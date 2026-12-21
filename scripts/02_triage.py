"""Set the "not sure" line on 2016 notes, then test it on 2017 notes.

    python scripts/02_triage.py --work work --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sight_reader import audit, calibrate, triage
from sight_reader.data import FIELDS

MAX_ERROR = 0.02       # share of accepted notes that may differ from the human coder
SHORTLIST_MISS = 0.01  # how often the shortlist may leave out the coder's answer
REREAD = 0.02          # share of records to mark for rereading


def load(work: Path, name: str) -> tuple[pd.DataFrame, list[np.ndarray], np.ndarray]:
    z = np.load(work / f"{name}_logits.npz")
    return pd.read_parquet(work / f"{name}.parquet"), [z[f] for f in FIELDS], z["y"]


def bootstrap_mean(x: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> list[float]:
    """95% interval for a share, by redrawing counts."""
    x = np.asarray(x, float)
    means = rng.binomial(len(x), x.mean(), draws) / len(x)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def subgroups(df: pd.DataFrame) -> dict[str, pd.Series]:
    age = pd.cut(df["age"], [-1, 4, 17, 64, 200], labels=["0 to 4", "5 to 17", "18 to 64", "65 and over"])
    race = df["race"].where(df["race"].isin(["White", "Black", "Asian"]), "Other or not stated")
    return {"age": age.astype(str), "sex": df["sex"], "race": race}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    _, cal_logits, cal_y = load(args.work, "calibrate")
    test, test_logits, y = load(args.work, "test")
    labels = json.loads((args.work / "labels.json").read_text())
    baseline = json.loads((args.work / "baseline.json").read_text())

    # One half sets the temperature, the other half sets the limits.
    half = rng.permutation(len(cal_y)) < len(cal_y) // 2
    temps = [calibrate.fit_temperature(z[half], cal_y[half, j]) for j, z in enumerate(cal_logits)]
    cal_p = [calibrate.probabilities(z[~half], t) for z, t in zip(cal_logits, temps)]
    test_p = [calibrate.probabilities(z, t) for z, t in zip(test_logits, temps)]
    y_cal = cal_y[~half]

    report: dict = {"test_notes": len(test), "fields": {}}
    keep = {}
    for j, f in enumerate(FIELDS):
        right = test_p[j].argmax(1) == y[:, j]
        raw = calibrate.probabilities(test_logits[j])
        cut = calibrate.conformal_cutoff(cal_p[j], y_cal[:, j], SHORTLIST_MISS)
        keep[f] = calibrate.shortlist(test_p[j], cut)
        report["fields"][f] = {
            "codes": len(labels[f]), "baseline_accuracy": baseline[f],
            "accuracy": float(right.mean()), "accuracy_95ci": bootstrap_mean(right, rng),
            "temperature": temps[j], "shortlist_cutoff": cut,
            "reread_cutoff": float(np.quantile(audit.disagreement(cal_p[j], y_cal[:, j]), 1 - REREAD)),
            "calibration_error_before": calibrate.calibration_error(raw.max(1), right),
            "calibration_error_after": calibrate.calibration_error(test_p[j].max(1), right),
            "shortlist_covers_coder": float(keep[f][np.arange(len(y)), np.maximum(y[:, j], 0)].mean()),
            "shortlist_average_length": float(keep[f].sum(1).mean()),
        }

    cal_conf = triage.joint_confidence(cal_p)
    cal_right = np.all([p.argmax(1) == y_cal[:, j] for j, p in enumerate(cal_p)], axis=0)
    conf = triage.joint_confidence(test_p)
    right = np.all([p.argmax(1) == y[:, j] for j, p in enumerate(test_p)], axis=0)
    report["both_fields_accuracy"] = float(right.mean())
    rows = []
    for target in (0.01, 0.015, 0.02, 0.03, 0.04):
        lim = calibrate.accept_limit(cal_conf, cal_right, target)
        take = conf >= lim.confidence
        rows.append({"promised_max_error": target, "confidence_limit": lim.confidence,
                     "accepted_2017": take.mean(),
                     "error_2017": 1 - right[take].mean() if take.any() else np.nan})
    limits = pd.DataFrame(rows)
    limits.to_csv(args.out / "limits.csv", index=False, float_format="%.4f")
    limit = float(limits.set_index("promised_max_error").loc[MAX_ERROR, "confidence_limit"])
    accepted = conf >= limit

    groups = []
    for name, g in subgroups(test).items():
        for level in sorted(g.unique()):
            m = (g == level).to_numpy()
            if level not in ("", "nan") and m.sum() >= 200:
                groups.append({"group": name, "level": level, "notes": int(m.sum()),
                               "both_fields_accuracy": right[m].mean(), "accepted": accepted[m].mean(),
                               "error_when_accepted": 1 - right[m & accepted].mean()})
    pd.DataFrame(groups).to_csv(args.out / "subgroups.csv", index=False, float_format="%.4f")

    found = []
    for j, f in enumerate(FIELDS):
        # Which codes get mixed up is learned from 2016, then planted in 2017.
        for kind, table in [("any wrong code", None), ("a code often mixed up with it",
                                                       audit.mix_ups(cal_p[j], y_cal[:, j]))]:
            damaged, changed = audit.plant_errors(y[:, j], 0.01, rng, table)
            score = audit.disagreement(test_p[j], damaged)
            found += [{"field": f, "planted": kind, "reread": share,
                       "planted_errors_found": audit.errors_found(score, changed, share)}
                      for share in (0.01, 0.02, 0.05, 0.10)]
    pd.DataFrame(found).to_csv(args.out / "planted_errors.csv", index=False, float_format="%.4f")

    order = np.argsort(conf)[::-1]
    pd.DataFrame({"accepted": np.arange(1, len(order) + 1) / len(order),
                  "error": np.cumsum(~right[order]) / np.arange(1, len(order) + 1)}
                 ).iloc[499::250].to_csv(args.out / "risk_curve.csv", index=False, float_format="%.5f")
    report.update(max_error=MAX_ERROR, confidence_limit=limit,
                  accepted_share=float(accepted.mean()), error_when_accepted=float(1 - right[accepted].mean()),
                  accuracy_on_the_rest=float(right[~accepted].mean()))
    (args.out / "fast_reader.json").write_text(json.dumps(report, indent=2) + "\n")

    out = test[["case_num", "note", "age", "sex", "race"]].copy()
    out["confidence"], out["accepted"] = conf, accepted
    for j, f in enumerate(FIELDS):
        names = np.array(labels[f])
        out[f"{f}_coder"] = test[f]
        out[f"{f}_fast"] = names[test_p[j].argmax(1)]
        out[f"{f}_options"] = [names[k].tolist() for k in keep[f]]
        out[f"{f}_disagreement"] = audit.disagreement(test_p[j], y[:, j])
    out.to_parquet(args.work / "triage.parquet")
    print(json.dumps(report, indent=2))
    print(limits.to_string(index=False))
    print(pd.DataFrame(groups).round(3).to_string(index=False))
    print(pd.DataFrame(found).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
