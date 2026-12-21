"""Score the second opinions and draw the figures.

    python scripts/04_report.py --work work --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sight_reader.evaluate import load_run, score, if_agreement_were_trusted


def draw(out: Path, fast: dict, second: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    curve = pd.read_csv(out / "risk_curve.csv")
    x, y = fast["accepted_share"] * 100, fast["error_when_accepted"] * 100
    left.plot(curve["accepted"] * 100, curve["error"] * 100, color="#1f5fa8", lw=2)
    left.axhline(fast["max_error"] * 100, color="#888", lw=1, ls="--")
    left.text(1, fast["max_error"] * 100 + .12, "limit set in advance: 2%", color="#555", fontsize=9)
    left.plot(x, y, "o", color="#c2571a", ms=8)
    left.annotate(f"cutoff chosen on 2016 notes:\n{x:.0f}% coded, {y:.1f}% differ", (x, y),
                  xytext=(-40, 45), textcoords="offset points", ha="right", color="#c2571a", fontsize=9,
                  arrowprops={"arrowstyle": "-", "color": "#c2571a"})
    left.set(xlabel="Notes coded without a person (%)", ylabel="Differ from the human coder (%)",
             title="Fast reader on 60,000 notes from 2017", xlim=(0, 101), ylim=(0, 5))
    bars = [("Notes it was sure of", 1 - fast["error_when_accepted"], "#1f5fa8"),
            ("Unsure, but both readers agree", second["right_when_agreed"], "#7fb0de"),
            ("Unsure, readers differ", second["fast_reader_right_when_not_agreed"], "#c2571a")]
    for i, (_, share, colour) in enumerate(bars):
        right.barh(i, share * 100, color=colour)
        right.text(share * 100 + 1, i, f"{share:.0%}", va="center")
    right.set_yticks(range(3), [b[0] for b in bars])
    right.invert_yaxis()
    right.set(xlabel="Match the human coder on both codes (%)", title="Agreement helps, but not enough",
              xlim=(0, 110), xticks=range(0, 101, 25))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "triage.png", dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    notes = pd.read_parquet(args.work / "triage.parquet")
    fast = json.loads((args.out / "fast_reader.json").read_text())
    runs = {f.stem.removeprefix("llm_"): load_run(f, notes) for f in sorted(args.out.glob("llm_*.jsonl"))}
    rows = [{"run": k, **score(d)} for k, d in runs.items()]
    # Compare settings on the very same notes.
    shared = set.intersection(*(set(runs[k]["case_num"]) for k in runs if k != "random_notes"))
    rows += [{"run": f"{k}, shared notes", **score(d[d["case_num"].isin(shared)])}
             for k, d in runs.items() if k != "random_notes"]
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "second_opinion.csv", index=False, float_format="%.4f")
    trusted = if_agreement_were_trusted(runs["full"], fast, np.random.default_rng(0))
    (args.out / "if_agreement_were_trusted.json").write_text(json.dumps(trusted, indent=2) + "\n")
    draw(args.out, fast, score(runs["full"]))
    print(table.round(3).T.to_string())
    print(json.dumps(trusted, indent=2))


if __name__ == "__main__":
    main()
