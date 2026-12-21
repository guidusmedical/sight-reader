"""Make a sheet for a person to code notes without seeing any answers, then score it.

    python scripts/05_blind_review.py make  --work work --sheet work/review.csv
    python scripts/05_blind_review.py score --work work --sheet work/review.csv

The human codes in the data are not perfect either. A fresh reading of the notes
where the coder and the fast reader differ shows which one was usually right.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sight_reader.data import FIELDS


def make(notes: pd.DataFrame, sheet: Path, count: int) -> None:
    differ = np.logical_or.reduce([notes[f"{f}_fast"] != notes[f"{f}_coder"] for f in FIELDS])
    sure = notes["accepted"].to_numpy()
    # Half are confident disagreements. Half are ordinary notes, so the reviewer cannot guess.
    pick = pd.concat([notes[differ & sure].sample(count // 2, random_state=0),
                      notes[~differ].sample(count - count // 2, random_state=0)])
    pick = pick.sample(frac=1, random_state=1)
    for f in FIELDS:
        # Both answers are always offered, in alphabetical order, with nothing marking the source.
        pick[f"{f}_choices"] = [" / ".join(sorted({*r[f"{f}_options"], r[f"{f}_coder"]}))
                                for r in pick.to_dict("records")]
    cols = ["case_num", "note", *(f"{f}_choices" for f in FIELDS)]
    pick[cols].assign(**{f"my_{f}": "" for f in FIELDS}).to_csv(sheet, index=False)
    print(f"Wrote {len(pick)} notes to {sheet}. Fill in the my_ columns.")


def score(notes: pd.DataFrame, sheet: Path) -> None:
    mine = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    d = mine[["case_num", *(f"my_{f}" for f in FIELDS)]].merge(notes, on="case_num")
    for f in FIELDS:
        filled = d[d[f"my_{f}"].ne("")]
        split = filled[filled[f"{f}_fast"] != filled[f"{f}_coder"]]
        print(f"{f}: {len(filled)} read, coder right {(filled[f'my_{f}'] == filled[f'{f}_coder']).mean():.0%}, "
              f"fast reader right {(filled[f'my_{f}'] == filled[f'{f}_fast']).mean():.0%}")
        if len(split):
            print(f"  where they differ ({len(split)}): sided with coder "
                  f"{(split[f'my_{f}'] == split[f'{f}_coder']).sum()}, with fast reader "
                  f"{(split[f'my_{f}'] == split[f'{f}_fast']).sum()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["make", "score"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--sheet", type=Path, required=True)
    p.add_argument("--count", type=int, default=40)
    args = p.parse_args()
    notes = pd.read_parquet(args.work / "triage.parquet")
    if args.step == "make":
        if args.sheet.exists():
            raise SystemExit(f"{args.sheet} exists. Move it first so no answers are lost.")
        make(notes, args.sheet, args.count)
    else:
        score(notes, args.sheet)


if __name__ == "__main__":
    main()
