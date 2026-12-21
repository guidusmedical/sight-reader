"""Score each reader against the human coder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import triage
from .data import FIELDS


def both_right(df: pd.DataFrame, who: str) -> pd.Series:
    return np.logical_and.reduce([df[f"{f}_{who}"] == df[f"{f}_coder"] for f in FIELDS])


def load_run(path: Path, notes: pd.DataFrame) -> pd.DataFrame:
    answers = pd.DataFrame([json.loads(line) for line in path.open()])
    answers = answers.rename(columns={f: f"{f}_careful" for f in FIELDS})
    d = answers.merge(notes, on="case_num", validate="one_to_one")
    fast = d[[f"{f}_fast" for f in FIELDS]].set_axis(FIELDS, axis=1)
    careful = d[[f"{f}_careful" for f in FIELDS]].set_axis(FIELDS, axis=1).assign(
        quotes_found=d["quotes_found"])
    # Every note here is treated as unsure, so the route shows what the second opinion adds.
    d["agreed"] = triage.route(np.zeros(len(d)), 1.0, fast, careful).eq(triage.QUICK)
    d["fast_right"], d["careful_right"] = both_right(d, "fast"), both_right(d, "careful")
    return d


def score(d: pd.DataFrame) -> dict:
    return {
        "notes": len(d), "fast_reader_right": d["fast_right"].mean(),
        "language_model_right": d["careful_right"].mean(), "quotes_found": d["quotes_found"].mean(),
        "agreed": d["agreed"].mean(), "right_when_agreed": d.loc[d["agreed"], "fast_right"].mean(),
        "fast_reader_right_when_not_agreed": d.loc[~d["agreed"], "fast_right"].mean(),
        "median_seconds": d["seconds"].median(),
    }


def if_agreement_were_trusted(d: pd.DataFrame, fast: dict, rng: np.random.Generator, draws: int = 2000) -> dict:
    """What would happen if agreement between the readers replaced the person?

    The interval covers the sampling of unsure notes, which is by far the
    smaller sample. The accepted notes number in the tens of thousands.
    """
    a, err = fast["accepted_share"], fast["error_when_accepted"]
    agreed, right = d["agreed"].to_numpy(), d["fast_right"].to_numpy()

    def combine(idx: np.ndarray) -> tuple[float, float]:
        extra = (1 - a) * agreed[idx].mean()
        wrong = a * err + (1 - a) * (agreed[idx] & ~right[idx]).mean()
        return a + extra, wrong / (a + extra)

    repeats = np.array([combine(rng.integers(0, len(d), len(d))) for _ in range(draws)])
    share, error = combine(np.arange(len(d)))
    low, high = np.percentile(repeats, [2.5, 97.5], axis=0)
    return {"coded_without_a_person": share, "coded_95ci": [low[0], high[0]],
            "error_when_coded": error, "error_95ci": [low[1], high[1]]}
