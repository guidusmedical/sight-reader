"""Find records where the note and the recorded code tell different stories."""

from __future__ import annotations

import numpy as np


def disagreement(prob: np.ndarray, recorded: np.ndarray) -> np.ndarray:
    """How much more the note supports its best code than the recorded one."""
    rows = np.arange(len(prob))
    support = np.where(recorded >= 0, prob[rows, np.maximum(recorded, 0)], 0.0)
    return np.log(prob.max(1) + 1e-9) - np.log(support + 1e-9)


def mix_ups(prob: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How often each true code (row) is mistaken for each other code (column)."""
    known = y >= 0
    counts = np.zeros((prob.shape[1], prob.shape[1]))
    np.add.at(counts, (y[known], prob[known].argmax(1)), 1)
    np.fill_diagonal(counts, 0)
    return counts


def plant_errors(y: np.ndarray, share: float, rng: np.random.Generator,
                 confusions: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Swap a share of codes for wrong ones. Returns the codes and which rows changed.

    Without confusions, the wrong code is any other common code, like a slip of
    the hand. With confusions, it is one that really gets mixed up with the
    right one, such as wrist for hand, which is much harder to spot.
    """
    damaged = y.copy()
    known = np.flatnonzero(y >= 0)
    rows = rng.choice(known, int(round(share * len(y))), replace=False)
    common = np.bincount(y[known])
    for r in rows:
        weights = common.astype(float) if confusions is None else confusions[y[r]].astype(float)
        if weights.sum() == 0:
            weights = common.astype(float)
        weights = weights.copy()
        weights[y[r]] = 0
        damaged[r] = rng.choice(len(weights), p=weights / weights.sum())
    changed = np.zeros(len(y), bool)
    changed[rows] = True
    return damaged, changed


def errors_found(score: np.ndarray, changed: np.ndarray, review: float) -> float:
    """Share of planted errors caught when a person rereads the top slice."""
    top = np.argsort(-score, kind="stable")[:int(round(review * len(score)))]
    return float(changed[top].sum() / changed.sum())
