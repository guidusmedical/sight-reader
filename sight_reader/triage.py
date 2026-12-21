"""Decide which notes need a person, and how much of their time."""

from __future__ import annotations

import numpy as np
import pandas as pd

AUTO = "coded"
QUICK = "person, quick check"   # both readers gave the same answer, with real quotes
FULL = "person, full read"


def joint_confidence(probs: list[np.ndarray]) -> np.ndarray:
    """Confidence that every field is right, as weak as the weakest field."""
    return np.min([p.max(1) for p in probs], axis=0)


def route(confidence: np.ndarray, limit: float, fast: pd.DataFrame,
          careful: pd.DataFrame | None = None) -> pd.Series:
    """Send every unsure note to a person, sorted by how much help it comes with.

    The first design coded a note when both readers agreed. On hard notes that
    was wrong too often, so agreement now only decides how the note is presented.
    """
    out = np.where(confidence >= limit, AUTO, FULL).astype(object)
    if careful is not None:
        same = np.all([fast[f].to_numpy() == careful[f].to_numpy()
                       for f in ("body_part", "diagnosis")], axis=0)
        agreed = same & careful["quotes_found"].to_numpy().astype(bool)
        out[(out == FULL) & agreed] = QUICK
    return pd.Series(out, index=fast.index, name="route")
