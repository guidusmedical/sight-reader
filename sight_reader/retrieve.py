"""Find already coded notes that resemble a new one."""

from __future__ import annotations

import numpy as np
import pandas as pd


class CodedNotes:
    """Exact nearest neighbour search over unit vectors."""

    def __init__(self, vectors: np.ndarray, records: pd.DataFrame):
        if len(vectors) != len(records):
            raise ValueError("One vector is needed per record")
        self.vectors = vectors.astype(np.float32)
        self.records = records.reset_index(drop=True)

    def similar(self, query: np.ndarray, k: int) -> list[pd.DataFrame]:
        found = []
        for start in range(0, len(query), 64):
            scores = query[start:start + 64].astype(np.float32) @ self.vectors.T
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            for row, idx in zip(scores, top):
                found.append(self.records.iloc[idx[np.argsort(-row[idx])]])
        return found
