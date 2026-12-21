"""Load the public injury records and split them by year.

Each record is one emergency visit: a short note, plus the body part and
diagnosis that a trained coder assigned after reading the chart.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ("body_part", "diagnosis")
SPLITS = {"train": ("2013", "2014", "2015"), "calibrate": ("2016",), "test": ("2017",)}


def clean_note(text: str) -> str:
    """Repair the export quirks without changing what the note says."""
    text = re.sub(r"\*{2,}", " [removed] ", text)     # brand names blanked by the agency
    text = re.sub(r"DX\s*[:=.\-]+", " DX: ", text)    # "TREEDX. CONTUSION", "DX=FRACTURE"
    text = re.sub(r"[#%=\s]+$", "", text)             # end markers left by coders
    return re.sub(r"\s+", " ", text).strip()


def note_key(text: str) -> str:
    """Letters and digits only, for finding the same note in two years."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def load_records(path: Path) -> pd.DataFrame:
    """Read the CSV written by scripts/00_get_data.R."""
    cols = ["case_num", "trmt_date", "age", "sex", "race", "body_part", "diag", "narrative"]
    df = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)
    df = df.rename(columns={"diag": "diagnosis", "narrative": "raw_note"})
    df["note"] = df["raw_note"].map(clean_note)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["year"] = df["trmt_date"].str[:4]
    usable = df["note"].str.len().ge(10) & df["body_part"].ne("") & df["diagnosis"].ne("")
    return df[usable].reset_index(drop=True)


def split_by_year(df: pd.DataFrame, sizes: dict[str, int], seed: int = 0) -> dict[str, pd.DataFrame]:
    """Train on early years, set thresholds on the next, test on the last.

    A random split would let the model see the same season, hospital habits and
    copied phrases it is tested on. Notes whose text already appears in an
    earlier split are dropped for the same reason.
    """
    seen: set[str] = set()
    out = {}
    for name, years in SPLITS.items():
        part = df[df["year"].isin(years)]
        keys = part["note"].map(note_key)
        part = part[~keys.isin(seen) & ~keys.duplicated()]
        seen.update(keys)
        n = min(sizes.get(name, len(part)), len(part))
        out[name] = part.sample(n, random_state=seed).reset_index(drop=True)
    return out


def label_index(train: pd.DataFrame) -> dict[str, list[str]]:
    """Fixed label order for each field, taken from training data only."""
    return {f: sorted(train[f].unique()) for f in FIELDS}


def encode_labels(df: pd.DataFrame, labels: dict[str, list[str]]) -> np.ndarray:
    """Integer codes, with -1 for a label never seen in training."""
    return np.column_stack([
        pd.Index(labels[f]).get_indexer(df[f]) for f in FIELDS]).astype(np.int64)
