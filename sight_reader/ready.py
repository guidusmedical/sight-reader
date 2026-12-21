"""The trained reader, ready to use on new notes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from transformers import BertConfig, BertModel

from . import audit, calibrate, encoder, triage
from .data import FIELDS, clean_note

MODEL = Path(__file__).parent / "model"
PUNCTUATION = ".,;:"
MATTERS = 0.05   # a word counts as relied on when covering it costs this much confidence


def percent(p: float) -> str:
    """Never shows 100%, because nothing here is certain."""
    return "over 99%" if p > 0.99 else f"{p:.0%}"


@dataclass(frozen=True)
class Settings:
    """Everything learned from the calibration year, stored beside the weights."""

    labels: dict[str, list[str]]
    temperature: dict[str, float]
    shortlist_cutoff: dict[str, float]
    reread_cutoff: dict[str, float]
    confidence_limit: float
    encoder: dict


def save(model: encoder.FastReader, tokenizer: Path, settings: Settings, folder: Path) -> None:
    """Store the reader at half precision, which halves the download."""
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.half().contiguous() for k, v in model.state_dict().items()
               if v.is_floating_point()}, folder / "weights.safetensors")
    (folder / "tokenizer.json").write_bytes(tokenizer.read_bytes())
    (folder / "settings.json").write_text(json.dumps(vars(settings), indent=1) + "\n")


class Reader:
    """Codes notes, says how sure it is, and shows the words it relied on."""

    def __init__(self, folder: Path = MODEL):
        self.settings = s = Settings(**json.loads((folder / "settings.json").read_text()))
        self.tok = encoder.load_tokenizer(folder)
        self.model = encoder.FastReader(BertModel(BertConfig(**s.encoder), add_pooling_layer=False),
                                        [len(s.labels[f]) for f in FIELDS])
        weights = {k: v.float() for k, v in load_file(folder / "weights.safetensors").items()}
        missing, unexpected = self.model.load_state_dict(weights, strict=False)
        if unexpected or any("position_ids" not in m for m in missing):
            raise ValueError(f"Weights do not fit: missing {missing}, unexpected {unexpected}")

    def probabilities(self, notes: list[str]) -> dict[str, np.ndarray]:
        logits = encoder.predict_logits(self.model, encoder.tokenize(self.tok, notes))
        return {f: calibrate.probabilities(z, self.settings.temperature[f])
                for f, z in zip(FIELDS, logits)}

    def read(self, notes: list[str], on_file: pd.DataFrame | None = None) -> pd.DataFrame:
        """One row per note. With codes on file, also marks the ones worth rereading."""
        s = self.settings
        notes = [clean_note(n) for n in notes]
        prob = self.probabilities(notes)
        out = pd.DataFrame({"note": notes})
        for f, p in prob.items():
            names = np.array(s.labels[f])
            out[f] = names[p.argmax(1)]
            out[f"{f}_confidence"] = p.max(1)
            keep = calibrate.shortlist(p, s.shortlist_cutoff[f])
            # Most likely code first.
            out[f"{f}_options"] = [names[[j for j in np.argsort(-row) if k[j]]].tolist()
                                   for row, k in zip(p, keep)]
            if on_file is not None and f in on_file:
                recorded = pd.Index(s.labels[f]).get_indexer(on_file[f])
                if (recorded < 0).any():
                    bad = sorted(set(on_file[f][recorded < 0].astype(str)))
                    raise ValueError(f"Unknown {f} codes: {'; '.join(bad)}.\nChoose from: {'; '.join(s.labels[f])}")
                out[f"{f}_on_file"] = on_file[f].to_numpy()
                out[f"{f}_reread"] = audit.disagreement(p, recorded) >= s.reread_cutoff[f]
        sure = triage.joint_confidence(list(prob.values())) >= s.confidence_limit
        out["route"] = np.where(sure, triage.AUTO, "person")
        return out

    def evidence(self, note: str) -> tuple[list[str], dict[str, np.ndarray]]:
        """How far confidence in each answer falls when each word is covered up.

        Every copy of the word is covered at once. Otherwise a body part named
        twice would look as if it did not matter.
        """
        words = clean_note(note).split()
        plain = [w.strip(PUNCTUATION) for w in words]
        covered = [" ".join(w for w, q in zip(words, plain) if q != p) for p in plain]
        prob = self.probabilities([" ".join(words), *covered])
        return words, {f: p[0].max() - p[1:, p[0].argmax()] for f, p in prob.items()}
