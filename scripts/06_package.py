"""Save the trained reader and its limits as a folder anyone can use.

    python scripts/06_package.py --work work --encoder models/minilm --results results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sight_reader import encoder, ready
from sight_reader.data import FIELDS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ready.MODEL)
    args = p.parse_args()

    labels = json.loads((args.work / "labels.json").read_text())
    report = json.loads((args.results / "fast_reader.json").read_text())
    model = encoder.FastReader(encoder.pretrained_encoder(args.encoder), [len(labels[f]) for f in FIELDS])
    model.load_state_dict(torch.load(args.work / "reader.pt", weights_only=True))
    fields = report["fields"]
    ready.save(model, args.encoder / "tokenizer.json", ready.Settings(
        labels=labels, confidence_limit=report["confidence_limit"],
        encoder=json.loads((args.encoder / "config.json").read_text()),
        **{k: {f: fields[f][k] for f in FIELDS}
           for k in ("temperature", "shortlist_cutoff", "reread_cutoff")}), args.out)

    # The saved copy must give the answers that were scored.
    test = pd.read_parquet(args.work / "triage.parquet")
    got = ready.Reader(args.out).read(test["note"].tolist(), test[[f"{f}_coder" for f in FIELDS]].set_axis(FIELDS, axis=1))
    for f in FIELDS:
        print(f"{f}: same answer on {np.mean(got[f] == test[f'{f}_fast']):.3%}, "
              f"matches the coder on {np.mean(got[f] == test[f'{f}_coder']):.2%}, "
              f"marked for rereading {got[f'{f}_reread'].mean():.2%}")
    print(f"same route on {np.mean((got['route'] == 'coded') == test['accepted']):.3%}")


if __name__ == "__main__":
    main()
