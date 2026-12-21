"""Ask the language model about notes the fast reader was not sure of.

    python scripts/03_second_opinion.py --work work --encoder models/minilm \\
        --model models/qwen3-4b-instruct --out results

Use --url instead of --model to send the notes to a running chat server.
Answers are saved as they arrive, so a stopped run picks up where it left off.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from sight_reader import encoder
from sight_reader.data import FIELDS
from sight_reader.llm import ChatReader
from sight_reader.local import LocalReader
from sight_reader.retrieve import CodedNotes

# name: (which notes, how many, similar notes shown, use the shortlist)
RUNS = {
    "full": ("unsure", 320, 6, True),
    "no_examples": ("unsure", 96, 0, True),
    "no_shortlist": ("unsure", 96, 6, False),
    "random_notes": ("any", 96, 6, True),
}


def example_bank(work: Path, enc, tok) -> CodedNotes:
    train = pd.read_parquet(work / "train.parquet", columns=["note", *FIELDS])
    saved = work / "train_vectors.npy"
    if saved.exists():
        vectors = np.load(saved)
    else:
        vectors = encoder.embed(enc, encoder.tokenize(tok, train["note"].tolist()))
        np.save(saved, vectors)
    return CodedNotes(vectors, train)


def ask_server(url: str):
    reader = ChatReader(url)
    return lambda notes, options, examples: [reader.read(*x) for x in zip(notes, options, examples)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--model", type=Path, help="folder with an open chat model")
    where.add_argument("--url", help="address of a chat server")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    p.add_argument("--limit", type=int, help="fewer notes, for a quick try")
    args = p.parse_args()

    notes = pd.read_parquet(args.work / "triage.parquet")
    labels = json.loads((args.work / "labels.json").read_text())
    # The original encoder, not the trained one, so the two readers stay separate.
    enc, tok = encoder.pretrained_encoder(args.encoder), encoder.load_tokenizer(args.encoder)
    bank = example_bank(args.work, enc, tok)
    read_many = ask_server(args.url) if args.url else LocalReader(args.model).read_many
    args.out.mkdir(parents=True, exist_ok=True)

    for name in args.runs:
        which, count, k, short = RUNS[name]
        pool = notes[~notes["accepted"]] if which == "unsure" else notes
        # The same seed gives smaller runs the first notes of the bigger one.
        sample = pool.sample(frac=1, random_state=1).head(args.limit or count)
        path = args.out / f"llm_{name}.jsonl"
        done = {json.loads(line)["case_num"] for line in path.open()} if path.exists() else set()
        todo = sample[~sample["case_num"].isin(done)]
        vectors = encoder.embed(enc, encoder.tokenize(tok, todo["note"].tolist()))
        similar = bank.similar(vectors, k) if k and len(todo) else [None] * len(todo)
        # Options stay in alphabetical order so they do not give away the first answer.
        options = [{f: sorted(r[f"{f}_options"]) if short else labels[f] for f in FIELDS}
                   for r in todo.to_dict("records")]
        cases, texts = todo["case_num"].tolist(), todo["note"].tolist()
        with path.open("a") as out:
            for i in range(0, len(todo), args.batch):
                part = slice(i, i + args.batch)
                start = time.time()
                readings = read_many(texts[part], options[part], similar[part])
                seconds = round((time.time() - start) / len(readings), 2)
                for case, reading in zip(cases[part], readings):
                    out.write(json.dumps({"case_num": case, **asdict(reading), "seconds": seconds}) + "\n")
                out.flush()
                print(f"{name} {min(i + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
