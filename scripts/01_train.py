"""Train the word-count baseline and the fast reader on the same notes.

    python scripts/01_train.py --records data/injuries.csv --encoder models/minilm --out work
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from sight_reader import data, encoder


def train_baseline(train, test) -> dict[str, float]:
    """Word pairs and a linear model. Anything fancier has to beat this."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    x, z = vec.fit_transform(train["note"]), vec.transform(test["note"])
    scores = {}
    for field in data.FIELDS:
        model = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=8, tol=None,
                              random_state=0, n_jobs=-1).fit(x, train[field])
        scores[field] = float((model.predict(z) == test[field]).mean())
    return scores


def train_reader(model, token_ids, y, epochs: float, batch: int, lr: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    lengths = np.array([len(t) for t in token_ids])
    batches = []
    while len(batches) < epochs * len(lengths) / batch:
        batches += encoder.bucketed_batches(lengths, batch, rng)
    batches = batches[:math.ceil(epochs * len(lengths) / batch)]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": lr},
                             {"params": head, "lr": lr * 5}], weight_decay=0.01)
    warm = max(1, len(batches) // 20)
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (len(batches) - s) / (len(batches) - warm))))
    model.train()
    start, running = time.time(), 0.0
    for step, idx in enumerate(batches, 1):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(*encoder.pad([token_ids[i] for i in idx]))
        target = torch.tensor(y[idx])
        loss = sum(torch.nn.functional.cross_entropy(z.float(), target[:, j])
                   for j, z in enumerate(logits))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
        opt.zero_grad()
        running += loss.item()
        if step % 100 == 0:
            print(f"{step}/{len(batches)} loss {running / 100:.3f} "
                  f"{step * batch / (time.time() - start):.0f} notes/s", flush=True)
            running = 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=300_000)
    p.add_argument("--holdout", type=int, default=60_000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    sizes = {"train": args.train, "calibrate": args.holdout, "test": args.holdout}
    splits = data.split_by_year(data.load_records(args.records), sizes, args.seed)
    labels = data.label_index(splits["train"])
    print({k: len(v) for k, v in splits.items()}, flush=True)
    for name, part in splits.items():
        part.to_parquet(args.out / f"{name}.parquet")

    baseline = train_baseline(splits["train"], splits["test"])
    print("baseline", baseline, flush=True)
    (args.out / "baseline.json").write_text(json.dumps(baseline))
    (args.out / "labels.json").write_text(json.dumps(labels))

    tok = encoder.load_tokenizer(args.encoder)
    model = encoder.FastReader(encoder.pretrained_encoder(args.encoder),
                               [len(labels[f]) for f in data.FIELDS])
    ids = encoder.tokenize(tok, splits["train"]["note"].tolist())
    train_reader(model, ids, data.encode_labels(splits["train"], labels),
                 args.epochs, args.batch, args.lr, args.seed)
    torch.save(model.state_dict(), args.out / "reader.pt")

    for name in ("calibrate", "test"):
        part = splits[name]
        logits = encoder.predict_logits(model, encoder.tokenize(tok, part["note"].tolist()))
        y = data.encode_labels(part, labels)
        np.savez_compressed(args.out / f"{name}_logits.npz", y=y,
                            **dict(zip(data.FIELDS, logits)))
        print(name, {f: round(float((z.argmax(1) == y[:, j]).mean()), 4)
                     for j, (f, z) in enumerate(zip(data.FIELDS, logits))}, flush=True)


if __name__ == "__main__":
    main()
