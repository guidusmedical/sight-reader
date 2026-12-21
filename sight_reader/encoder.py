"""The fast reader: a small transformer with one output head per field."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from transformers import BertConfig, BertModel

MAX_TOKENS = 64
LAYER_ORDER = ("attention.self.query", "attention.self.key", "attention.self.value",
               "attention.output.dense", "intermediate.dense", "output.dense")


def load_tokenizer(folder: Path) -> Tokenizer:
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(MAX_TOKENS)
    tok.no_padding()
    return tok


def pretrained_encoder(folder: Path) -> BertModel:
    """Rebuild all-MiniLM-L6-v2 in PyTorch from its published ONNX file.

    The ONNX export keeps names for embeddings and biases, but stores the weight
    matrices unnamed, transposed, and in the order the layers run.
    """
    import onnx
    from onnx import numpy_helper

    config = BertConfig.from_pretrained(folder)
    model = BertModel(config, add_pooling_layer=False)
    arrays = [(t.name, numpy_helper.to_array(t))
              for t in onnx.load(str(folder / "model.onnx")).graph.initializer]
    state = {n: torch.tensor(a) for n, a in arrays if not n.startswith("onnx::")}
    state.pop("embeddings.position_ids", None)
    matrices = [a for n, a in arrays if n.startswith("onnx::MatMul")]
    names = [f"encoder.layer.{i}.{part}.weight"
             for i in range(config.num_hidden_layers) for part in LAYER_ORDER]
    if len(matrices) != len(names):
        raise ValueError(f"Expected {len(names)} weight matrices, found {len(matrices)}")
    state.update({n: torch.tensor(m.T.copy()) for n, m in zip(names, matrices)})
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any("position_ids" not in m for m in missing):
        raise ValueError(f"Weights do not fit: missing {missing}, unexpected {unexpected}")
    return model


def pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average the word vectors, ignoring padding."""
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)


class FastReader(nn.Module):
    """One shared encoder, two answers: body part and diagnosis."""

    def __init__(self, encoder: BertModel, sizes: list[int]):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.body = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Dropout(0.1))
        self.heads = nn.ModuleList(nn.Linear(width, n) for n in sizes)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        shared = self.body(torch.cat([hidden[:, 0], pool(hidden, mask)], dim=1))
        return [head(shared) for head in self.heads]


def tokenize(tok: Tokenizer, notes: list[str]) -> list[list[int]]:
    return [e.ids for e in tok.encode_batch(notes)]


def pad(batch: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(map(len, batch))
    ids = torch.zeros(len(batch), width, dtype=torch.long)
    mask = torch.zeros(len(batch), width, dtype=torch.long)
    for i, row in enumerate(batch):
        ids[i, :len(row)] = torch.tensor(row)
        mask[i, :len(row)] = 1
    return ids, mask


def bucketed_batches(lengths: np.ndarray, size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Batch notes of similar length together, so little time goes to padding."""
    order = np.argsort(lengths + rng.uniform(0, 4, len(lengths)))
    batches = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def predict_logits(model: FastReader, token_ids: list[list[int]], batch: int = 256) -> list[np.ndarray]:
    model.eval()
    order = np.argsort([len(t) for t in token_ids])
    out = [np.zeros((len(token_ids), h.out_features), np.float32) for h in model.heads]
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(*pad([token_ids[j] for j in idx]))
        for store, part in zip(out, logits):
            store[idx] = part.float().numpy()
    return out


@torch.inference_mode()
def embed(encoder: BertModel, token_ids: list[list[int]], batch: int = 256) -> np.ndarray:
    """Unit length note vectors, for finding similar notes."""
    encoder.eval()
    order = np.argsort([len(t) for t in token_ids])
    out = np.zeros((len(token_ids), encoder.config.hidden_size), np.float32)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        ids, mask = pad([token_ids[j] for j in idx])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        out[idx] = nn.functional.normalize(pool(hidden.float(), mask), dim=1).numpy()
    return out
