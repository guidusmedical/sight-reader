"""Run an open language model in this process, many notes at a time.

The model fills in a form. It writes each quote freely, but it can only pick
codes from the list, because every other word is blocked while it picks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch

from .data import FIELDS
from .llm import RULES, Reading, build_prompt, quote_in_note

TITLES = {"body_part": "Body part", "diagnosis": "Diagnosis"}
MAX_QUOTE_TOKENS = 24


@dataclass
class Form:
    """One note's answer, filled in token by token.

    Steps are ("fixed", ids), ("quote", field) or ("pick", field, choices).
    """

    steps: list[tuple]
    quote_end: int
    tokens: list[int] = field(default_factory=list)   # everything written so far
    answers: dict[str, list[int]] = field(default_factory=dict)
    current: list[int] = field(default_factory=list)  # tokens written in this step

    @property
    def done(self) -> bool:
        return not self.steps

    def allowed(self) -> list[int] | None:
        """Tokens that may come next, or None when any plain text is fine."""
        kind = self.steps[0][0]
        n = len(self.current)
        if kind == "fixed":
            return [self.steps[0][1][n]]
        if kind == "quote":
            return [self.quote_end] if n >= MAX_QUOTE_TOKENS else None
        return sorted({c[n] for c in self.steps[0][2] if c[:n] == self.current and len(c) > n})

    def write(self, token: int) -> None:
        self.tokens.append(token)
        self.current.append(token)
        kind, *rest = self.steps[0]
        if kind == "fixed":
            finished = len(self.current) == len(rest[0])
        elif kind == "quote":
            finished = token == self.quote_end
        else:
            finished = self.current in rest[1]
        if finished:
            if kind != "fixed":
                self.answers[f"{rest[0]}_{kind}"] = self.current
            self.steps, self.current = self.steps[1:], []


class LocalReader:
    def __init__(self, folder: Path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).eval()
        self.quote_end = self._ids('"')[0]
        self.opening = f'{TITLES[FIELDS[0]]} words: "'
        width = self.model.config.vocab_size
        words = self.tok.batch_decode([[i] for i in range(len(self.tok))])
        plain = torch.zeros(width, dtype=torch.bool)
        plain[:len(words)] = torch.tensor([bool(w) and '"' not in w and "\n" not in w for w in words])
        plain[self.tok.all_special_ids] = False
        plain[self.quote_end] = True
        self.blocked_in_quotes = ~plain

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _form(self, options: dict[str, list[str]]) -> Form:
        steps: list[tuple] = []
        for i, f in enumerate(FIELDS):
            if i:
                steps.append(("fixed", self._ids(f'{TITLES[f]} words: "')))
            steps.append(("quote", f))
            steps.append(("fixed", self._ids(f"\n{TITLES[f]}:")))
            steps.append(("pick", f, [self._ids(f" {o}\n") for o in options[f]]))
        return Form(steps, self.quote_end)

    def _prompt(self, note: str, options: dict[str, list[str]], examples) -> list[int]:
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": RULES},
             {"role": "user", "content": build_prompt(note, options, examples)}],
            tokenize=False, add_generation_prompt=True)
        return self._ids(text + self.opening)

    @torch.inference_mode()
    def read_many(self, notes: list[str], options: list[dict[str, list[str]]],
                  examples: list[pd.DataFrame | None]) -> list[Reading]:
        prompts = [self._prompt(*x) for x in zip(notes, options, examples)]
        forms = [self._form(o) for o in options]
        width = max(map(len, prompts))
        pad = self.tok.pad_token_id or 0
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts])
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
        cache = None
        while not all(f.done for f in forms):
            positions = (mask.cumsum(1) - 1).clamp(min=0)[:, -ids.shape[1]:]
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                             past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            chosen = [pad if f.done else self._next(f, z) for f, z in zip(forms, out.logits[:, -1].float())]
            ids = torch.tensor(chosen).unsqueeze(1)
            mask = torch.cat([mask, torch.ones(len(forms), 1, dtype=mask.dtype)], 1)
        return [self._reading(f, n) for f, n in zip(forms, notes)]

    def _next(self, form: Form, scores: torch.Tensor) -> int:
        allowed = form.allowed()
        if allowed is None:
            token = int(scores.masked_fill(self.blocked_in_quotes, -torch.inf).argmax())
        else:
            token = allowed[int(scores[allowed].argmax())]
        form.write(token)
        return token

    def _reading(self, form: Form, note: str) -> Reading:
        text = {k: self.tok.decode(v) for k, v in form.answers.items()}
        codes = [text[f"{f}_pick"].strip() for f in FIELDS]
        quotes = [text[f"{f}_quote"].removesuffix('"').strip() for f in FIELDS]
        return Reading(*codes, *quotes, all(quote_in_note(q, note) for q in quotes))
