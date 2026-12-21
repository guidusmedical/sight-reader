"""The careful reader: a language model that must quote the note.

This file holds the instructions, the quote check, and a client for any server
that speaks the common chat API. local.py runs a model without a server.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass

import pandas as pd

from .data import FIELDS

RULES = """You code emergency room notes the way a trained hospital coder does.
Pick the ONE most serious injury in the note. Give its body part and its diagnosis.
Use only the options listed. Similar notes that people already coded show the coding habits. Follow them.
For each answer, copy the exact words from the note that support it. Never quote the similar notes.
If the note does not say, quote an empty string."""


@dataclass(frozen=True)
class Reading:
    body_part: str | None
    diagnosis: str | None
    body_part_quote: str
    diagnosis_quote: str
    quotes_found: bool


def build_prompt(note: str, options: dict[str, list[str]], examples: pd.DataFrame | None) -> str:
    parts = []
    if examples is not None and len(examples):
        parts.append("Similar notes already coded by people:")
        for r in examples.itertuples():
            parts.append(f"- {r.note}\n  body part: {r.body_part} | diagnosis: {r.diagnosis}")
        parts.append("")
    parts.append(f"Body part options: {'; '.join(options['body_part'])}")
    parts.append(f"Diagnosis options: {'; '.join(options['diagnosis'])}")
    parts.append(f"\nNOTE TO CODE: {note}")
    return "\n".join(parts)


def answer_schema(options: dict[str, list[str]]) -> dict:
    """The server may only produce JSON of this shape, with listed codes."""
    props = {}
    for f in FIELDS:
        props[f"{f}_quote"] = {"type": "string", "maxLength": 80}
        props[f] = {"type": "string", "enum": list(options[f])}
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def quote_in_note(quote: str, note: str) -> bool:
    """A quote counts only if those words, in that order, are in the note."""
    q = _plain(quote)
    return bool(q) and f" {q} " in f" {_plain(note)} "


def parse_reading(text: str, note: str, options: dict[str, list[str]]) -> Reading:
    """Check the model's answer. Anything malformed becomes 'no answer'."""
    try:
        raw = json.loads(text)
        if not isinstance(raw, dict):
            raise ValueError("not an object")
    except ValueError:
        return Reading(None, None, "", "", False)
    codes = [raw.get(f) if raw.get(f) in options[f] else None for f in FIELDS]
    quotes = [str(raw.get(f"{f}_quote") or "") for f in FIELDS]
    return Reading(*codes, *quotes, all(quote_in_note(q, note) for q in quotes))


class ChatReader:
    """Minimal client for a chat server with schema constrained output."""

    def __init__(self, url: str = "http://127.0.0.1:8080", model: str = "local",
                 key: str | None = None, timeout: float = 300):
        self.url, self.model, self.key, self.timeout = url.rstrip("/"), model, key, timeout

    def request_body(self, prompt: str, options: dict[str, list[str]]) -> dict:
        return {
            "model": self.model, "temperature": 0, "max_tokens": 160,
            "messages": [{"role": "system", "content": RULES}, {"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "reading", "strict": True, "schema": answer_schema(options)}},
        }

    def read(self, note: str, options: dict[str, list[str]],
             examples: pd.DataFrame | None = None) -> Reading:
        body = self.request_body(build_prompt(note, options, examples), options)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(f"{self.url}/v1/chat/completions",
                                     json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            text = json.load(response)["choices"][0]["message"]["content"]
        return parse_reading(text, note, options)
