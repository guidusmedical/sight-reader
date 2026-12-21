"""Draw what the reader does with a few made-up notes, shaded by what it relied on.

    python scripts/07_examples.py --out docs/examples.svg
"""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import pandas as pd

from sight_reader.data import FIELDS
from sight_reader.ready import MATTERS, Reader, percent

NOTES = [  # note, codes on file
    ("7YOM FELL OFF MONKEY BARS AT SCHOOL, LANDED ON ELBOW. DX ELBOW FRACTURE", None),
    ("72YOF TRIPPED ON RUG AND LANDED ON OUTSTRETCHED HAND, WRIST SWOLLEN. DX DISTAL RADIUS FRACTURE", None),
    ("60YOM MISSED A STEP AND TWISTED ANKLE. DX ANKLE FRACTURE", {"body_part": "Ankle", "diagnosis": "Laceration"}),
]
COLOUR = {"body_part": (31, 95, 168), "diagnosis": (194, 87, 26)}
MONO, SANS = "ui-monospace,Menlo,Consolas,monospace", "system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
CHAR, WIDTH, PAD, LINE = 8.43, 920, 28, 30   # CHAR is the width of one 14px monospace letter


def text(x, y, s, size=14, fill="#1b1f24", weight=400, font=SANS, extra="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" {extra}>{escape(s)}</text>')


def card(reader: Reader, note: str, on_file: dict | None, top: float) -> tuple[list[str], float]:
    row = reader.read([note], pd.DataFrame([on_file]) if on_file else None).iloc[0]
    words, drop = reader.evidence(note)
    svg, x, y = [], PAD + 18, top + 36
    for i, word in enumerate(words):
        wide = len(word) * CHAR
        if x + wide > WIDTH - PAD - 18:
            x, y = PAD + 18, y + LINE
        f = max(FIELDS, key=lambda k: drop[k][i])
        strength = min(1.0, max(0.0, drop[f][i]) / 0.5)
        if drop[f][i] >= MATTERS:
            r, g, b = COLOUR[f]
            svg.append(f'<rect x="{x - 3:.1f}" y="{y - 16}" width="{wide + 6:.1f}" height="22" rx="4" '
                       f'fill="rgb({r},{g},{b})" fill-opacity="{0.12 + 0.33 * strength:.2f}"/>')
        svg.append(text(x, y, word, font=MONO, extra=f'textLength="{wide:.1f}"'))
        x += wide + CHAR
    y += 36
    for f, title in (("body_part", "Body part"), ("diagnosis", "Diagnosis")):
        svg.append(text(PAD + 18, y, title, 13, "#57606a"))
        svg.append(text(PAD + 100, y, f"{row[f]}, {percent(row[f'{f}_confidence'])} sure", 14, weight=600,
                        fill="rgb{}".format(COLOUR[f])))
        others = row[f"{f}_options"][1:]
        if row.get(f"{f}_reread", False):
            svg.append(text(PAD + 300, y, f"on file as {row[f'{f}_on_file']}", 13, "#57606a"))
        elif others and row["route"] == "person":
            svg.append(text(PAD + 300, y, f"could also be {', '.join(others)}", 13, "#57606a"))
        y += 24
    if any(row.get(f"{f}_reread", False) for f in FIELDS):
        label, fill = "Reread the record", "#a40e26"
    elif row["route"] == "person":
        label, fill = "Ask a person", "#7a4d00"
    else:
        label, fill = "Coded", "#1a6b34"
    svg.append(f'<rect x="{WIDTH - PAD - 178}" y="{y - 54}" width="160" height="32" rx="16" fill="{fill}"/>')
    svg.append(text(WIDTH - PAD - 98, y - 33, label, 14, "#ffffff", 600, extra='text-anchor="middle"'))
    height = y - top - 4
    frame = (f'<rect x="{PAD}" y="{top}" width="{WIDTH - 2 * PAD}" height="{height:.0f}" rx="10" '
             'fill="#ffffff" stroke="#d0d7de"/>')
    return [frame, *svg], top + height + 16


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    reader = Reader()
    body, y = [], 58.0
    for note, on_file in NOTES:
        part, y = card(reader, note, on_file, y)
        body += part
    key = [text(PAD, 34, "Words it relied on for the", 13, "#57606a")]
    for x, f, name in ((PAD + 164, "body_part", "body part"), (PAD + 252, "diagnosis", "diagnosis")):
        r, g, b = COLOUR[f]
        key.append(f'<rect x="{x}" y="19" width="78" height="22" rx="4" fill="rgb({r},{g},{b})" fill-opacity="0.3"/>')
        key.append(text(x + 39, 34, name, 13, extra='text-anchor="middle"'))
    height = y + 8
    args.out.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" role="img" '
        'aria-label="Three made-up notes with the words the reader relied on shaded, its answers and the next step">\n'
        f'<rect width="{WIDTH}" height="{height:.0f}" rx="12" fill="#f6f8fa"/>\n' + "\n".join(key + body) + "\n</svg>\n")


if __name__ == "__main__":
    main()
