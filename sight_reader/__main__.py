"""Read notes from the command line.

    python -m sight_reader "64YOF SLIPPED ON ICE, FELL ON WRIST. DX WRIST FRACTURE"
    python -m sight_reader "..." --diagnosis Laceration
    python -m sight_reader --file notes.csv --out coded.csv
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .data import FIELDS
from .ready import MATTERS, PUNCTUATION, Reader, percent

TITLES = {"body_part": "Body part", "diagnosis": "Diagnosis"}


def describe(reader: Reader, note: str, on_file: pd.DataFrame | None) -> str:
    row = reader.read([note], on_file).iloc[0]
    words, drop = reader.evidence(note)
    lines = []
    for f in FIELDS:
        top = dict.fromkeys(words[i].strip(PUNCTUATION) for i in (-drop[f]).argsort() if drop[f][i] >= MATTERS)
        why = f"  relied on: {', '.join([*top][:3])}" if top else ""
        lines.append(f"{TITLES[f]:<11}{row[f]:<24}{percent(row[f'{f}_confidence']) + ' sure':<15}{why}")
        if row["route"] == "person" and len(row[f"{f}_options"]) > 1:
            lines.append(f"{'':<11}could also be: {', '.join(row[f'{f}_options'][1:])}")
        if row.get(f"{f}_reread", False):
            lines.append(f"{'':<11}on file as {row[f'{f}_on_file']}, worth rereading")
    if any(row.get(f"{f}_reread", False) for f in FIELDS):
        step = "reread the record"
    else:
        step = "none, coded" if row["route"] == "coded" else "not sure enough, ask a person"
    lines.append(f"{'Next step':<11}{step}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(prog="sight_reader", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("note", nargs="?")
    p.add_argument("--body-part", help="the code on file, to check it")
    p.add_argument("--diagnosis", help="the code on file, to check it")
    p.add_argument("--file", help="CSV with a note column, and code columns to check if you have them")
    p.add_argument("--out", help="where to write the coded CSV")
    args = p.parse_args()
    if bool(args.note) == bool(args.file):
        p.error("give one note, or --file")
    if args.file and not args.out:
        p.error("--file needs --out")
    try:
        reader = Reader()
        if args.note:
            known = {f: [getattr(args, f)] for f in FIELDS if getattr(args, f)}
            print(describe(reader, args.note, pd.DataFrame(known) if known else None))
            return
        notes = pd.read_csv(args.file, dtype=str, keep_default_na=False)
        if "note" not in notes:
            p.error(f"{args.file} has no note column")
        coded = reader.read(notes["note"].tolist(), notes)
    except ValueError as e:
        sys.exit(str(e))
    coded.to_csv(args.out, index=False)
    print(f"{len(coded)} notes read, {(coded['route'] == 'person').sum()} need a person. Saved to {args.out}")


if __name__ == "__main__":
    main()
