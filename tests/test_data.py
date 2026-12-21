import pandas as pd
import pytest

from sight_reader import data


@pytest.mark.parametrize("raw, clean", [
    ("FELL ON STEP, TREEDX.  CONTUSION LOWER LEG. #", "FELL ON STEP, TREE DX: CONTUSION LOWER LEG."),
    ("20YOM LAC HAND. DX=HAND LACERATION=", "20YOM LAC HAND. DX: HAND LACERATION"),
    ("BIT A *** PACKAGE", "BIT A [removed] PACKAGE"),
    ("26 YOF KNEE PAIN", "26 YOF KNEE PAIN"),
])
def test_clean_note(raw, clean):
    assert data.clean_note(raw) == clean


def records():
    rows = [(f"{y}-01-01", f"{i} YOF FELL AND HURT LEFT WRIST CASE {y}{i}") for y in range(2013, 2018)
            for i in range(30)]
    rows += [("2013-05-01", "SAME NOTE COPIED TWICE"), ("2017-05-01", "Same note, copied twice!")]
    df = pd.DataFrame(rows, columns=["trmt_date", "note"])
    df["year"] = df["trmt_date"].str[:4]
    df["body_part"], df["diagnosis"] = "Wrist", "Fracture"
    return df


def test_years_never_mix_and_copies_are_dropped():
    parts = data.split_by_year(records(), {})
    assert set(parts["train"]["year"]) == {"2013", "2014", "2015"}
    assert set(parts["calibrate"]["year"]) == {"2016"} and set(parts["test"]["year"]) == {"2017"}
    keys = {k: set(v["note"].map(data.note_key)) for k, v in parts.items()}
    assert not keys["train"] & keys["test"] and not keys["calibrate"] & keys["test"]
    assert len(parts["test"]) == 30


def test_unseen_label_is_minus_one():
    df = pd.DataFrame({"body_part": ["Wrist", "Tail"], "diagnosis": ["Fracture", "Fracture"]})
    y = data.encode_labels(df, {"body_part": ["Head", "Wrist"], "diagnosis": ["Fracture"]})
    assert y.tolist() == [[1, 0], [-1, 0]]
