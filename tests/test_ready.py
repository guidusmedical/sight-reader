"""These use the trained reader that ships with the package."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from sight_reader.ready import Reader, percent

CLEAR = "7YOM FELL OFF MONKEY BARS, LANDED ON ELBOW. DX ELBOW FRACTURE"
UNCLEAR = "72YOF TRIPPED ON RUG AND LANDED ON OUTSTRETCHED HAND, WRIST SWOLLEN. DX DISTAL RADIUS FRACTURE"


@pytest.fixture(scope="module")
def reader():
    return Reader()


def test_clear_note_is_coded_and_unclear_note_is_not(reader):
    got = reader.read([CLEAR, UNCLEAR])
    assert got.loc[0, ["body_part", "diagnosis", "route"]].tolist() == ["Elbow", "Fracture", "coded"]
    assert got.loc[1, "route"] == "person"
    assert {"Wrist", "Lower Arm"} <= set(got.loc[1, "body_part_options"])


def test_wrong_code_on_file_is_marked(reader):
    on_file = pd.DataFrame({"body_part": ["Elbow", "Elbow"], "diagnosis": ["Fracture", "Laceration"]})
    got = reader.read([CLEAR, CLEAR], on_file)
    assert got["diagnosis_reread"].tolist() == [False, True]
    assert not got["body_part_reread"].any()


def test_unknown_code_is_refused(reader):
    with pytest.raises(ValueError, match="Unknown diagnosis"):
        reader.read([CLEAR], pd.DataFrame({"diagnosis": ["Broken"]}))


def test_repeated_words_are_covered_together(reader):
    words, drop = reader.evidence(CLEAR)
    top = [words[i].strip(".") for i in np.argsort(-drop["body_part"])[:2]]
    assert top == ["ELBOW", "ELBOW"]
    assert words[int(drop["diagnosis"].argmax())] == "FRACTURE"


def test_certainty_is_never_claimed():
    assert percent(0.9999) == "over 99%"
    assert percent(0.74) == "74%"


def test_command_line_reads_a_file(tmp_path):
    source, out = tmp_path / "notes.csv", tmp_path / "coded.csv"
    pd.DataFrame({"note": [CLEAR, UNCLEAR]}).to_csv(source, index=False)
    run = subprocess.run([sys.executable, "-m", "sight_reader", "--file", source, "--out", out],
                         capture_output=True, text=True, check=True)
    assert "2 notes read, 1 need a person" in run.stdout
    assert pd.read_csv(out)["diagnosis"].tolist() == ["Fracture", "Fracture"]
