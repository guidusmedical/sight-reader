import json

import numpy as np
import pandas as pd
import pytest

from sight_reader import evaluate


@pytest.fixture
def run(tmp_path):
    notes = pd.DataFrame({
        "case_num": list("abcd"),
        "body_part_coder": ["Wrist", "Wrist", "Head", "Head"], "diagnosis_coder": ["Fracture"] * 4,
        "body_part_fast": ["Wrist", "Head", "Head", "Head"], "diagnosis_fast": ["Fracture"] * 4})
    answers = [("a", "Wrist", True), ("b", "Head", True), ("c", "Head", False), ("d", "Wrist", True)]
    path = tmp_path / "llm_full.jsonl"
    path.write_text("".join(json.dumps({
        "case_num": c, "body_part": part, "diagnosis": "Fracture", "body_part_quote": "x",
        "diagnosis_quote": "x", "quotes_found": q, "seconds": 1.0}) + "\n" for c, part, q in answers))
    return evaluate.load_run(path, notes)


def test_agreement_needs_a_match_and_a_real_quote(run):
    assert run["agreed"].tolist() == [True, True, False, False]


def test_scores(run):
    s = evaluate.score(run)
    assert s["agreed"] == 0.5 and s["right_when_agreed"] == 0.5
    assert s["language_model_right"] == 0.5 and s["fast_reader_right"] == 0.75


def test_trusting_agreement_by_hand(run):
    fast = {"accepted_share": 0.6, "error_when_accepted": 0.05}
    s = evaluate.if_agreement_were_trusted(run, fast, np.random.default_rng(0), draws=50)
    # 60% accepted, plus half of the other 40%. Wrong: 0.6 * 0.05 + 0.4 * 1/4.
    assert s["coded_without_a_person"] == pytest.approx(0.8)
    assert s["error_when_coded"] == pytest.approx((0.03 + 0.1) / 0.8)
    assert s["coded_95ci"][0] <= 0.8 <= s["coded_95ci"][1]
