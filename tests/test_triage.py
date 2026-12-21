import numpy as np
import pandas as pd
import pytest

from sight_reader import audit, retrieve, triage


def frame(parts, dx, quotes=None):
    d = pd.DataFrame({"body_part": parts, "diagnosis": dx})
    if quotes is not None:
        d["quotes_found"] = quotes
    return d


def test_routes():
    fast = frame(["Wrist"] * 5, ["Fracture"] * 5)
    careful = frame(["Wrist", "Wrist", "Head", "Wrist", None],
                    ["Fracture", "Fracture", "Fracture", "Laceration", None],
                    [True, False, True, True, False])
    conf = np.array([0.5] * 5)
    assert triage.route(conf, 0.9, fast, careful).tolist() == [
        triage.QUICK, triage.FULL, triage.FULL, triage.FULL, triage.FULL]
    assert set(triage.route(conf, 0.5, fast, careful)) == {triage.AUTO}


def test_confidence_is_the_weakest_field():
    a, b = np.array([[0.9, 0.1]]), np.array([[0.4, 0.6]])
    assert triage.joint_confidence([a, b]).tolist() == [0.6]


def test_planted_errors():
    y = np.random.default_rng(0).integers(0, 5, 1000)
    damaged, changed = audit.plant_errors(y, 0.02, np.random.default_rng(1))
    assert changed.sum() == 20 and (damaged[changed] != y[changed]).all()
    assert (damaged[~changed] == y[~changed]).all()


def test_lookalike_errors_follow_the_mix_up_table():
    prob = np.eye(3)[[0, 1, 1, 2]]
    table = audit.mix_ups(prob, np.array([0, 0, 1, 2]))
    assert table.tolist() == [[0, 1, 0], [0, 0, 0], [0, 0, 0]]
    damaged, changed = audit.plant_errors(np.zeros(50, int), 0.5, np.random.default_rng(0), table)
    assert (damaged[changed] == 1).all() and changed.sum() == 25


def test_audit_ranks_a_wrong_code_first():
    prob = np.array([[0.98, 0.02], [0.98, 0.02], [0.6, 0.4]])
    score = audit.disagreement(prob, np.array([0, 1, 1]))
    assert score.argmax() == 1 and score[0] == pytest.approx(0)
    assert audit.errors_found(score, np.array([False, True, False]), 1 / 3) == 1


def test_nearest_notes_come_back_in_order():
    vec = np.eye(4, dtype=np.float32)
    bank = retrieve.CodedNotes(vec, pd.DataFrame({"note": list("abcd")}))
    q = np.array([[0.1, 0.9, 0.5, 0.0]], np.float32)
    assert bank.similar(q, 2)[0]["note"].tolist() == ["b", "c"]
