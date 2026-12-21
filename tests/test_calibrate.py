import numpy as np
import pytest

from sight_reader import calibrate


def toy(n, rng, classes=6, sharp=3.0):
    """Labels drawn from known probabilities, so the right answer is known."""
    logits = rng.normal(size=(n, classes)) * sharp
    p = calibrate.probabilities(logits)
    y = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
    return logits, y


def test_temperature_undoes_overconfidence():
    logits, y = toy(20000, np.random.default_rng(0))
    assert calibrate.fit_temperature(logits * 2.5, y) == pytest.approx(2.5, rel=0.05)


def test_calibration_error_is_small_only_when_honest():
    logits, y = toy(20000, np.random.default_rng(1))
    honest, bold = calibrate.probabilities(logits), calibrate.probabilities(logits * 3)
    ece = [calibrate.calibration_error(p.max(1), p.argmax(1) == y) for p in (honest, bold)]
    assert ece[0] < 0.015 < 0.08 < ece[1]


def test_shortlist_covers_the_truth_even_for_a_bad_model():
    rng = np.random.default_rng(2)
    hits = []
    for _ in range(200):
        logits, y = toy(1000, rng)
        p = calibrate.probabilities(logits * 4 + rng.normal(size=logits.shape) * 3)
        cut = calibrate.conformal_cutoff(p[:500], y[:500], miss=0.1)
        hits.append(calibrate.shortlist(p[500:], cut)[np.arange(500), y[500:]].mean())
    assert np.mean(hits) == pytest.approx(0.9, abs=0.01)


def test_accept_limit_keeps_its_promise():
    """In 400 repeats the true error may pass the limit about 5% of the time, not more."""
    rng = np.random.default_rng(3)
    broken = 0
    for _ in range(400):
        conf = rng.uniform(0.5, 1, 4000)
        correct = rng.random(4000) < conf
        limit = calibrate.accept_limit(conf, correct, max_error=0.05).confidence
        true_error = 1 - (limit + 1) / 2 if np.isfinite(limit) else 0.0
        broken += true_error > 0.05
    assert broken / 400 <= 0.075


def test_accept_limit_accepts_nothing_when_the_model_is_poor():
    rng = np.random.default_rng(4)
    limit = calibrate.accept_limit(rng.random(2000), rng.random(2000) < 0.6, max_error=0.02)
    assert limit.accepted == 0 and limit.confidence == np.inf


def test_exact_bound_matches_the_rule_of_three():
    assert calibrate.upper_error_bound(0, 100, 0.05) == pytest.approx(0.0295, abs=1e-3)
