"""Turn raw scores into honest confidence, then set limits with a guarantee."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import beta


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """One number that stretches or shrinks confidence without changing any answer."""
    known = y >= 0
    z, t = logits[known].astype(np.float64), y[known]

    def loss(log_temp: float) -> float:
        return -log_softmax(z / np.exp(log_temp), axis=1)[np.arange(len(t)), t].mean()

    return float(np.exp(minimize_scalar(loss, bounds=(-2, 2), method="bounded").x))


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return softmax(logits.astype(np.float64) / temperature, axis=1)


def calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Average gap between stated confidence and how often the answer was right."""
    edges = np.quantile(confidence, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, bins - 1)
    gap = 0.0
    for b in range(bins):
        hit = which == b
        if hit.any():
            gap += hit.mean() * abs(confidence[hit].mean() - correct[hit].mean())
    return float(gap)


def conformal_cutoff(prob: np.ndarray, y: np.ndarray, miss: float) -> float:
    """Smallest probability a label may have and still make the shortlist.

    Split conformal prediction. If new notes resemble the calibration notes, the
    shortlist contains the coder's answer at least 1 - miss of the time, however
    good or bad the model is.
    """
    score = np.where(y >= 0, 1 - prob[np.arange(len(y)), np.maximum(y, 0)], 1.0)
    rank = int(np.ceil((len(y) + 1) * (1 - miss)))
    if rank > len(y):
        return 0.0
    return float(1 - np.sort(score)[rank - 1])


def shortlist(prob: np.ndarray, cutoff: float) -> np.ndarray:
    """True for each label on the shortlist. The top label is always kept."""
    keep = prob >= cutoff
    keep[np.arange(len(prob)), prob.argmax(1)] = True
    return keep


def upper_error_bound(errors: int, n: int, delta: float) -> float:
    """Exact upper limit on an error rate (Clopper and Pearson)."""
    return 1.0 if errors >= n else float(beta.ppf(1 - delta, errors + 1, n - errors))


@dataclass(frozen=True)
class Limit:
    confidence: float
    accepted: float
    error: float
    bound: float


def accept_limit(confidence: np.ndarray, correct: np.ndarray, max_error: float,
                 delta: float = 0.05, steps: int = 200) -> Limit:
    """Lowest confidence at which notes may be coded without a second look.

    Walks from strict to loose and stops at the first limit whose error could
    plausibly exceed max_error. Testing in a fixed order keeps the overall
    chance of a wrong limit at delta without a correction for many tests.
    """
    order = np.argsort(-confidence, kind="stable")
    conf, wrong = confidence[order], np.cumsum(~correct[order].astype(bool))
    best = Limit(np.inf, 0.0, 0.0, 1.0)
    start = int(np.ceil(np.log(delta) / np.log(1 - max_error)))  # fewest notes that could pass
    for n in np.unique(np.linspace(start, len(conf), steps).astype(int)):
        if n > len(conf):
            break
        # Notes tied with the limit are accepted together, so count them all.
        n = int(np.searchsorted(-conf, -conf[n - 1], side="right"))
        bound = upper_error_bound(int(wrong[n - 1]), n, delta)
        if bound > max_error:
            break
        best = Limit(float(conf[n - 1]), n / len(conf), wrong[n - 1] / n, bound)
    return best
