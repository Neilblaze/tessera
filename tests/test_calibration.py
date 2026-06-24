import random

import pytest

from tessera import Criterion, CriterionResult, Verdict
from tessera.graders.base import assemble
from tessera.metrics import (
    PlattScaler,
    brier,
    calibration_bins,
    expected_calibration_error,
    max_calibration_error,
    probabilities,
)


def sample(n, seed, squash):
    """Labels drawn from a true rate, and a judge that reports a squashed version of it."""
    rng = random.Random(seed)
    probs, labels = [], []
    for _ in range(n):
        true = rng.random()
        labels.append(rng.random() < true)
        probs.append(squash(true))
    return probs, labels


def overconfident(p):
    return 0.98 if p > 0.5 else 0.02


def test_calibrated_judge_has_small_error():
    probs, labels = sample(4000, 1, lambda p: p)
    assert expected_calibration_error(probs, labels) < 0.03
    assert brier(probs, labels) < 0.2


def test_overconfident_judge_has_large_error():
    probs, labels = sample(2000, 2, overconfident)
    assert expected_calibration_error(probs, labels) > 0.2
    assert max_calibration_error(probs, labels) > 0.2


def test_platt_scaling_fixes_overconfidence():
    train_p, train_y = sample(400, 3, overconfident)
    test_p, test_y = sample(2000, 4, overconfident)
    scaler = PlattScaler.fit(train_p, train_y)
    assert 0 < scaler.a < 1
    before = expected_calibration_error(test_p, test_y)
    after = expected_calibration_error(scaler.apply(test_p), test_y)
    assert after < before / 3


def test_platt_survives_a_perfectly_separated_set():
    scaler = PlattScaler.fit([0.1, 0.2, 0.8, 0.9], [False, False, True, True])
    assert 0.5 < scaler(0.9) < 1.0
    assert scaler.a < 50


def test_bins():
    probs = [0.05, 0.15, 0.95, 0.95]
    labels = [False, True, True, True]
    found = calibration_bins(probs, labels)
    assert [b.count for b in found] == [1, 1, 2]
    assert found[1].gap == pytest.approx(0.85)
    quantile = calibration_bins(probs, labels, bins=2, strategy="quantile")
    assert [b.count for b in quantile] == [2, 2]
    assert brier([1.0, 0.0], [True, True]) == 0.5
    with pytest.raises(ValueError):
        brier([1.5], [True])


def test_probabilities_from_results():
    c = Criterion("x", id="x")
    soft = CriterionResult.from_verdict(c, Verdict.MET).model_copy(update={"value": 0.7})
    results = {"a": assemble([soft]), "b": assemble([CriterionResult.failure(c, "no")])}
    probs, labels = probabilities(results, {"a": {"x": True}, "b": {"x": False}, "c": {"x": True}})
    assert probs == [0.7]
    assert labels == [True]
