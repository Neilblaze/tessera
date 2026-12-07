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
    selective_threshold,
)
from tessera.metrics.calibration import GRID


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


def test_selective_bound_matches_the_closed_form_with_no_errors():
    # with no errors the bound is 1 - delta ** (1 / n), so 22 answers pass and 21 don't
    found = selective_threshold([0.99] * 22, [True] * 22, alpha=0.1, grid=[0.95])
    assert found.threshold == 0.95
    assert found.accepted == 22 and found.errors == 0 and found.total == 22
    assert found.bound == pytest.approx(1 - 0.1 ** (1 / 22), abs=1e-9)
    assert found.coverage == 1.0
    short = selective_threshold([0.99] * 21, [True] * 21, alpha=0.1, grid=[0.95])
    assert short.threshold is None
    assert short.bound == pytest.approx(1 - 0.1 ** (1 / 21), abs=1e-9)
    assert short.coverage == 0.0


@pytest.mark.parametrize(("alpha", "needed"), [(0.1, [22, 38, 52, 65]), (0.2, [11, 18, 25, 32])])
def test_selective_answers_needed_for_each_error_count(alpha, needed):
    # the table in the docs
    for errors, n in enumerate(needed):
        right = [False] * errors + [True] * (n - errors)
        found = selective_threshold([0.99] * n, right, alpha=alpha)
        # the same answers pass at every point below, down to the bottom of the grid
        assert found.threshold == 0.0 and found.accepted == n
        fewer = [False] * errors + [True] * (n - errors - 1)
        assert selective_threshold([0.99] * (n - 1), fewer, alpha=alpha).threshold is None


def test_selective_stops_at_the_first_failure():
    # 0.9 passes, 0.8 adds ten errors and fails, 0.7 would pass again but is never reached
    confidences = [0.95] * 40 + [0.85] * 10 + [0.75] * 400
    right = [True] * 40 + [False] * 10 + [True] * 400
    found = selective_threshold(confidences, right, alpha=0.1, grid=[0.9, 0.8, 0.7])
    assert found.threshold == 0.9
    assert (found.accepted, found.errors) == (40, 0)
    assert selective_threshold(confidences[50:], right[50:], alpha=0.1, grid=[0.7]).threshold


def test_selective_skips_points_no_answer_reaches():
    confidences = [0.6] * 30 + [0.3] * 30
    right = [True] * 30 + [False] * 30
    found = selective_threshold(confidences, right, alpha=0.1)
    # 0.95 to 0.65 have no answers and are skipped, 0.3 lets the errors in and fails
    assert found.threshold == pytest.approx(0.35)
    assert (found.accepted, found.errors, found.total) == (30, 0, 60)
    assert found.coverage == 0.5


def test_selective_returns_none_with_the_failing_numbers():
    found = selective_threshold([0.99] * 10, [True] * 10, alpha=0.1)
    assert found.threshold is None
    assert (found.accepted, found.errors, found.total) == (10, 0, 10)
    assert found.bound == pytest.approx(1 - 0.1 ** (1 / 10), abs=1e-9)
    # nothing to test, so nothing is claimed
    empty = selective_threshold([None, None], [True, True], alpha=0.1)
    assert empty.threshold is None and empty.accepted == 0 and empty.total == 2


def test_selective_never_counts_an_answer_without_confidence():
    confidences = [0.99] * 22 + [None] * 50
    right = [True] * 22 + [False] * 50
    found = selective_threshold(confidences, right, alpha=0.1)
    assert found.threshold == 0.0
    assert (found.accepted, found.errors, found.total) == (22, 0, 72)


def test_selective_checks_its_inputs():
    with pytest.raises(ValueError, match="strictly down"):
        selective_threshold([0.5], [True], alpha=0.1, grid=[0.5, 0.6])
    with pytest.raises(ValueError, match="strictly down"):
        selective_threshold([0.5], [True], alpha=0.1, grid=[0.5, 0.5])
    with pytest.raises(ValueError, match="between 0 and 1"):
        selective_threshold([0.5], [True], alpha=0.1, grid=[1.5, 0.5])
    with pytest.raises(ValueError, match="empty"):
        selective_threshold([0.5], [True], alpha=0.1, grid=[])
    with pytest.raises(ValueError, match="alpha"):
        selective_threshold([0.5], [True], alpha=0)
    with pytest.raises(ValueError, match="delta"):
        selective_threshold([0.5], [True], alpha=0.1, delta=1)
    with pytest.raises(ValueError, match="confidences"):
        selective_threshold([0.5], [True, False], alpha=0.1)
    with pytest.raises(ValueError, match="confidences"):
        selective_threshold([float("nan")], [True], alpha=0.1)
    assert GRID[0] == 0.95 and GRID[-1] == 0.0 and len(GRID) == 20


def simulate(runs, n, alpha, draw, risk, seed):
    """How often the chosen threshold's true error rate is above alpha, and how often
    a threshold was found at all, over ``runs`` labelled sets of ``n`` answers."""
    rng = random.Random(seed)
    over = found = 0
    for _ in range(runs):
        confidences, right = [], []
        for _ in range(n):
            c, wrong = draw(rng)
            confidences.append(c)
            right.append(rng.random() >= wrong)
        threshold = selective_threshold(confidences, right, alpha=alpha).threshold
        if threshold is not None:
            found += 1
            over += risk(threshold) > alpha
    return over / runs, found / runs


def test_selective_bound_holds_when_every_point_is_just_too_risky():
    # the hardest case, every grid point is wrong a little more than alpha of the time,
    # so any threshold found breaks the bound and the test alone has to keep it to delta
    over, found = simulate(
        400, 200, 0.1, lambda rng: (0.97, 0.1001), lambda threshold: 0.1001, seed=11
    )
    assert over == found
    # delta is 0.1, with room for the monte carlo error of 400 runs
    assert over <= 0.1 + 0.05


def test_selective_bound_holds_for_an_overconfident_judge():
    # confidence uniform from 0.5 to 1 and wrong 1.5 (1 - c) of the time, so the error
    # rate of the answers at or above a threshold t >= 0.5 is 0.75 (1 - t). At alpha 0.2
    # 0.75 is the lowest safe point and 0.7 is already over
    def draw(rng):
        c = rng.uniform(0.5, 1.0)
        return c, 1.5 * (1 - c)

    def risk(threshold):
        return 0.75 * (1 - max(threshold, 0.5))

    over, found = simulate(200, 200, 0.2, draw, risk, seed=12)
    assert over <= 0.1 + 0.05
    # and it isn't safe only because it never answers
    assert found > 0.6
