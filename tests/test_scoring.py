import pytest

from tessera.criterion import Criterion
from tessera.results import CriterionResult, Verdict
from tessera.scoring import weighted_score


def result(weight: float, met: bool) -> CriterionResult:
    verdict = Verdict.MET if met else Verdict.UNMET
    return CriterionResult.from_verdict(Criterion("x", weight=weight), verdict)


def test_all_met_is_one():
    s = weighted_score([result(3, True), result(1, True)])
    assert s.score == 1.0
    assert s.raw == 4.0
    assert s.max == 4.0


def test_partial_credit_is_weighted():
    s = weighted_score([result(3, True), result(1, False)])
    assert s.score == pytest.approx(0.75)


def test_penalty_subtracts():
    s = weighted_score([result(4, True), result(-1, True)])
    assert s.score == pytest.approx(0.75)
    assert s.raw == 3.0


def test_score_is_clipped_but_raw_is_not():
    s = weighted_score([result(1, False), result(-5, True)])
    assert s.score == 0.0
    assert s.raw == -5.0


def test_penalty_only_rubric_starts_at_one():
    assert weighted_score([result(-2, False), result(-2, False)]).score == 1.0
    assert weighted_score([result(-2, True), result(-2, False)]).score == 0.5
    assert weighted_score([result(-2, True), result(-2, True)]).score == 0.0


def test_unmet_penalty_counts_as_ok():
    r = result(-1, False)
    assert r.ok
    assert not result(-1, True).ok
