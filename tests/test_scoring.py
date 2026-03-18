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


def test_errors_are_excluded_and_lower_coverage():
    ok = result(3, True)
    broken = CriterionResult.failure(Criterion("y", weight=1), "parse failed")
    s = weighted_score([ok, broken])
    assert s.score == 1.0
    assert s.coverage == pytest.approx(0.75)
    assert weighted_score([ok, broken], on_error="fail").score == pytest.approx(0.75)


def test_broken_penalty_counts_as_triggered_when_failing():
    broken = CriterionResult.failure(Criterion("y", weight=-1), "timeout")
    s = weighted_score([result(2, True), broken], on_error="fail")
    assert s.score == pytest.approx(0.5)


def test_nothing_graded_scores_zero():
    broken = CriterionResult.failure(Criterion("y", weight=1), "timeout")
    s = weighted_score([broken])
    assert s.score == 0.0
    assert s.coverage == 0.0


def critical(weight: float, met: bool) -> CriterionResult:
    verdict = Verdict.MET if met else Verdict.UNMET
    return CriterionResult.from_verdict(Criterion("c", weight=weight, critical=True), verdict)


def test_missed_critical_zeroes_the_score():
    s = weighted_score([critical(1, False), result(5, True)])
    assert s.score == 0.0
    assert s.gated
    # raw keeps the plain weighted sum so it is still useful for debugging
    assert s.raw == 5.0


def test_critical_penalty_triggered_zeroes_the_score():
    s = weighted_score([result(3, True), critical(-1, True)])
    assert s.score == 0.0
    assert s.gated


def test_critical_met_does_not_gate():
    s = weighted_score([critical(2, True), result(2, False), critical(-1, False)])
    assert s.score == 0.5
    assert not s.gated


def test_soft_values_gate_softly():
    soft = critical(1, True).model_copy(update={"value": 0.5})
    s = weighted_score([soft, result(1, True)])
    assert s.score == pytest.approx(0.75 * 0.5)


def na(weight: float, critical: bool = False) -> CriterionResult:
    criterion = Criterion("n", weight=weight, critical=critical, allow_na=True)
    return CriterionResult.from_verdict(criterion, Verdict.NA)


def test_na_drops_out_of_both_sums():
    s = weighted_score([result(2, True), result(1, False), na(5), na(-3)])
    assert s.score == pytest.approx(2 / 3)
    assert s.max == 3.0
    assert s.coverage == 1.0


def test_na_critical_does_not_gate():
    s = weighted_score([result(1, True), na(1, critical=True)])
    assert s.score == 1.0
    assert not s.gated


def test_na_is_ok_and_not_failed():
    assert na(1).ok
    assert na(-1).ok
    assert na(1).value is None
