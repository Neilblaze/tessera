import math

import pytest

from tessera import Criterion, CriterionResult, Verdict
from tessera.graders.base import assemble
from tessera.metrics import (
    agreement_by_criterion,
    binary_agreement,
    cohen_kappa,
    kendall_tau,
    krippendorff_alpha,
    score_agreement,
    spearman,
    weighted_kappa,
)

# the reliability data from Krippendorff's own write up, four coders and twelve units
UNITS = [
    [1, 1, None, 1],
    [2, 2, 3, 2],
    [3, 3, 3, 3],
    [3, 3, 3, 3],
    [2, 2, 2, 2],
    [1, 2, 3, 4],
    [4, 4, 4, 4],
    [1, 1, 2, 1],
    [2, 2, 2, 2],
    [None, 5, 5, 5],
    [None, None, 1, 1],
    [None, 3, None, None],
]


def test_krippendorff_reference_values():
    assert krippendorff_alpha(UNITS) == pytest.approx(0.743, abs=1e-3)
    assert krippendorff_alpha(UNITS, level="interval") == pytest.approx(0.849, abs=1e-3)
    assert krippendorff_alpha(UNITS, level="ordinal") == pytest.approx(0.815, abs=1e-3)


def test_krippendorff_edges():
    assert krippendorff_alpha([[1, 1], [2, 2]]) == 1.0
    assert math.isnan(krippendorff_alpha([[1, 1], [1, 1]]))
    assert math.isnan(krippendorff_alpha([[1], [2, None]]))
    assert krippendorff_alpha([["yes", "yes"], ["no", "no"], ["yes", "no"]]) < 1


def test_cohen_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert math.isnan(cohen_kappa([1, 1], [1, 1]))
    with pytest.raises(ValueError, match="line up"):
        cohen_kappa([1], [1, 2])


def test_weighted_kappa_rewards_near_misses():
    human = [1, 2, 3, 4, 5, 3]
    close = [2, 2, 3, 4, 4, 3]
    far = [5, 2, 3, 4, 1, 3]
    assert weighted_kappa(close, human) > weighted_kappa(far, human)
    assert weighted_kappa(human, human) == 1.0
    assert weighted_kappa(close, human, weights="linear") < weighted_kappa(close, human)


def test_rank_correlations():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert kendall_tau([1, 2, 3], [1, 3, 2]) == pytest.approx(1 / 3)
    assert kendall_tau([1, 1, 2], [1, 2, 3]) == pytest.approx(2 / math.sqrt(6))
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))
    found = score_agreement([0.9, 0.5, 0.1], [1.0, 0.5, 0.0])
    assert found["mae"] == pytest.approx(0.2 / 3)
    assert found["kendall"] == 1.0


def test_yes_sayer_has_high_accuracy_and_no_kappa():
    human = [True] * 9 + [False]
    judge = [True] * 10
    found = binary_agreement(judge, human)
    assert found.accuracy == 0.9
    assert found.kappa == 0.0
    assert found.specificity == 0.0
    assert found.bias == pytest.approx(0.1)


def result(**verdicts):
    criteria = [CriterionResult.from_verdict(Criterion(k, id=k), v) for k, v in verdicts.items()]
    return assemble(criteria)


def test_by_criterion():
    results = {
        "s1": result(cites=Verdict.MET, polite=Verdict.MET),
        "s2": result(cites=Verdict.UNMET, polite=Verdict.ERROR),
        "s3": result(cites=Verdict.MET, polite=Verdict.UNMET),
    }
    labels = {
        "s1": {"cites": True, "polite": True},
        "s2": {"cites": False, "polite": True},
        "s3": {"cites": False, "polite": False},
        "s4": {"cites": True},
    }
    found = agreement_by_criterion(results, labels)
    assert found["cites"].n == 3
    assert found["cites"].accuracy == pytest.approx(2 / 3)
    assert found["polite"].n == 2
    assert found["all"].n == 5
