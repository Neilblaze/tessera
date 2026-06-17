import pytest

from tessera.metrics import bootstrap_ci, paired_bootstrap, wilson


def test_bootstrap_covers_the_mean_and_narrows_with_n():
    small = bootstrap_ci([0.2, 0.9, 0.5, 0.7, 0.4])
    assert small.low < small.estimate < small.high
    assert small.estimate == pytest.approx(0.54)
    big = bootstrap_ci([0.2, 0.9, 0.5, 0.7, 0.4] * 20)
    assert big.width < small.width
    assert bootstrap_ci([0.3, 0.6, 0.9]) == bootstrap_ci([0.3, 0.6, 0.9])
    assert bootstrap_ci([0.5]).width == 0
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError, match="level"):
        bootstrap_ci([1.0, 2.0], level=95)


def test_wilson_reference_and_edges():
    # 8 of 10, the textbook example
    found = wilson(8, 10)
    assert found.low == pytest.approx(0.4902, abs=1e-3)
    assert found.high == pytest.approx(0.9433, abs=1e-3)
    assert wilson(0, 10).low == 0.0
    assert wilson(0, 10).high > 0.2
    assert wilson(10, 10).high == 1.0
    with pytest.raises(ValueError):
        wilson(3, 2)


def test_paired_bootstrap_sees_a_small_steady_gap():
    base = [0.1 * (i % 10) for i in range(40)]
    better = [s + 0.05 for s in base]
    found = paired_bootstrap(better, base)
    assert found.significant
    assert found.p_better == 1.0
    assert found.difference.estimate == pytest.approx(0.05)
    noisy = paired_bootstrap([0.5, 0.4, 0.6, 0.5], [0.5, 0.6, 0.4, 0.5])
    assert not noisy.significant
    with pytest.raises(ValueError, match="line up"):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_report_summary_has_an_interval():
    from tessera.runner import Report, SampleResult

    report = Report(
        samples=[SampleResult(id=str(i), score=s) for i, s in enumerate([0.2, 0.8, 0.6])]
    )
    low, high = report.summary()["ci95"]
    assert low <= report.mean <= high
    single = Report(samples=[SampleResult(id="a", score=0.5)])
    assert single.summary()["ci95"] is None
