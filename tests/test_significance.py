"""Grouped intervals, non-inferiority, the sign test, Holm and PPI."""

import math
import random
import statistics

import pytest

from tessera.metrics import (
    Comparison,
    Interval,
    bootstrap_ci,
    holm,
    paired_bootstrap,
    ppi_mean,
    sign_test,
)

Z95 = statistics.NormalDist().inv_cdf(0.975)


def tries(seed, tasks=20, each=5, noise=0.1):
    """Scores mostly set by the task, the way repeated tries of one task go."""
    rng = random.Random(seed)
    values, groups = [], []
    for t in range(tasks):
        level = rng.random()
        for _ in range(each):
            values.append(level + rng.gauss(0, noise))
            groups.append(f"t{t}")
    return values, groups


def test_defaults_are_the_numbers_from_before():
    # pinned from 0.4.1, the path without clusters must not move
    found = bootstrap_ci([0.2, 0.9, 0.5, 0.7, 0.4])
    assert (found.estimate, found.low, found.high) == pytest.approx((0.54, 0.34, 0.76), abs=1e-12)
    paired = paired_bootstrap([0.9, 0.4, 0.7, 0.8, 0.6], [0.5, 0.5, 0.6, 0.6, 0.6])
    gap = paired.difference
    assert (gap.estimate, gap.low, gap.high) == pytest.approx((0.12, -0.02, 0.28), abs=1e-12)
    assert paired.p_better == 0.937
    assert paired.clusters is None


def test_groups_of_one_change_nothing():
    values, _ = tries(3)
    other = [v + random.Random(4).gauss(0, 0.1) for v in values]
    ids = [str(i) for i in range(len(values))]
    assert bootstrap_ci(values, clusters=ids) == bootstrap_ci(values)
    plain = paired_bootstrap(values, other)
    grouped = paired_bootstrap(values, other, clusters=ids)
    assert (grouped.difference, grouped.p_better, grouped.n) == (
        plain.difference,
        plain.p_better,
        plain.n,
    )
    assert grouped.clusters == len(values)


def test_grouped_interval_edges():
    with pytest.raises(ValueError, match="line up"):
        bootstrap_ci([0.1, 0.2], clusters=["a"])
    with pytest.raises(ValueError, match="line up"):
        paired_bootstrap([0.1, 0.2], [0.2, 0.1], clusters=["a", "b", "c"])
    # one group leaves nothing to resample, a zero width interval would read as certain
    with pytest.raises(ValueError, match="one group"):
        bootstrap_ci([0.1, 0.5, 0.9], clusters=["a", "a", "a"])
    with pytest.raises(ValueError, match="one group"):
        paired_bootstrap([0.5, 0.6], [0.4, 0.4], clusters=["a", "a"])
    # one value in its own group is what it is without groups
    assert bootstrap_ci([0.4], clusters=["a"]) == bootstrap_ci([0.4])
    single, plain = paired_bootstrap([0.5], [0.4], clusters=["a"]), paired_bootstrap([0.5], [0.4])
    assert (single.difference, single.p_better, single.n) == (
        plain.difference,
        plain.p_better,
        plain.n,
    )
    found = paired_bootstrap([0.5, 0.6, 0.7, 0.8], [0.4, 0.5, 0.6, 0.7], clusters=[1, 1, 2, 2])
    assert found.clusters == 2 and found.n == 4
    assert found.difference.estimate == pytest.approx(0.1)


def test_tries_that_go_together_widen_the_interval():
    values, groups = tries(1)
    plain = bootstrap_ci(values)
    grouped = bootstrap_ci(values, clusters=groups)
    assert grouped.estimate == plain.estimate
    assert grouped.width > 1.5 * plain.width


def test_grouped_interval_keeps_its_coverage():
    # 20 tasks of 5 tries, the true mean is 0.5
    sims = 60
    plain = grouped = 0
    for s in range(sims):
        values, groups = tries(s)
        plain += 0.5 in bootstrap_ci(values, resamples=300, seed=s)
        grouped += 0.5 in bootstrap_ci(values, resamples=300, seed=s, clusters=groups)
    assert plain / sims < 0.75
    assert grouped / sims > 0.85


def test_grouped_pairs_stop_false_alarms():
    # the new run is better on some tasks and worse on others, 0 on average
    sims = 60
    plain = grouped = 0
    for s in range(sims):
        rng = random.Random(1000 + s)
        a, b, groups = [], [], []
        for t in range(20):
            effect, level = rng.gauss(0, 0.15), rng.random()
            for _ in range(5):
                b.append(level + rng.gauss(0, 0.05))
                a.append(level + effect + rng.gauss(0, 0.05))
                groups.append(t)
        plain += paired_bootstrap(a, b, resamples=300, seed=s).significant
        grouped += paired_bootstrap(a, b, resamples=300, seed=s, clusters=groups).significant
    assert plain / sims > 0.25
    assert grouped / sims < 0.15


def comparison(low, high):
    return Comparison(Interval((low + high) / 2, low, high), 0.5, 10)


def test_no_worse_than():
    assert comparison(-0.01, 0.03).no_worse_than(0.02)
    # the boundary itself is not shown
    assert not comparison(-0.02, 0.03).no_worse_than(0.02)
    assert not comparison(-0.05, 0.03).no_worse_than(0.02)
    # a margin of 0 asks for a gain
    assert comparison(0.01, 0.03).no_worse_than(0)
    assert not comparison(-0.01, 0.03).no_worse_than(0)
    with pytest.raises(ValueError, match="0 or more"):
        comparison(0.0, 0.1).no_worse_than(-0.01)
    with pytest.raises(ValueError, match="0 or more"):
        comparison(0.0, 0.1).no_worse_than(math.nan)
    # the field is optional, so the old positional form still works
    assert comparison(0.0, 0.1).clusters is None


def test_sign_test_by_hand():
    assert sign_test([1, 1, 1, 1, 1]) == pytest.approx(0.0625)
    assert sign_test([-1, -1, -1, -1, -1]) == pytest.approx(0.0625)
    # 8 up and 2 down, 2 * (1 + 10 + 45) / 1024
    eight_two = [0.3] * 8 + [-0.1] * 2 + [0.0] * 5
    assert sign_test(eight_two) == pytest.approx(112 / 1024)
    assert sign_test([-d for d in eight_two]) == sign_test(eight_two)
    assert sign_test([0.0, 0.0, 0.0]) == 1.0
    assert sign_test([]) == 1.0
    assert sign_test([1, -1, 1, -1]) == 1.0
    assert sign_test([1] * 30) < 1e-8
    with pytest.raises(ValueError, match="NaN"):
        sign_test([1.0, math.nan])


def test_holm_by_hand():
    found = holm([0.01, 0.04, 0.03, 0.005])
    assert found == pytest.approx([0.03, 0.06, 0.06, 0.02])
    # never goes down along the sorted p-values, and never above 1
    raw = [0.2, 0.001, 0.04, 0.5, 0.011]
    adjusted = holm(raw)
    ordered = [adjusted[i] for i in sorted(range(len(raw)), key=lambda i: raw[i])]
    assert ordered == sorted(ordered)
    assert all(a >= p for a, p in zip(adjusted, raw, strict=True))
    assert holm([0.5, 0.6]) == [1.0, 1.0]
    assert holm([0.03]) == [0.03]
    assert holm([]) == []
    with pytest.raises(ValueError, match="between 0 and 1"):
        holm([0.5, 1.5])


def test_ppi_without_tuning_by_hand():
    judge, human = [1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]
    rest = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    found = ppi_mean(judge, human, rest, tune=False)
    # 1/2 from people, plus the judge's 2/3 on the rest less its 3/4 where people scored
    assert found.estimate == pytest.approx(5 / 12)
    # the rest vary by 4/15 over 6 samples, human minus judge by 1/4 over 4
    half = Z95 * math.sqrt(4 / 15 / 6 + 1 / 4 / 4)
    assert (found.low, found.high) == pytest.approx((5 / 12 - half, 5 / 12 + half))


def test_ppi_tuning_by_hand():
    judge, human = [0.9, 0.2, 0.8, 0.4], [1.0, 0.0, 0.0, 1.0]
    rest = [0.7, 0.3, 0.6, 0.9, 0.1, 0.5, 0.8, 0.2]
    # covariance over (1 + n/N) times the judge's variance over all 12 samples
    weight = statistics.covariance(judge, human) / ((1 + 4 / 8) * statistics.variance(judge + rest))
    assert weight == pytest.approx(0.3957, abs=1e-4)
    found = ppi_mean(judge, human, rest)
    expected = statistics.fmean(human) + weight * (statistics.fmean(rest) - statistics.fmean(judge))
    assert found.estimate == pytest.approx(expected)
    rectified = [y - weight * f for f, y in zip(judge, human, strict=True)]
    se = math.sqrt(weight**2 * statistics.variance(rest) / 8 + statistics.variance(rectified) / 4)
    assert found.width == pytest.approx(2 * Z95 * se)
    # a judge that follows people closely gets full weight and no more
    close = [1.0, 0.0, 1.0, 0.0]
    assert ppi_mean(judge, close, rest) == ppi_mean(judge, close, rest, tune=False)


def test_ppi_falls_back_to_people_alone():
    human = [1.0, 1.0, 0.0, 0.0, 1.0]
    alone = statistics.fmean(human)
    half = Z95 * statistics.stdev(human) / math.sqrt(len(human))
    # a judge that always says the same, and one that goes against people
    for judge, rest in (([1.0] * 5, [1.0] * 9), ([0.0, 1.0, 1.0, 1.0, 0.0], [0.0, 1.0] * 4)):
        found = ppi_mean(judge, human, rest)
        assert found.estimate == pytest.approx(alone)
        assert (found.low, found.high) == pytest.approx((alone - half, alone + half))


def test_ppi_checks_its_input():
    with pytest.raises(ValueError, match="line up"):
        ppi_mean([1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="at least 2 samples scored"):
        ppi_mean([1.0], [1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="at least 2 samples only the judge"):
        ppi_mean([1.0, 0.0], [1.0, 0.0], [1.0])
    with pytest.raises(ValueError, match="level"):
        ppi_mean([1.0, 0.0], [1.0, 0.0], [1.0, 0.0], level=95)


def test_ppi_covers_what_people_would_say():
    # a judge that says yes too often, 40 of 400 samples scored by people
    sims = 300
    covered = 0
    ppi_width = human_width = 0.0
    judge_off = 0
    for s in range(sims):
        rng = random.Random(s)
        people, judged = [], []
        for _ in range(400):
            yes = rng.random() < 0.6
            people.append(1.0 if yes else 0.0)
            judged.append(1.0 if rng.random() < (0.9 if yes else 0.35) else 0.0)
        found = ppi_mean(judged[:40], people[:40], judged[40:])
        covered += 0.6 in found
        ppi_width += found.width
        human_width += 2 * Z95 * statistics.stdev(people[:40]) / math.sqrt(40)
        judge_off += abs(statistics.fmean(judged) - 0.6) > 0.04
    assert covered / sims > 0.92
    assert ppi_width < human_width
    # the judge alone is off by more than the interval's half width most of the time
    assert judge_off / sims > 0.8
