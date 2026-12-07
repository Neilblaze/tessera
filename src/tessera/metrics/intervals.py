"""How much to trust a mean score from a few dozen samples.

An eval set of 50 prompts gives a mean with a wide margin, wider than most of the
differences people report between two models. These give the margin.

    bootstrap_ci    any statistic, resampling the samples or whole groups of them
    wilson          a pass rate, behaves near 0 and 1 where the usual one doesn't
    paired_bootstrap  two systems graded on the same samples, the honest way to
                      say one is better
    sign_test       whether ups outnumber downs by more than luck, exactly
    holm            p-values corrected for testing many things at once
    ppi_mean        a judge's mean corrected by a few dozen human scores
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    level: float = 0.95

    @property
    def width(self) -> float:
        return self.high - self.low

    def __contains__(self, value: float) -> bool:
        return self.low <= value <= self.high

    def __str__(self) -> str:
        return f"{self.estimate:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _level(level: float) -> None:
    if not 0 < level < 1:
        raise ValueError("level should be between 0 and 1, like 0.95")


def _quantile(ordered: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics."""
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = statistics.fmean,
    *,
    level: float = 0.95,
    resamples: int = 2000,
    seed: int | None = 0,
    clusters: Sequence[Hashable] | None = None,
) -> Interval:
    """Percentile bootstrap interval for ``stat`` over ``values``.

    Seeded by default so a report doesn't change between runs.

    ``clusters`` gives each value its group, like the task a repeated try belongs
    to. Each resample then draws whole groups, as many as there are, so values that
    move together don't count as separate evidence. Groups of one value give the
    same interval as no groups. Several values all in one group raise ValueError,
    since one group leaves nothing to resample and the interval would have no width.
    """
    _level(level)
    if not values:
        raise ValueError("no values")
    if clusters is not None:
        return _cluster_ci(values, stat, _grouped(values, clusters), level, resamples, seed)
    rng = random.Random(seed)
    n = len(values)
    estimate = stat(values)
    if n == 1:
        return Interval(estimate, estimate, estimate, level)
    draws = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    tail = (1 - level) / 2
    return Interval(estimate, _quantile(draws, tail), _quantile(draws, 1 - tail), level)


def _grouped(values: Sequence[float], clusters: Sequence[Hashable]) -> list[list[float]]:
    # groups keep the order they first turn up in
    if len(clusters) != len(values):
        raise ValueError(
            f"got {len(values)} values and {len(clusters)} clusters, they should line up"
        )
    groups: dict[Hashable, list[float]] = {}
    for value, key in zip(values, clusters, strict=True):
        groups.setdefault(key, []).append(value)
    return list(groups.values())


def _cluster_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float],
    groups: list[list[float]],
    level: float,
    resamples: int,
    seed: int | None,
) -> Interval:
    rng = random.Random(seed)
    g = len(groups)
    estimate = stat(values)
    if g == 1:
        if len(values) > 1:
            # a zero width interval would read as certain
            raise ValueError(
                f"all {len(values)} values are in one group, so there is nothing to "
                "resample. Pass more than one group, or no clusters"
            )
        # one value, as without clusters
        return Interval(estimate, estimate, estimate, level)
    # as many groups as there are, drawn with replacement, every value of each kept
    draws = sorted(
        stat([v for _ in range(g) for v in groups[rng.randrange(g)]]) for _ in range(resamples)
    )
    tail = (1 - level) / 2
    return Interval(estimate, _quantile(draws, tail), _quantile(draws, 1 - tail), level)


def wilson(successes: int, n: int, *, level: float = 0.95) -> Interval:
    """Wilson score interval for a pass rate."""
    _level(level)
    if n <= 0:
        raise ValueError("n should be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes should be between 0 and n")
    z = statistics.NormalDist().inv_cdf(1 - (1 - level) / 2)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # the bounds at the ends are exactly 0 and 1, rounding can leave them a hair off
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(p, low, high, level)


@dataclass(frozen=True)
class Comparison:
    """``a`` minus ``b`` on the same samples.

    ``p_better`` is the share of resamples where ``a`` came out ahead, a rough
    probability that the gap is real and not the luck of the sample.
    """

    difference: Interval
    p_better: float
    n: int
    # how many groups the pairs came in, when they were resampled by group
    clusters: int | None = None

    @property
    def significant(self) -> bool:
        """True when the interval stays clear of zero."""
        return 0.0 not in self.difference

    def no_worse_than(self, margin: float) -> bool:
        """True when ``a`` is shown to be at most ``margin`` worse than ``b``.

        That holds when the low end of the interval stays above ``-margin``, so with
        the usual 95% interval it is a one sided test at 2.5%. A margin of 0 asks
        for ``a`` to be shown better.
        """
        if not margin >= 0:
            raise ValueError(f"margin is how much worse is acceptable, 0 or more, got {margin}")
        return self.difference.low > -margin


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    level: float = 0.95,
    resamples: int = 2000,
    seed: int | None = 0,
    clusters: Sequence[Hashable] | None = None,
) -> Comparison:
    """Compare two systems scored on the same samples, in the same order.

    Resampling pairs keeps the difficulty of each sample, which makes this much
    tighter than comparing two separate intervals. ``clusters`` gives each pair its
    group and resamples whole groups, as :func:`bootstrap_ci` does, for pairs that
    come in groups like repeated tries of one task. Several pairs all in one group
    raise ValueError, as there.
    """
    if len(a) != len(b):
        raise ValueError(f"got {len(a)} and {len(b)} scores, they should line up")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    if clusters is not None:
        return _cluster_paired(diffs, clusters, level, resamples, seed)
    interval = bootstrap_ci(diffs, level=level, resamples=resamples, seed=seed)
    rng = random.Random(seed)
    n = len(diffs)
    ahead = 0
    for _ in range(resamples):
        total = sum(diffs[rng.randrange(n)] for _ in range(n))
        ahead += total > 0
    return Comparison(interval, ahead / resamples, n)


def _cluster_paired(
    diffs: list[float],
    clusters: Sequence[Hashable],
    level: float,
    resamples: int,
    seed: int | None,
) -> Comparison:
    interval = bootstrap_ci(diffs, level=level, resamples=resamples, seed=seed, clusters=clusters)
    totals = [sum(group) for group in _grouped(diffs, clusters)]
    rng = random.Random(seed)
    g = len(totals)
    ahead = 0
    for _ in range(resamples):
        total = sum(totals[rng.randrange(g)] for _ in range(g))
        ahead += total > 0
    return Comparison(interval, ahead / resamples, len(diffs), g)


def sign_test(differences: Sequence[float]) -> float:
    """Two sided p-value for ups and downs being equally likely, exact.

    Counts the positive and the negative differences, leaves the zeros out, and
    asks how unusual that split would be from a fair coin. On paired yes or no
    outcomes, differences of 1, 0 and -1, this is McNemar's exact test. 1.0 when
    nothing differs.
    """
    if any(math.isnan(d) for d in differences):
        raise ValueError("a difference is NaN")
    up = sum(1 for d in differences if d > 0)
    down = sum(1 for d in differences if d < 0)
    n = up + down
    if n == 0:
        return 1.0
    # the chance of a split at least this uneven, on either side
    term = tail = 1
    for i in range(1, min(up, down) + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, tail / (1 << (n - 1)))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm's adjusted p-values, in the order given.

    Test many things at 0.05 and some pass by luck. Comparing these adjusted values
    with 0.05 instead keeps the chance of any false alarm among them at 5%, whether
    or not the tests are independent.
    """
    for p in pvalues:
        if not 0 <= p <= 1:
            raise ValueError(f"p-values are between 0 and 1, got {p}")
    m = len(pvalues)
    out = [1.0] * m
    running = 0.0
    # step down from the smallest, each times the number of tests still left
    for rank, i in enumerate(sorted(range(m), key=lambda i: pvalues[i])):
        running = max(running, (m - rank) * pvalues[i])
        out[i] = min(1.0, running)
    return out


def ppi_mean(
    judge: Sequence[float],
    human: Sequence[float],
    unlabelled: Sequence[float],
    *,
    level: float = 0.95,
    tune: bool = True,
) -> Interval:
    """Interval for the mean score people would give, from a judge and a few of them.

    ``judge`` and ``human`` line up on the samples people scored, and ``unlabelled``
    holds the judge's scores on the rest. The judge's mean over the rest is
    corrected by how far it was off where people scored too, prediction powered
    inference in its PPI++ form. With ``tune`` the correction is weighted by how
    closely the judge follows people, so a judge that doesn't falls back to the
    human scores alone. ``tune=False`` takes the correction at full weight.

    The samples people score have to be picked at random from the graded set, not
    the hard ones, and their scores have to be on the judge's 0 to 1 scale. The
    interval uses the normal approximation and is not clipped to 0 to 1.
    """
    _level(level)
    n, big = len(human), len(unlabelled)
    if len(judge) != n:
        raise ValueError(f"got {len(judge)} judge and {n} human scores, they should line up")
    if n < 2:
        raise ValueError("needs at least 2 samples scored by people")
    if big < 2:
        raise ValueError("needs at least 2 samples only the judge scored")
    weight = 1.0
    if tune:
        spread = statistics.variance([*judge, *unlabelled])
        weight = 0.0
        if spread > 0:
            best = statistics.covariance(judge, human) / ((1 + n / big) * spread)
            weight = min(1.0, max(0.0, best))
    estimate = statistics.fmean(human) + weight * (
        statistics.fmean(unlabelled) - statistics.fmean(judge)
    )
    rectified = [y - weight * f for f, y in zip(judge, human, strict=True)]
    se = math.sqrt(
        weight * weight * statistics.variance(unlabelled) / big + statistics.variance(rectified) / n
    )
    z = statistics.NormalDist().inv_cdf(1 - (1 - level) / 2)
    return Interval(estimate, estimate - z * se, estimate + z * se, level)
