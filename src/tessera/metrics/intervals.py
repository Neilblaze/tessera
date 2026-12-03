"""How much to trust a mean score from a few dozen samples.

An eval set of 50 prompts gives a mean with a wide margin, wider than most of the
differences people report between two models. These give the margin.

    bootstrap_ci    any statistic, resampling the samples
    wilson          a pass rate, behaves near 0 and 1 where the usual one doesn't
    paired_bootstrap  two systems graded on the same samples, the honest way to
                      say one is better
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence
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
) -> Interval:
    """Percentile bootstrap interval for ``stat`` over ``values``.

    Seeded by default so a report doesn't change between runs.
    """
    _level(level)
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    estimate = stat(values)
    if n == 1:
        return Interval(estimate, estimate, estimate, level)
    draws = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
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

    @property
    def significant(self) -> bool:
        """True when the interval stays clear of zero."""
        return 0.0 not in self.difference


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    level: float = 0.95,
    resamples: int = 2000,
    seed: int | None = 0,
) -> Comparison:
    """Compare two systems scored on the same samples, in the same order.

    Resampling pairs keeps the difficulty of each sample, which makes this much
    tighter than comparing two separate intervals.
    """
    if len(a) != len(b):
        raise ValueError(f"got {len(a)} and {len(b)} scores, they should line up")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    interval = bootstrap_ci(diffs, level=level, resamples=resamples, seed=seed)
    rng = random.Random(seed)
    n = len(diffs)
    ahead = 0
    for _ in range(resamples):
        total = sum(diffs[rng.randrange(n)] for _ in range(n))
        ahead += total > 0
    return Comparison(interval, ahead / resamples, n)
