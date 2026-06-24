"""Whether a judge's confidence means what it says.

A judge that reports $p(\\text{yes}) = 0.9$ should be right about nine times in ten
on those criteria. Small judges rarely are. Their token probabilities pile up near
0 and 1 whatever the case, so a cascade threshold of 0.8 escalates far less than it
should. These measure how far off a judge is, and Platt scaling fixes most of it
from a few dozen labelled examples.

Everything here takes ``probs``, the judge's probability that a criterion is met,
and ``labels``, what people said.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from tessera.results import GradeResult, Verdict


def _check(probs: Sequence[float], labels: Sequence[bool]) -> None:
    if len(probs) != len(labels):
        raise ValueError(f"got {len(probs)} probabilities and {len(labels)} labels")
    if not probs:
        raise ValueError("nothing to measure")
    if any(not 0.0 <= p <= 1.0 for p in probs):
        raise ValueError("probabilities should be between 0 and 1")


@dataclass(frozen=True)
class Bin:
    low: float
    high: float
    count: int
    confidence: float
    frequency: float

    @property
    def gap(self) -> float:
        return self.frequency - self.confidence


def calibration_bins(
    probs: Sequence[float],
    labels: Sequence[bool],
    *,
    bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> list[Bin]:
    """The points of a reliability diagram, empty bins left out.

    ``uniform`` cuts 0 to 1 into equal widths. ``quantile`` puts about the same number
    of examples in each bin, which is kinder to judges whose probabilities bunch up.
    """
    _check(probs, labels)
    if bins < 1:
        raise ValueError("bins should be at least 1")
    pairs = sorted(zip(probs, labels, strict=True))
    if strategy == "quantile":
        size = len(pairs) / bins
        groups = [pairs[round(i * size) : round((i + 1) * size)] for i in range(bins)]
    else:
        groups = [[] for _ in range(bins)]
        for p, y in pairs:
            groups[min(int(p * bins), bins - 1)].append((p, y))
    out = []
    for group in groups:
        if not group:
            continue
        out.append(
            Bin(
                low=group[0][0],
                high=group[-1][0],
                count=len(group),
                confidence=sum(p for p, _ in group) / len(group),
                frequency=sum(y for _, y in group) / len(group),
            )
        )
    return out


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[bool],
    *,
    bins: int = 10,
    strategy: Literal["uniform", "quantile"] = "uniform",
) -> float:
    """Mean gap between predicted and observed rates, weighted by bin size.

    $$\\text{ECE} = \\sum_b \\frac{n_b}{N} \\left| \\bar{y}_b - \\bar{p}_b \\right|$$
    """
    found = calibration_bins(probs, labels, bins=bins, strategy=strategy)
    total = sum(b.count for b in found)
    return sum(b.count * abs(b.gap) for b in found) / total


def max_calibration_error(
    probs: Sequence[float], labels: Sequence[bool], *, bins: int = 10
) -> float:
    """The worst bin, for when one badly calibrated region matters more than the mean."""
    return max(abs(b.gap) for b in calibration_bins(probs, labels, bins=bins))


def brier(probs: Sequence[float], labels: Sequence[bool]) -> float:
    """Mean squared error of the probabilities, 0 is perfect, 0.25 is a coin."""
    _check(probs, labels)
    return sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / len(probs)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _softplus(z: float) -> float:
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class PlattScaler:
    """Maps a judge's probability through $\\sigma(a \\cdot \\text{logit}(p) + b)$.

    ``a`` below 1 pulls overconfident probabilities back towards the middle, ``b``
    corrects a lean towards yes or no.
    """

    a: float = 1.0
    b: float = 0.0

    @classmethod
    def fit(
        cls, probs: Sequence[float], labels: Sequence[bool], *, iterations: int = 100
    ) -> PlattScaler:
        """Newton's method on the log loss.

        Uses Platt's smoothed targets, so a small and cleanly separated set doesn't
        send ``a`` off to infinity.
        """
        _check(probs, labels)
        positives = sum(labels)
        negatives = len(labels) - positives
        hi = (positives + 1) / (positives + 2)
        lo = 1 / (negatives + 2)
        targets = [hi if y else lo for y in labels]
        xs = [_logit(p) for p in probs]

        def loss(a: float, b: float) -> float:
            total = 0.0
            for x, t in zip(xs, targets, strict=True):
                z = a * x + b
                total += t * _softplus(-z) + (1 - t) * _softplus(z)
            return total

        # start flat at the base rate, the way Lin, Lin and Weng 2007 do
        a, b = 0.0, math.log((positives + 1) / (negatives + 1))
        current = loss(a, b)
        for _ in range(iterations):
            g_a = g_b = h_aa = h_ab = h_bb = 0.0
            for x, t in zip(xs, targets, strict=True):
                q = _sigmoid(a * x + b)
                d = q - t
                w = q * (1 - q)
                g_a += d * x
                g_b += d
                h_aa += w * x * x
                h_ab += w * x
                h_bb += w
            if abs(g_a) < 1e-9 and abs(g_b) < 1e-9:
                break
            # a little ridge keeps the step defined when every x is the same
            h_aa += 1e-12
            h_bb += 1e-12
            det = h_aa * h_bb - h_ab * h_ab
            step_a = (h_bb * g_a - h_ab * g_b) / det
            step_b = (h_aa * g_b - h_ab * g_a) / det
            # halve the newton step until the loss goes down enough
            size = 1.0
            while size > 1e-10:
                na, nb = a - size * step_a, b - size * step_b
                trial = loss(na, nb)
                if trial < current - 1e-4 * size * (g_a * step_a + g_b * step_b):
                    break
                size /= 2
            else:
                break
            a, b, current = na, nb, trial
        return cls(a, b)

    def __call__(self, p: float) -> float:
        return _sigmoid(self.a * _logit(p) + self.b)

    def apply(self, probs: Sequence[float]) -> list[float]:
        return [self(p) for p in probs]


def probabilities(
    results: Mapping[str, GradeResult],
    labels: Mapping[str, Mapping[str, bool]],
) -> tuple[list[float], list[bool]]:
    """Pair the judge's values with human labels, ready for the functions above.

    Uses each criterion's ``value``, which is $p(\\text{yes})$ from the logprob grader
    and the share of yes votes from a jury using ``mean``. N/A and failed criteria are
    left out.
    """
    probs: list[float] = []
    truth: list[bool] = []
    for sample, human in labels.items():
        if sample not in results:
            continue
        by_id = {r.id: r for r in results[sample].criteria}
        for criterion, met in human.items():
            found = by_id.get(criterion)
            if found is None or found.value is None:
                continue
            if found.verdict not in (Verdict.MET, Verdict.UNMET) or found.level is not None:
                continue
            probs.append(found.value)
            truth.append(bool(met))
    return probs, truth
