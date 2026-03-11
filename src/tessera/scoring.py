"""Turning per criterion verdicts into a single number."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from tessera.errors import GradingError
from tessera.results import CriterionResult, Verdict

# what an ungraded criterion does to the score
#   exclude  leave it out of both sums, coverage drops below 1
#   fail     count it as the worst case, missed or penalty triggered
#   raise    refuse to score at all
ErrorPolicy = Literal["exclude", "fail", "raise"]


@dataclass(frozen=True)
class Score:
    score: float
    raw: float
    max: float
    coverage: float = 1.0


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def weighted_score(
    results: Iterable[CriterionResult], *, on_error: ErrorPolicy = "exclude"
) -> Score:
    """Weighted sum over the positive weight, clipped to the unit interval.

    A rubric made only of penalties starts at 1 and loses points for every mistake found.
    """
    items = list(results)
    graded: list[tuple[float, float]] = []
    for r in items:
        if r.verdict is Verdict.ERROR or r.value is None:
            if on_error == "raise":
                raise GradingError(f"criterion {r.id!r} was not graded, {r.error or 'no value'}")
            if on_error == "fail":
                graded.append((r.weight, 0.0 if r.weight > 0 else 1.0))
            continue
        graded.append((r.weight, r.value))

    positive = sum(w for w, _ in graded if w > 0)
    negative = sum(-w for w, _ in graded if w < 0)
    raw = sum(w * v for w, v in graded)
    if positive > 0:
        score = raw / positive
    elif negative > 0:
        score = 1.0 + raw / negative
    else:
        score = 0.0
    total = sum(abs(r.weight) for r in items)
    covered = sum(abs(w) for w, _ in graded)
    coverage = covered / total if total else 0.0
    return Score(score=clamp(score), raw=raw, max=positive, coverage=coverage)
