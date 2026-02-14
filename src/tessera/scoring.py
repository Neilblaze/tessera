"""Turning per criterion verdicts into a single number."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from tessera.results import CriterionResult


@dataclass(frozen=True)
class Score:
    score: float
    raw: float
    max: float


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def weighted_score(results: Iterable[CriterionResult]) -> Score:
    """Weighted sum over the positive weight, clipped to the unit interval.

    A rubric made only of penalties starts at 1 and loses points for every mistake found.
    """
    items = list(results)
    positive = sum(r.weight for r in items if r.weight > 0)
    negative = sum(-r.weight for r in items if r.weight < 0)
    raw = sum(r.weight * r.value for r in items)
    if positive > 0:
        score = raw / positive
    elif negative > 0:
        score = 1.0 + raw / negative
    else:
        score = 0.0
    return Score(score=clamp(score), raw=raw, max=positive)
