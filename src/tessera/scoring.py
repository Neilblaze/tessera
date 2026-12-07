"""Turning per criterion verdicts into a single number."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from tessera.errors import GradingError
from tessera.results import CriterionResult, Verdict

# what an ungraded criterion does to the score
#   exclude        leave it out of both sums, coverage drops below 1
#   fail           count it as the worst case, missed or penalty triggered
#   fail-critical  worst case for critical criteria, so they still gate, exclude the rest
#   raise          refuse to score at all
ErrorPolicy = Literal["exclude", "fail", "fail-critical", "raise"]
ERROR_POLICIES: tuple[str, ...] = ("exclude", "fail", "fail-critical", "raise")


@dataclass(frozen=True)
class Score:
    score: float
    raw: float
    max: float
    coverage: float = 1.0
    gated: bool = False
    # False when nothing that could earn points was graded, the score is then 0
    scorable: bool = True


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def weighted_score(
    results: Iterable[CriterionResult], *, on_error: ErrorPolicy = "exclude"
) -> Score:
    """Weighted sum over the positive weight, clipped to the unit interval.

    A rubric made only of penalties starts at 1 and loses points for every mistake found.
    Critical criteria then multiply in, by ``v`` when positive and by ``1 - v`` when
    they are penalties, so a missed one takes the score to zero. N/A results are
    left out completely, they neither earn nor lower coverage.

    Which of the two sums applies depends on the rubric, not on what got graded. A
    rubric with positive criteria where none of them was graded scores 0, with
    ``scorable`` False, rather than being scored as if it held only penalties.
    """
    if on_error not in ERROR_POLICIES:
        raise ValueError(f"on_error should be one of {', '.join(ERROR_POLICIES)}")
    items = [r for r in results if r.verdict is not Verdict.NA]
    graded: list[tuple[float, float]] = []
    gate = 1.0
    for r in items:
        value = r.value
        if r.verdict is Verdict.ERROR or value is None:
            if on_error == "raise":
                raise GradingError(f"criterion {r.id!r} was not graded, {r.error or 'no value'}")
            worst = on_error == "fail" or (on_error == "fail-critical" and r.critical)
            if not worst:
                continue
            value = 0.0 if r.weight > 0 else 1.0
        graded.append((r.weight, value))
        if r.critical:
            gate *= (1.0 - value) if r.weight < 0 else value

    positive = sum(w for w, _ in graded if w > 0)
    negative = sum(-w for w, _ in graded if w < 0)
    raw = sum(w * v for w, v in graded)
    scorable = True
    if any(r.weight > 0 for r in items):
        scorable = positive > 0
        score = raw / positive if scorable else 0.0
    elif negative > 0:
        score = 1.0 + raw / negative
    else:
        scorable = not any(r.weight < 0 for r in items)
        score = 0.0
    total = sum(abs(r.weight) for r in items)
    covered = sum(abs(w) for w, _ in graded)
    coverage = covered / total if total else 1.0
    return Score(
        score=clamp(score) * gate,
        raw=raw,
        max=positive,
        coverage=coverage,
        gated=gate < 1.0,
        scorable=scorable,
    )


def sectioned_score(
    results: Iterable[CriterionResult],
    weights: Mapping[str, float],
    *,
    on_error: ErrorPolicy = "exclude",
) -> tuple[Score, dict[str, float]]:
    """Score each section on its own, then take the weighted mean of the sections.

    A critical criterion gates its own section. A section where every criterion came
    out N/A, or failed and was excluded, drops out of the mean.
    """
    grouped: dict[str, list[CriterionResult]] = {name: [] for name in weights}
    for r in results:
        if r.section not in grouped:
            raise ValueError(f"criterion {r.id!r} is not in any of the rubric's sections")
        grouped[r.section].append(r)
    scores: dict[str, float] = {}
    present = scored = raw = coverage = 0.0
    gated = False
    for name, items in grouped.items():
        if all(r.verdict is Verdict.NA for r in items):
            continue
        part = weighted_score(items, on_error=on_error)
        weight = weights[name]
        present += weight
        coverage += weight * part.coverage
        if part.coverage == 0 or not (part.scorable or part.gated):
            # nothing in it that earns points was graded, it lowers coverage but not
            # the score, unless a critical criterion in it gated
            continue
        scores[name] = part.score
        scored += weight
        raw += weight * part.score
        gated = gated or part.gated
    if not scored:
        return Score(
            score=0.0,
            raw=0.0,
            max=0.0,
            coverage=coverage / present if present else 1.0,
            scorable=not present,
        ), scores
    return (
        Score(
            score=raw / scored,
            raw=raw,
            max=scored,
            coverage=coverage / present,
            gated=gated,
        ),
        scores,
    )
