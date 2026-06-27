"""A panel of judges that vote.

A few small judges from different model families tend to agree with people more
often than one bigger judge does, and they don't share the same blind spots (Verga
et al. 2024, "Replacing Judges with Juries"). Each juror grades on its own, with its
own context window and grader, and the verdicts are pooled per criterion.

    majority    the verdict with the most votes wins, a tie counts as unmet
    mean        the weighted mean of the jurors' values, soft scores included
    unanimous   met only when every juror says met

For scaled criteria majority takes the median level, mean the mean and unanimous the
lowest.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

from tessera.criterion import Criterion
from tessera.graders.base import Grader, assemble
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Completion, Judge, Message
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import ErrorPolicy

Method = Literal["majority", "mean", "unanimous"]
T = TypeVar("T")


def _median(pairs: list[tuple[float, float]]) -> float:
    """Weighted median of ``(value, weight)`` pairs, the lower one on a tie."""
    ordered = sorted(pairs)
    half = sum(w for _, w in ordered) / 2
    running = 0.0
    for value, weight in ordered:
        running += weight
        if running >= half:
            return value
    return ordered[-1][0]


def pool(
    criterion: Criterion,
    votes: Sequence[CriterionResult],
    weights: Sequence[float] | None = None,
    method: Method = "majority",
) -> CriterionResult:
    """One result for ``criterion`` out of every juror's result."""
    weights = list(weights) if weights is not None else [1.0] * len(votes)
    attempts = sum(v.attempts for v in votes)
    truncated = any(v.truncated for v in votes)
    valid = [(v, w) for v, w in zip(votes, weights, strict=True) if v.verdict is not Verdict.ERROR]
    if not valid:
        errors = sorted({v.error or "no answer" for v in votes})
        failed = CriterionResult.failure(
            criterion, "every juror failed, " + ", ".join(errors), attempts=attempts
        )
        return failed.model_copy(update={"truncated": truncated})
    total = sum(w for _, w in valid)
    na = sum(w for v, w in valid if v.verdict is Verdict.NA)
    voting = [(v, w) for v, w in valid if v.verdict is not Verdict.NA and v.value is not None]
    extra: dict[str, Any] = {"attempts": attempts, "truncated": truncated}

    if not voting or na * 2 > total:
        result = CriterionResult.from_verdict(criterion, Verdict.NA, _reason(valid, Verdict.NA))
        return result.model_copy(update={**extra, "confidence": na / total if total else None})

    weight = sum(w for _, w in voting)
    if criterion.scale is not None:
        levels = [(v.level, w) for v, w in voting if v.level is not None]
        if levels:
            if method == "mean":
                level = sum(lv * w for lv, w in levels) / sum(w for _, w in levels)
            elif method == "unanimous":
                level = min(lv for lv, _ in levels)
            else:
                level = _median(levels)
            spread = ", ".join(f"{v.level:g}" for v, _ in voting if v.level is not None)
            reason = f"levels {spread}. {_reason(voting, None)}".strip()
            return CriterionResult.from_level(criterion, level, reason).model_copy(update=extra)

    values = [(v.value or 0.0, w) for v, w in voting]
    yes = sum(w for v, w in voting if v.verdict is Verdict.MET)
    if method == "mean":
        value = sum(x * w for x, w in values) / weight
    elif method == "unanimous":
        value = min(x for x, _ in values)
    else:
        value = 1.0 if yes * 2 > weight else 0.0 if yes * 2 < weight else 0.5
    verdict = Verdict.MET if value > 0.5 else Verdict.UNMET
    agree = sum(w for v, w in voting if (v.verdict is Verdict.MET) == (verdict is Verdict.MET))
    count = sum(1 for v, _ in voting if v.verdict is Verdict.MET)
    reason = f"{count} of {len(voting)} jurors said yes. {_reason(voting, verdict)}".strip()
    result = CriterionResult.from_verdict(criterion, verdict, reason)
    return result.model_copy(update={**extra, "value": value, "confidence": agree / weight})


def _reason(votes: list[tuple[CriterionResult, float]], side: Verdict | None) -> str:
    """The first reason given by a juror on the winning side."""
    for vote, _ in votes:
        if vote.reason and (side is None or vote.verdict is side):
            return vote.reason
    return ""


class Jury(Grader):
    """Grades with every juror and pools the verdicts.

    Jurors are graders, or judges and spec strings that get a per criterion grader.
    ``weights`` gives some jurors more say. Pick an odd number of jurors for
    majority votes, and mix model families.
    """

    def __init__(
        self,
        jurors: Sequence[Grader | Judge | str],
        *,
        method: Method = "majority",
        weights: Sequence[float] | None = None,
        concurrency: int = 4,
        on_error: ErrorPolicy = "exclude",
    ) -> None:
        if isinstance(jurors, str) or len(jurors) < 2:
            raise ValueError("a jury needs at least two jurors")
        if method not in ("majority", "mean", "unanimous"):
            raise ValueError(f"unknown method {method!r}")
        self.jurors = [
            j if isinstance(j, Grader) else PerCriterion(j, concurrency=concurrency) for j in jurors
        ]
        if weights is not None:
            if len(weights) != len(self.jurors):
                raise ValueError("give one weight per juror")
            if any(w < 0 for w in weights) or not sum(weights):
                raise ValueError("weights must be non negative and not all zero")
        self.weights = list(weights) if weights is not None else [1.0] * len(self.jurors)
        self.method: Method = method
        first = self.jurors[0]
        super().__init__(
            first.judge,
            concurrency=concurrency,
            max_tokens=max(j.max_tokens for j in self.jurors),
            # trajectory windows are cut once for everyone, so they have to fit the smallest
            context_window=min(j.context_window for j in self.jurors),
            retries=first.retries,
            on_error=on_error,
        )

    def pool(self, criterion: Criterion, votes: Sequence[CriterionResult]) -> CriterionResult:
        return pool(criterion, votes, self.weights, self.method)

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        # each juror fits the response to its own window
        graded = await asyncio.gather(
            *(j.grade(rubric, response, query=query) for j in self.jurors)
        )
        by_juror = [{r.id: r for r in g.criteria} for g in graded]
        results = []
        for criterion in rubric.criteria:
            votes = [found[criterion.id] for found in by_juror]
            # checks give the same answer for everyone
            results.append(votes[0] if criterion.check is not None else self.pool(criterion, votes))
        return assemble(
            results,
            on_error=self.on_error,
            truncated=any(g.truncated for g in graded),
            sections=rubric.sections,
        )

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        graded = await asyncio.gather(
            *(j.judge_criteria(criteria, response, query=query) for j in self.jurors)
        )
        return [self.pool(c, [found[i] for found in graded]) for i, c in enumerate(criteria)]

    async def judge_one(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        votes = await asyncio.gather(
            *(j.judge_one(criterion, response, query) for j in self.jurors)
        )
        return self.pool(criterion, votes)

    async def judge_scaled(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        votes = await asyncio.gather(
            *(j.judge_scaled(criterion, response, query) for j in self.jurors)
        )
        return self.pool(criterion, votes)

    async def ask(
        self,
        messages: list[Message],
        parse: Callable[[str], T | None],
        repair: str,
        max_tokens: int | None = None,
    ) -> tuple[T | None, Completion | None, int, str]:
        """Ask every juror the same prompt and return the winning answer.

        Verdicts go by weighted vote, scores by weighted median. Anything else, the
        step labels of a process grade say, comes from the first juror that answered.
        """
        answers = await asyncio.gather(
            *(j.ask(messages, parse, repair, max_tokens) for j in self.jurors)
        )
        calls = sum(a[2] for a in answers)
        parsed = [
            (a[0], a[1], w) for a, w in zip(answers, self.weights, strict=True) if a[0] is not None
        ]
        if not parsed:
            return None, answers[-1][1], calls, answers[-1][3]
        value, completion = _winner(parsed)
        return value, completion, calls, ""


def _winner(answers: list[tuple[Any, Completion | None, float]]) -> tuple[Any, Completion | None]:
    labels = [a.label for a, _, _ in answers if isinstance(getattr(a, "label", None), str)]
    if len(labels) == len(answers):
        tally: dict[str, float] = {}
        for label, (_, _, weight) in zip(labels, answers, strict=True):
            tally[label] = tally.get(label, 0.0) + weight
        # on a tie anything beats yes, a split jury should not pass a criterion
        best = max(tally, key=lambda k: (tally[k], k != "yes"))
        found = next(a for a in answers if a[0].label == best)
        return found[0], found[1]
    scores = [getattr(a, "value", None) for a, _, _ in answers]
    if all(isinstance(s, (int, float)) for s in scores):
        middle = _median([(float(a.value), w) for a, _, w in answers])
        found = next(a for a in answers if float(a[0].value) == middle)
        return found[0], found[1]
    return answers[0][0], answers[0][1]
