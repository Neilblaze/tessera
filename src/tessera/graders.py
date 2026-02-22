"""Graders turn a rubric and a judge into a score."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence

from tessera import prompts
from tessera.criterion import Criterion
from tessera.judges import Judge
from tessera.parsing import parse_verdict, split_reasoning
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import weighted_score


class Grader(ABC):
    """Base class. Subclasses decide how criteria are put in front of the judge."""

    def __init__(
        self,
        judge: Judge,
        *,
        concurrency: int = 4,
        temperature: float = 0.0,
        max_tokens: int = 200,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        self.judge = judge
        self.concurrency = concurrency
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        results = await self.judge_criteria(rubric.criteria, response, query=query)
        score = weighted_score(results)
        return GradeResult(
            score=score.score, raw_score=score.raw, max_score=score.max, criteria=results
        )

    @abstractmethod
    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]: ...


class PerCriterion(Grader):
    """One judge call per criterion.

    More calls than batching, but each prompt stays tiny, which is what small
    models need to give stable answers.
    """

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        gate = asyncio.Semaphore(self.concurrency)

        async def one(criterion: Criterion) -> CriterionResult:
            async with gate:
                return await self._judge_one(criterion, response, query)

        return list(await asyncio.gather(*(one(c) for c in criteria)))

    async def _judge_one(
        self, criterion: Criterion, response: str, query: str | None
    ) -> CriterionResult:
        messages = prompts.binary(criterion, response, query=query)
        completion = await self.judge.complete(
            messages, temperature=self.temperature, max_tokens=self.max_tokens
        )
        answer, _ = split_reasoning(completion.text)
        parsed = parse_verdict(answer)
        if parsed is None:
            if not answer and completion.finish_reason == "length":
                raise ValueError(f"judge ran out of tokens while thinking on {criterion.id!r}")
            raise ValueError(f"no verdict in judge output for {criterion.id!r}")
        verdict = Verdict.MET if parsed.label == "yes" else Verdict.UNMET
        return CriterionResult.from_verdict(criterion, verdict, parsed.reason)
