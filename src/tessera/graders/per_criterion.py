"""One judge call per criterion."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from tessera.criterion import Criterion
from tessera.graders.base import Grader
from tessera.results import CriterionResult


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
                return await self.judge_one(criterion, response, query)

        return list(await asyncio.gather(*(one(c) for c in criteria)))
