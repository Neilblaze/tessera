"""Several criteria per judge call."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from tessera import prompts
from tessera.criterion import Criterion
from tessera.graders.base import Grader
from tessera.judges import Judge
from tessera.parsing import parse_batch, split_reasoning
from tessera.results import CriterionResult, Verdict


class Batched(Grader):
    """Packs up to ``max_criteria`` criteria into each judge call.

    Far fewer calls than per criterion grading. Small models drop lines now and then,
    so any criterion missing from the reply gets asked again on its own.
    """

    def __init__(
        self,
        judge: Judge,
        *,
        max_criteria: int = 6,
        concurrency: int = 4,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> None:
        if max_criteria < 1:
            raise ValueError("max_criteria must be at least 1")
        super().__init__(judge, concurrency=concurrency, temperature=temperature)
        self.max_criteria = max_criteria
        self._batch_tokens = max_tokens

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        chunks = [
            list(criteria[i : i + self.max_criteria])
            for i in range(0, len(criteria), self.max_criteria)
        ]
        gate = asyncio.Semaphore(self.concurrency)

        async def run(chunk: list[Criterion]) -> list[CriterionResult]:
            async with gate:
                return await self._judge_chunk(chunk, response, query)

        results: list[CriterionResult] = []
        for part in await asyncio.gather(*(run(c) for c in chunks)):
            results.extend(part)
        return results

    async def _judge_chunk(
        self, chunk: list[Criterion], response: str, query: str | None
    ) -> list[CriterionResult]:
        messages = prompts.batch(chunk, response, query=query)
        # roughly 30 tokens per answer line is plenty for a short reason
        max_tokens = self._batch_tokens or 64 + 40 * len(chunk)
        completion = await self.judge.complete(
            messages, temperature=self.temperature, max_tokens=max_tokens
        )
        answer, _ = split_reasoning(completion.text)
        parsed = parse_batch(answer, len(chunk))
        results: list[CriterionResult] = []
        for index, criterion in enumerate(chunk):
            verdict = parsed.get(index)
            if verdict is None:
                results.append(await self.judge_one(criterion, response, query))
                continue
            label = Verdict.MET if verdict.label == "yes" else Verdict.UNMET
            results.append(CriterionResult.from_verdict(criterion, label, verdict.reason))
        return results
