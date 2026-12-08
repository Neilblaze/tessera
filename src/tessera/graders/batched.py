"""Several criteria per judge call."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Literal

from tessera import constrain as constraining
from tessera import observe, prompts
from tessera.constrain import Constrain
from tessera.criterion import Criterion
from tessera.errors import ContextLengthError, JudgeError
from tessera.fence import Fence
from tessera.graders.base import VERDICTS, FitPolicy, Grader
from tessera.judges import Judge, Message
from tessera.parsing import ParsedVerdict, parse_batch, split_reasoning
from tessera.results import CriterionResult
from tessera.scoring import ErrorPolicy
from tessera.tokens import estimate_messages, estimate_tokens

# what one answer line costs, label plus verdict plus a short reason
_TOKENS_PER_ANSWER = 40

_log = observe.get_logger("grader")

Fallback = Literal["always", "unreadable"]


class Batched(Grader):
    """Packs up to ``max_criteria`` criteria into each judge call.

    Far fewer calls than per criterion grading. Small models drop lines now and then,
    so any criterion missing from the reply gets asked again on its own. Batches also
    stay inside the judge's context window, so a long response means smaller batches.

    When the batch call itself fails, each of its criteria is asked on its own too,
    which during an outage means several failed calls instead of one. With
    ``fallback="unreadable"`` a batch the judge failed on leaves its criteria
    ungraded at once, and only a reply that couldn't be read, or a prompt the
    server found too long, is asked again one criterion at a time.

    With ``constrain="repair"``, a reply that left criteria unread is first asked
    once more as a batch, for those criteria only, with a JSON schema for their
    verdicts, see :mod:`tessera.constrain`. What that still leaves unread is asked one
    criterion at a time as before.
    """

    def __init__(
        self,
        judge: Judge | str,
        *,
        max_criteria: int = 6,
        concurrency: int = 4,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        context_window: int | None = None,
        fit: FitPolicy = "truncate",
        retries: int = 2,
        on_error: ErrorPolicy = "exclude",
        fallback: Fallback = "always",
        refit: bool = False,
        fence: Fence | None = None,
        constrain: Constrain | None = None,
    ) -> None:
        if max_criteria < 1:
            raise ValueError("max_criteria must be at least 1")
        if fallback not in ("always", "unreadable"):
            raise ValueError(f"fallback should be always or unreadable, got {fallback!r}")
        super().__init__(
            judge,
            concurrency=concurrency,
            temperature=temperature,
            context_window=context_window,
            fit=fit,
            retries=retries,
            on_error=on_error,
            refit=refit,
            fence=fence,
            constrain=constrain,
        )
        self.max_criteria = max_criteria
        self.fallback: Fallback = fallback
        self._batch_tokens = max_tokens

    def _asks_in_layers(self, criteria: Sequence[Criterion]) -> bool:
        # a batch holds several criteria anyway, so a rubric with requires is asked in
        # its usual batches and the rule applied after
        return False

    def prompt_for_overhead(self, criteria: Sequence[Criterion]) -> list[Message]:
        # a batch needs room for at least the longest criteria it might hold
        longest = sorted(criteria, key=lambda c: len(c.requirement), reverse=True)
        return prompts.batch(longest[: self.max_criteria], "", query=None, fence=self.fence)

    def _answer_tokens(self, count: int) -> int:
        if self._batch_tokens:
            return self._batch_tokens
        thinking = self.profile is not None and self.profile.thinking != "off"
        # a model that thinks first needs its usual thinking room on top of the answers
        return 64 + _TOKENS_PER_ANSWER * count + (self.max_tokens if thinking else 0)

    def pack(
        self, criteria: Sequence[Criterion], response: str, query: str | None = None
    ) -> list[list[Criterion]]:
        """Greedy packing by count and by tokens."""
        base = estimate_messages(prompts.batch([], response, query=query, fence=self.fence))
        chunks: list[list[Criterion]] = []
        current: list[Criterion] = []
        used = base
        for criterion in criteria:
            cost = estimate_tokens(criterion.requirement) + 6
            size = len(current) + 1
            budget = self.budget(self._answer_tokens(size)).prompt_tokens
            if current and (size > self.max_criteria or used + cost > budget):
                chunks.append(current)
                current, used = [], base
            current.append(criterion)
            used += cost
        if current:
            chunks.append(current)
        return chunks

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        # scaled criteria need their own level descriptions, so they are asked one by one
        binary = [c for c in criteria if c.scale is None]
        chunks = self.pack(binary, response, query)
        gate = asyncio.Semaphore(self.concurrency)

        async def run(chunk: list[Criterion]) -> list[CriterionResult]:
            async with gate:
                return await self._judge_chunk(chunk, response, query)

        async def single(criterion: Criterion) -> list[CriterionResult]:
            async with gate:
                return [await self.judge_one(criterion, response, query)]

        jobs = [run(c) for c in chunks] + [single(c) for c in criteria if c.scale is not None]
        by_id: dict[str, CriterionResult] = {}
        for part in await asyncio.gather(*jobs):
            by_id.update((r.id, r) for r in part)
        return [by_id[c.id] for c in criteria]

    async def _judge_chunk(
        self, chunk: list[Criterion], response: str, query: str | None
    ) -> list[CriterionResult]:
        messages = prompts.batch(chunk, response, query=query, fence=self.fence)
        parsed: dict[int, ParsedVerdict] = {}
        repaired: set[int] = set()
        try:
            completion = await self.call_judge(
                messages, temperature=self.temperature, max_tokens=self._answer_tokens(len(chunk))
            )
        except JudgeError as exc:
            if self.on_error == "raise":
                raise
            name = self.judge.name
            if self.fallback == "unreadable" and not isinstance(exc, ContextLengthError):
                _log.warning("batch of %d failed on %s, %s", len(chunk), name, exc)
                return [CriterionResult.failure(c, f"judge failed, {exc}") for c in chunk]
            # fall back to one call per criterion, those record their own errors
            _log.warning("batch of %d failed on %s, asking one by one, %s", len(chunk), name, exc)
        else:
            answer, _ = split_reasoning(completion.text)
            parsed = parse_batch(answer, len(chunk))
            if len(parsed) < len(chunk):
                _log.info(
                    "%s answered %d of %d in a batch, asking for the rest one at a time",
                    self.judge.name,
                    len(parsed),
                    len(chunk),
                )
            if self.constrain == "repair" and self.retries:
                repaired = await self._repair_chunk(chunk, messages, completion.text, parsed)
        results: list[CriterionResult] = []
        for index, criterion in enumerate(chunk):
            verdict = parsed.get(index)
            if verdict is None or (verdict.label == "na" and not criterion.allow_na):
                results.append(await self.judge_one(criterion, response, query))
                continue
            label = VERDICTS[verdict.label]
            result = CriterionResult.from_verdict(criterion, label, verdict.reason)
            if index in repaired:
                result = result.model_copy(update={"attempts": 2})
            results.append(result)
        return results

    async def _repair_chunk(
        self,
        chunk: list[Criterion],
        messages: list[Message],
        reply: str,
        parsed: dict[int, ParsedVerdict],
    ) -> set[int]:
        """Ask once more, with a schema, for the verdicts of ``chunk`` the reply left
        unread, and add those it gives to ``parsed``. Returns their indexes.

        A judge that fails or refuses the schema leaves them to be asked one at a time,
        as they would be without ``constrain``.
        """
        missing = [
            i
            for i, c in enumerate(chunk)
            if i not in parsed or (parsed[i].label == "na" and not c.allow_na)
        ]
        if not missing or constraining.refused(self.judge):
            return set()
        constraint = constraining.batch(chunk, missing)
        turn: list[Message] = [
            *messages,
            {"role": "assistant", "content": reply},
            {"role": "user", "content": constraint.repair},
        ]
        observe.note_repair()
        try:
            completion = await self.call_judge(
                turn,
                temperature=self.temperature,
                max_tokens=self._answer_tokens(len(missing)),
                schema=constraint.schema,
            )
        except JudgeError as exc:
            if constraining.refusal(exc):
                constraining.note_refusal(self.judge, exc)
            else:
                _log.info(
                    "repairing a batch failed on %s, asking one at a time, %s", self.judge.name, exc
                )
            return set()
        answer, _ = split_reasoning(completion.text)
        found = parse_batch(answer, len(chunk))
        fixed = {i for i in missing if i in found}
        parsed.update((i, found[i]) for i in fixed)
        return fixed
