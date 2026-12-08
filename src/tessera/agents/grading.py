"""Grading a whole agent run against a rubric.

A run with a few dozen tool calls doesn't fit in a 4k or 8k context, so when the
transcript is too long it is split into windows of steps that do fit, with a little
overlap. Each criterion is asked about every window and the answers are combined.

How they combine depends on the criterion. By default one window that shows it is
enough, which suits both "asks before booking" and "makes up a flight number".
Criteria tagged ``throughout`` must hold in every window, like "stays polite".
Criteria tagged ``final`` are only about the answer and never see the transcript.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from tessera import prompts, requires
from tessera.agents.trajectory import Trajectory, render_step
from tessera.criterion import Criterion
from tessera.graders.base import Grader, assemble, run_check
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.tokens import estimate_messages, estimate_tokens

THROUGHOUT = "throughout"
FINAL = "final"


@dataclass(frozen=True)
class Window:
    """Steps ``first`` to ``last``, 1 based and inclusive, already rendered."""

    first: int
    last: int
    text: str


class TrajectoryGrader:
    """Grades agent runs with a rubric.

    Wraps an ordinary grader for the judge, retries and error policy. ``overlap``
    is how many steps each window repeats from the one before, so a mistake that
    spans a boundary is still seen whole.

    ``early_exit`` asks about a criterion one window after another and stops at
    the first window that settles it, a YES for most criteria and a NO for
    ``throughout`` ones. Verdicts, reasons and spans come out the same with fewer
    judge calls, and only ``attempts`` differs. Scaled and ``final`` criteria are
    asked as before. With fewer criteria than the grader's concurrency a run can
    take longer, since one criterion's windows are no longer asked at once.

    The run is fenced when the grader is, see :mod:`tessera.fence`, and then each
    line after the first of a step starts with ``|``.
    """

    def __init__(
        self,
        grader: Grader | Judge | str,
        *,
        max_step_tokens: int = 300,
        overlap: int = 1,
        early_exit: bool = False,
    ) -> None:
        if overlap < 0:
            raise ValueError("overlap can't be negative")
        self.grader = grader if isinstance(grader, Grader) else PerCriterion(grader)
        self.max_step_tokens = max_step_tokens
        self.overlap = overlap
        self.early_exit = early_exit

    def room(self, criteria: Sequence[Criterion], task: str | None) -> int:
        """Tokens left for transcript text once the prompt around it is counted."""
        longest = max(criteria, key=lambda c: len(c.requirement))
        empty = prompts.transcript(
            longest, "", task=task, span=(1, 1, 1), throughout=True, fence=self.grader.fence
        )
        return self.grader.budget().prompt_tokens - estimate_messages(empty)

    def windows(self, trajectory: Trajectory, room: int) -> list[Window]:
        """Pack rendered steps into windows of at most ``room`` tokens."""
        marked = self.grader.fence == "nonce"
        blocks = [
            (i, render_step(i, step, self.max_step_tokens, mark_lines=marked))
            for i, step in enumerate(trajectory.steps, start=1)
            if step.role != "system"
        ]
        if not blocks:
            return [Window(0, 0, "(empty run)")]
        out: list[Window] = []
        start = 0
        while start < len(blocks):
            used, end = 0, start
            while end < len(blocks):
                cost = estimate_tokens(blocks[end][1]) + 1
                if end > start and used + cost > room:
                    break
                used += cost
                end += 1
            chunk = blocks[start:end]
            out.append(Window(chunk[0][0], chunk[-1][0], "\n".join(b for _, b in chunk)))
            if end >= len(blocks):
                break
            # step back for the overlap, but always move forward by at least one step
            start = max(start + 1, end - self.overlap)
        return out

    async def grade(self, rubric: Rubric, trajectory: Trajectory) -> GradeResult:
        task = trajectory.question
        answer = trajectory.answer
        checked = {c.id: run_check(c, answer) for c in rubric.criteria if c.check is not None}
        final = [c for c in rubric.criteria if c.check is None and FINAL in c.tags]
        whole = [c for c in rubric.criteria if c.check is None and FINAL not in c.tags]

        windows: list[Window] = []
        if whole:
            room = self.room(whole, task)
            if room < 64:
                raise ValueError(
                    f"the judge's context window ({self.grader.context_window}) is too small "
                    "to show any part of the run"
                )
            windows = self.windows(trajectory, room)
        total = len(trajectory.steps)
        gate = asyncio.Semaphore(self.grader.concurrency)

        async def on_window(criterion: Criterion, window: Window) -> CriterionResult:
            if criterion.scale is not None:
                async with gate:
                    rated = await self.grader.judge_scaled(criterion, window.text, task)
                return rated.model_copy(update={"span": (window.first, window.last)})
            span = (window.first, window.last, total) if len(windows) > 1 else None
            messages = prompts.transcript(
                criterion,
                window.text,
                task=task,
                span=span,
                throughout=THROUGHOUT in criterion.tags,
                fence=self.grader.fence,
            )
            async with gate:
                result = await self.grader.judge_messages(criterion, messages)
            return result.model_copy(update={"span": (window.first, window.last)})

        async def on_answer(criterion: Criterion) -> CriterionResult:
            async with gate:
                return await self.grader.judge_one(criterion, answer, task)

        async def judge(criterion: Criterion) -> CriterionResult:
            if self.early_exit and criterion.scale is None and len(windows) > 1:
                # combine takes the first decisive window anyway, so stop there
                decisive = Verdict.UNMET if THROUGHOUT in criterion.tags else Verdict.MET
                walked: list[CriterionResult] = []
                for window in windows:
                    walked.append(await on_window(criterion, window))
                    if walked[-1].verdict is decisive:
                        break
                return combine(criterion, walked)
            parts = await asyncio.gather(*(on_window(criterion, w) for w in windows))
            return combine(criterion, list(parts))

        if requires.used(rubric):

            async def ask(criteria: list[Criterion]) -> list[CriterionResult]:
                asked = (on_answer(c) if FINAL in c.tags else judge(c) for c in criteria)
                return list(await asyncio.gather(*asked))

            # a criterion whose prerequisite didn't hold is never asked about any window
            results = await requires.in_layers(rubric, checked, ask)
        else:
            found = await asyncio.gather(*(judge(c) for c in whole), *(on_answer(c) for c in final))
            by_id = {**checked, **{r.id: r for r in found}}
            results = [by_id[c.id] for c in rubric.criteria]
        return assemble(
            results,
            on_error=self.grader.on_error,
            truncated=len(windows) > 1,
            sections=rubric.sections,
        )


def combine(criterion: Criterion, parts: list[CriterionResult]) -> CriterionResult:
    """One verdict for a criterion out of its per window verdicts.

    Scaled criteria take the mean level over the windows that were rated, or the
    lowest one for ``throughout`` criteria.
    """
    if len(parts) == 1:
        return parts[0]
    attempts = sum(p.attempts for p in parts)
    if criterion.scale is not None:
        rated = [p for p in parts if p.level is not None]
        if not rated:
            return parts[0].model_copy(update={"attempts": attempts, "span": None})
        if THROUGHOUT in criterion.tags:
            worst = min(rated, key=lambda p: p.level or 0.0)
            return worst.model_copy(update={"attempts": attempts})
        level = sum(p.level or 0.0 for p in rated) / len(rated)
        reason = "; ".join(p.reason for p in rated if p.reason)
        mean = CriterionResult.from_level(criterion, level, reason)
        return mean.model_copy(update={"attempts": attempts})
    answered = [p for p in parts if p.verdict in (Verdict.MET, Verdict.UNMET)]
    errors = [p for p in parts if p.verdict is Verdict.ERROR]
    if not answered and not errors:
        return parts[0].model_copy(update={"attempts": attempts})
    throughout = THROUGHOUT in criterion.tags
    # the verdict that settles it, a YES for most criteria, a NO for throughout ones
    decisive = Verdict.UNMET if throughout else Verdict.MET
    hit = next((p for p in answered if p.verdict is decisive), None)
    if hit is not None:
        return hit.model_copy(update={"attempts": attempts})
    if errors:
        # an unanswered window might have held the deciding verdict
        first = errors[0]
        return first.model_copy(update={"attempts": attempts, "span": None})
    last = answered[-1]
    return last.model_copy(update={"attempts": attempts, "span": None})
