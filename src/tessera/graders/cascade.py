"""Start small, escalate when unsure.

Most criteria are easy, and a 1.7b judge gets them right. A cascade asks the
cheapest grader first and only sends a criterion on to the next one when the answer
came back unsure or broken (after Jung et al. 2024, "Trust or Escalate").

Unsure needs a confidence, so the stages that can stop early should report one. The
logprob grader does, and so does a jury, where it is the share of jurors that agreed.
A stage without a confidence only escalates the criteria it failed on.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import TypeVar

from tessera.criterion import Criterion
from tessera.graders.base import Grader, assemble, run_check
from tessera.graders.decision import grader_for
from tessera.graders.panels import PanelMode, explicit, panel_mode, warn_legacy
from tessera.judges import Completion, Judge, Message
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import ErrorPolicy

T = TypeVar("T")


class Cascade(Grader):
    """Graders from cheapest to most trusted.

    ``threshold`` is the confidence a stage needs for its answer to stand, one number
    for every stage or one per stage except the last. The last stage always has the
    final say, unless it fails, then the best earlier answer is kept.
    ``decided`` counts how many criteria each stage settled. ``panels`` decides how
    the cascade answers prompts made elsewhere, like the windows of an agent run, see
    :mod:`tessera.graders.panels`.
    """

    takes_decision_models = True

    def __init__(
        self,
        stages: Sequence[Grader | Judge | str],
        *,
        threshold: float | Sequence[float] = 0.75,
        concurrency: int = 4,
        on_error: ErrorPolicy = "exclude",
        panels: PanelMode | None = None,
    ) -> None:
        if isinstance(stages, str) or len(stages) < 2:
            raise ValueError("a cascade needs at least two stages")
        self.stages = [grader_for(s, concurrency=concurrency) for s in stages]
        self.panels: PanelMode = panel_mode(panels)
        self._chose_panels = explicit(panels)
        if isinstance(threshold, (int, float)):
            thresholds = [float(threshold)] * (len(self.stages) - 1)
        else:
            thresholds = [float(t) for t in threshold]
        if len(thresholds) != len(self.stages) - 1:
            raise ValueError("give one threshold per stage except the last")
        if any(not 0 <= t <= 1 for t in thresholds):
            raise ValueError("thresholds are confidences, between 0 and 1")
        self.thresholds = thresholds
        self.decided: Counter[int] = Counter()
        first = self.stages[0]
        super().__init__(
            first.judge,
            concurrency=concurrency,
            max_tokens=max(s.max_tokens for s in self.stages),
            context_window=min(s.context_window for s in self.stages),
            retries=first.retries,
            on_error=on_error,
        )

    def sure(self, result: CriterionResult, stage: int) -> bool:
        if result.verdict is Verdict.ERROR:
            return False
        if stage >= len(self.thresholds) or result.confidence is None:
            return True
        return result.confidence >= self.thresholds[stage]

    def _settle(self, history: list[CriterionResult], stage: int) -> CriterionResult:
        """The answer to keep once a criterion leaves the cascade at ``stage``."""
        result = history[-1]
        if result.verdict is Verdict.ERROR:
            answered = [r for r in history if r.verdict is not Verdict.ERROR]
            if answered:
                result = max(answered, key=lambda r: r.confidence or 0.0)
                stage = history.index(result)
        self.decided[stage] += 1
        attempts = sum(r.attempts for r in history)
        update: dict[str, object] = {"attempts": attempts}
        if stage:
            update["reason"] = f"stage {stage + 1}. {result.reason}".strip()
        return result.model_copy(update=update)

    async def escalate(
        self,
        criteria: Sequence[Criterion],
        response: str,
        query: str | None,
        *,
        fit: bool,
    ) -> tuple[list[CriterionResult], bool]:
        """Walk the criteria up the stages.

        With ``fit`` each stage trims the response to its own window first.
        """
        holistic = [s for s in self.stages if not s.per_criterion]
        if holistic and criteria:
            raise TypeError(
                f"{type(holistic[0]).__name__} gives one score for the whole rubric, so a "
                "cascade can't grade a rubric with it as a stage"
            )
        history: dict[str, list[CriterionResult]] = {c.id: [] for c in criteria}
        done: dict[str, CriterionResult] = {}
        pending = list(criteria)
        truncated = False
        last = len(self.stages) - 1
        for index, stage in enumerate(self.stages):
            if not pending:
                break
            if fit:
                # each stage cuts to its own window, and refits when it was made to
                found, _ = await stage._fit_and_judge(pending, response, query)
            else:
                found = await stage.judge_criteria(pending, response, query=query)
            # decision models can report a cut made on the server
            truncated = truncated or any(r.truncated for r in found)
            unsure = []
            for criterion, result in zip(pending, found, strict=True):
                history[criterion.id].append(result)
                if index == last or self.sure(result, index):
                    done[criterion.id] = self._settle(history[criterion.id], index)
                else:
                    unsure.append(criterion)
            pending = unsure
        return [done[c.id] for c in criteria], truncated

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        checked = {c.id: run_check(c, response) for c in rubric.criteria if c.check is not None}
        judged = [c for c in rubric.criteria if c.check is None]
        found, truncated = await self.escalate(judged, response, query, fit=True)
        by_id = {**checked, **{r.id: r for r in found}}
        results = [by_id[c.id] for c in rubric.criteria]
        return assemble(
            results, on_error=self.on_error, truncated=truncated, sections=rubric.sections
        )

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        found, _ = await self.escalate(criteria, response, query, fit=False)
        return found

    async def judge_one(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        return (await self.judge_criteria([criterion], response, query=query))[0]

    async def judge_scaled(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        return (await self.judge_criteria([criterion], response, query=query))[0]

    async def judge_messages(
        self, criterion: Criterion, messages: list[Message]
    ) -> CriterionResult:
        """With ``panels="full"`` an unsure answer escalates, as in :meth:`grade`.

        In legacy mode the answer goes through :meth:`ask`, as it did up to 0.4.0,
        and only a failed answer escalates.
        """
        if self.panels == "legacy":
            if not self._chose_panels:
                warn_legacy("Cascade", "escalates agent run answers only when they fail")
            return await super().judge_messages(criterion, messages)
        history: list[CriterionResult] = []
        last = len(self.stages) - 1
        for index, stage in enumerate(self.stages):
            result = await stage.judge_messages(criterion, messages)
            history.append(result)
            if index == last or self.sure(result, index):
                return self._settle(history, index)
        raise AssertionError("the last stage always settles")

    async def ask(
        self,
        messages: list[Message],
        parse: Callable[[str], T | None],
        repair: str,
        max_tokens: int | None = None,
    ) -> tuple[T | None, Completion | None, int, str]:
        """Free form prompts carry no confidence, so only a failed answer escalates."""
        calls = 0
        last: tuple[T | None, Completion | None, int, str] = (None, None, 0, "")
        for stage in self.stages:
            last = await stage.ask(messages, parse, repair, max_tokens)
            calls += last[2]
            if last[0] is not None:
                break
        return last[0], last[1], calls, last[3]
