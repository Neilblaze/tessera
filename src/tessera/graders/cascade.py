"""Start small, escalate when unsure.

Most criteria are easy, and a 1.7b judge gets them right. A cascade asks the
cheapest grader first and only sends a criterion on to the next one when the answer
came back unsure or broken (after Jung et al. 2024, "Trust or Escalate").

Unsure needs a confidence, so the stages that can stop early should report one. The
logprob grader does, and so does a jury, where it is the share of jurors that agreed.
A stage without a confidence only escalates the criteria it failed on, unless
``escalate_unscored`` is set. ``abstain`` lets the last stage leave a criterion
ungraded when it is unsure too, and :meth:`Cascade.calibrate` picks the thresholds
from hand labels, with the paper's bound on how often the answers that stand are wrong.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from tessera import observe, requires
from tessera.constrain import Constrain, Constraint
from tessera.criterion import Criterion
from tessera.fence import Fence
from tessera.graders.base import Grader, Shape, assemble, run_check, shared_constrain
from tessera.graders.panels import PanelMode, member, panel_mode
from tessera.judges import Completion, Judge, Message
from tessera.metrics.calibration import GRID, SelectiveThreshold, selective_threshold
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import ErrorPolicy

T = TypeVar("T")

# the error of a criterion the last stage was not sure enough of starts with this
ABSTAINED = "abstained, "

_SAID = {Verdict.MET: "met", Verdict.UNMET: "unmet", Verdict.NA: "n/a"}

_log = observe.get_logger("grader")


def _confidence_or_inf(value: float) -> bool:
    """True for a confidence from 0 to 1, or math.inf for one no answer reaches."""
    return 0.0 <= value <= 1.0 or value == math.inf


@dataclass(frozen=True)
class CascadeCalibration:
    """What :meth:`Cascade.calibrate` chose, and the numbers behind it.

    ``thresholds`` and ``abstain`` rebuild the cascade later without the labels,
    ``Cascade(stages, threshold=cal.thresholds, abstain=cal.abstain,
    escalate_unscored=True)``. A threshold of ``math.inf`` means the stage found none,
    so every answer moves on from it. ``stages`` holds what the test found for each
    stage it covered, and ``skipped`` counts the labelled criteria left out, scaled
    ones and the ones no stage spent a judge call on, like checks.
    """

    thresholds: tuple[float, ...]
    abstain: float | None
    alpha: float
    delta: float
    stages: tuple[SelectiveThreshold, ...]
    skipped: int


class Cascade(Grader):
    """Graders from cheapest to most trusted.

    ``threshold`` is the confidence a stage needs for its answer to stand, one number
    for every stage or one per stage except the last. ``math.inf`` makes every answer
    of a stage move on. The last stage always has the final say, unless it fails, then
    the best earlier answer is kept.
    ``decided`` counts how many criteria each stage settled, over every grade the
    cascade has made. ``panels`` decides how the cascade answers prompts made
    elsewhere, like the windows of an agent run, see :mod:`tessera.graders.panels`.

    An answer that comes with no confidence stands where it is given, unless
    ``escalate_unscored`` is set, then it moves on like an unsure one. The ``tessera``
    logger says so the first time such an answer stands before the last stage.

    ``abstain`` is the confidence the last stage needs as well. Below it, or when the
    last stage fails or gives no confidence, the criterion is left ungraded, with an
    error that starts with ``"abstained, "``, and no earlier answer is kept in its
    place. ``on_error`` and ``--min-coverage`` treat it like any other ungraded
    criterion, and ``decided`` doesn't count it.

    With ``escalate_unscored`` or ``abstain`` set, each result records in ``stage``
    the index of the stage whose answer was kept, counted from 0 like ``decided`` and
    the thresholds. Both apply to plain grades and to the windows of an agent run,
    unless ``panels="legacy"``.

    ``fence`` goes on the stages built here from judges and specs, and stages passed
    in as graders have to use the same one, see :mod:`tessera.fence`. ``constrain``
    goes on the stages built here, and stages passed in as graders keep their own, see
    :mod:`tessera.constrain`.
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
        escalate_unscored: bool = False,
        abstain: float | None = None,
        fence: Fence | None = None,
        constrain: Constrain | None = None,
    ) -> None:
        if isinstance(stages, str) or len(stages) < 2:
            raise ValueError("a cascade needs at least two stages")
        self.stages = [
            member(s, concurrency=concurrency, fence=fence, constrain=constrain) for s in stages
        ]
        self.panels: PanelMode = panel_mode(panels)
        if isinstance(threshold, (int, float)):
            thresholds = [float(threshold)] * (len(self.stages) - 1)
        else:
            thresholds = [float(t) for t in threshold]
        if len(thresholds) != len(self.stages) - 1:
            raise ValueError("give one threshold per stage except the last")
        if not all(_confidence_or_inf(t) for t in thresholds):
            raise ValueError(
                "thresholds are confidences, between 0 and 1, or math.inf for a stage whose "
                "answers never stand on their own"
            )
        if isinstance(abstain, bool):
            # True would read as a cutoff of 1 and abstain on nearly everything
            raise TypeError(
                "abstain is the confidence the last stage needs, like 0.8. To have one "
                "picked from hand labels, use calibrate(..., abstain=True)"
            )
        if abstain is not None and not _confidence_or_inf(float(abstain)):
            raise ValueError("abstain is a confidence, between 0 and 1, or math.inf")
        self.thresholds = thresholds
        self.escalate_unscored = escalate_unscored
        self.abstain = None if abstain is None else float(abstain)
        self.decided: Counter[int] = Counter()
        self._said_unscored = False
        first = self.stages[0]
        super().__init__(
            first.judge,
            concurrency=concurrency,
            max_tokens=max(s.max_tokens for s in self.stages),
            context_window=min(s.context_window for s in self.stages),
            retries=first.retries,
            on_error=on_error,
            fence=fence,
            constrain=shared_constrain(self.stages, constrain),
        )

    def sure(self, result: CriterionResult, stage: int) -> bool:
        """Whether ``result`` can stand at ``stage`` without asking the next one.

        A failed answer never can. One with no confidence can, unless
        ``escalate_unscored`` is set. The last stage's answers always can, ``abstain``
        is applied when the criterion settles.
        """
        if result.verdict is Verdict.ERROR:
            return False
        if stage >= len(self.thresholds):
            return True
        if result.confidence is None:
            return not self.escalate_unscored
        return result.confidence >= self.thresholds[stage]

    @property
    def _records_stage(self) -> bool:
        # only the new options record it, so other cascade results read as before
        return self.escalate_unscored or self.abstain is not None

    def _settle(self, history: list[CriterionResult], stage: int) -> CriterionResult:
        """The answer to keep once a criterion leaves the cascade at ``stage``."""
        result = history[-1]
        attempts = sum(r.attempts for r in history)
        last = len(self.stages) - 1
        if self.abstain is not None and stage == last:
            unsure = result.confidence is None or result.confidence < self.abstain
            if result.verdict is Verdict.ERROR or unsure:
                return self._abstained(result, stage, attempts)
        elif result.verdict is Verdict.ERROR:
            answered = [r for r in history if r.verdict is not Verdict.ERROR]
            if answered:
                result = max(answered, key=lambda r: r.confidence or 0.0)
                stage = history.index(result)
        elif stage < last and result.confidence is None and not self._said_unscored:
            self._said_unscored = True
            _log.warning(
                "stage %d of the cascade gave no confidence for %r, so its answer stood "
                "without asking the next stage. Stages that report no confidence only pass "
                "on what they fail, escalate_unscored=True passes these on too",
                stage + 1,
                result.id,
            )
        self.decided[stage] += 1
        update: dict[str, object] = {"attempts": attempts}
        if stage:
            update["reason"] = f"stage {stage + 1}. {result.reason}".strip()
        if self._records_stage:
            update["stage"] = stage
        return result.model_copy(update=update)

    def _abstained(self, result: CriterionResult, stage: int, attempts: int) -> CriterionResult:
        """``result`` from the last stage, left ungraded since it wasn't sure enough."""
        if result.verdict is Verdict.ERROR:
            why = f"stage {stage + 1} failed, {result.error or 'no answer'}"
        else:
            said = f"level {result.level:g}" if result.level is not None else _SAID[result.verdict]
            if result.confidence is None:
                why = f"stage {stage + 1} said {said} with no confidence"
            else:
                why = (
                    f"stage {stage + 1} said {said} with confidence {result.confidence:.4g}, "
                    f"below {self.abstain:g}"
                )
        # the last stage's confidence, raw reply and truncation stay, for a look later
        update: dict[str, object] = {
            "verdict": Verdict.ERROR,
            "value": None,
            "level": None,
            "reason": "",
            "error": ABSTAINED + why,
            "attempts": attempts,
            "stage": stage,
        }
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
        if requires.used(rubric):
            # the rule goes by the answers that stood, so the cascade asks in layers itself
            return await self._grade_with_requires(rubric, response, query)
        checked = {c.id: run_check(c, response) for c in rubric.criteria if c.check is not None}
        judged = [c for c in rubric.criteria if c.check is None]
        found, truncated = await self.escalate(judged, response, query, fit=True)
        by_id = {**checked, **{r.id: r for r in found}}
        results = [by_id[c.id] for c in rubric.criteria]
        return assemble(
            results, on_error=self.on_error, truncated=truncated, sections=rubric.sections
        )

    async def _grade_judged(
        self, criteria: Sequence[Criterion], response: str, query: str | None
    ) -> tuple[list[CriterionResult], bool]:
        # each stage fits the response to its own window, as in grade
        return await self.escalate(criteria, response, query, fit=True)

    def _asks_in_layers(self, criteria: Sequence[Criterion]) -> bool:
        return any(s._asks_in_layers(criteria) for s in self.stages)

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
        """An unsure answer escalates, as in :meth:`grade`.

        With ``panels="legacy"`` the answer goes through :meth:`ask` instead, as in
        0.4, and only a failed answer escalates.
        """
        if self.panels == "legacy":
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
        *,
        constraint: Constraint | None = None,
    ) -> tuple[T | None, Completion | None, int, str]:
        """Free form prompts carry no confidence, so only a failed answer escalates."""
        calls = 0
        last: tuple[T | None, Completion | None, int, str] = (None, None, 0, "")
        shape: Shape = {} if constraint is None else {"constraint": constraint}
        for stage in self.stages:
            last = await stage.ask(messages, parse, repair, max_tokens, **shape)
            calls += last[2]
            if last[0] is not None:
                break
        return last[0], last[1], calls, last[3]

    def calibrate(
        self,
        results: Sequence[Mapping[str, GradeResult]],
        labels: Mapping[str, Mapping[str, bool | None]],
        *,
        alpha: float,
        delta: float = 0.1,
        abstain: bool = False,
        grid: Sequence[float] = GRID,
    ) -> CascadeCalibration:
        """Pick each stage's threshold from hand labels, by the fixed sequence test of
        Jung et al. 2024, "Trust or Escalate".

        ``results[i]`` maps a sample id to stage ``i``'s grade of that sample on its
        own, from ``evaluate(samples, cascade.stages[i], rubric=rubric)`` say.
        ``labels`` maps a sample id to ``{criterion id: met}`` as people saw it, with
        None for N/A. Without ``abstain`` the last stage's grades can be left out.
        Only yes or no criteria count. Scaled ones, and ones no stage spent a judge
        call on, like checks, are skipped and counted. A criterion that one stage
        failed on without a call, like a jury whose jurors all timed out, still counts
        when another stage spent one on it, and moves on from the stage that failed.

        The stages are tested in order. Each one sees the labelled criteria that the
        stages before it would have passed on, and its threshold is what
        :func:`~tessera.metrics.selective_threshold` finds for them, the last point of
        ``grid`` before the first that fails, with ``delta`` split evenly over the
        stages tested. An answer counts as right when it
        is met and people said met, unmet and they said not met, or N/A and they said
        N/A. A failed answer, or one with no confidence, moves on. A stage where no
        point passes gets ``math.inf``, so all its answers move on, and a warning on
        the ``tessera`` logger. Every stage but the last is tested, and with
        ``abstain=True`` the last one too, whose threshold becomes ``abstain``.

        The cascade changes in place. ``thresholds`` and ``abstain`` are set, and so
        is ``escalate_unscored=True``, since the bound counts an answer with no
        confidence as one that moves on. Results then record their ``stage``. Don't
        call it while the cascade is grading.

        The guarantee: suppose the labelled criteria are independent draws from the
        same distribution as the criteria the cascade will grade, and ``grid``,
        ``alpha`` and ``delta`` were chosen before looking at the labels. Then with
        probability at least ``1 - delta`` the answers each tested stage lets stand
        disagree with people at most ``alpha`` of the time, and so do all of them
        together. With ``abstain=True`` that covers every criterion the cascade
        grades, the ones it leaves ungraded aside. Without it, the last stage's answers
        have no bound, only those settled before it do. Nor does an earlier answer
        kept because the last stage failed. It was below its own stage's threshold,
        yet ``stage`` names that stage and ``decided`` counts it there. With
        ``abstain=True`` such a criterion is left ungraded instead.

        Two limits, the same as in the paper. The split of ``delta`` is a union bound
        over the stages. It is exact for the first stage, while a later one is tested
        on the criteria that reached it, which depends on thresholds picked from the
        same labels, and those are treated as a fresh sample. The criteria of one
        response are not independent either, so leave some slack in ``alpha``, or
        label one criterion per response when it matters.
        """
        # checked here, since the test sees delta split over the stages
        if not 0 < alpha < 1:
            raise ValueError("alpha is an error rate, between 0 and 1")
        if not 0 < delta < 1:
            raise ValueError("delta is a probability, between 0 and 1")
        count = len(self.stages) if abstain else len(self.stages) - 1
        if len(results) not in (count, len(self.stages)):
            raise ValueError(
                f"give the grades of {len(self.stages)} stages, one mapping of sample id to "
                "grade per stage, made by that stage alone"
            )
        # per stage, sample id to {criterion id: result}
        index: list[dict[str, dict[str, CriterionResult]]] = [
            {sample: {r.id: r for r in grade.criteria} for sample, grade in found.items()}
            for found in results
        ]

        def lookup(stage: int, sample: str, criterion: str) -> CriterionResult:
            found = index[stage].get(sample, {}).get(criterion)
            if found is None:
                raise ValueError(
                    f"stage {stage + 1} has no result for criterion {criterion!r} of sample "
                    f"{sample!r}, grade every labelled sample with every stage"
                )
            return found

        items: list[tuple[str, str, bool | None]] = []
        skipped = 0
        for sample, marks in labels.items():
            for criterion, met in marks.items():
                lookup(0, sample, criterion)
                # a scaled criterion that failed has no level, another stage may show one
                answers = [found.get(sample, {}).get(criterion) for found in index]
                scaled = any(r is not None and r.level is not None for r in answers)
                # checks take no calls at any stage. a jury whose jurors all timed out
                # took none either, but a later stage may still answer it
                unasked = all(r is None or r.attempts == 0 for r in answers)
                if scaled or unasked:
                    skipped += 1
                    continue
                items.append((sample, criterion, None if met is None else bool(met)))
        if not items:
            raise ValueError("no labelled yes or no criteria to calibrate on")

        chosen: list[float] = []
        tests: list[SelectiveThreshold] = []
        pending = items
        for stage in range(count):
            confidences: list[float | None] = []
            correct: list[bool] = []
            for sample, criterion, met in pending:
                found = lookup(stage, sample, criterion)
                answered = found.verdict is not Verdict.ERROR
                confidences.append(found.confidence if answered else None)
                correct.append(_agrees(found, met))
            test = selective_threshold(
                confidences, correct, alpha=alpha, delta=delta / count, grid=grid
            )
            cutoff = math.inf if test.threshold is None else test.threshold
            if test.threshold is None:
                _log.warning(
                    "stage %d of the cascade found no threshold for alpha=%g on the %d "
                    "labelled criteria that reached it, so every answer it gives moves on. "
                    "More labels or a larger alpha may find one",
                    stage + 1,
                    alpha,
                    len(pending),
                )
            chosen.append(cutoff)
            tests.append(test)
            pending = [
                item
                for item, c in zip(pending, confidences, strict=True)
                if c is None or c < cutoff
            ]
        self.thresholds = chosen[: len(self.stages) - 1]
        self.abstain = chosen[-1] if abstain else None
        self.escalate_unscored = True
        return CascadeCalibration(
            thresholds=tuple(self.thresholds),
            abstain=self.abstain,
            alpha=alpha,
            delta=delta,
            stages=tuple(tests),
            skipped=skipped,
        )


def _agrees(result: CriterionResult, met: bool | None) -> bool:
    """Whether people agreed with ``result``, who said met, not met or N/A as None."""
    if met is None:
        return result.verdict is Verdict.NA
    if result.verdict is Verdict.MET:
        return met
    return result.verdict is Verdict.UNMET and not met
