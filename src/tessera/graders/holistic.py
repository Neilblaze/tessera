"""One overall score for the whole rubric."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tessera import constrain as constraining
from tessera import prompts, requires
from tessera.criterion import Criterion, Scale
from tessera.errors import GradingError
from tessera.graders.base import Grader, assemble, run_check
from tessera.judges import Judge, Message
from tessera.parsing import parse_score
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric


class Holistic(Grader):
    """Shows the judge the whole rubric and asks for a single score.

    One call per response and no per criterion breakdown. Useful as a cheap first
    pass, less so for small judges on long rubrics, since they can't really keep a
    dozen weighted criteria in mind at once.

    By default the judge reads every criterion, checks included, and nothing runs in
    Python, so a critical check can't gate the score. With ``run_checks`` the checks
    run in Python as with the other graders, only the rest goes to the judge, and
    the score is the weighted mean of the judge's score, carrying the weight of the
    criteria it read, and the checks. A failed critical check gates it. The checks'
    results are the ``criteria`` of the result.
    """

    per_criterion = False

    def __init__(
        self,
        judge: Judge | str,
        *,
        low: int = 1,
        high: int = 10,
        run_checks: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(judge, **kwargs)
        self.scale = Scale(low=low, high=high)
        self.run_checks = run_checks

    def prompt_for_overhead(self, criteria: Sequence[Criterion]) -> list[Message]:
        return prompts.holistic(criteria, "", self.scale, fence=self.fence)

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        raise TypeError("holistic grading has no per criterion results, call grade()")

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        if not self.run_checks or all(c.check is None for c in rubric.criteria):
            return await self._judge_whole(rubric.criteria, response, query)
        checked = [run_check(c, response) for c in rubric.criteria if c.check is not None]
        judged = [c for c in rubric.criteria if c.check is None]
        if requires.used(rubric):
            # the judge's verdicts aren't known one by one, so only the checks can rule
            # criteria out. those the checks ruled out are left out of what it reads
            settled = requires.settle(requires.order(rubric.criteria), {r.id: r for r in checked})
            judged = [c for c in judged if c.id not in settled]
            # the skipped ones are listed with the checks, N/A drops out of the score
            checked = [settled[c.id] for c in rubric.criteria if c.id in settled]
        if not judged:
            return assemble(checked, on_error=self.on_error)
        whole = await self._judge_whole(judged, response, query)
        positive = sum(c.weight for c in judged if c.weight > 0)
        # the judge's score stands in for the criteria it read, as one weighted criterion
        if positive > 0:
            weight, value = positive, whole.score
        else:
            weight, value = -sum(abs(c.weight) for c in judged), 1.0 - whole.score
        part = CriterionResult(
            id="judged-as-a-whole",
            requirement="the criteria the judge read, scored as a whole",
            weight=weight,
            verdict=Verdict.MET if value >= 0.5 else Verdict.UNMET,
            value=value,
            reason=whole.reason,
        )
        if whole.coverage == 0:
            stand_in = Criterion(part.requirement, weight=weight, id=part.id)
            part = CriterionResult.failure(stand_in, whole.reason)
        scored = assemble([part, *checked], on_error=self.on_error, truncated=whole.truncated)
        return scored.model_copy(
            update={"criteria": checked, "level": whole.level, "reason": whole.reason}
        )

    async def _judge_whole(
        self, criteria: Sequence[Criterion], response: str, query: str | None
    ) -> GradeResult:
        response, query, truncated = self.fit_inputs(criteria, response, query)
        messages = prompts.holistic(criteria, response, self.scale, query=query, fence=self.fence)
        low, high = self.scale.low, self.scale.high
        repair = prompts.render(prompts.REPAIR_SCALED, low=str(low), high=str(high))
        shape = self._shape(lambda: constraining.score(low, high))
        parsed, _, _, error = await self.ask(
            messages, lambda text: parse_score(text, low, high), repair, **shape
        )
        max_score = sum(c.weight for c in criteria if c.weight > 0)
        if parsed is None:
            if self.on_error == "raise":
                raise GradingError(f"holistic grade failed, {error}")
            return GradeResult(
                score=0.0,
                raw_score=0.0,
                max_score=max_score,
                coverage=0.0,
                criteria=[],
                truncated=truncated,
                reason=error,
            )
        score = self.scale.normalize(parsed.value)
        if max_score > 0:
            raw = score * max_score
        else:
            # penalty only rubric, a perfect score means no penalty at all
            raw = -(1.0 - score) * sum(abs(c.weight) for c in criteria)
        return GradeResult(
            score=score,
            raw_score=raw,
            max_score=max_score,
            criteria=[],
            truncated=truncated,
            level=parsed.value,
            reason=parsed.reason,
        )
