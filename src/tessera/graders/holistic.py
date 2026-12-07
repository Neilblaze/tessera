"""One overall score for the whole rubric."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tessera import prompts
from tessera.criterion import Criterion, Scale
from tessera.errors import GradingError
from tessera.graders.base import Grader
from tessera.judges import Judge, Message
from tessera.parsing import parse_score
from tessera.results import CriterionResult, GradeResult
from tessera.rubric import Rubric


class Holistic(Grader):
    """Shows the judge the whole rubric and asks for a single score.

    One call per response and no per criterion breakdown. Useful as a cheap first
    pass, less so for small judges on long rubrics, since they can't really keep a
    dozen weighted criteria in mind at once.
    """

    per_criterion = False

    def __init__(self, judge: Judge | str, *, low: int = 1, high: int = 10, **kwargs: Any) -> None:
        super().__init__(judge, **kwargs)
        self.scale = Scale(low=low, high=high)

    def prompt_for_overhead(self, criteria: Sequence[Criterion]) -> list[Message]:
        return prompts.holistic(criteria, "", self.scale)

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        raise TypeError("holistic grading has no per criterion results, call grade()")

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        response, query, truncated = self.fit_inputs(rubric.criteria, response, query)
        messages = prompts.holistic(rubric.criteria, response, self.scale, query=query)
        low, high = self.scale.low, self.scale.high
        repair = prompts.render(prompts.REPAIR_SCALED, low=str(low), high=str(high))
        parsed, _, _, error = await self.ask(
            messages, lambda text: parse_score(text, low, high), repair
        )
        max_score = rubric.max_score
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
            raw = -(1.0 - score) * sum(abs(c.weight) for c in rubric)
        return GradeResult(
            score=score,
            raw_score=raw,
            max_score=max_score,
            criteria=[],
            truncated=truncated,
            level=parsed.value,
            reason=parsed.reason,
        )
