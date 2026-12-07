"""Result types returned by graders."""

from __future__ import annotations

import inspect
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from tessera.checks import Outcome
from tessera.criterion import Criterion

# pydantic 2.12 and later can leave a field out by its value, in rust, so a dump stays
# as fast as before stage existed. older ones get a wrap serializer, which runs in python
_EXCLUDE_IF = "exclude_if" in inspect.signature(Field).parameters


def _unset(value: Any) -> bool:
    return value is None


class Verdict(str, Enum):
    MET = "met"
    UNMET = "unmet"
    # the criterion does not apply to this response, it counts for nothing
    NA = "na"
    # the judge never gave a usable answer
    ERROR = "error"


class CriterionResult(BaseModel):
    """What the judge decided for one criterion."""

    id: str
    requirement: str
    weight: float
    verdict: Verdict
    value: float | None = Field(default=None, ge=0.0, le=1.0)
    level: float | None = None
    reason: str = ""
    critical: bool = False
    truncated: bool = False
    # judge calls spent on this criterion, zero for checks
    attempts: int = 1
    # how sure the judge was, from token probabilities when the grader reads them
    confidence: float | None = None
    # for agent runs, the steps the deciding verdict came from, 1 based and inclusive
    span: tuple[int, int] | None = None
    error: str | None = None
    raw: str | None = None
    section: str | None = None
    # for a cascade, the 0 based index of the stage whose answer was kept. Only set when
    # the cascade uses escalate_unscored, abstain or calibrate. an unset stage is left
    # out of every dump, so results read exactly as before it existed
    stage: int | None = Field(default=None, exclude_if=_unset) if _EXCLUDE_IF else None

    if not _EXCLUDE_IF:

        @model_serializer(mode="wrap")
        def _leave_out_unset_stage(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
            # no return type, so json schemas still list the fields
            data = handler(self)
            if self.stage is None and isinstance(data, dict):
                data.pop("stage", None)
            return data

    @classmethod
    def from_verdict(
        cls, criterion: Criterion, verdict: Verdict, reason: str = ""
    ) -> CriterionResult:
        return cls(
            id=criterion.id,
            requirement=criterion.requirement,
            weight=criterion.weight,
            verdict=verdict,
            value=_VALUES.get(verdict),
            reason=reason,
            critical=criterion.critical,
            section=criterion.section,
        )

    @classmethod
    def from_level(cls, criterion: Criterion, level: float, reason: str = "") -> CriterionResult:
        """Result for a scaled criterion, ``value`` is the level mapped onto 0..1."""
        if criterion.scale is None:
            raise ValueError(f"criterion {criterion.id!r} has no scale")
        value = criterion.scale.normalize(level)
        return cls(
            id=criterion.id,
            requirement=criterion.requirement,
            weight=criterion.weight,
            # a level above the midpoint reads as met, handy for tables and pass rates
            verdict=Verdict.MET if value >= 0.5 else Verdict.UNMET,
            value=value,
            level=level,
            reason=reason,
            critical=criterion.critical,
            section=criterion.section,
        )

    @classmethod
    def from_check(cls, criterion: Criterion, outcome: Outcome) -> CriterionResult:
        value = min(1.0, max(0.0, outcome.value))
        return cls(
            id=criterion.id,
            requirement=criterion.requirement,
            weight=criterion.weight,
            verdict=Verdict.MET if value >= 0.5 else Verdict.UNMET,
            value=value,
            reason=outcome.reason,
            critical=criterion.critical,
            section=criterion.section,
            attempts=0,
        )

    @classmethod
    def failure(
        cls, criterion: Criterion, error: str, *, raw: str | None = None, attempts: int = 1
    ) -> CriterionResult:
        return cls(
            id=criterion.id,
            requirement=criterion.requirement,
            weight=criterion.weight,
            verdict=Verdict.ERROR,
            error=error,
            raw=raw,
            attempts=attempts,
            critical=criterion.critical,
            section=criterion.section,
        )

    @property
    def ok(self) -> bool:
        """True when this criterion helped the response, or a penalty was avoided.

        N/A counts as ok since nothing went wrong.
        """
        if self.verdict is Verdict.NA:
            return True
        met = self.verdict is Verdict.MET
        return not met if self.weight < 0 else met


_VALUES = {Verdict.MET: 1.0, Verdict.UNMET: 0.0}


class GradeResult(BaseModel):
    """Score for one response plus the per criterion breakdown."""

    score: float
    raw_score: float
    max_score: float
    coverage: float = 1.0
    gated: bool = False
    criteria: list[CriterionResult]
    truncated: bool = False
    # only set by graders that score the response as a whole
    level: float | None = None
    reason: str = ""
    # score per section, for rubrics split into weighted sections
    sections: dict[str, float] | None = None

    @property
    def failed(self) -> list[CriterionResult]:
        """Requirements that were missed and penalties that were triggered."""
        return [r for r in self.criteria if r.verdict is not Verdict.ERROR and not r.ok]

    @property
    def errors(self) -> list[CriterionResult]:
        return [r for r in self.criteria if r.verdict is Verdict.ERROR]

    @property
    def critical_unknown(self) -> bool:
        """True when a critical criterion could not be graded.

        With ``on_error="exclude"``, the default, such a criterion can't gate the score,
        so a high score may hide a critical failure. ``on_error="fail-critical"``
        counts it as failed instead.
        """
        return any(r.critical and r.verdict is Verdict.ERROR for r in self.criteria)

    @property
    def not_applicable(self) -> list[CriterionResult]:
        return [r for r in self.criteria if r.verdict is Verdict.NA]
