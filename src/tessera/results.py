"""Result types returned by graders."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from tessera.criterion import Criterion


class Verdict(str, Enum):
    MET = "met"
    UNMET = "unmet"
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
    truncated: bool = False
    attempts: int = 1
    error: str | None = None
    raw: str | None = None

    @classmethod
    def from_verdict(
        cls, criterion: Criterion, verdict: Verdict, reason: str = ""
    ) -> CriterionResult:
        return cls(
            id=criterion.id,
            requirement=criterion.requirement,
            weight=criterion.weight,
            verdict=verdict,
            value=1.0 if verdict is Verdict.MET else 0.0,
            reason=reason,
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
        )

    @property
    def ok(self) -> bool:
        """True when this criterion helped the response, or a penalty was avoided."""
        met = self.verdict is Verdict.MET
        return not met if self.weight < 0 else met


class GradeResult(BaseModel):
    """Score for one response plus the per criterion breakdown."""

    score: float
    raw_score: float
    max_score: float
    coverage: float = 1.0
    criteria: list[CriterionResult]

    @property
    def failed(self) -> list[CriterionResult]:
        """Requirements that were missed and penalties that were triggered."""
        return [r for r in self.criteria if r.verdict is not Verdict.ERROR and not r.ok]

    @property
    def errors(self) -> list[CriterionResult]:
        return [r for r in self.criteria if r.verdict is Verdict.ERROR]

    @property
    def truncated(self) -> bool:
        """True if the judge only saw a shortened copy of the input."""
        return any(r.truncated for r in self.criteria)
