"""Rubrics are ordered, weighted lists of criteria."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, overload

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tessera.criterion import Criterion

if TYPE_CHECKING:
    from tessera.graders import Grader
    from tessera.judges import Judge
    from tessera.results import GradeResult

CriterionLike = Criterion | str | Mapping[str, Any]


def _coerce(item: CriterionLike) -> Criterion:
    if isinstance(item, Criterion):
        return item
    if isinstance(item, str):
        return Criterion(item)
    if isinstance(item, Mapping):
        return Criterion(**dict(item))
    raise TypeError(f"cannot build a criterion from {type(item).__name__}")


class Rubric(BaseModel):
    """An ordered set of weighted criteria."""

    model_config = ConfigDict(frozen=True)

    criteria: tuple[Criterion, ...] = Field(min_length=1)
    name: str | None = None
    description: str | None = None

    def __init__(self, criteria: Iterable[CriterionLike] | None = None, /, **data: Any) -> None:
        if criteria is not None:
            data["criteria"] = tuple(_coerce(c) for c in criteria)
        super().__init__(**data)

    @model_validator(mode="after")
    def _check(self) -> Rubric:
        if not any(c.weight for c in self.criteria):
            raise ValueError("rubric needs at least one criterion with a nonzero weight")
        # ids get used as keys later, so make sure they never collide
        taken: set[str] = set()
        fixed: list[Criterion] = []
        for criterion in self.criteria:
            cid, n = criterion.id, 1
            while cid in taken:
                n += 1
                cid = f"{criterion.id}-{n}"
            taken.add(cid)
            fixed.append(
                criterion if cid == criterion.id else criterion.model_copy(update={"id": cid})
            )
        object.__setattr__(self, "criteria", tuple(fixed))
        return self

    def __len__(self) -> int:
        return len(self.criteria)

    def __iter__(self) -> Iterator[Criterion]:  # type: ignore[override]
        return iter(self.criteria)

    @overload
    def __getitem__(self, key: int) -> Criterion: ...
    @overload
    def __getitem__(self, key: str) -> Criterion: ...
    def __getitem__(self, key: int | str) -> Criterion:
        if isinstance(key, int):
            return self.criteria[key]
        for criterion in self.criteria:
            if criterion.id == key:
                return criterion
        raise KeyError(key)

    @property
    def max_score(self) -> float:
        """Sum of the positive weights, the most a response can earn."""
        return sum(c.weight for c in self.criteria if c.weight > 0)

    @property
    def penalties(self) -> tuple[Criterion, ...]:
        return tuple(c for c in self.criteria if c.is_penalty)

    async def grade(
        self,
        response: str,
        *,
        judge: Judge | None = None,
        grader: Grader | None = None,
        query: str | None = None,
    ) -> GradeResult:
        """Grade ``response`` with ``grader``, or with a per criterion grader around ``judge``."""
        if grader is None:
            if judge is None:
                raise ValueError("pass either a judge or a grader")
            from tessera.graders import PerCriterion

            grader = PerCriterion(judge)
        return await grader.grade(self, response, query=query)
