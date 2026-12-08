"""Rubrics are ordered, weighted lists of criteria."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tessera import loading
from tessera.criterion import Criterion

if TYPE_CHECKING:
    from tessera.agents.trajectory import Trajectory
    from tessera.graders import Grader
    from tessera.judges import Judge
    from tessera.results import GradeResult

    Jurors = list[Judge | str] | tuple[Judge | str, ...]

CriterionLike = Criterion | str | Mapping[str, Any]


@dataclass(frozen=True)
class Section:
    """A named group of criteria with one weight for the whole group.

    Pass sections to :class:`Rubric` in place of criteria. Each section is scored on
    its own and the rubric score is the weighted mean of the section scores.
    """

    name: str
    criteria: Sequence[CriterionLike]
    weight: float = 1.0


def _expand(items: Iterable[CriterionLike | Section]) -> tuple[list[Criterion], dict[str, float]]:
    criteria: list[Criterion] = []
    weights: dict[str, float] = {}
    for item in items:
        if not isinstance(item, Section):
            criteria.append(_coerce(item))
            continue
        if item.name in weights:
            raise ValueError(f"section {item.name!r} appears twice")
        weights[item.name] = item.weight
        for inner in item.criteria:
            criterion = _coerce(inner)
            criteria.append(criterion.model_copy(update={"section": item.name}))
    return criteria, weights


def _coerce(item: CriterionLike) -> Criterion:
    if isinstance(item, Criterion):
        return item
    if isinstance(item, str):
        return Criterion(item)
    if isinstance(item, Mapping):
        return Criterion(**dict(item))
    raise TypeError(f"cannot build a criterion from {type(item).__name__}")


def _dump(criterion: Criterion) -> dict[str, Any]:
    data: dict[str, Any] = criterion.model_dump(exclude_defaults=True, mode="json")
    if criterion.check is not None:
        # the type tag is a default, but loading needs it to pick the check class
        dumped = criterion.check.model_dump(exclude_defaults=True, mode="json")
        data["check"] = {"type": criterion.check.type, **dumped}
    return data


class Rubric(BaseModel):
    """An ordered set of weighted criteria."""

    model_config = ConfigDict(frozen=True)

    criteria: tuple[Criterion, ...] = Field(min_length=1)
    name: str | None = None
    description: str | None = None
    # weight per section name, empty when the rubric has no sections
    sections: dict[str, float] = Field(default_factory=dict)

    def __init__(
        self, criteria: Iterable[CriterionLike | Section] | None = None, /, **data: Any
    ) -> None:
        if criteria is not None:
            found, weights = _expand(criteria)
            data["criteria"] = tuple(found)
            if weights:
                data["sections"] = {**weights, **data.get("sections", {})}
        super().__init__(**data)

    @model_validator(mode="after")
    def _check(self) -> Rubric:
        if not any(c.weight for c in self.criteria):
            raise ValueError("rubric needs at least one criterion with a nonzero weight")
        self._check_sections()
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
        if any(c.requires for c in fixed):
            from tessera.requires import validate

            validate(fixed)
        return self

    def _check_sections(self) -> None:
        used = {c.section for c in self.criteria}
        if used == {None} and not self.sections:
            return
        loose = [c.id for c in self.criteria if c.section is None]
        if loose:
            raise ValueError(f"criteria {loose} are outside any section, put them in one")
        weights = {
            name: self.sections.get(name, 1.0)
            for name in dict.fromkeys(c.section for c in self.criteria if c.section is not None)
        }
        empty = set(self.sections) - set(weights)
        if empty:
            raise ValueError(f"sections {sorted(empty)} have no criteria")
        bad = [name for name, w in weights.items() if not w > 0]
        if bad:
            raise ValueError(f"section weights must be positive, check {bad}")
        object.__setattr__(self, "sections", weights)

    def section(self, name: str) -> tuple[Criterion, ...]:
        """The criteria in one section."""
        if name not in self.sections:
            raise KeyError(name)
        return tuple(c for c in self.criteria if c.section == name)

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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | list[Any]) -> Rubric:
        return loading.build_rubric(data, cls)

    @classmethod
    def from_json(cls, text: str) -> Rubric:
        return loading.build_rubric(loading.parse_text(text, "json"), cls)

    @classmethod
    def from_yaml(cls, text: str) -> Rubric:
        return loading.build_rubric(loading.parse_text(text, "yaml"), cls)

    @classmethod
    def from_toml(cls, text: str) -> Rubric:
        return loading.build_rubric(loading.parse_text(text, "toml"), cls)

    @classmethod
    def load(cls, path: str | Path) -> Rubric:
        """Load a rubric file, the format comes from the extension.

        ``preset:NAME`` loads one of the presets that ship with tessera.
        """
        if isinstance(path, str) and path.startswith("preset:"):
            from tessera import presets

            return cls.from_yaml(presets.text(path))
        return loading.build_rubric(loading.read_file(path), cls)

    def fingerprint(self) -> str:
        """sha256 of the criteria and section weights, the parts that change a grade.

        Two rubrics with the same fingerprint grade alike. The name and description
        are left out, and a Python function check counts by its name.
        """
        data = self.model_dump(mode="json", exclude={"name", "description"})
        for criterion, dumped in zip(self.criteria, data["criteria"], strict=True):
            if criterion.check is not None and criterion.check.type == "function":
                # the function itself isn't dumped, so tell checks apart by its name
                dumped["check"]["name"] = criterion.check.describe()
        blob = json.dumps(data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        custom = [c.id for c in self.criteria if c.check is not None and c.check.type == "function"]
        if custom:
            raise ValueError(f"criteria {custom} use python functions and can't be saved")
        data: dict[str, Any] = self.model_dump(exclude_defaults=True, mode="json")
        data.pop("sections", None)
        if not self.sections:
            data["criteria"] = [_dump(c) for c in self.criteria]
            return data
        data.pop("criteria", None)
        data["sections"] = []
        for name, weight in self.sections.items():
            items = []
            for criterion in self.section(name):
                dumped = _dump(criterion)
                dumped.pop("section", None)
                # loading adds the section name as a tag, so leave it off here
                tags = [t for t in dumped.pop("tags", []) if t != name]
                if tags:
                    dumped["tags"] = tags
                items.append(dumped)
            entry: dict[str, Any] = {"name": name}
            if weight != 1.0:
                entry["weight"] = weight
            entry["criteria"] = items
            data["sections"].append(entry)
        return data

    def dump(self, path: str | Path) -> None:
        """Write the rubric as YAML or JSON depending on the extension."""
        path = Path(path)
        fmt = loading.SUFFIXES.get(path.suffix.lower())
        if fmt == "json":
            path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        elif fmt == "yaml":
            import yaml

            path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        else:
            raise ValueError(f"can only dump to .json, .yaml or .yml, got {path.name}")

    async def grade(
        self,
        response: str | Trajectory,
        *,
        judge: Judge | str | Jurors | None = None,
        grader: Grader | None = None,
        query: str | None = None,
    ) -> GradeResult:
        """Grade ``response`` with ``grader``, or with a per criterion grader around ``judge``.

        A decision model spec such as ``"jev:jev-latest"`` gets the Decision grader.

        Pass a :class:`~tessera.agents.Trajectory` to grade a whole agent run, and a
        list of judges to have them vote as a :class:`~tessera.graders.Jury`.
        """
        from tessera.agents.trajectory import Trajectory

        if isinstance(judge, (list, tuple)):
            from tessera.graders.jury import Jury

            grader = grader or Jury(judge)
            judge = None

        if isinstance(response, Trajectory):
            from tessera.agents.grading import TrajectoryGrader

            target = grader or judge
            if target is None:
                raise ValueError("pass either a judge or a grader")
            return await TrajectoryGrader(target).grade(self, response)
        if grader is None:
            if judge is None:
                if all(c.check is not None for c in self.criteria):
                    from tessera.graders.base import grade_checks

                    return grade_checks(self, response)
                raise ValueError("pass either a judge or a grader")
            from tessera.graders.decision import grader_for

            # a chat judge gets PerCriterion, a decision model the Decision grader
            grader = grader_for(judge)
        return await grader.grade(self, response, query=query)

    def grade_sync(
        self,
        response: str | Trajectory,
        *,
        judge: Judge | str | Jurors | None = None,
        grader: Grader | None = None,
        query: str | None = None,
    ) -> GradeResult:
        """Blocking version of :meth:`grade`, safe to call from a notebook cell."""
        from tessera._sync import run_sync

        return run_sync(self.grade(response, judge=judge, grader=grader, query=query))
