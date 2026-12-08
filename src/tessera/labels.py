"""Rows labelled by people, read the same way by ``tessera calibrate`` and ``tessera doctor``.

A labelled file is a jsonl file like the one ``tessera grade -i`` reads, with an
``id``, a ``response``, an optional ``query`` and any metadata, where each row also
carries what a person said about it.

``labels`` maps a criterion to the person's answer. The criterion is named by its id
or by its requirement text, the way ``benchmarks/agreement.py`` reads it, and the
answer is ``true`` or ``false``, a level for a scaled criterion, or ``null`` where the
person found the criterion didn't apply. ``score``, when a row has one, is the
person's overall score for the response from 0 to 1.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tessera.criterion import Criterion
from tessera.rubric import Rubric
from tessera.runner import Sample, sample_from_row

# what a person said about one criterion. None is N/A, a float is a level
Label = bool | float | None


def _wording(text: str) -> str:
    # the same normalising tessera lint uses to spot duplicates
    return " ".join(re.findall(r"\w+", text.lower()))


def _find(rubric: Rubric, key: str, where: str) -> Criterion:
    """The criterion ``key`` names, by id, then by its text, then by its words."""
    for criterion in rubric.criteria:
        if criterion.id == key:
            return criterion
    found = [c for c in rubric.criteria if c.requirement == key]
    if not found:
        words = _wording(key)
        found = [c for c in rubric.criteria if _wording(c.requirement) == words]
    if len(found) == 1:
        return found[0]
    if found:
        ids = ", ".join(c.id for c in found)
        raise ValueError(
            f"{where}labels name {key!r}, the text of more than one criterion, {ids}. "
            "Label them by id"
        )
    raise ValueError(
        f"{where}labels name {key!r}, which is neither the id nor the text of a criterion "
        "in the rubric"
    )


def _value(criterion: Criterion, value: Any, where: str) -> Label:
    if value is None:
        return None
    scale = criterion.scale
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if scale is not None:
        if not number or not math.isfinite(value) or not scale.low <= value <= scale.high:
            raise ValueError(
                f"{where}label for {criterion.id!r} should be a level from {scale.low} to "
                f"{scale.high}, or null for N/A, got {value!r}"
            )
        return float(value)
    if isinstance(value, bool):
        return value
    if number and value in (0, 1):
        return bool(value)
    raise ValueError(
        f"{where}label for {criterion.id!r} should be true or false, or null for N/A, got {value!r}"
    )


def read_labels(given: Mapping[str, Any], rubric: Rubric, *, where: str = "") -> dict[str, Label]:
    """One row's labels keyed by criterion id, checked against ``rubric``.

    ``where`` starts any error message, like ``"row 3 "``.
    """
    out: dict[str, Label] = {}
    for key, value in given.items():
        criterion = _find(rubric, str(key), where)
        if criterion.id in out:
            raise ValueError(f"{where}labels give {criterion.id!r} twice")
        out[criterion.id] = _value(criterion, value, where)
    return out


def resolve_labels(
    labels: Mapping[str, Mapping[str, Any]], rubric: Rubric
) -> dict[str, dict[str, Label]]:
    """Labels by sample id, each keyed by criterion id, as :func:`read_labels` reads them."""
    return {
        str(sample): read_labels(given, rubric, where=f"sample {sample!r} ")
        for sample, given in labels.items()
    }


def _score(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}has a score that isn't a number, {value!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{where}has a score of {value!r}, scores go from 0 to 1")
    return float(value)


@dataclass(frozen=True)
class LabelledRow:
    """One row of a labelled file.

    ``row`` holds the rest of the row, which :meth:`sample` reads as ``tessera grade
    -i`` would, and ``line`` is where it was in the file.
    """

    id: str
    labels: dict[str, Label]
    score: float | None
    row: dict[str, Any]
    line: int

    def sample(self, trajectory_key: str | None = None) -> Sample:
        return sample_from_row(self.row, self.line, trajectory_key=trajectory_key)


@dataclass(frozen=True)
class Labelled:
    """Every row of a labelled file, in file order."""

    rows: tuple[LabelledRow, ...]

    @property
    def labels(self) -> dict[str, dict[str, Label]]:
        """Labels by sample id, each keyed by criterion id."""
        return {row.id: row.labels for row in self.rows if row.labels}

    @property
    def scores(self) -> dict[str, float]:
        """People's overall scores by sample id, for the rows that have one."""
        return {row.id: row.score for row in self.rows if row.score is not None}

    def samples(self, trajectory_key: str | None = None) -> list[Sample]:
        """The rows as samples to grade, without their labels and scores."""
        return [row.sample(trajectory_key) for row in self.rows]


def load_labelled(path: str | Path, rubric: Rubric) -> Labelled:
    """Read a labelled file, checking every label against ``rubric``.

    Each row needs ``labels`` naming at least one criterion, a ``score`` or both, and
    its own id. A row that carries its own rubric is refused, since its labels are
    read against ``rubric``.
    """
    rows: list[LabelledRow] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"{path} line {n} is not valid json, {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"{path} line {n} is not a json object")
            where = f"{path} line {n} "
            if "rubric" in data:
                raise ValueError(
                    f"{where}carries its own rubric, and labels are read against the one given"
                )
            given = data.pop("labels", None)
            score = data.pop("score", None)
            if given is None and score is None:
                raise ValueError(f"{where}has no labels and no score")
            if given is not None and not isinstance(given, Mapping):
                raise ValueError(
                    f"{where}has labels that aren't a mapping from criterion to answer"
                )
            if not given and score is None:
                # nothing to compare the judge with, so grading it would be wasted
                raise ValueError(f"{where}has empty labels and no score")
            sample_id = str(data.get("id", n))
            if sample_id in seen:
                raise ValueError(f"{where}repeats the id {sample_id!r}, each row needs its own")
            seen.add(sample_id)
            rows.append(
                LabelledRow(
                    id=sample_id,
                    labels=read_labels(given or {}, rubric, where=where),
                    score=None if score is None else _score(score, where),
                    row=data,
                    line=n,
                )
            )
    if not rows:
        raise ValueError(f"{path} has no labelled rows")
    return Labelled(tuple(rows))
