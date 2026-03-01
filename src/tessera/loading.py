"""Reading rubrics from YAML, JSON and TOML.

A rubric file is either a bare list of criteria or a mapping with a ``criteria``
list. Criteria can also be grouped under ``sections``, each section name becomes
a tag on its criteria.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import ValidationError

from tessera.criterion import Criterion

if TYPE_CHECKING:
    from tessera.rubric import Rubric

SUFFIXES = {".yaml": "yaml", ".yml": "yaml", ".json": "json", ".toml": "toml"}
_RUBRIC_KEYS = {"name", "description"}


class RubricFormatError(ValueError):
    """The rubric data is shaped wrong. The message says where."""


def parse_text(text: str, fmt: str) -> Any:
    if fmt == "yaml":
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise RubricFormatError(f"invalid yaml, {exc}") from exc
    if fmt == "json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RubricFormatError(f"invalid json, {exc}") from exc
    if fmt == "toml":
        import tomllib

        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise RubricFormatError(f"invalid toml, {exc}") from exc
    raise ValueError(f"unknown format {fmt!r}, expected one of yaml, json, toml")


def read_file(path: str | Path) -> Any:
    path = Path(path)
    fmt = SUFFIXES.get(path.suffix.lower())
    if fmt is None:
        supported = ", ".join(sorted(SUFFIXES))
        raise ValueError(f"can't tell the format of {path.name}, use one of {supported}")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise RubricFormatError(f"{path} is empty")
    return parse_text(text, fmt)


def build_rubric(data: Any, cls: type[Rubric]) -> Rubric:
    """Validate loaded data and turn it into ``cls``."""
    meta: dict[str, Any] = {}
    if isinstance(data, Mapping):
        meta = {k: data[k] for k in _RUBRIC_KEYS if k in data}
        if "criteria" in data:
            items = data["criteria"]
        elif "sections" in data:
            items = data["sections"]
        else:
            raise RubricFormatError("expected a 'criteria' or 'sections' key")
    else:
        items = data
    if not isinstance(items, list) or not items:
        raise RubricFormatError("criteria must be a non empty list")
    return cls(_flatten(items), **meta)


def _flatten(items: list[Any]) -> list[Criterion]:
    criteria: list[Criterion] = []
    for index, item in enumerate(items):
        if isinstance(item, Mapping) and "criteria" in item:
            section = str(item.get("name") or f"section {index}")
            for inner in item["criteria"]:
                criteria.append(_criterion(inner, f"{section}", extra_tags=(section,)))
            continue
        criteria.append(_criterion(item, f"criterion {index}"))
    return criteria


def _criterion(item: Any, where: str, extra_tags: tuple[str, ...] = ()) -> Criterion:
    if isinstance(item, str):
        return Criterion(item, tags=extra_tags)
    if not isinstance(item, Mapping):
        raise RubricFormatError(f"{where} should be a mapping or a string")
    fields = dict(item)
    if extra_tags:
        fields["tags"] = (*extra_tags, *fields.get("tags", ()))
    try:
        return Criterion(**fields)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'value'} {e['msg'].lower()}"
            for e in exc.errors()
        )
        raise RubricFormatError(f"{where} is invalid, {problems}") from exc
