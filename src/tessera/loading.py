"""Reading rubrics from YAML, JSON and TOML.

A rubric file is either a bare list of criteria or a mapping with a ``criteria``
list. Criteria can also be grouped under ``sections``, each section name becomes
a tag on its criteria.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import ValidationError
from pydantic_core import ErrorDetails

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from tessera.criterion import Criterion

if TYPE_CHECKING:
    from tessera.rubric import Rubric

SUFFIXES = {".yaml": "yaml", ".yml": "yaml", ".json": "json", ".toml": "toml"}
_RUBRIC_KEYS = {"name", "description"}
# other rubric dumps in the wild use these names, map them onto ours
_ALIASES = {"criterion": "requirement", "text": "requirement", "points": "weight"}
_LIST_KEYS = ("criteria", "rubrics", "items")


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
    criteria, sections = _flatten(_items(data))
    if sections:
        meta["sections"] = sections
    try:
        return cls(criteria, **meta)
    except ValueError as exc:
        raise RubricFormatError(str(exc)) from exc


def given_ids(data: Any) -> list[str | None]:
    """The id each criterion was given in loaded rubric data, None where it has none.

    A criterion without one gets an id made from its text. The list is in the order
    :func:`build_rubric` makes the criteria, so it lines up with the rubric's.
    """
    found: list[str | None] = []
    for item, _, _, _ in _walk(_items(data)):
        given = item.get("id") if isinstance(item, Mapping) else None
        found.append(given if isinstance(given, str) and given else None)
    return found


def _items(data: Any) -> list[Any]:
    """The list of criteria, or of sections, in loaded rubric data."""
    if isinstance(data, Mapping):
        key = next((k for k in (*_LIST_KEYS, "sections") if k in data), None)
        if key is None:
            raise RubricFormatError("expected a 'criteria' or 'sections' key")
        items = data[key]
    else:
        items = data
    if not isinstance(items, list) or not items:
        raise RubricFormatError("criteria must be a non empty list")
    return items


def _walk(items: list[Any]) -> Iterator[tuple[Any, str, str | None, float]]:
    """Each criterion entry in rubric order, with where it is, its section and that
    section's weight. Sections are checked on the way."""
    seen: set[str] = set()
    for index, item in enumerate(items):
        if isinstance(item, Mapping) and "criteria" in item:
            section = str(item.get("name") or f"section {index + 1}")
            if section in seen:
                raise RubricFormatError(f"section {section!r} appears twice")
            seen.add(section)
            weight = item.get("weight", 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise RubricFormatError(f"section {section!r} has a weight that isn't a number")
            inner_items = item["criteria"]
            if not isinstance(inner_items, list) or not inner_items:
                raise RubricFormatError(f"section {section!r} needs a non empty criteria list")
            for inner in inner_items:
                yield inner, section, section, float(weight)
            continue
        yield item, f"criterion {index}", None, 1.0


def _flatten(items: list[Any]) -> tuple[list[Criterion], dict[str, float]]:
    criteria: list[Criterion] = []
    sections: dict[str, float] = {}
    for item, where, section, weight in _walk(items):
        if section is None:
            criteria.append(_criterion(item, where))
            continue
        sections[section] = weight
        found = _criterion(item, where, extra_tags=(section,))
        criteria.append(found.model_copy(update={"section": section}))
    return criteria, sections


def _criterion(item: Any, where: str, extra_tags: tuple[str, ...] = ()) -> Criterion:
    if isinstance(item, str):
        return Criterion(item, tags=extra_tags)
    if not isinstance(item, Mapping):
        raise RubricFormatError(f"{where} should be a mapping or a string")
    fields = dict(item)
    for alias, name in _ALIASES.items():
        if alias in fields and name not in fields:
            fields[name] = fields.pop(alias)
    if extra_tags:
        fields["tags"] = (*extra_tags, *fields.get("tags", ()))
    try:
        return Criterion(**fields)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'value'} {_message(e)}" for e in exc.errors()
        )
        raise RubricFormatError(f"{where} is invalid, {problems}") from exc


def _message(error: ErrorDetails) -> str:
    # pydantic's messages read lower case, as they always have. the one for a plugin
    # check keeps its case, since it can name an env variable or an exception
    return error["msg"] if error["type"] == "check_plugin" else error["msg"].lower()
