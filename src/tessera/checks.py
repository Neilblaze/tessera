"""Checks that run in plain Python, no judge involved.

Plenty of rubric lines are mechanical. "Under 150 words", "valid JSON", "mentions the
order id". Asking a 2B model about those is slow and it gets them wrong more often
than a regex does, so a criterion can carry a ``check`` instead.

In a rubric file a check is a small mapping.

    - requirement: Keeps it under 100 words
      check: {type: length, unit: words, max: 100}

Other packages can add check types, subclasses of :class:`BaseCheck`, see
:mod:`tessera.plugins`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tessera.parsing import extract_json


@dataclass(frozen=True)
class Outcome:
    """What a check found. ``value`` is 1 for a pass and 0 for a miss."""

    value: float
    reason: str = ""


class BaseCheck(BaseModel):
    """Base for checks. One of your own sets a ``type`` and both methods.

    ``type`` is a ``Literal`` with the check's name as its default, which is how
    rubric files name it. ``run`` looks at the whole response and returns an
    :class:`Outcome`, and ``describe`` is the requirement text for a criterion
    that has none. Offer it as a plugin and rubric files can use it like a built in
    check, see :mod:`tessera.plugins`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    def run(self, response: str) -> Outcome:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError


# the old private name, for code that imported it
_Check = BaseCheck


class Contains(BaseCheck):
    """Passes when the response contains ``text``, or any or all of a list."""

    type: Literal["contains"] = "contains"
    text: str | tuple[str, ...]
    mode: Literal["any", "all"] = "any"
    case_sensitive: bool = False

    @property
    def needles(self) -> tuple[str, ...]:
        return (self.text,) if isinstance(self.text, str) else self.text

    def run(self, response: str) -> Outcome:
        hay = response if self.case_sensitive else response.lower()
        found = [n for n in self.needles if (n if self.case_sensitive else n.lower()) in hay]
        missing = [n for n in self.needles if n not in found]
        ok = bool(found) if self.mode == "any" else not missing
        if ok:
            return Outcome(1.0, f"found {', '.join(map(repr, found))}")
        return Outcome(0.0, f"missing {', '.join(map(repr, missing))}")

    def describe(self) -> str:
        joined = f" {self.mode} of " if len(self.needles) > 1 else " "
        return f"Contains{joined}{', '.join(map(repr, self.needles))}"


class Regex(BaseCheck):
    """Passes when ``pattern`` matches anywhere in the response."""

    type: Literal["regex"] = "regex"
    pattern: str
    ignore_case: bool = False

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"bad regex, {exc}") from exc
        return value

    def run(self, response: str) -> Outcome:
        flags = re.IGNORECASE if self.ignore_case else 0
        match = re.search(self.pattern, response, flags | re.MULTILINE)
        if match:
            return Outcome(1.0, f"matched {match.group(0)[:80]!r}")
        return Outcome(0.0, "no match")

    def describe(self) -> str:
        return f"Matches /{self.pattern}/"


# the lookbehind starts a match only at the first mark of a run, which keeps a long
# run of marks with no space after it linear instead of quadratic
_SENTENCE_END = re.compile(r"(?<![.!?。！？])[.!?。！？]+(?=\s|$)\s*")


def count(text: str, unit: str) -> int:
    text = text.strip()
    if not text:
        return 0
    if unit == "chars":
        return len(text)
    if unit == "words":
        return len(text.split())
    if unit == "sentences":
        return len([s for s in _SENTENCE_END.split(text) if s.strip()])
    if unit == "paragraphs":
        return len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    if unit == "lines":
        return len([line for line in text.splitlines() if line.strip()])
    raise ValueError(f"unknown unit {unit!r}")


class Length(BaseCheck):
    """Passes when the response length in ``unit`` falls inside ``min`` and ``max``."""

    type: Literal["length"] = "length"
    unit: Literal["words", "sentences", "paragraphs", "lines", "chars"] = "words"
    min: int | None = None
    max: int | None = None

    @model_validator(mode="after")
    def _bounds(self) -> Length:
        if self.min is None and self.max is None:
            raise ValueError("length check needs min, max or both")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("length min is above max")
        return self

    def run(self, response: str) -> Outcome:
        n = count(response, self.unit)
        if self.min is not None and n < self.min:
            return Outcome(0.0, f"{n} {self.unit}, needs at least {self.min}")
        if self.max is not None and n > self.max:
            return Outcome(0.0, f"{n} {self.unit}, allows at most {self.max}")
        return Outcome(1.0, f"{n} {self.unit}")

    def describe(self) -> str:
        if self.min is not None and self.max is not None:
            return f"Between {self.min} and {self.max} {self.unit}"
        if self.max is not None:
            return f"At most {self.max} {self.unit}"
        return f"At least {self.min} {self.unit}"


class Json(BaseCheck):
    """Passes when the response is a JSON object, optionally with some keys present.

    A fenced block or a little text around the object is tolerated unless ``strict``.
    """

    type: Literal["json"] = "json"
    keys: tuple[str, ...] = ()
    strict: bool = False

    def run(self, response: str) -> Outcome:
        obj: Any
        if self.strict:
            try:
                obj = json.loads(response)
            except (ValueError, RecursionError):
                return Outcome(0.0, "not valid json")
        else:
            obj = extract_json(response)
        if not isinstance(obj, dict):
            return Outcome(0.0, "no json object found")
        missing = [k for k in self.keys if k not in obj]
        if missing:
            return Outcome(0.0, f"json is missing {', '.join(missing)}")
        return Outcome(1.0, "valid json")

    def describe(self) -> str:
        suffix = f" with keys {', '.join(self.keys)}" if self.keys else ""
        return f"Is a JSON object{suffix}"


class StartsWith(BaseCheck):
    type: Literal["starts_with"] = "starts_with"
    text: str
    case_sensitive: bool = False

    def run(self, response: str) -> Outcome:
        a, b = response.lstrip(), self.text
        if not self.case_sensitive:
            a, b = a.lower(), b.lower()
        return Outcome(1.0 if a.startswith(b) else 0.0)

    def describe(self) -> str:
        return f"Starts with {self.text!r}"


class EndsWith(BaseCheck):
    type: Literal["ends_with"] = "ends_with"
    text: str
    case_sensitive: bool = False

    def run(self, response: str) -> Outcome:
        a, b = response.rstrip(), self.text
        if not self.case_sensitive:
            a, b = a.lower(), b.lower()
        return Outcome(1.0 if a.endswith(b) else 0.0)

    def describe(self) -> str:
        return f"Ends with {self.text!r}"


# leading space stays on its own line, so blank lines are not rescanned from every start
_BULLET = re.compile(r"^[^\S\n]*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)


class Bullets(BaseCheck):
    """Counts markdown bullet and numbered list items."""

    type: Literal["bullets"] = "bullets"
    min: int | None = None
    max: int | None = None

    def run(self, response: str) -> Outcome:
        n = len(_BULLET.findall(response))
        ok = (self.min is None or n >= self.min) and (self.max is None or n <= self.max)
        return Outcome(1.0 if ok else 0.0, f"{n} list items")

    def describe(self) -> str:
        return f"Has between {self.min or 0} and {self.max or 'any number of'} list items"


class Case(BaseCheck):
    """Passes when every letter in the response is lower case, or upper case."""

    type: Literal["case"] = "case"
    case: Literal["lower", "upper"]

    def run(self, response: str) -> Outcome:
        ok = response == (response.lower() if self.case == "lower" else response.upper())
        return Outcome(1.0 if ok else 0.0)

    def describe(self) -> str:
        return f"Written entirely in {self.case} case"


CheckFn = Callable[[str], "bool | float | Outcome"]


class FunctionCheck(BaseCheck):
    """Any Python function of the response. Can't be saved to a rubric file."""

    type: Literal["function"] = "function"
    fn: CheckFn = Field(exclude=True)
    name: str = ""

    def run(self, response: str) -> Outcome:
        out = self.fn(response)
        if isinstance(out, Outcome):
            return out
        if isinstance(out, bool):
            return Outcome(1.0 if out else 0.0)
        return Outcome(min(1.0, max(0.0, float(out))))

    def describe(self) -> str:
        return self.name or getattr(self.fn, "__name__", "custom check")


Check = Annotated[
    Contains | Regex | Length | Json | StartsWith | EndsWith | Bullets | Case | FunctionCheck,
    Field(discriminator="type"),
]

BUILT_IN_CHECKS: tuple[type[BaseCheck], ...] = (
    Contains,
    Regex,
    Length,
    Json,
    StartsWith,
    EndsWith,
    Bullets,
    Case,
    FunctionCheck,
)
BUILT_IN_TYPES = frozenset(str(c.model_fields["type"].default) for c in BUILT_IN_CHECKS)


def is_plugin_check(value: Any) -> bool:
    """True for a check object of a type that doesn't ship with tessera."""
    if not isinstance(value, BaseCheck) or isinstance(value, BUILT_IN_CHECKS):
        return False
    kind = getattr(value, "type", None)
    return isinstance(kind, str) and kind not in BUILT_IN_TYPES


def plugin_problem(name: str) -> Callable[[Any], str | None]:
    """What is wrong with a class offered as the check type ``name``, for plugins."""

    def problem(found: Any) -> str | None:
        if not isinstance(found, type) or not issubclass(found, BaseCheck):
            return "it is not a subclass of tessera.checks.BaseCheck"
        if issubclass(found, BUILT_IN_CHECKS):
            return f"it is a built in check, {found.__name__}"
        field = found.model_fields.get("type")
        tag = field.default if field is not None else None
        if tag != name:
            return f"its type is {tag!r}, it should be {name!r}"
        return None

    return problem


def coerce(value: Any) -> Any:
    """Let plain callables stand in for a ``FunctionCheck``."""
    if callable(value) and not isinstance(value, BaseModel):
        return FunctionCheck(fn=value)
    return value
