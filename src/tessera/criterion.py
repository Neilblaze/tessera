"""A criterion is one weighted thing to look for in a response."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidatorFunctionWrapHandler,
    WrapSerializer,
    WrapValidator,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from tessera import plugins
from tessera.checks import BUILT_IN_TYPES, Check, coerce, is_plugin_check, plugin_problem

_NON_WORD = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_words: int = 6) -> str:
    """Short stable id built from the first few words of ``text``."""
    words = _NON_WORD.sub(" ", text.lower()).split()
    if words:
        return "-".join(words[:max_words])
    # non latin text has no ascii words, a hash keeps ids stable anyway
    return "c-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


class Scale(BaseModel):
    """Ordinal levels for criteria that are rated instead of checked.

    ``levels`` maps a level to what it looks like, which matters a lot for small
    judges. Without descriptions they tend to give everything a 4.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: int = 1
    high: int = 5
    levels: dict[int, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_range(self) -> Scale:
        if self.high <= self.low:
            raise ValueError("scale high must be greater than low")
        outside = [k for k in self.levels if not self.low <= k <= self.high]
        if outside:
            raise ValueError(f"levels {outside} fall outside {self.low}..{self.high}")
        return self

    def normalize(self, level: float) -> float:
        """Map a level onto the unit interval."""
        level = min(max(level, self.low), self.high)
        return (level - self.low) / (self.high - self.low)


_CHECK: TypeAdapter[Check] = TypeAdapter(Check)


def _load_check(value: Any) -> Any:
    """A check object from a mapping or an object, with plugin types found by name."""
    if is_plugin_check(value):
        return value
    if isinstance(value, Mapping):
        kind = value.get("type")
        if isinstance(kind, str) and kind not in BUILT_IN_TYPES:
            found = plugins.find(plugins.CHECKS, kind, plugin_problem(kind))
            if found is not None:
                return found.model_validate(dict(value))
            reason = plugins.why(plugins.CHECKS, kind)
            if reason:
                raise PydanticCustomError(
                    "check_plugin",
                    "check type {kind} is not available, {reason}",
                    {"kind": repr(kind), "reason": reason},
                )
    # anything else gets the errors it always got
    return _CHECK.validate_python(value)


def _keep_plugin_check(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
    # a plugin's check isn't in the union, and was validated when it was made
    return value if is_plugin_check(value) else handler(value)


def _dump_check(value: Any, handler: SerializerFunctionWrapHandler, info: SerializationInfo):  # type: ignore[no-untyped-def]
    # no return type, so the json schemas stay the check union's.
    # any check but a plugin's dumps as its declared type, as in 0.4.1, so a subclass
    # of a built in check dumps as that check
    if not is_plugin_check(value):
        return handler(value)
    # a plugin's check isn't in the union, so it dumps its own fields with the same options
    return value.model_dump(
        mode=info.mode,
        include=info.include,
        exclude=info.exclude,
        context=info.context,
        by_alias=info.by_alias,
        exclude_unset=info.exclude_unset,
        exclude_defaults=info.exclude_defaults,
        exclude_none=info.exclude_none,
        round_trip=info.round_trip,
        serialize_as_any=info.serialize_as_any,
    )


class Criterion(BaseModel):
    """One requirement with a weight.

    Positive weights reward a response that meets the requirement. Negative weights
    describe mistakes, and the weight is subtracted when the mistake shows up.
    A ``critical`` criterion gates the whole score, missing it (or making the
    mistake) zeroes the response no matter what else it got right.

    Set ``allow_na`` for criteria that only make sense for some prompts, like
    "warns about drug interactions" on a rubric shared across medical questions.
    The judge may then answer N/A and the criterion drops out of the score.

    A criterion with a ``check`` is decided in Python and never reaches the judge.
    The requirement text defaults to a description of the check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    requirement: str = Field(min_length=1)
    weight: float = 1.0
    id: str = ""
    tags: tuple[str, ...] = ()
    scale: Scale | None = None
    critical: bool = False
    allow_na: bool = False
    check: Annotated[
        Check | None, WrapValidator(_keep_plugin_check), WrapSerializer(_dump_check)
    ] = None
    section: str | None = None

    def __init__(self, requirement: str | None = None, /, **data: Any) -> None:
        if requirement is not None:
            data["requirement"] = requirement
        super().__init__(**data)

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if data.get("check") is not None:
            check = _load_check(coerce(data["check"]))
            data["check"] = check
            if not data.get("requirement"):
                data["requirement"] = check.describe()
        if not data.get("id") and isinstance(data.get("requirement"), str):
            data["id"] = slugify(data["requirement"])
        return data

    @field_validator("requirement")
    @classmethod
    def _clean_requirement(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("requirement is empty")
        return value

    @field_validator("weight")
    @classmethod
    def _finite_weight(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("weight must be a finite number")
        return value

    @property
    def is_penalty(self) -> bool:
        return self.weight < 0
