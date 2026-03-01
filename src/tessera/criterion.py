"""A criterion is one weighted thing to look for in a response."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_NON_WORD = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_words: int = 6) -> str:
    """Short stable id built from the first few words of ``text``."""
    words = _NON_WORD.sub(" ", text.lower()).split()
    if words:
        return "-".join(words[:max_words])
    # non latin text has no ascii words, a hash keeps ids stable anyway
    return "c-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


class Criterion(BaseModel):
    """One requirement with a weight.

    Positive weights reward a response that meets the requirement. Negative weights
    describe mistakes, and the weight is subtracted when the mistake shows up.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    requirement: str = Field(min_length=1)
    weight: float = 1.0
    id: str = ""
    tags: tuple[str, ...] = ()

    def __init__(self, requirement: str | None = None, /, **data: Any) -> None:
        if requirement is not None:
            data["requirement"] = requirement
        super().__init__(**data)

    @model_validator(mode="before")
    @classmethod
    def _default_id(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("id"):
            requirement = data.get("requirement")
            if isinstance(requirement, str):
                data = {**data, "id": slugify(requirement)}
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
