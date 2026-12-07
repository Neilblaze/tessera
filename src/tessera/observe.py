"""Seeing what a run did, logging and usage accounting.

Both stay out of the way until asked for. Tessera logs under the ``tessera`` logger,
which has a ``NullHandler``, so nothing is printed unless your application sets up
logging or you pass ``-v`` to the CLI. The child loggers are

    tessera.judge    each call to a judge, HTTP retries
    tessera.grader   repair prompts, criteria the judge failed on, fallbacks
    tessera.cache    cache hits and misses
    tessera.runner   samples that could not be graded
    tessera.agents   agent logs that turned into empty runs

Usage is counted per task while a :func:`track_usage` block is open, and the runner
opens one per sample when ``evaluate(..., usage=True)``. With no block open, every
hook is a single ``None`` check.

    with track_usage() as usage:
        result = await grader.grade(rubric, response)
    print(usage.calls, usage.prompt_tokens)
"""

from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, Field, field_serializer

logger = logging.getLogger("tessera")
logger.addHandler(logging.NullHandler())


def get_logger(name: str) -> logging.Logger:
    """The child logger ``tessera.<name>``."""
    return logger.getChild(name)


class ModelUsage(BaseModel):
    """What the calls to one model cost."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    @field_serializer("seconds")
    def _round(self, value: float) -> float:
        return round(value, 4)


class Usage(BaseModel):
    """Judge calls made while grading, and what they cost.

    ``calls`` are requests a judge or decision model answered, ``errors`` the ones
    that failed after their retries. Replies served from a cache are counted in
    ``cache_hits`` and cost no tokens or time. ``retries`` are HTTP requests sent
    again after a rate limit or an outage, ``repairs`` prompts that asked the judge
    to fix a reply nobody could read. ``seconds`` adds up the time calls took, so
    calls made at once count once each.
    """

    calls: int = 0
    errors: int = 0
    retries: int = 0
    repairs: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    models: dict[str, ModelUsage] = Field(default_factory=dict)

    @field_serializer("seconds")
    def _round(self, value: float) -> float:
        return round(value, 4)

    def add_call(
        self,
        model: str,
        seconds: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        found = self.models.setdefault(model or "unknown", ModelUsage())
        found.calls += 1
        found.prompt_tokens += prompt_tokens or 0
        found.completion_tokens += completion_tokens or 0
        found.seconds += seconds
        self.calls += 1
        self.prompt_tokens += prompt_tokens or 0
        self.completion_tokens += completion_tokens or 0
        self.seconds += seconds

    def merge(self, other: Usage) -> None:
        """Add ``other``'s counts to this one."""
        for name in ("calls", "errors", "retries", "repairs", "cache_hits"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.seconds += other.seconds
        for model, found in other.models.items():
            mine = self.models.setdefault(model, ModelUsage())
            mine.calls += found.calls
            mine.prompt_tokens += found.prompt_tokens
            mine.completion_tokens += found.completion_tokens
            mine.seconds += found.seconds

    @property
    def cache_hit_rate(self) -> float | None:
        asked = self.calls + self.errors + self.cache_hits
        return self.cache_hits / asked if asked else None


_ACTIVE: ContextVar[Usage | None] = ContextVar("tessera_usage", default=None)
# set by a caching judge when the reply it just gave came from the cache
_FROM_CACHE: ContextVar[bool] = ContextVar("tessera_from_cache", default=False)


def current() -> Usage | None:
    """The usage being counted for this task, or None when nobody asked."""
    return _ACTIVE.get()


@contextmanager
def track_usage(usage: Usage | None = None) -> Iterator[Usage]:
    """Count judge calls made inside the block, including tasks it starts."""
    found = usage if usage is not None else Usage()
    token = _ACTIVE.set(found)
    try:
        yield found
    finally:
        _ACTIVE.reset(token)


def note_cache_hit() -> None:
    """Called by caching judges, so the caller doesn't count a reply it got for free."""
    _FROM_CACHE.set(True)


def note_retry() -> None:
    found = _ACTIVE.get()
    if found is not None:
        found.retries += 1


def note_repair() -> None:
    found = _ACTIVE.get()
    if found is not None:
        found.repairs += 1


def note_error() -> None:
    found = _ACTIVE.get()
    if found is not None:
        found.errors += 1


def note_call(
    model: str,
    seconds: float,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    *,
    cached: bool = False,
) -> None:
    found = _ACTIVE.get()
    if found is None:
        return
    if cached:
        found.cache_hits += 1
    else:
        found.add_call(model, seconds, prompt_tokens, completion_tokens)


def start_call() -> None:
    """Forget a cache hit noted by an earlier call in this task."""
    if _FROM_CACHE.get():
        _FROM_CACHE.set(False)


def was_cached() -> bool:
    return _FROM_CACHE.get()


def summarise(found: Iterable[Usage | None]) -> dict[str, Any] | None:
    """Totals over several samples' usage, with percentiles of the time per sample.

    None when no sample had its usage counted.
    """
    counted = [u for u in found if u is not None]
    if not counted:
        return None
    total = Usage()
    for usage in counted:
        total.merge(usage)
    return summary_of(total, [u.seconds for u in counted])


def summary_of(total: Usage, seconds: list[float]) -> dict[str, Any]:
    """What :func:`summarise` gives, from usage already added up and the judge time
    of each sample."""
    per_sample = sorted(seconds)
    out: dict[str, Any] = total.model_dump(exclude={"models"})
    out["samples"] = len(per_sample)
    out["cache_hit_rate"] = total.cache_hit_rate
    out["sample_seconds_p50"] = round(statistics.median(per_sample), 4) if per_sample else 0.0
    out["sample_seconds_p95"] = round(_percentile(per_sample, 0.95), 4) if per_sample else 0.0
    out["models"] = {k: v.model_dump() for k, v in sorted(total.models.items())}
    return out


def _percentile(ordered: list[float], q: float) -> float:
    """Nearest rank percentile of already sorted values."""
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]
