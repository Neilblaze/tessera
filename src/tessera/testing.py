"""Rubric checks for tests, with pytest or anything that reads ``AssertionError``.

    from tessera.testing import assert_grade


    def test_refund_reply():
        reply = support_bot("Where is my refund?")
        assert_grade(reply, "rubrics/support.yaml", "ollama:qwen3:4b", min_score=0.8)

A failed check raises ``AssertionError`` with a table of the criteria that were
missed, so the test report says what was wrong. Nothing here registers a pytest
plugin, so installing tessera changes nothing about your test runs.
"""

from __future__ import annotations

from typing import Any

from tessera._sync import run_sync
from tessera.agents.trajectory import Trajectory
from tessera.graders.base import Grader
from tessera.integrations import (
    JudgeLike,
    RubricLike,
    grade,
    load_rubric,
    make_grader,
    missed,
    summary,
    table,
)
from tessera.results import GradeResult


def assert_grade(
    response: str | Trajectory,
    rubric: RubricLike,
    judge: JudgeLike | None = None,
    *,
    min_score: float = 1.0,
    query: str | None = None,
    grader: Grader | str | None = None,
    **options: Any,
) -> GradeResult:
    """Grade ``response`` and raise ``AssertionError`` when it scores below ``min_score``.

    ``rubric`` is a :class:`~tessera.Rubric`, a rubric file, ``preset:NAME``, or a
    rubric's data. ``judge`` is a judge or a spec, a list of them to vote as a jury,
    or None for a rubric made only of checks. ``grader`` is a grader to use instead,
    or the name of one as ``tessera grade -g`` takes it, and ``options`` go to the
    grader made around ``judge``, like ``fence="nonce"`` or ``on_error="fail"``.

    ``min_score`` is 1 by default, so every criterion has to come out right. A
    criterion the judge failed on is left out of the score, as everywhere in
    tessera, so pass ``on_error="fail"`` to count it against the response instead.

    Returns the :class:`~tessera.GradeResult`, for further checks of your own.
    Called inside a running event loop it grades on a thread of its own, but in
    async tests :func:`assert_grade_async` is the one to use.
    """
    loaded, grading = _setup(rubric, judge, grader, min_score, options)
    result = run_sync(grade(loaded, response, grading, query=query))
    return _check(result, min_score)


async def assert_grade_async(
    response: str | Trajectory,
    rubric: RubricLike,
    judge: JudgeLike | None = None,
    *,
    min_score: float = 1.0,
    query: str | None = None,
    grader: Grader | str | None = None,
    **options: Any,
) -> GradeResult:
    """:func:`assert_grade` for async tests."""
    loaded, grading = _setup(rubric, judge, grader, min_score, options)
    result = await grade(loaded, response, grading, query=query)
    return _check(result, min_score)


def _setup(
    rubric: RubricLike,
    judge: JudgeLike | None,
    grader: Grader | str | None,
    min_score: float,
    options: dict[str, Any],
) -> tuple[Any, Grader | None]:
    if not 0 <= min_score <= 1:
        raise ValueError("min_score is a score, between 0 and 1")
    loaded = load_rubric(rubric)
    grading = make_grader(judge, grader, **options)
    if grading is None and any(c.check is None for c in loaded.criteria):
        raise ValueError("this rubric needs a judge, pass judge= or grader=")
    return loaded, grading


def _check(result: GradeResult, min_score: float) -> GradeResult:
    if result.score >= min_score:
        return result
    lines = [f"tessera {summary(result)}, below the {min_score:g} asked for"]
    failing = missed(result)
    if failing:
        lines.append(table(failing))
    raise AssertionError("\n".join(lines))
