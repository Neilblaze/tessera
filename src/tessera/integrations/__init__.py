"""Grading with tessera from inside other evaluation tools.

``tessera.integrations.inspect`` gives an Inspect scorer and
``tessera.integrations.promptfoo`` a promptfoo assertion. ``tessera.testing`` has
the pytest helpers. Each imports its tool only when used, and none of the tools is
needed to import tessera.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from tessera.graders.base import Grader
from tessera.judges.base import Judge, judge_kind
from tessera.judges.systemone import is_decision_spec
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric

if TYPE_CHECKING:
    from tessera.judges.systemone import DecisionModel

RubricLike = Rubric | str | Path | Mapping[str, Any] | Sequence[Any]
JudgeLike = Judge | str | list[Judge | str] | tuple[Judge | str, ...]

_MARKS = {Verdict.MET: "met", Verdict.UNMET: "unmet", Verdict.NA: "n/a", Verdict.ERROR: "error"}
# what Decision takes of the options a chat grader takes
_DECISION_OPTIONS = ("concurrency", "context_window", "fit", "on_error", "calibrator")
# what a jury takes of them as well, as tessera grade gives its panel
_PANEL_OPTIONS = ("concurrency", "on_error")


def load_rubric(rubric: RubricLike) -> Rubric:
    """A rubric, from a :class:`~tessera.Rubric`, a file path or ``preset:NAME``, or the
    data of a rubric file as a mapping or a list of criteria."""
    if isinstance(rubric, Rubric):
        return rubric
    if isinstance(rubric, (str, Path)):
        return Rubric.load(rubric)
    if isinstance(rubric, (Mapping, list)):
        return Rubric.from_dict(rubric)
    return Rubric(rubric)


def make_grader(
    judge: JudgeLike | None = None, grader: Grader | str | None = None, **options: Any
) -> Grader | None:
    """The grader to grade with, None for a rubric of checks graded without a judge.

    ``grader`` is a grader to use as it is, or the name of one as ``tessera grade -g``
    takes it, ``per-criterion`` by default, made around ``judge`` with ``options``.
    A list of judges vote as a :class:`~tessera.Jury`, which takes ``on_error`` and
    ``concurrency`` as well, and a decision model gets the :class:`~tessera.Decision`
    grader.
    """
    if isinstance(grader, Grader):
        if judge is not None or options:
            raise ValueError("pass a grader on its own, or a judge with grader options")
        return grader
    from tessera.cli import GRADERS

    name = grader or "per-criterion"
    if name not in GRADERS:
        raise ValueError(f"unknown grader {name!r}, try one of {', '.join(sorted(GRADERS))}")
    if judge is None:
        if grader is not None or options:
            raise ValueError("grader options need a judge to go with them, pass a judge")
        return None
    if isinstance(judge, (list, tuple)):
        from tessera.graders.jury import Jury

        # the jury's own on_error says how a criterion every juror failed on counts
        panel = {k: v for k, v in options.items() if k in _PANEL_OPTIONS}
        return Jury([_one(j, GRADERS[name], options) for j in judge], **panel)
    return _one(judge, GRADERS[name], options)


def _one(judge: Judge | str, cls: type[Grader], options: dict[str, Any]) -> Grader:
    decided = is_decision_spec(judge) if isinstance(judge, str) else judge_kind(judge) == "decision"
    if decided:
        from tessera.graders.decision import Decision

        kept = {k: v for k, v in options.items() if k in _DECISION_OPTIONS}
        return Decision(cast("DecisionModel | str", judge), **kept)
    return cls(judge, **options)


async def grade(
    rubric: Rubric, response: Any, grader: Grader | None, *, query: str | None = None
) -> GradeResult:
    """``response`` graded with ``grader``, or with its checks alone when that is None."""
    if grader is None:
        return await rubric.grade(response, query=query)
    return await rubric.grade(response, grader=grader, query=query)


def criterion_line(r: CriterionResult) -> str:
    """One criterion as ``tessera grade`` prints it, mark, weight and requirement."""
    return f"{_MARKS[r.verdict]:<6} {r.weight:+g}  {r.requirement}"


def why(r: CriterionResult) -> str:
    """The judge's reason for a criterion, or what went wrong with it."""
    return (r.error if r.verdict is Verdict.ERROR else r.reason) or ""


def table(criteria: Sequence[CriterionResult]) -> str:
    """Criteria as lines of mark, weight and requirement, each with its reason below."""
    lines = []
    for r in criteria:
        lines.append(f"  {criterion_line(r)}")
        reason = why(r)
        if reason:
            lines.append(f"{'':16}{reason}")
    return "\n".join(lines)


def missed(result: GradeResult) -> list[CriterionResult]:
    """Requirements missed, penalties found and criteria the judge failed on."""
    return [r for r in result.criteria if r.verdict is Verdict.ERROR or not r.ok]


def summary(result: GradeResult) -> str:
    """The score line ``tessera grade`` prints."""
    line = f"score {result.score:.3f}"
    if result.coverage < 1:
        line += f", coverage {result.coverage:.0%}"
    if result.gated:
        line += ", gated by a critical criterion"
    if result.truncated:
        line += ", response was truncated to fit"
    return line
