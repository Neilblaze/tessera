"""A promptfoo assertion that grades the output against a rubric.

promptfoo runs a Python assertion by calling ``get_assert(output, context)`` in the
file it names. Make that file two lines,

    from tessera.integrations.promptfoo import get_assert

    __all__ = ["get_assert"]

and point an assertion at it with the rubric and judge in its ``config``. See the
integrations page of the docs for the promptfooconfig.yaml.

Nothing here imports promptfoo, which runs the file from its own process.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

from tessera._sync import run_sync
from tessera.integrations import (
    criterion_line,
    grade,
    load_rubric,
    make_grader,
    missed,
    summary,
    why,
)
from tessera.results import GradeResult, Verdict


def get_assert(output: Any, context: Any) -> dict[str, Any]:
    """Grade ``output`` against the rubric the assertion's ``config`` names.

    ``config`` takes:

    - ``rubric``: a rubric file, ``preset:NAME``, or the rubric itself as a mapping;
    - ``judge``: a judge spec, or a list of them to vote as a jury.
      ``TESSERA_JUDGE`` when left out, and none for a rubric of checks;
    - ``threshold``: the score the output needs to pass, 1 by default;
    - ``grader``: ``per-criterion``, ``batched``, ``holistic`` or ``logprob``;
    - ``fence``: ``nonce`` to fence the output and the question.

    The question comes from the test's ``query`` or ``question`` variable.

    Returns promptfoo's grading result, ``pass``, ``score``, ``reason`` and a
    ``componentResults`` entry for each criterion, whose ``pass`` says whether it
    helped the output, so a penalty that was found fails.
    """
    config = _part(context, "config")
    found = _part(context, "vars")
    rubric = config.get("rubric")
    if not rubric:
        raise ValueError("the tessera assertion needs a rubric in its config")
    threshold = float(config.get("threshold", 1.0))
    if not 0 <= threshold <= 1:
        raise ValueError("threshold is a score, between 0 and 1")
    judge = config.get("judge") or os.environ.get("TESSERA_JUDGE") or None
    options: dict[str, Any] = {}
    if config.get("fence"):
        options["fence"] = config["fence"]
    loaded = load_rubric(rubric)
    if judge is None and any(c.check is None for c in loaded.criteria):
        raise ValueError(
            "this rubric needs a judge, give the assertion's config a judge or set TESSERA_JUDGE"
        )
    grader = make_grader(judge, config.get("grader"), **options) if judge else None
    query = found.get("query", found.get("question"))
    text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
    result = run_sync(grade(loaded, text, grader, query=None if query is None else str(query)))
    return grading_result(result, threshold)


def grading_result(result: GradeResult, threshold: float = 1.0) -> dict[str, Any]:
    """``result`` as promptfoo's grading result, passing at ``threshold`` or above."""
    passed = result.score >= threshold
    if passed:
        reason = f"{summary(result)}, at least {threshold:g}"
    else:
        reason = f"{summary(result)}, below {threshold:g}"
    failing = missed(result)
    if failing:
        reason += ". " + "; ".join(_short(r.requirement, why(r)) for r in failing)
    return {
        "pass": passed,
        "score": result.score,
        "reason": reason,
        "componentResults": [_component(r) for r in result.criteria],
    }


def _component(r: Any) -> dict[str, Any]:
    # a score for how much the criterion helped, so a penalty that was found reads 0
    if r.value is None:
        score = 1.0 if r.verdict is Verdict.NA else 0.0
    else:
        score = r.value if r.weight >= 0 else 1.0 - r.value
    passed = r.verdict is not Verdict.ERROR and r.ok
    reason = criterion_line(r)
    detail = why(r)
    if detail:
        reason += f", {detail}"
    return {"pass": passed, "score": float(score), "reason": reason}


def _short(requirement: str, reason: str) -> str:
    return f"{requirement} ({reason})" if reason else requirement


def _part(context: Any, key: str) -> Mapping[str, Any]:
    """``context[key]``, or the attribute, as a mapping, empty when it isn't there."""
    if isinstance(context, Mapping):
        found = context.get(key)
    else:
        found = getattr(context, key, None)
    return found if isinstance(found, Mapping) else {}
