"""An Inspect scorer that grades each sample's output against a rubric.

    from inspect_ai import Task, task
    from inspect_ai.dataset import json_dataset
    from inspect_ai.solver import generate

    from tessera.integrations.inspect import rubric_scorer


    @task
    def support() -> Task:
        return Task(
            dataset=json_dataset("questions.jsonl"),
            solver=generate(),
            scorer=rubric_scorer("rubrics/support.yaml", "ollama:qwen3:4b"),
        )

It needs ``inspect_ai``, which tessera doesn't install, and imports it only when
:func:`rubric_scorer` is called.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from tessera.graders.base import Grader
from tessera.integrations import (
    JudgeLike,
    RubricLike,
    grade,
    load_rubric,
    make_grader,
    summary,
    table,
)


def rubric_scorer(
    rubric: RubricLike,
    judge: JudgeLike | None = None,
    *,
    grader: Grader | str | None = None,
    threshold: float | None = None,
    **grade_options: Any,
) -> Any:
    """An Inspect ``Scorer`` that grades ``state.output.completion`` against ``rubric``.

    The sample's input, ``state.input_text``, is the question. ``rubric``,
    ``judge``, ``grader`` and ``grade_options`` work as in
    :func:`tessera.testing.assert_grade`.

    Each ``Score`` has the rubric score as its ``value``, the output as its
    ``answer``, the verdict and reason for every criterion as its ``explanation``,
    and ``{criterion id: verdict}`` as its ``metadata``. With ``threshold`` the
    value is ``CORRECT`` at or above it and ``INCORRECT`` below, and the score
    goes in the explanation. The scorer reports the ``mean`` and ``stderr`` of the
    values.
    """
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("threshold is a score, between 0 and 1")
    factory = _factory()
    return factory(rubric, judge, grader=grader, threshold=threshold, **grade_options)


@cache
def _factory() -> Any:
    """The scorer factory, registered with Inspect the first time it is asked for."""
    try:
        from inspect_ai.scorer import CORRECT, INCORRECT, Score, mean, scorer, stderr
    except ImportError as exc:
        raise ImportError(
            "rubric_scorer needs Inspect, install it with pip install inspect-ai"
        ) from exc

    def tessera_rubric(
        rubric: RubricLike,
        judge: JudgeLike | None = None,
        *,
        grader: Grader | str | None = None,
        threshold: float | None = None,
        **grade_options: Any,
    ) -> Any:
        loaded = load_rubric(rubric)
        grading = make_grader(judge, grader, **grade_options)
        if grading is None and any(c.check is None for c in loaded.criteria):
            raise ValueError("this rubric needs a judge, pass judge= or grader=")

        async def score(state: Any, target: Any) -> Any:
            response = state.output.completion
            result = await grade(loaded, response, grading, query=state.input_text)
            explanation = summary(result)
            value: Any = result.score
            if threshold is not None:
                passed = result.score >= threshold
                value = CORRECT if passed else INCORRECT
                explanation += f", {'at least' if passed else 'below'} {threshold:g}"
            if result.criteria:
                explanation += "\n" + table(result.criteria)
            return Score(
                value=value,
                answer=response,
                explanation=explanation,
                metadata={r.id: r.verdict.value for r in result.criteria},
            )

        return score

    return scorer(metrics=[mean(), stderr()], name="rubric_scorer")(tessera_rubric)
