"""Grading a pipeline one stage at a time.

A pipeline here is any fixed chain of steps where each one hands its output to the
next. Retrieve, summarise, answer. Plan, write, review. Grading only the end hides
where things broke, so each stage gets its own rubric, and the first stage that
falls below its threshold is reported as the place the run went wrong. Later stages
usually fail because of it, not on their own.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from tessera.agents.multi import by_agent
from tessera.agents.trajectory import Trajectory
from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge
from tessera.results import GradeResult
from tessera.rubric import Rubric


@dataclass(frozen=True)
class Stage:
    """One link in the chain. ``threshold`` is the score it needs to count as passed."""

    name: str
    rubric: Rubric
    weight: float = 1.0
    threshold: float = 0.5


@dataclass(frozen=True)
class StageOutput:
    output: str
    input: str | None = None


StageValue = StageOutput | str | tuple[str, str] | Trajectory


class StageResult(BaseModel):
    name: str
    score: float
    passed: bool
    result: GradeResult | None = None
    error: str | None = None


class PipelineResult(BaseModel):
    stages: list[StageResult]
    score: float

    @property
    def first_failure(self) -> str | None:
        """The earliest stage below its threshold, where to start debugging."""
        return next((s.name for s in self.stages if not s.passed), None)

    @property
    def passed(self) -> bool:
        return all(s.passed for s in self.stages)

    def __getitem__(self, name: str) -> StageResult:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(name)


def _normalise(value: StageValue) -> StageOutput | Trajectory:
    if isinstance(value, (StageOutput, Trajectory)):
        return value
    if isinstance(value, tuple):
        return StageOutput(output=value[1], input=value[0])
    return StageOutput(output=value)


async def grade_pipeline(
    stages: Sequence[Stage],
    outputs: Mapping[str, StageValue],
    grader: Grader | Judge | str,
    *,
    task: str | None = None,
) -> PipelineResult:
    """Grade every stage that produced something and combine the scores.

    Each stage is graded against its own input when one is given, and against the
    original ``task`` otherwise. A stage with no output scores zero. The pipeline
    score is the weighted mean of the stage scores.
    """
    names = [s.name for s in stages]
    if len(set(names)) != len(names):
        raise ValueError("stage names must be unique")
    if any(s.weight < 0 for s in stages) or not sum(s.weight for s in stages):
        raise ValueError("stage weights must be non negative and not all zero")
    unknown = set(outputs) - set(names)
    if unknown:
        raise ValueError(f"outputs for unknown stages {sorted(unknown)}")
    run_grader = grader if isinstance(grader, Grader) else PerCriterion(grader)

    async def one(stage: Stage) -> StageResult:
        if stage.name not in outputs:
            return StageResult(name=stage.name, score=0.0, passed=False, error="no output")
        value = _normalise(outputs[stage.name])
        if isinstance(value, Trajectory):
            result = await stage.rubric.grade(value, grader=run_grader)
        else:
            if not value.output.strip():
                return StageResult(name=stage.name, score=0.0, passed=False, error="empty output")
            result = await run_grader.grade(stage.rubric, value.output, query=value.input or task)
        return StageResult(
            name=stage.name,
            score=result.score,
            passed=result.score >= stage.threshold,
            result=result,
        )

    results = list(await asyncio.gather(*(one(s) for s in stages)))
    total = sum(s.weight for s in stages)
    score = sum(r.score * s.weight for r, s in zip(results, stages, strict=True)) / total
    return PipelineResult(stages=results, score=score)


def stages_from_trajectory(trajectory: Trajectory) -> dict[str, Trajectory]:
    """Treat each agent in a run as a stage, for pipelines built out of agents."""
    return {agent: by_agent(trajectory, agent) for agent in trajectory.agents()}
