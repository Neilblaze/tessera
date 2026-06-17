"""Grade a whole set of responses and summarise the run."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from tessera.errors import TesseraError
from tessera.graders.base import Grader
from tessera.metrics.intervals import Interval, bootstrap_ci
from tessera.metrics.reliability import reliability
from tessera.results import GradeResult, Verdict
from tessera.rubric import Rubric


class Sample(BaseModel):
    """One response to grade. ``rubric`` overrides the run wide rubric when set."""

    id: str
    response: str
    query: str | None = None
    rubric: Rubric | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SampleResult(BaseModel):
    id: str
    score: float | None
    result: GradeResult | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Report(BaseModel):
    """Everything from one run, plus the usual summary numbers."""

    samples: list[SampleResult]

    @property
    def scored(self) -> list[float]:
        return [s.score for s in self.samples if s.score is not None]

    @property
    def mean(self) -> float:
        scores = self.scored
        return statistics.fmean(scores) if scores else math.nan

    @property
    def stdev(self) -> float:
        scores = self.scored
        return statistics.stdev(scores) if len(scores) > 1 else 0.0

    @property
    def failed(self) -> list[SampleResult]:
        """Samples that could not be graded at all."""
        return [s for s in self.samples if s.score is None]

    def criterion_rates(self) -> dict[str, float]:
        """Share of samples where each criterion came out ok, by criterion id.

        Only meaningful when samples share a rubric. N/A and errors are left out.
        """
        hits: dict[str, list[bool]] = {}
        for sample in self.samples:
            if sample.result is None:
                continue
            for r in sample.result.criteria:
                if r.verdict in (Verdict.NA, Verdict.ERROR):
                    continue
                hits.setdefault(r.id, []).append(r.ok)
        return {cid: sum(v) / len(v) for cid, v in hits.items()}

    def reliability(
        self, key: str = "task", *, threshold: float = 1.0, ks: Iterable[int] = (1, 2, 4, 8)
    ) -> dict[int, dict[str, float]]:
        """``pass@k`` and ``pass^k`` when the same task was run several times.

        Samples are grouped by ``metadata[key]``, and a try counts as a success when
        its score reaches ``threshold``. Ungraded samples count as failures.
        """
        groups: dict[str, list[bool]] = {}
        for sample in self.samples:
            if key not in sample.metadata:
                raise ValueError(f"sample {sample.id!r} has no {key!r} in its metadata")
            ok = sample.score is not None and sample.score >= threshold
            groups.setdefault(str(sample.metadata[key]), []).append(ok)
        return reliability(groups, ks)

    def ci(self, level: float = 0.95) -> Interval:
        """Bootstrap interval for the mean score."""
        if not self.scored:
            raise ValueError("no graded samples")
        return bootstrap_ci(self.scored, level=level)

    def summary(self) -> dict[str, Any]:
        interval = self.ci() if len(self.scored) > 1 else None
        return {
            "n": len(self.samples),
            "graded": len(self.scored),
            "failed": len(self.failed),
            "mean": self.mean,
            "ci95": [interval.low, interval.high] if interval else None,
            "stdev": self.stdev,
        }

    def to_jsonl(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as f:
            for sample in self.samples:
                f.write(sample.model_dump_json(exclude_none=True) + "\n")


def load_samples(
    path: str | Path,
    *,
    id_key: str = "id",
    response_key: str = "response",
    query_key: str = "query",
    rubric_key: str = "rubric",
) -> list[Sample]:
    """Read samples from a jsonl file. Unknown keys end up in ``metadata``."""
    samples: list[Sample] = []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {n} is not valid json, {exc}") from exc
            samples.append(sample_from_row(row, n, id_key, response_key, query_key, rubric_key))
    return samples


def sample_from_row(
    row: Mapping[str, Any],
    n: int,
    id_key: str = "id",
    response_key: str = "response",
    query_key: str = "query",
    rubric_key: str = "rubric",
) -> Sample:
    if response_key not in row:
        raise ValueError(f"row {n} has no {response_key!r} field")
    rubric = row.get(rubric_key)
    used = {id_key, response_key, query_key, rubric_key}
    return Sample(
        id=str(row.get(id_key, n)),
        response=str(row[response_key]),
        query=row.get(query_key),
        rubric=Rubric.from_dict(rubric) if rubric is not None else None,
        metadata={k: v for k, v in row.items() if k not in used},
    )


async def evaluate(
    samples: Iterable[Sample | Mapping[str, Any]],
    grader: Grader,
    *,
    rubric: Rubric | None = None,
    parallel: int = 4,
    fail_fast: bool = False,
    on_result: Callable[[SampleResult], None] | None = None,
) -> Report:
    """Grade every sample with ``grader``.

    ``parallel`` caps how many samples are in flight. Each of them can still make up
    to ``grader.concurrency`` judge calls at once, so keep the product reasonable for
    a local server. A sample that fails to grade is recorded with its error unless
    ``fail_fast`` is set.
    """
    if parallel < 1:
        raise ValueError("parallel must be at least 1")
    items = [
        s if isinstance(s, Sample) else sample_from_row(s, n) for n, s in enumerate(samples, 1)
    ]
    for s in items:
        if s.rubric is None and rubric is None:
            raise ValueError(f"sample {s.id!r} has no rubric and no run wide rubric was given")
    gate = asyncio.Semaphore(parallel)

    async def one(sample: Sample) -> SampleResult:
        used = sample.rubric or rubric
        assert used is not None
        async with gate:
            try:
                result = await grader.grade(used, sample.response, query=sample.query)
            except TesseraError as exc:
                if fail_fast:
                    raise
                out = SampleResult(
                    id=sample.id, score=None, error=str(exc), metadata=sample.metadata
                )
            else:
                out = SampleResult(
                    id=sample.id, score=result.score, result=result, metadata=sample.metadata
                )
        if on_result is not None:
            on_result(out)
        return out

    results = await asyncio.gather(*(one(s) for s in items))
    return Report(samples=list(results))
