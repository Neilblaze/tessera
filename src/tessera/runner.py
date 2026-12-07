"""Grade a whole set of responses and summarise the run."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import stat
import statistics
import uuid
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from contextlib import aclosing
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from tessera import observe
from tessera.errors import TesseraError
from tessera.graders.base import Grader
from tessera.metrics.intervals import Interval, bootstrap_ci
from tessera.metrics.reliability import reliability
from tessera.observe import Usage
from tessera.results import GradeResult, Verdict
from tessera.rubric import Rubric

# starts the error of a sample whose grading raised something other than a TesseraError
UNEXPECTED = "unexpected error, "

_log = observe.get_logger("runner")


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
    # judge calls and tokens spent on this sample, when the run counted them
    usage: Usage | None = None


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

    @property
    def incomplete(self) -> list[SampleResult]:
        """Samples that got a score while some of their criteria went ungraded."""
        return [
            s
            for s in self.samples
            if s.score is not None and s.result is not None and s.result.coverage < 1
        ]

    @property
    def mean_coverage(self) -> float | None:
        """Mean share of criteria weight that was graded, 0 for a sample that failed."""
        found = [s.result.coverage if s.result is not None else 0.0 for s in self.samples]
        return statistics.fmean(found) if found else None

    def require_coverage(self, min_coverage: float) -> Report:
        """A copy where samples graded below ``min_coverage`` count as not graded."""
        return Report(samples=[_require(s, min_coverage) for s in self.samples])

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

    def usage(self) -> dict[str, Any] | None:
        """Judge calls, tokens, time and cache hits over the run, and per model.

        Needs a run made with ``usage=True``, None otherwise. ``sample_seconds_p50``
        and ``sample_seconds_p95`` are percentiles of the judge time per sample.
        """
        return observe.summarise(s.usage for s in self.samples)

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
            "incomplete": len(self.incomplete),
            "mean_coverage": self.mean_coverage,
            "critical_unknown": sum(
                1 for s in self.samples if s.result is not None and s.result.critical_unknown
            ),
        }

    def to_jsonl(self, path: str | Path) -> None:
        """Write one sample per line.

        A plain file is replaced whole, never left half written. A link, a device
        like ``/dev/stdout`` or a pipe is written through, the way it always was.
        """
        lines = [sample.model_dump_json(exclude_none=True) + "\n" for sample in self.samples]
        target = Path(path)
        if not _replaceable(target):
            _write_through(target, lines)
            return
        temp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            handle = temp.open("x", encoding="utf-8")
        except OSError:
            # a folder we can't add a file to, but the file itself may be writable
            _write_through(target, lines)
            return
        try:
            with handle:
                handle.writelines(lines)
            if target.exists():
                shutil.copymode(target, temp)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def _replaceable(target: Path) -> bool:
    """True for a missing path or a plain file with one name, safe to swap for a new one."""
    if target.is_symlink():
        return False
    try:
        found = target.stat()
    except FileNotFoundError:
        return True
    return stat.S_ISREG(found.st_mode) and found.st_nlink == 1


def _write_through(target: Path, lines: list[str]) -> None:
    with target.open("w", encoding="utf-8") as f:
        f.writelines(lines)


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
            except RecursionError as exc:
                raise ValueError(f"{path} line {n} nests too deep to read") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {n} is not a json object")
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


def _require(sample: SampleResult, min_coverage: float | None) -> SampleResult:
    """``sample`` as not graded when its coverage is below ``min_coverage``."""
    found = sample.result
    if min_coverage is None or found is None or sample.score is None:
        return sample
    if found.coverage >= min_coverage:
        return sample
    error = f"coverage {found.coverage:.2f} is below {min_coverage:g}"
    return sample.model_copy(update={"score": None, "error": error})


def _check_coverage(min_coverage: float | None) -> None:
    if min_coverage is not None and not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage is a share of the criteria weight, between 0 and 1")


def _prepare(
    samples: Iterable[Sample | Mapping[str, Any]], rubric: Rubric | None, parallel: int
) -> list[Sample]:
    if parallel < 1:
        raise ValueError("parallel must be at least 1")
    items = [
        s if isinstance(s, Sample) else sample_from_row(s, n) for n, s in enumerate(samples, 1)
    ]
    for s in items:
        if s.rubric is None and rubric is None:
            raise ValueError(f"sample {s.id!r} has no rubric and no run wide rubric was given")
    return items


async def _grade_one(
    sample: Sample,
    grader: Grader,
    rubric: Rubric | None,
    fail_fast: bool,
    min_coverage: float | None = None,
    usage: bool = False,
) -> SampleResult:
    if not usage:
        return await _graded(sample, grader, rubric, fail_fast, min_coverage)
    with observe.track_usage() as counted:
        found = await _graded(sample, grader, rubric, fail_fast, min_coverage)
    return found.model_copy(update={"usage": counted})


async def _graded(
    sample: Sample,
    grader: Grader,
    rubric: Rubric | None,
    fail_fast: bool,
    min_coverage: float | None,
) -> SampleResult:
    used = sample.rubric or rubric
    assert used is not None
    try:
        result = await grader.grade(used, sample.response, query=sample.query)
    except TesseraError as exc:
        if fail_fast:
            raise
        _log.warning("sample %r was not graded, %s", sample.id, exc)
        return SampleResult(id=sample.id, score=None, error=str(exc), metadata=sample.metadata)
    except Exception as exc:
        # anything else, a judge function that throws or a reply nobody expected, costs
        # this sample and not the whole run
        if fail_fast:
            raise
        error = f"{UNEXPECTED}{type(exc).__name__}: {exc}"
        _log.warning("sample %r stopped on an %s", sample.id, error, exc_info=True)
        return SampleResult(id=sample.id, score=None, error=error, metadata=sample.metadata)
    found = SampleResult(id=sample.id, score=result.score, result=result, metadata=sample.metadata)
    _log.debug("sample %r scored %.3f, coverage %.2f", sample.id, result.score, result.coverage)
    return _require(found, min_coverage)


async def _finished(
    items: list[Sample],
    grader: Grader,
    rubric: Rubric | None,
    parallel: int,
    fail_fast: bool,
    min_coverage: float | None = None,
    usage: bool = False,
) -> AsyncGenerator[tuple[int, SampleResult], None]:
    # a fixed pool of workers, so a big file doesn't turn into a big pile of waiting tasks
    queue: asyncio.Queue[tuple[int, SampleResult] | BaseException | None] = asyncio.Queue()
    order = iter(enumerate(items))

    async def worker() -> None:
        try:
            for n, sample in order:
                found = await _grade_one(sample, grader, rubric, fail_fast, min_coverage, usage)
                await queue.put((n, found))
        except Exception as exc:
            await queue.put(exc)
        finally:
            await queue.put(None)

    workers = [asyncio.create_task(worker()) for _ in range(min(parallel, len(items)))]
    running = len(workers)
    try:
        while running:
            item = await queue.get()
            if item is None:
                running -= 1
            elif isinstance(item, BaseException):
                raise item
            else:
                yield item
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


async def stream(
    samples: Iterable[Sample | Mapping[str, Any]],
    grader: Grader,
    *,
    rubric: Rubric | None = None,
    parallel: int = 4,
    fail_fast: bool = False,
    min_coverage: float | None = None,
    usage: bool = False,
) -> AsyncGenerator[SampleResult, None]:
    """Grade samples and yield each result as soon as it is done.

    Results come in the order they finish, not the order they went in. Close the
    stream early, with ``contextlib.aclosing`` for example, and the samples still in
    flight are cancelled. ``min_coverage`` and ``usage`` work as in :func:`evaluate`.
    """
    _check_coverage(min_coverage)
    items = _prepare(samples, rubric, parallel)
    # close the inner generator here, not whenever it gets collected
    running = _finished(items, grader, rubric, parallel, fail_fast, min_coverage, usage)
    async with aclosing(running) as found:
        async for _, result in found:
            yield result


async def evaluate(
    samples: Iterable[Sample | Mapping[str, Any]],
    grader: Grader,
    *,
    rubric: Rubric | None = None,
    parallel: int = 4,
    fail_fast: bool = False,
    on_result: Callable[[SampleResult], None] | None = None,
    min_coverage: float | None = None,
    usage: bool = False,
) -> Report:
    """Grade every sample with ``grader``.

    ``parallel`` caps how many samples are in flight. Each of them can still make up
    to ``grader.concurrency`` judge calls at once, and a panel makes that many per
    juror or stage, so keep the product reasonable for a local server, or give the
    judges a ``max_in_flight``. A sample that fails to grade is recorded with its
    error unless ``fail_fast`` is set. ``on_result`` sees each result as it finishes, the report
    keeps the input order.

    ``min_coverage`` is the share of a rubric's weight that has to be graded for a
    sample to count. Below it the sample keeps its result but gets no score, so it
    is left out of the mean and counted as failed. By default every sample counts.

    With ``usage`` each result carries the judge calls, tokens and time its sample
    took, and :meth:`Report.usage` adds them up.
    """
    _check_coverage(min_coverage)
    items = _prepare(samples, rubric, parallel)
    results: list[SampleResult | None] = [None] * len(items)
    running = _finished(items, grader, rubric, parallel, fail_fast, min_coverage, usage)
    async with aclosing(running) as found:
        async for n, result in found:
            results[n] = result
            if on_result is not None:
                on_result(result)
    return Report(samples=[r for r in results if r is not None])
