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
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import aclosing
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from tessera import manifest, observe
from tessera.agents.trajectory import Trajectory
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
    """One response to grade. ``rubric`` overrides the run wide rubric when set.

    A sample with a ``trajectory`` is an agent run, graded window by window with
    :class:`~tessera.agents.TrajectoryGrader`, and ``response`` can then be left out.
    ``trajectory`` takes a :class:`~tessera.agents.Trajectory`, or anything
    :func:`~tessera.agents.from_any` reads, like chat messages, Responses API items
    or a saved trajectory, and is graded in place of the response. A value it can't
    read is refused. Keep a reference run under another key, in ``metadata`` say.
    Rows read from a file become runs only with ``load_samples(..., trajectory_key=)``.
    """

    id: str
    response: str = ""
    query: str | None = None
    rubric: Rubric | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    trajectory: Trajectory | None = None

    @model_validator(mode="before")
    @classmethod
    def _needs_something(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "response" not in data:
            if data.get("trajectory") is None:
                raise ValueError("a sample needs a response, or a trajectory to grade instead")
        return data

    @field_validator("trajectory", mode="before")
    @classmethod
    def _only_runs(cls, value: Any) -> Any:
        if value is None or isinstance(value, Trajectory):
            return value
        return _agent_run(value)


def _agent_run(value: Any) -> Trajectory:
    """``value`` read with :func:`~tessera.agents.from_any`, or a ValueError that says
    what is wrong with it rather than where the reading broke."""
    from tessera.agents.adapters import from_any

    try:
        if isinstance(value, list) and not all(isinstance(item, Mapping) for item in value):
            # from_any skips such items, which would leave less of the run than was given
            raise ValueError("it is a list holding something other than objects")
        run = from_any(value)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        problem = f"{first['msg']} at {where}" if where else first["msg"]
    except ValueError as exc:
        problem = str(exc)
    except (TypeError, AttributeError, KeyError, IndexError) as exc:
        # a shape from_any guessed but couldn't follow, like messages that aren't objects
        problem = f"its parts aren't in the shape it looks like, {type(exc).__name__}: {exc}"
    else:
        # a saved trajectory may have no steps, anything else read that way was empty
        if run.steps or (isinstance(value, Mapping) and "steps" in value):
            return run
        problem = "it reads as a run with no steps"
    raise ValueError(
        f"the trajectory isn't an agent run tessera can read, {problem}. It is graded "
        "as the sample's run, and can be a Trajectory or a saved one, chat messages, "
        "content blocks, Responses API items or smolagents steps. Keep a reference run "
        "under another key"
    )


class SampleResult(BaseModel):
    id: str
    # left out of result lines for a sample that wasn't graded
    score: float | None = None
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

    def ci(self, level: float = 0.95, *, cluster: str | None = None) -> Interval:
        """Bootstrap interval for the mean score.

        ``cluster`` resamples whole groups of samples, for samples that come in
        groups like repeated tries of a task or several questions on one document.
        ``"id"`` groups the samples that share an id, and any other key groups them
        by ``metadata[key]``. Several graded samples all in one group raise
        ValueError, since one group leaves nothing to resample.
        """
        if not self.scored:
            raise ValueError("no graded samples")
        if cluster is not None:
            graded = [s for s in self.samples if s.score is not None]
            return bootstrap_ci(self.scored, level=level, clusters=_groups_of(graded, cluster))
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
        _write_lines(path, lines)


def _write_lines(path: str | Path, lines: Sequence[str]) -> None:
    """Write ``lines`` to ``path`` the way :meth:`Report.to_jsonl` does."""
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


def _groups_of(samples: Iterable[SampleResult], key: str) -> list[str]:
    """The group of each sample, its id for ``"id"`` and ``metadata[key]`` otherwise."""
    out = []
    for sample in samples:
        if key == "id":
            out.append(sample.id)
        elif key in sample.metadata:
            out.append(str(sample.metadata[key]))
        else:
            raise ValueError(f"sample {sample.id!r} has no {key!r} in its metadata")
    return out


def _replaceable(target: Path) -> bool:
    """True for a missing path or a plain file with one name, safe to swap for a new one."""
    if target.is_symlink():
        return False
    try:
        found = target.stat()
    except FileNotFoundError:
        return True
    return stat.S_ISREG(found.st_mode) and found.st_nlink == 1


def _write_through(target: Path, lines: Sequence[str]) -> None:
    with target.open("w", encoding="utf-8") as f:
        f.writelines(lines)


def load_samples(
    path: str | Path,
    *,
    id_key: str = "id",
    response_key: str = "response",
    query_key: str = "query",
    rubric_key: str = "rubric",
    trajectory_key: str | None = None,
) -> list[Sample]:
    """Read samples from a jsonl file. Unknown keys end up in ``metadata``.

    With ``trajectory_key``, a row holding that key is an agent run, in any shape
    :func:`~tessera.agents.from_any` reads, and needs no response. Without it a
    ``trajectory`` in a row is kept in ``metadata`` like any other key, and the row
    needs its response. A :class:`Sample` built directly reads its ``trajectory`` as
    a run either way.
    """
    return list(
        iter_samples(
            path,
            id_key=id_key,
            response_key=response_key,
            query_key=query_key,
            rubric_key=rubric_key,
            trajectory_key=trajectory_key,
        )
    )


def iter_samples(
    path: str | Path,
    *,
    id_key: str = "id",
    response_key: str = "response",
    query_key: str = "query",
    rubric_key: str = "rubric",
    trajectory_key: str | None = None,
) -> Iterator[Sample]:
    """:func:`load_samples` one line at a time, for files too big to hold.

    Pass it to ``stream(..., lazy=True)`` to grade as it reads. The file stays open
    until the last sample is read or the iterator is closed.
    """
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
            yield sample_from_row(
                row, n, id_key, response_key, query_key, rubric_key, trajectory_key=trajectory_key
            )


def sample_from_row(
    row: Mapping[str, Any],
    n: int,
    id_key: str = "id",
    response_key: str = "response",
    query_key: str = "query",
    rubric_key: str = "rubric",
    *,
    trajectory_key: str | None = None,
) -> Sample:
    run = row.get(trajectory_key) if trajectory_key else None
    if run is None and response_key not in row:
        also = f" or {trajectory_key!r}" if trajectory_key else ""
        raise ValueError(f"row {n} has no {response_key!r}{also} field")
    trajectory = None
    if run is not None:
        from tessera.agents.adapters import from_any

        try:
            trajectory = from_any(run)
        except ValueError as exc:
            raise ValueError(f"row {n} has a {trajectory_key!r} tessera can't read, {exc}") from exc
    rubric = row.get(rubric_key)
    used = {id_key, response_key, query_key, rubric_key}
    if trajectory_key:
        used.add(trajectory_key)
    return Sample(
        id=str(row.get(id_key, n)),
        response=str(row.get(response_key, "")),
        query=row.get(query_key),
        rubric=Rubric.from_dict(rubric) if rubric is not None else None,
        metadata={k: v for k, v in row.items() if k not in used},
        trajectory=trajectory,
    )


def load_results(path: str | Path) -> dict[str, SampleResult]:
    """Results already written to ``path`` by id, the last line for an id winning.

    For picking a run up where it stopped. A last line cut short by a crash is
    skipped, any other line that isn't a result is an error.
    """
    found: dict[str, SampleResult] = {}
    with Path(path).open(encoding="utf-8") as f:
        lines = f.readlines()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            result = SampleResult.model_validate_json(line)
        except ValueError as exc:
            if n == len(lines) and not line.endswith("\n"):
                _log.warning("%s ends in a line cut short, grading that sample again", path)
                continue
            raise ValueError(f"{path} line {n} is not a graded sample, {exc}") from exc
        found[result.id] = result
    return found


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
    return list(_checked(samples, rubric))


def _checked(
    samples: Iterable[Sample | Mapping[str, Any]], rubric: Rubric | None
) -> Iterator[Sample]:
    for n, given in enumerate(samples, 1):
        sample = given if isinstance(given, Sample) else sample_from_row(given, n)
        if sample.rubric is None and rubric is None:
            raise ValueError(f"sample {sample.id!r} has no rubric and no run wide rubric was given")
        yield sample


async def _grade_one(
    sample: Sample,
    grader: Grader,
    rubric: Rubric | None,
    fail_fast: bool,
    min_coverage: float | None = None,
    usage: bool = False,
    early_exit: bool = False,
) -> SampleResult:
    if not usage:
        return await _graded(sample, grader, rubric, fail_fast, min_coverage, early_exit)
    with observe.track_usage() as counted:
        found = await _graded(sample, grader, rubric, fail_fast, min_coverage, early_exit)
    return found.model_copy(update={"usage": counted})


async def _graded(
    sample: Sample,
    grader: Grader,
    rubric: Rubric | None,
    fail_fast: bool,
    min_coverage: float | None,
    early_exit: bool = False,
) -> SampleResult:
    used = sample.rubric or rubric
    assert used is not None
    try:
        if sample.trajectory is not None:
            from tessera.agents.grading import TrajectoryGrader

            runs = TrajectoryGrader(grader, early_exit=early_exit)
            result = await runs.grade(used, sample.trajectory)
        else:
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
    items: Iterable[Sample],
    grader: Grader,
    rubric: Rubric | None,
    parallel: int,
    fail_fast: bool,
    min_coverage: float | None = None,
    usage: bool = False,
    early_exit: bool = False,
) -> AsyncGenerator[tuple[int, SampleResult], None]:
    # a fixed pool of workers, so a big file doesn't turn into a big pile of waiting tasks
    queue: asyncio.Queue[tuple[int, SampleResult] | BaseException | None] = asyncio.Queue()
    # workers take turns pulling from one iterator, so lazy input stays lazy
    order = enumerate(items)

    async def worker() -> None:
        try:
            for n, sample in order:
                found = await _grade_one(
                    sample, grader, rubric, fail_fast, min_coverage, usage, early_exit
                )
                await queue.put((n, found))
        except Exception as exc:
            await queue.put(exc)
        finally:
            await queue.put(None)

    count = min(parallel, len(items)) if isinstance(items, Sequence) else parallel
    workers = [asyncio.create_task(worker()) for _ in range(count)]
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
    lazy: bool = False,
    early_exit: bool = False,
) -> AsyncGenerator[SampleResult, None]:
    """Grade samples and yield each result as soon as it is done.

    Results come in the order they finish, not the order they went in. Close the
    stream early, with ``contextlib.aclosing`` for example, and the samples still in
    flight are cancelled. ``min_coverage``, ``usage`` and ``early_exit`` work as in
    :func:`evaluate`.

    Every sample is read and checked before anything is graded. With ``lazy`` they
    are read as the graders free up instead, so a file too big to hold, from
    :func:`iter_samples` say, can be graded, and a bad row stops the stream when it
    is reached.
    """
    _check_coverage(min_coverage)
    items: Iterable[Sample]
    if lazy:
        if parallel < 1:
            raise ValueError("parallel must be at least 1")
        items = _checked(samples, rubric)
    else:
        items = _prepare(samples, rubric, parallel)
    # close the inner generator here, not whenever it gets collected
    running = _finished(items, grader, rubric, parallel, fail_fast, min_coverage, usage, early_exit)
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
    early_exit: bool = False,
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

    ``early_exit`` is passed to the :class:`~tessera.agents.TrajectoryGrader` that
    grades samples holding an agent run. It stops asking about a criterion once a
    window settles it, which gives the same verdicts with fewer calls.
    """
    _check_coverage(min_coverage)
    items = _prepare(samples, rubric, parallel)
    results: list[SampleResult | None] = [None] * len(items)
    running = _finished(items, grader, rubric, parallel, fail_fast, min_coverage, usage, early_exit)
    async with aclosing(running) as found:
        async for n, result in found:
            results[n] = result
            if on_result is not None:
                on_result(result)
    return Report(samples=[r for r in results if r is not None])


class Tally:
    """Running numbers over results seen once each, for runs too big to keep.

    Gives what :meth:`Report.summary` gives, with the interval for the mean from
    the normal approximation rather than the bootstrap, and holds no results.
    ``min_coverage`` counts the samples graded below it in ``short``.
    """

    def __init__(self, min_coverage: float | None = None) -> None:
        self.min_coverage = min_coverage
        self.n = 0
        self.graded = 0
        self.failed = 0
        self.incomplete = 0
        self.critical_unknown = 0
        self.short = 0
        # samples that hit an error tessera didn't expect, and the first of them
        self.unexpected = 0
        self.first_unexpected: SampleResult | None = None
        self.sample_errors: Counter[str] = Counter()
        self.criterion_errors: Counter[str] = Counter()
        self._mean = 0.0
        self._m2 = 0.0
        self._coverage = 0.0
        self._usage = Usage()
        self._seconds: list[float] = []

    def add(self, result: SampleResult) -> None:
        self.n += 1
        found = result.result
        coverage = found.coverage if found is not None else 0.0
        self._coverage += coverage
        if self.min_coverage is not None and coverage < self.min_coverage:
            self.short += 1
        if result.score is None:
            self.failed += 1
        else:
            # welford's update, steady over long runs
            self.graded += 1
            step = result.score - self._mean
            self._mean += step / self.graded
            self._m2 += step * (result.score - self._mean)
            if found is not None and found.coverage < 1:
                self.incomplete += 1
        if found is not None:
            if found.critical_unknown:
                self.critical_unknown += 1
            self.criterion_errors.update(manifest._kind(r.error) for r in found.criteria if r.error)
        if result.error:
            self.sample_errors[manifest._kind(result.error)] += 1
            if result.error.startswith(UNEXPECTED):
                self.unexpected += 1
                self.first_unexpected = self.first_unexpected or result
        if result.usage is not None:
            self._usage.merge(result.usage)
            self._seconds.append(result.usage.seconds)

    @property
    def mean(self) -> float:
        return self._mean if self.graded else math.nan

    @property
    def stdev(self) -> float:
        return math.sqrt(self._m2 / (self.graded - 1)) if self.graded > 1 else 0.0

    def summary(self) -> dict[str, Any]:
        ci95 = None
        if self.graded > 1:
            half = 1.959964 * self.stdev / math.sqrt(self.graded)
            # scores live in 0..1, the approximation doesn't know that on small runs
            ci95 = [max(0.0, self.mean - half), min(1.0, self.mean + half)]
        return {
            "n": self.n,
            "graded": self.graded,
            "failed": self.failed,
            "mean": self.mean,
            "ci95": ci95,
            "stdev": self.stdev,
            "incomplete": self.incomplete,
            "mean_coverage": self._coverage / self.n if self.n else None,
            "critical_unknown": self.critical_unknown,
        }

    def outcomes(self) -> dict[str, Any]:
        """What :func:`tessera.manifest.outcomes` gives for a report."""
        out: dict[str, Any] = {
            "samples": self.n,
            "graded": self.graded,
            "failed": self.failed,
            "incomplete": self.incomplete,
        }
        if self.sample_errors:
            out["sample_errors"] = dict(self.sample_errors.most_common())
        if self.criterion_errors:
            out["criterion_errors"] = dict(self.criterion_errors.most_common())
        return out

    def usage(self) -> dict[str, Any] | None:
        """What :meth:`Report.usage` gives, None when no result had its usage counted."""
        if not self._seconds:
            return None
        return observe.summary_of(self._usage, self._seconds)
