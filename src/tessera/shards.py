"""Splitting a run over several machines and putting the results back together.

``tessera grade --shard K/N`` grades only the samples whose id falls in shard ``K``
of ``N``, so ``N`` machines, or ``N`` processes on one, can each grade a part of the
same input. A sample's shard comes from the sha256 of its id, so it is the same on
every machine and in every Python, and the tries of an id that repeats all land in
one shard. ``tessera merge`` joins the shards' results into one file.
"""

from __future__ import annotations

import hashlib
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tessera import manifest
from tessera.runner import Report, SampleResult
from tessera.runs import load_report

# parts of a grader's description that say how a shard ran, not how it graded
_OPERATIONAL = frozenset(
    {"cache", "calls", "circuit_breaker", "concurrency", "endpoint", "max_in_flight"}
)


def parse_shard(text: str) -> tuple[int, int]:
    """``"K/N"`` as ``(K, N)``, with ``K`` counted from 1."""
    head, slash, tail = str(text).strip().partition("/")
    try:
        k, n = int(head), int(tail)
    except ValueError:
        k = n = 0
    if not slash or n < 1 or not 1 <= k <= n:
        raise ValueError(f"a shard is K/N, like 2/4, with K from 1 to N, got {text!r}")
    return k, n


def shard_of(sample_id: str, count: int) -> int:
    """The shard, from 1 to ``count``, that ``sample_id`` belongs to."""
    if count < 1:
        raise ValueError("the number of shards should be at least 1")
    digest = hashlib.sha256(str(sample_id).encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % count + 1


def in_shard(sample_id: str, shard: tuple[int, int]) -> bool:
    """Whether ``sample_id`` belongs to ``shard``, a ``(K, N)`` pair."""
    k, n = shard
    return shard_of(sample_id, n) == k


@dataclass
class Merged:
    """Shards joined into one run.

    ``missing`` holds the ids the input has and no shard graded, in input order,
    and is empty when no input order was given.
    """

    report: Report
    missing: list[str] = field(default_factory=list)


def merge(paths: Sequence[str | Path], *, order: Sequence[str] | None = None) -> Merged:
    """Join the results files written by the shards of one run.

    Each id belongs to one shard, so an id found in two files raises ValueError.
    An id that repeats within one file is another try and stays. Without ``order``
    the results come file by file, in the order given. With ``order``, the ids of
    the input rows, they come in input order, and ids no file has are listed in
    ``missing``. A result for an id the input doesn't have raises ValueError.
    """
    files = [Path(p) for p in paths]
    if not files:
        raise ValueError("there are no shards to merge")
    seen_files: dict[Path, Path] = {}
    for path in files:
        key = path.resolve()
        if key in seen_files:
            raise ValueError(f"{path} is given twice")
        seen_files[key] = path
    owner: dict[str, Path] = {}
    samples: list[SampleResult] = []
    for path in files:
        found = load_report(path).samples
        for sample in found:
            other = owner.setdefault(sample.id, path)
            if other != path:
                raise ValueError(
                    f"{sample.id!r} is in both {other} and {path}, and each id belongs to one "
                    "shard. Merge the results of one split of one input"
                )
        samples.extend(found)
    if order is None:
        return Merged(Report(samples=samples))
    waiting: dict[str, deque[SampleResult]] = {}
    for sample in samples:
        waiting.setdefault(sample.id, deque()).append(sample)
    rows = Counter(order)
    for sample_id, queued in waiting.items():
        if len(queued) > rows[sample_id]:
            where = owner[sample_id]
            if not rows[sample_id]:
                problem = "which the input doesn't have"
            else:
                problem = f"more often than the input has rows for it, {len(queued)} times"
            raise ValueError(
                f"{where} holds results for {sample_id!r}, {problem}. Merge against the "
                "input the shards were graded from"
            )
    out: list[SampleResult] = []
    missing: dict[str, None] = {}
    for sample_id in order:
        lines = waiting.get(sample_id)
        if lines:
            out.append(lines.popleft())
        else:
            missing[sample_id] = None
    return Merged(Report(samples=out), list(missing))


def _plain(value: Any) -> Any:
    """A grader description without the parts that say how a shard ran."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items() if k not in _OPERATIONAL}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _graded_by(found: Mapping[str, Any]) -> Any:
    """The grader in a shard's manifest, as merge compares it."""
    return _plain(manifest.as_replica(found.get("grader")))


def merge_manifests(
    paths: Sequence[str | Path],
    report: Report,
    *,
    found: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """One manifest for the merged run, from the manifest next to each shard.

    The shards have to agree on the rubric, the grader and its judges, the prompts,
    the fence and the token estimator, or ValueError says where they differ. Judge
    addresses, cache counts and settings like ``concurrency`` that don't change an
    answer may differ, and are left out of the merged grader. A judge pool counts as
    the model it pools, so shards with pools of other sizes, or that model alone, may
    be merged. The outcomes and usage are counted again over ``report``, and
    ``shards`` lists each shard with its own manifest. ``found`` gives the manifests
    already read, in the order of ``paths``.
    """
    files = [Path(p) for p in paths]
    kept = [manifest.sidecar(p) for p in files]
    if found is None:
        found = read_manifests(files)
    _agree(files, found)
    first = found[0]
    out: dict[str, Any] = {}
    for key, value in first.items():
        if key in ("shard", "seconds", "options", "results", "usage"):
            continue
        if key in ("started", "finished"):
            times = [m[key] for m in found if isinstance(m.get(key), str)]
            if times:
                out[key] = min(times) if key == "started" else max(times)
        elif key == "grader":
            out[key] = _plain(value)
        elif key == "input":
            # kept only when every shard read the same file
            if all(m.get("input", {}).get("sha256") == value.get("sha256") for m in found):
                out[key] = value
        else:
            out[key] = value
    out["results"] = manifest.outcomes(report)
    usage = report.usage()
    if usage is not None:
        out["usage"] = usage
    shards = []
    for path, side, m in zip(files, kept, found, strict=True):
        entry: dict[str, Any] = {"results": str(path), "manifest": str(side)}
        for key in ("shard", "started", "finished", "seconds", "options"):
            if key in m:
                entry[key] = m[key]
        shards.append(entry)
    out["shards"] = shards
    return out


def read_manifests(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """The manifest next to each results file, ValueError when one has none."""
    out = []
    for path in paths:
        side = manifest.sidecar(path)
        if not side.is_file():
            raise ValueError(
                f"a merged manifest needs each shard's manifest, and {path} has none next "
                f"to it at {side}"
            )
        out.append(manifest.read(side))
    return out


def absent_shards(found: Sequence[Mapping[str, Any]]) -> list[str]:
    """The shards of the split the manifests name that none of them is, like ``3/4``."""
    splits = {parse_shard(str(m["shard"])) for m in found if m.get("shard") is not None}
    counts = {n for _, n in splits}
    if len(counts) != 1:
        return []
    n = counts.pop()
    return [f"{k}/{n}" for k in range(1, n + 1) if (k, n) not in splits]


def _agree(files: Sequence[Path], found: Sequence[Mapping[str, Any]]) -> None:
    """Raise ValueError unless the shards were graded the same way."""
    first, base = files[0], found[0]

    def differ(what: str, path: Path) -> ValueError:
        return ValueError(
            f"{first} and {path} were graded with other {what}, say their manifests, so "
            "their scores don't mean the same thing. Grade every shard alike, or merge "
            "without --manifest"
        )

    def rubric(m: Mapping[str, Any]) -> Any:
        found = m.get("rubric")
        return found.get("fingerprint") if isinstance(found, Mapping) else None

    for path, m in zip(files[1:], found[1:], strict=True):
        if rubric(m) != rubric(base):
            raise differ("rubrics", path)
        # a pool counts as the model it pools, however many servers it had
        if _graded_by(m) != _graded_by(base):
            raise differ("graders or judges", path)
        if not manifest.same_prompts(m.get("prompts", ""), base.get("prompts", "")):
            raise differ("prompts", path)
        if m.get("fence", "plain") != base.get("fence", "plain"):
            raise differ("fences", path)
        # manifests before 0.4.1 don't say, and those runs all used v1
        if m.get("tokens", "v1") != base.get("tokens", "v1"):
            raise differ("token estimators", path)
    splits: dict[tuple[int, int], Path] = {}
    counts = set()
    for path, m in zip(files, found, strict=True):
        if m.get("shard") is None:
            continue
        shard = parse_shard(str(m["shard"]))
        counts.add(shard[1])
        if shard in splits:
            raise ValueError(f"{splits[shard]} and {path} are both shard {shard[0]}/{shard[1]}")
        splits[shard] = path
    if len(counts) > 1:
        sizes = ", ".join(str(n) for n in sorted(counts))
        raise ValueError(f"the shards come from splits into {sizes}, merge one split at a time")
