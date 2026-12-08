"""A record of how a run was made, kept next to its results.

Two runs can only be compared when they were graded the same way. The manifest
says what that way was: tessera's version, the grader and its settings, which
judges it called and where, fingerprints of the rubric, the prompt templates and
the input file, the fence when one was on, the git commit of the folder the run
started in, the token estimator, the plugins it used, timing, and what went wrong
how often. It never holds API keys, headers or the text that was graded, and judge
addresses are cut down to their scheme and host.

``tessera grade --manifest`` writes one, :func:`build` makes one in code.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from tessera import plugins, tokens

if TYPE_CHECKING:
    from tessera.fence import Fence
    from tessera.graders.base import Grader
    from tessera.rubric import Rubric
    from tessera.runner import Report, Tally

FORMAT = 1
# modules whose upper case constants hold prompt templates, or text that goes into one
_TEMPLATES = (
    "tessera.prompts",
    "tessera.pairwise",
    "tessera.grounding",
    "tessera.mqm",
    "tessera.graders.guardian",
    "tessera.agents.steps",
    "tessera.agents.blame",
    "tessera.agents.mast",
)
# the text a fence adds, counted only when the fence is on so plain runs keep their value
_FENCE_TEMPLATES = ("tessera.fence",)
# older prompts fingerprints whose graders send the same prompts as a newer one, when
# only text no grader sends changed. each maps to the one it is the same as
_SAME_PROMPTS = {
    # 0.4.1 plain. after it only blame gained WINDOW_USER
    "1b55f17125400cb7596fa588e7ba81959cf3ed82683976268a2d002b398e1d71": (
        "479a4a03f0959b5f7ab65983c20168c36a3f1c94fd5e7b6ecb78db9f4e195c8c"
    ),
}


def now() -> str:
    """The time in UTC, as the manifest writes it."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompts_fingerprint(*, fence: Fence = "plain") -> str:
    """sha256 over every prompt template tessera ships, so a template change shows.

    With ``fence="nonce"`` it covers the text the fence adds as well, see
    :mod:`tessera.fence`.
    """
    import importlib

    found: list[tuple[str, str]] = []
    names = _TEMPLATES if fence == "plain" else (*_TEMPLATES, *_FENCE_TEMPLATES)
    for name in names:
        module = importlib.import_module(name)
        for key, value in vars(module).items():
            if not key.isupper():
                continue
            # sets are left out, their order changes from one process to the next
            if isinstance(value, str):
                found.append((f"{name}.{key}", value))
            elif isinstance(value, (tuple, dict)):
                found.append((f"{name}.{key}", repr(value)))
    return _sha(json.dumps(sorted(found), ensure_ascii=False).encode("utf-8"))


def _newest(fingerprint: str) -> str:
    # follows the table along, so an entry can point at one that later got its own
    for _ in range(len(_SAME_PROMPTS)):
        fingerprint = _SAME_PROMPTS.get(fingerprint, fingerprint)
    return fingerprint


def same_prompts(a: str, b: str) -> bool:
    """True when two prompts fingerprints stand for the same prompts sent to judges.

    Equal ones do, and so do the fingerprints of releases that changed only text no
    grader sends, like 0.4.1's plain one and the current plain one.
    """
    if not (isinstance(a, str) and isinstance(b, str)):
        # a manifest edited by hand can hold anything there
        return a == b
    return _newest(a) == _newest(b)


def file_fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def endpoint(url: str | None) -> str | None:
    """Scheme, host and port of ``url``, nothing that could hold a secret."""
    if not url:
        return None
    parts = urlsplit(url)
    if not parts.scheme or not parts.hostname:
        return None
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname}{port}"


def describe_judge(judge: Any) -> dict[str, Any]:
    """What kind of judge, which model and where, never keys or headers."""
    from tessera.cache import CachedJudge, judge_identity

    if isinstance(judge, CachedJudge):
        inner = describe_judge(judge.judge)
        inner["cache"] = {
            "hits": judge.hits,
            "misses": judge.misses,
            "key_version": judge.key_version,
        }
        return inner
    from tessera.judges.base import MAX_WRAPPERS, JudgeWrapper

    wrappers: list[str] = []
    while isinstance(judge, JudgeWrapper) and not isinstance(judge, CachedJudge):
        if len(wrappers) == MAX_WRAPPERS:
            break
        wrappers.append(type(judge).__name__)
        judge = judge.judge
    if wrappers:
        # the judge underneath says what answers, the wrappers what was done around it
        if isinstance(judge, JudgeWrapper) and not isinstance(judge, CachedJudge):
            # wrapped deeper than anyone would, likely around itself, so stop here
            inner = {"type": type(judge).__name__, "name": getattr(judge, "name", None)}
        else:
            inner = describe_judge(judge)
        inner["wrappers"] = [*wrappers, *inner.get("wrappers", [])]
        return inner
    out: dict[str, Any] = {"type": type(judge).__name__, "name": getattr(judge, "name", None)}
    model = getattr(judge, "model", None)
    if model and model != out["name"]:
        out["model"] = model
    where = endpoint(getattr(judge, "base_url", None))
    if where:
        out["endpoint"] = where
    settings = {k: v for k, v in judge_identity(judge).items() if k != "base_url"}
    if settings:
        out["settings"] = settings
    window = getattr(judge, "context_window", None)
    if isinstance(window, int):
        out["context_window"] = window
    limiter = judge.limiter() if callable(getattr(judge, "limiter", None)) else None
    if limiter is not None:
        out["max_in_flight"] = limiter.limit
    breaker = getattr(judge, "breaker", None)
    if breaker is not None:
        out["circuit_breaker"] = {"failures": breaker.failures, "cooldown": breaker.cooldown}
    from tessera.judges.pool import JudgePool

    if isinstance(judge, JudgePool):
        # where each replica was and how many calls it took
        out["replicas"] = [
            {**describe_judge(replica), "calls": calls}
            for replica, calls in zip(judge.replicas, judge.calls, strict=True)
        ]
    return out


def as_replica(value: Any) -> Any:
    """``value``, a judge or grader description or a list of them, with each judge pool
    described as its first replica, without the replica's address and calls.

    The replicas of a pool answer as one model, so comparing descriptions this way
    finds a pool the same as a pool of that model on other servers, or as the model
    on its own.
    """
    if isinstance(value, Mapping):
        replicas = value.get("replicas")
        if isinstance(replicas, list) and replicas and isinstance(replicas[0], Mapping):
            first = {k: v for k, v in replicas[0].items() if k not in ("endpoint", "calls")}
            # a cache or wrappers around the pool sit around the model it pools
            if "cache" in value:
                first["cache"] = value["cache"]
            outer = value.get("wrappers")
            if isinstance(outer, list) and outer:
                first["wrappers"] = [*outer, *first.get("wrappers", [])]
            return as_replica(first)
        return {k: as_replica(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_replica(v) for v in value]
    return value


def describe_grader(grader: Grader) -> dict[str, Any]:
    """The grader's class and the settings that change what it does."""
    out: dict[str, Any] = {"type": type(grader).__name__}
    for name in (
        "concurrency",
        "temperature",
        "max_tokens",
        "context_window",
        "retries",
        "on_error",
        "fit",
        "method",
        "weights",
        "thresholds",
        "rounds",
        "stop_early",
        "max_criteria",
        "top_logprobs",
        "quorum",
        "timeout",
        "confidence",
        "panels",
        "refit",
        "constrain",
    ):
        value = getattr(grader, name, None)
        if value is not None:
            out[name] = value
    if "thresholds" in out:
        # a cascade stage that never settles has math.inf, written as null
        out["thresholds"] = [_finite(t) for t in out["thresholds"]]
    abstain = getattr(grader, "abstain", None)
    if isinstance(abstain, (int, float)):
        out["abstain"] = _finite(abstain)
    if getattr(grader, "escalate_unscored", False) is True:
        out["escalate_unscored"] = True
    calibrator = getattr(grader, "calibrator", None)
    if calibrator is not None:
        out["calibrator"] = describe_calibrator(calibrator)
    fence = getattr(grader, "fence", "plain")
    if fence != "plain":
        # only when on, so a plain grader is described as it always was
        out["fence"] = fence
    members = next(
        (getattr(grader, n) for n in ("jurors", "stages", "debaters") if hasattr(grader, n)),
        None,
    )
    if members is not None:
        out["members"] = [describe_grader(m) for m in members]
    else:
        out["judge"] = describe_judge(grader.judge)
    return out


def describe_calibrator(calibrator: Any) -> dict[str, Any]:
    """A PlattScaler's two numbers, or the name of any other calibrator."""
    from tessera.metrics.calibration import PlattScaler

    if isinstance(calibrator, PlattScaler):
        return {"type": "PlattScaler", "a": calibrator.a, "b": calibrator.b}
    name = getattr(calibrator, "__qualname__", None) or type(calibrator).__qualname__
    return {"type": name}


def _finite(value: Any) -> Any:
    """``value``, or None for a float json can't hold, so the file stays strict json."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def git_state(start: str | Path | None = None) -> dict[str, str] | None:
    """The commit and branch of the repository around ``start``, read from ``.git``.

    Reads the files, it doesn't run git, so there's no telling whether the tree has
    uncommitted changes. None outside a repository.
    """
    here = Path(start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        dot = folder / ".git"
        if dot.is_file():
            # a worktree or submodule points at its real git folder
            text = dot.read_text(encoding="utf-8", errors="replace").strip()
            if not text.startswith("gitdir:"):
                return None
            dot = (folder / text.removeprefix("gitdir:").strip()).resolve()
        if dot.is_dir():
            return _read_head(dot)
    return None


def _read_head(git: Path) -> dict[str, str] | None:
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return {"commit": head}
    ref = head.removeprefix("ref:").strip()
    out = {"branch": ref.removeprefix("refs/heads/")}
    # a worktree keeps its refs in the main repository
    common = git
    if (git / "commondir").is_file():
        common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
    for root in (git, common):
        loose = root / ref
        if loose.is_file():
            out["commit"] = loose.read_text(encoding="utf-8").strip()
            return out
        packed = root / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                sha, _, name = line.partition(" ")
                if name.strip() == ref:
                    out["commit"] = sha
                    return out
    return out


def _kind(error: str) -> str:
    return error.split(", ", 1)[0][:80]


def outcomes(report: Report) -> dict[str, Any]:
    """How the samples came out, with errors counted by kind."""
    samples = Counter(_kind(s.error) for s in report.samples if s.error)
    criteria = Counter(
        _kind(r.error)
        for s in report.samples
        if s.result is not None
        for r in s.result.criteria
        if r.error
    )
    out: dict[str, Any] = {
        "samples": len(report.samples),
        "graded": len(report.scored),
        "failed": len(report.failed),
        "incomplete": len(report.incomplete),
    }
    if samples:
        out["sample_errors"] = dict(samples.most_common())
    if criteria:
        out["criterion_errors"] = dict(criteria.most_common())
    return out


def build(
    *,
    grader: Grader | None = None,
    rubric: Rubric | None = None,
    rubric_source: str | None = None,
    input_path: str | Path | None = None,
    report: Report | Tally | None = None,
    started: str | None = None,
    finished: str | None = None,
    seconds: float | None = None,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A manifest for a run, every part optional."""
    from tessera import __version__

    out: dict[str, Any] = {
        "format": FORMAT,
        "tessera": __version__,
        "python": platform.python_version(),
        "platform": sys.platform,
    }
    if started:
        out["started"] = started
    if finished:
        out["finished"] = finished
    if seconds is not None:
        out["seconds"] = round(seconds, 3)
    if options:
        out["options"] = dict(options)
    if grader is not None:
        out["grader"] = describe_grader(grader)
    if rubric is not None:
        out["rubric"] = {"fingerprint": rubric.fingerprint(), "criteria": len(rubric.criteria)}
        if rubric_source:
            out["rubric"]["source"] = rubric_source
    # a panel and its members use the same fence, so the grader's own says it
    fence: Fence = getattr(grader, "fence", "plain") if grader is not None else "plain"
    out["prompts"] = prompts_fingerprint(fence=fence)
    if fence != "plain":
        out["fence"] = fence
    out["tokens"] = tokens.estimator_name()
    used = plugins.used()
    if used:
        # a plugin's code is part of how the run was graded
        out["plugins"] = used
    if input_path is not None:
        out["input"] = {"path": str(input_path), "sha256": file_fingerprint(input_path)}
    git = git_state()
    if git:
        out["git"] = git
    if report is not None:
        # a tally from a streamed run counts the same things as it goes
        out["results"] = report.outcomes() if hasattr(report, "outcomes") else outcomes(report)
        usage = report.usage()
        if usage is not None:
            out["usage"] = usage
    return out


def write(path: str | Path, manifest: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")


def read(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a manifest")
    return data


def sidecar(results: str | Path) -> Path:
    """Where the manifest for a results file goes, ``runs/a.jsonl.manifest.json``."""
    target = Path(results)
    return target.with_name(target.name + ".manifest.json")
