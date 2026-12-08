"""How well does the MAST rubric agree with the MAST annotations?

MAST, from Cemri et al. 2025, "Why Do Multi-Agent LLM Systems Fail?"
(https://arxiv.org/abs/2503.13657), sorts what goes wrong in multi agent runs into
fourteen failure modes, and tessera's ``mast_rubric`` asks a judge about each. This
script grades the MAST traces with that rubric and compares the judge with the labels,
mode by mode.

The data is on Hugging Face, as two JSON files that each hold one array.

    https://huggingface.co/datasets/mcemri/MAST-Data (once mcemri/MAD)
    https://github.com/multi-agent-systems-failure-taxonomy/MAST

MAD_full_dataset.json holds 1642 traces from seven frameworks, like this.

    {"mas_name": "ChatDev", "llm_name": "...", "benchmark_name": "ProgramDev",
     "trace_id": 0,
     "trace": {"key": "...", "index": 0, "trajectory": "<the log>"},
     "mast_annotation": {"1.1": 0, "1.2": 1, ..., "3.3": 0}}

A label is 1 when the mode is present, 0 when not, and null when it is missing, and a
missing label is left out. The dataset card says these labels come from an LLM
annotator that was checked against people, not from people.

MAD_human_labelled_dataset.json holds 19 traces, each labelled by three people.

    {"round": "Round 1", "mas_name": "AG2", "benchmark_name": "GSM-Plus", "trace_id": 2,
     "trace": "<the log>",
     "annotations": [{"failure mode": "1.1 Disobey Task Specification\\n\\n<definition>",
                      "annotator_1": true, "annotator_2": false, "annotator_3": true},
                     ...]}

Each round used a draft of the taxonomy whose codes mean other things, so only rows
labelled with the fourteen codes of the final one are kept, 4 of the 19 when this was
written, and a mode counts as present when most of the people said so. A file of JSON
lines holding either kind of row works too.

A trace is the framework's own log as text. When it is JSON with a list of chat
messages under ``trajectory``, as AG2 runs are, each message is a step by the agent it
names. Anything else, ChatDev and Magentic logs say, is cut into steps of whole lines.
Steps are kept to about ``--step-tokens`` tokens, so the judge reads all of a long
trace, window by window. An N/A from the judge counts as the mode not found.

    python benchmarks/mast.py -j ollama:qwen3:4b
    python benchmarks/mast.py -j ollama:qwen3:4b -d MAD_human_labelled_dataset.json --download
    python benchmarks/mast.py -j vllm:Qwen/Qwen3-4B-Instruct-2507 -d MAD_full_dataset.json \\
        --limit 100 --early-exit -o mast.md

``--download`` fetches the file named by ``--data`` from Hugging Face with urllib when it
isn't there yet. The full file is about 200 MB.

The sample data is a few short traces made up by hand in the format of the full file.
It is enough to see the script work and says nothing about any judge.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import sys
import time
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tessera import Logprob, PerCriterion, Verdict
from tessera.agents import Role, Step, Trajectory
from tessera.agents.adapters import text_of
from tessera.agents.mast import MODES, mast_rubric
from tessera.graders import Grader
from tessera.judges import from_spec
from tessera.metrics import cohen_kappa
from tessera.profiles import tune
from tessera.runner import Sample, evaluate
from tessera.tokens import estimate_tokens

HERE = Path(__file__).parent
URL = "https://huggingface.co/datasets/mcemri/MAST-Data/resolve/main/{name}"
FILES = ("MAD_full_dataset.json", "MAD_human_labelled_dataset.json")
GRADERS: dict[str, type[Grader]] = {"per-criterion": PerCriterion, "logprob": Logprob}
# "1.1" in the data is FM-1.1 in tessera
CODES = {mode.code.removeprefix("FM-"): mode for mode in MODES}
# a step shows at most this many tokens of its text when the run is graded
STEP_LIMIT = 300


def criterion_id(code: str) -> str:
    return "fm-" + code.replace(".", "-")


@dataclass
class Trace:
    id: str
    run: Trajectory
    # criterion id to whether the mode is present
    labels: dict[str, bool]
    mas: str = ""


def read_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not all(isinstance(r, Mapping) for r in rows):
        raise ValueError(f"{path} should hold an array of objects or JSON lines")
    return [dict(r) for r in rows]


def labels_of(row: Mapping[str, Any], n: int) -> dict[str, bool] | None:
    """The row's labels by criterion id, None for a row from an earlier draft of the taxonomy."""
    found = row.get("mast_annotation")
    if isinstance(found, Mapping):
        return {criterion_id(c): bool(v) for c, v in found.items() if c in CODES and v is not None}
    annotations = row.get("annotations")
    if not isinstance(annotations, list):
        raise ValueError(f"row {n} has neither mast_annotation nor annotations")
    votes: dict[str, bool] = {}
    for item in annotations:
        head = str(item.get("failure mode", "")).split()
        said = [bool(v) for k, v in item.items() if k.startswith("annotator") and v is not None]
        if head and said:
            # present when most annotators said so
            votes[head[0]] = 2 * sum(said) > len(said)
    if set(votes) != set(CODES):
        return None
    return {criterion_id(c): v for c, v in votes.items()}


def pieces(text: str, tokens: int) -> list[str]:
    """``text`` cut into chunks of whole lines of about ``tokens`` tokens each."""
    out: list[str] = []
    chunk: list[str] = []
    used = 0
    for line in text.splitlines():
        parts = [line]
        cost = estimate_tokens(line)
        if cost > tokens:
            # a line longer than a step, a JSON blob say, is cut into slices
            width = max(1, len(line) * tokens // cost)
            parts = [line[i : i + width] for i in range(0, len(line), width)]
        for part in parts:
            cost = estimate_tokens(part) + 1
            if chunk and used + cost > tokens:
                out.append("\n".join(chunk))
                chunk, used = [], 0
            chunk.append(part)
            used += cost
    if chunk:
        out.append("\n".join(chunk))
    return [c for c in out if c.strip()]


def _task(data: Mapping[str, Any]) -> str | None:
    found = data.get("problem_statement", data.get("prompt", data.get("task")))
    if isinstance(found, list):
        found = "\n".join(str(x) for x in found)
    if not isinstance(found, str) or not found.strip():
        return None
    return found.strip()


ROLES: dict[str, Role] = {"system": "system", "user": "user", "assistant": "assistant"}


def _message_steps(message: Mapping[str, Any], tokens: int) -> list[Step]:
    """A chat message as one step, or several when it is long. A message that names
    its sender is a turn by that agent, whatever its role says."""
    name = message.get("name")
    agent = name if isinstance(name, str) and name else None
    role: Role = "assistant"
    if agent is None:
        role = ROLES.get(str(message.get("role", "")).lower(), "assistant")
    content = text_of(message.get("content"))
    return [Step(role=role, agent=agent, content=c) for c in pieces(content, tokens) or [""]]


def to_trajectory(trace: Any, tokens: int = 250) -> Trajectory:
    """One MAST trace as a run, see the module docstring."""
    if isinstance(trace, Mapping):
        trace = trace.get("trajectory", "")
    text = trace if isinstance(trace, str) else json.dumps(trace, ensure_ascii=False)
    data: Any = None
    if text.lstrip().startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
    if isinstance(data, Mapping):
        task = _task(data)
        body = data.get("trajectory", data.get("content"))
        if isinstance(body, list) and body and all(isinstance(m, Mapping) for m in body):
            steps = [s for m in body for s in _message_steps(m, tokens)]
            return Trajectory(steps=steps, task=task)
        if isinstance(body, list):
            text = "\n".join(str(x) for x in body)
        elif isinstance(body, str):
            text = body
        return Trajectory(steps=_text_steps(text, tokens), task=task)
    return Trajectory(steps=_text_steps(text, tokens))


def _text_steps(text: str, tokens: int) -> list[Step]:
    return [Step(role="assistant", content=chunk) for chunk in pieces(text, tokens)]


def load(path: Path, tokens: int = 250, limit: int | None = None) -> tuple[list[Trace], int]:
    """The traces in ``path`` with their labels, and how many rows were left out."""
    traces: list[Trace] = []
    skipped = 0
    seen: set[str] = set()
    for n, row in enumerate(read_rows(path)):
        if limit is not None and len(traces) >= limit:
            break
        labels = labels_of(row, n)
        if not labels:
            skipped += 1
            continue
        run = to_trajectory(row.get("trace", ""), tokens)
        if not run.steps:
            skipped += 1
            continue
        sid = str(row.get("trace_id", n))
        if sid in seen:
            sid = f"{sid}-{n}"
        seen.add(sid)
        traces.append(Trace(sid, run, labels, str(row.get("mas_name", ""))))
    return traces, skipped


@dataclass
class Run:
    judge: str
    seconds: float
    # criterion id, and "all", to the judge's and the labels' answers
    pairs: dict[str, tuple[list[bool], list[bool]]] = field(default_factory=dict)
    # pairs the judge gave no answer for
    missed: dict[str, int] = field(default_factory=dict)


async def run_judge(spec: str, traces: Sequence[Trace], args: argparse.Namespace) -> Run:
    grader = GRADERS[args.grader](tune(from_spec(spec)), concurrency=args.concurrency)
    samples = [Sample(id=t.id, trajectory=t.run) for t in traces]
    started = time.perf_counter()
    report = await evaluate(
        samples, grader, rubric=mast_rubric(), parallel=args.parallel, early_exit=args.early_exit
    )
    run = Run(judge=spec, seconds=time.perf_counter() - started)
    results = {s.id: s.result for s in report.samples if s.result is not None}
    for trace in traces:
        result = results.get(trace.id)
        by_id = {r.id: r for r in result.criteria} if result is not None else {}
        for cid, present in trace.labels.items():
            found = by_id.get(cid)
            keys = (cid, "all")
            if found is None or found.verdict is Verdict.ERROR:
                for key in keys:
                    run.missed[key] = run.missed.get(key, 0) + 1
                continue
            # N/A means the mode doesn't apply, so it wasn't found
            said = found.verdict is Verdict.MET
            for key in keys:
                judge, human = run.pairs.setdefault(key, ([], []))
                judge.append(said)
                human.append(present)
    return run


@dataclass(frozen=True)
class Scores:
    n: int
    positives: int
    judge_positives: int
    accuracy: float
    f1: float
    kappa: float


def scores(judge: Sequence[bool], human: Sequence[bool]) -> Scores:
    n = len(judge)
    if not n:
        return Scores(0, 0, 0, math.nan, math.nan, math.nan)
    hits = sum(j and h for j, h in zip(judge, human, strict=True))
    agree = sum(j == h for j, h in zip(judge, human, strict=True))
    said, truth = sum(judge), sum(human)
    return Scores(
        n=n,
        positives=truth,
        judge_positives=said,
        accuracy=agree / n,
        f1=2 * hits / (said + truth) if said + truth else math.nan,
        kappa=cohen_kappa(list(judge), list(human)),
    )


def _f(value: float, digits: int = 2) -> str:
    return "" if math.isnan(value) else f"{value:.{digits}f}"


def report(runs: Sequence[Run], traces: Sequence[Trace], skipped: int, source: str) -> str:
    pairs = sum(len(t.labels) for t in traces)
    out = [
        "# MAST agreement",
        "",
        f"{len(traces)} traces and {pairs} labelled pairs from {source}.",
    ]
    if skipped:
        out.append(
            f"{skipped} rows were left out, labelled with an earlier draft of the "
            "taxonomy or holding no labels or no trace."
        )
    out += [
        "",
        "| judge | n | accuracy | F1 | kappa | judge positives | positives | missed | seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        s = scores(*run.pairs.get("all", ([], [])))
        out.append(
            f"| {run.judge} | {s.n} | {_f(s.accuracy)} | {_f(s.f1)} | {_f(s.kappa)} "
            f"| {s.judge_positives} | {s.positives} | {run.missed.get('all', 0)} "
            f"| {run.seconds:.1f} |"
        )
    for run in runs:
        out += [
            "",
            f"## {run.judge}",
            "",
            "| mode | name | n | positives | judge positives | accuracy | F1 | kappa |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        rows = [(m.code, m.name, criterion_id(c)) for c, m in CODES.items()]
        for code, name, key in [*rows, ("overall", "", "all")]:
            s = scores(*run.pairs.get(key, ([], [])))
            out.append(
                f"| {code} | {name} | {s.n} | {s.positives} | {s.judge_positives} "
                f"| {_f(s.accuracy)} | {_f(s.f1)} | {_f(s.kappa)} |"
            )
    return "\n".join(out) + "\n"


def download(path: Path) -> None:
    """Fetch ``path`` from the MAST dataset on Hugging Face unless it is already there."""
    if path.name not in FILES:
        raise ValueError(f"--download fetches {' or '.join(FILES)}, name --data after one")
    if path.exists():
        return
    url = URL.format(name=path.name)
    print(f"fetching {url}", file=sys.stderr)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    part.replace(path)


def _step_tokens(value: str) -> int:
    tokens = int(value)
    if not 20 <= tokens <= STEP_LIMIT:
        raise argparse.ArgumentTypeError(f"should be from 20 to {STEP_LIMIT}")
    return tokens


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-j", "--judge", action="append", required=True, help="judge spec, repeat it"
    )
    parser.add_argument("-d", "--data", type=Path, default=HERE / "data" / "mast_sample.json")
    parser.add_argument("-g", "--grader", choices=sorted(GRADERS), default="per-criterion")
    parser.add_argument("--download", action="store_true", help="fetch --data when it is missing")
    parser.add_argument("--limit", type=int, help="grade only the first this many traces")
    parser.add_argument(
        "--step-tokens", type=_step_tokens, default=250, help="about how long a step is"
    )
    parser.add_argument(
        "--early-exit", action="store_true", help="stop asking once a window settles a mode"
    )
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("-o", "--output", type=Path, help="write the report here")
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> str:
    args = parse_args(argv)
    if args.download:
        download(args.data)
    traces, skipped = load(args.data, args.step_tokens, args.limit)
    if not traces:
        raise ValueError(f"no labelled traces in {args.data}")
    # one judge at a time, so the timings aren't fighting over the same machine
    runs = [await run_judge(spec, traces, args) for spec in args.judge]
    text = report(runs, traces, skipped, args.data.name)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    return text


def _cli(argv: Any = None) -> None:
    print(asyncio.run(main(argv)), end="")


if __name__ == "__main__":
    _cli()
