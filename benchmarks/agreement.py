"""How well do small judges agree with people on your criteria?

Point it at a jsonl file where each line has a ``response``, an optional ``query``
and ``labels``, a mapping from criterion text to whether a person said it was met.
Every judge grades every labelled criterion and the script prints a markdown report.

    python benchmarks/agreement.py -j ollama:qwen3:4b -j ollama:gemma3:4b
    python benchmarks/agreement.py -j vllm:Qwen/Qwen3-4B-Instruct-2507 -g logprob -o report.md
    python benchmarks/agreement.py -j laya:auto -j jev:jev-latest

Decision models always use the Decision grader, ``-g`` picks the grader for the rest.

The sample data is a handful of support replies labelled by hand. It is enough to
see the script work and to spot a judge that says yes to everything, not enough to
rank judges. Use a few hundred labels of your own for that.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tessera import (
    Batched,
    Criterion,
    Decision,
    GradeResult,
    Logprob,
    PerCriterion,
    Rubric,
    Verdict,
)
from tessera.graders import Grader
from tessera.judges import from_spec, is_decision_spec
from tessera.metrics import (
    Agreement,
    agreement_by_criterion,
    brier,
    cohen_kappa,
    expected_calibration_error,
    wilson,
)
from tessera.profiles import tune
from tessera.runner import Sample, evaluate

HERE = Path(__file__).parent
GRADERS: dict[str, type[Grader]] = {
    "per-criterion": PerCriterion,
    "batched": Batched,
    "logprob": Logprob,
}


@dataclass
class Row:
    id: str
    response: str
    query: str | None
    labels: dict[str, bool]


def load(path: Path) -> tuple[list[Row], dict[str, Criterion]]:
    rows: list[Row] = []
    criteria: dict[str, Criterion] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        data = json.loads(line)
        labels = data.get("labels")
        if not isinstance(labels, Mapping) or not labels:
            raise ValueError(f"line {n} has no labels")
        for text in labels:
            if text not in criteria:
                criterion = Criterion(text)
                taken = {c.id for c in criteria.values()}
                # long criteria that start the same way would share a slug
                n_id, base = 2, criterion.id
                while criterion.id in taken:
                    criterion = Criterion(text, id=f"{base}-{n_id}")
                    n_id += 1
                criteria[text] = criterion
        rows.append(
            Row(
                id=str(data.get("id", n)),
                response=str(data["response"]),
                query=data.get("query"),
                labels={criteria[t].id: bool(v) for t, v in labels.items()},
            )
        )
    return rows, criteria


@dataclass
class Run:
    judge: str
    results: dict[str, GradeResult]
    seconds: float
    unanswered: int
    agreement: dict[str, Agreement]
    probs: list[float]
    truth: list[bool]


async def run_judge(
    spec: str, rows: Sequence[Row], criteria: Mapping[str, Criterion], args: argparse.Namespace
) -> Run:
    by_id = {c.id: c for c in criteria.values()}
    grader: Grader
    if is_decision_spec(spec):
        grader = Decision(spec, concurrency=args.concurrency)
    else:
        grader = GRADERS[args.grader](tune(from_spec(spec)), concurrency=args.concurrency)
    samples = [
        Sample(
            id=row.id,
            response=row.response,
            query=row.query,
            rubric=Rubric([by_id[c] for c in row.labels]),
        )
        for row in rows
    ]
    started = time.perf_counter()
    report = await evaluate(samples, grader, parallel=args.parallel)
    seconds = time.perf_counter() - started
    results = {s.id: s.result for s in report.samples if s.result is not None}
    labels = {row.id: row.labels for row in rows}
    unanswered = sum(len(row.labels) for row in rows if row.id not in results)
    probs: list[float] = []
    truth: list[bool] = []
    for sample_id, result in results.items():
        for r in result.criteria:
            if r.verdict not in (Verdict.MET, Verdict.UNMET):
                unanswered += 1
            elif r.value is not None and 0 < r.value < 1:
                # only graders that read token probabilities give values in between
                probs.append(r.value)
                truth.append(labels[sample_id][r.id])
    return Run(
        judge=spec,
        results=results,
        seconds=seconds,
        unanswered=unanswered,
        agreement=agreement_by_criterion(results, labels),
        probs=probs,
        truth=truth,
    )


def _f(value: float, digits: int = 2) -> str:
    return "" if math.isnan(value) else f"{value:.{digits}f}"


def _verdicts(run: Run) -> dict[tuple[str, str], bool]:
    return {
        (sample, r.id): r.verdict is Verdict.MET
        for sample, result in run.results.items()
        for r in result.criteria
        if r.verdict in (Verdict.MET, Verdict.UNMET)
    }


def report(runs: Sequence[Run], criteria: Mapping[str, Criterion], pairs: int) -> str:
    out = ["# Judge agreement", "", f"{pairs} labelled pairs.", ""]
    out += [
        "| judge | n | accuracy | 95% CI | kappa | says yes | people say yes | missed | seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        a = run.agreement.get("all")
        if a is None:
            out.append(f"| {run.judge} | 0 | | | | | | {run.unanswered} | {run.seconds:.1f} |")
            continue
        ci = wilson(round(a.accuracy * a.n), a.n)
        out.append(
            f"| {run.judge} | {a.n} | {_f(a.accuracy)} | {_f(ci.low)} to {_f(ci.high)} "
            f"| {_f(a.kappa)} | {_f(a.judge_yes)} | {_f(a.human_yes)} | {run.unanswered} "
            f"| {run.seconds:.1f} |"
        )

    calibrated = [r for r in runs if len(r.probs) >= 10]
    if calibrated:
        out += [
            "",
            "## Calibration",
            "",
            "| judge | n | ECE | Brier |",
            "| --- | ---: | ---: | ---: |",
        ]
        for run in calibrated:
            ece = expected_calibration_error(run.probs, run.truth, bins=5)
            score = brier(run.probs, run.truth)
            out.append(f"| {run.judge} | {len(run.probs)} | {_f(ece, 3)} | {_f(score, 3)} |")

    out += ["", "## By criterion", "", "Accuracy against people, kappa in brackets.", ""]
    out += ["| criterion | " + " | ".join(r.judge for r in runs) + " |"]
    out += ["| --- |" + " ---: |" * len(runs)]
    for c in criteria.values():
        cells = []
        for run in runs:
            a = run.agreement.get(c.id)
            cells.append(f"{_f(a.accuracy)} ({_f(a.kappa)})" if a else "")
        out.append(f"| {c.requirement} | " + " | ".join(cells) + " |")

    if len(runs) > 1:
        out += [
            "",
            "## Judges against each other",
            "",
            "Cohen's kappa on the pairs both answered.",
            "",
        ]
        out += ["| | " + " | ".join(r.judge for r in runs) + " |"]
        out += ["| --- |" + " ---: |" * len(runs)]
        verdicts = [_verdicts(r) for r in runs]
        for i, run in enumerate(runs):
            cells = []
            for j in range(len(runs)):
                shared = sorted(set(verdicts[i]) & set(verdicts[j]))
                if i == j or len(shared) < 2:
                    cells.append("")
                    continue
                a = [verdicts[i][k] for k in shared]
                b = [verdicts[j][k] for k in shared]
                cells.append(_f(cohen_kappa(a, b)))
            out.append(f"| {run.judge} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-j", "--judge", action="append", required=True, help="judge spec, repeat it"
    )
    parser.add_argument("-d", "--data", type=Path, default=HERE / "data" / "support_labels.jsonl")
    parser.add_argument("-g", "--grader", choices=sorted(GRADERS), default="per-criterion")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("-o", "--output", type=Path, help="write the report here")
    return parser.parse_args(argv)


async def main(argv: Sequence[str] | None = None) -> str:
    args = parse_args(argv)
    rows, criteria = load(args.data)
    pairs = sum(len(r.labels) for r in rows)
    # one judge at a time, so the timings aren't fighting over the same machine
    runs = [await run_judge(spec, rows, criteria, args) for spec in args.judge]
    text = report(runs, criteria, pairs)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    return text


def _cli(argv: Any = None) -> None:
    print(asyncio.run(main(argv)), end="")


if __name__ == "__main__":
    _cli()
