"""Command line entry point, ``tessera grade`` and ``tessera validate``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from tessera import presets
from tessera.cache import Cache, CachedJudge
from tessera.errors import TesseraError
from tessera.graders import Batched, Grader, Holistic, Jury, PerCriterion
from tessera.judges import FunctionJudge, Judge, from_spec
from tessera.results import GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.runner import evaluate, load_samples

GRADERS: dict[str, type[Grader]] = {
    "per-criterion": PerCriterion,
    "batched": Batched,
    "holistic": Holistic,
}

_MARKS = {Verdict.MET: "met", Verdict.UNMET: "unmet", Verdict.NA: "n/a", Verdict.ERROR: "error"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tessera", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    grade = sub.add_parser("grade", help="grade one response or a jsonl file of them")
    grade.add_argument("rubric", help="rubric file, yaml, json or toml, or preset:NAME")
    source = grade.add_mutually_exclusive_group(required=True)
    source.add_argument("-r", "--response", help="response text, or - to read stdin")
    source.add_argument("-i", "--input", type=Path, help="jsonl file with one sample per line")
    grade.add_argument("-q", "--query", help="the question the response answers")
    grade.add_argument(
        "-j",
        "--judge",
        action="append",
        help="judge spec, like ollama:qwen3:4b, repeat it to have several judges vote",
    )
    grade.add_argument("-g", "--grader", choices=sorted(GRADERS), default="per-criterion")
    grade.add_argument("-o", "--output", type=Path, help="write per sample results here")
    grade.add_argument("--context-window", type=int)
    grade.add_argument("--concurrency", type=int, default=4)
    grade.add_argument("--parallel", type=int, default=4, help="samples in flight at once")
    grade.add_argument("--cache", type=Path, help="sqlite file to cache judge replies in")
    grade.add_argument("--json", action="store_true", help="print the result as json")
    grade.add_argument(
        "--min-score",
        type=float,
        help="exit with status 1 when the score, or the mean over a file, is below this",
    )

    sub.add_parser("mcp", help="run an MCP server over stdio, needs the mcp extra")

    shown = sub.add_parser("presets", help="list the preset rubrics, or print one")
    shown.add_argument("name", nargs="?", help="print this preset as yaml")

    validate = sub.add_parser("validate", help="load a rubric and show what tessera sees")
    validate.add_argument("rubric", help="rubric file or preset:NAME")
    return parser


def _no_judge(messages: object) -> str:
    raise TesseraError("this rubric needs a judge, pass --judge")


def make_grader(args: argparse.Namespace) -> Grader:
    # a rubric made only of checks never calls the judge, so a stub is enough
    judges: list[Judge] = [from_spec(j) for j in args.judge or []] or [
        FunctionJudge(_no_judge, "none")
    ]
    if args.cache:
        cache = Cache(args.cache)
        judges = [CachedJudge(j, cache) for j in judges]
    cls = GRADERS[args.grader]
    graders = [
        cls(j, concurrency=args.concurrency, context_window=args.context_window) for j in judges
    ]
    return graders[0] if len(graders) == 1 else Jury(graders, concurrency=args.concurrency)


def print_result(result: GradeResult, out: TextIO) -> None:
    for r in result.criteria:
        weight = f"{r.weight:+g}"
        print(f"  {_MARKS[r.verdict]:<6} {weight:>4}  {r.requirement}", file=out)
        if r.reason and r.verdict is not Verdict.MET:
            print(f"                {r.reason}", file=out)
    if result.level is not None:
        print(f"  level {result.level:g}, {result.reason}", file=out)
    line = f"score {result.score:.3f}"
    if result.coverage < 1:
        line += f", coverage {result.coverage:.0%}"
    if result.gated:
        line += ", gated by a critical criterion"
    if result.truncated:
        line += ", response was truncated to fit"
    print(line, file=out)


async def run_grade(args: argparse.Namespace, out: TextIO) -> int:
    rubric = Rubric.load(args.rubric)
    needs_judge = any(c.check is None for c in rubric.criteria)
    if args.input:
        if needs_judge and not args.judge:
            raise TesseraError("this rubric needs a judge, pass --judge")
        grader = make_grader(args)
        samples = load_samples(args.input)
        report = await evaluate(samples, grader, rubric=rubric, parallel=args.parallel)
        if args.output:
            report.to_jsonl(args.output)
        print(json.dumps(report.summary(), indent=2), file=out)
        return _below(report.mean if report.scored else 0.0, args.min_score)

    if needs_judge and not args.judge:
        raise TesseraError("this rubric needs a judge, pass --judge")
    response = sys.stdin.read() if args.response == "-" else args.response
    result = await make_grader(args).grade(rubric, response, query=args.query)
    if args.json:
        print(result.model_dump_json(indent=2), file=out)
    else:
        print_result(result, out)
    if args.output:
        args.output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return _below(result.score, args.min_score)


def _below(score: float, threshold: float | None) -> int:
    if threshold is None or score >= threshold:
        return 0
    print(f"tessera: score {score:.3f} is below {threshold:g}", file=sys.stderr)
    return 1


def run_validate(args: argparse.Namespace, out: TextIO) -> int:
    rubric = Rubric.load(args.rubric)
    checks = sum(1 for c in rubric.criteria if c.check is not None)
    print(f"{len(rubric)} criteria, max score {rubric.max_score:g}", file=out)
    print(f"{len(rubric.penalties)} penalties, {checks} checks", file=out)
    for c in rubric.criteria:
        flags = [
            name
            for name, on in (
                ("critical", c.critical),
                ("n/a ok", c.allow_na),
                (f"scale {c.scale.low}-{c.scale.high}" if c.scale else "", c.scale is not None),
                (f"check {c.check.type}" if c.check else "", c.check is not None),
            )
            if on
        ]
        extra = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  {c.weight:+g}  {c.id}{extra}", file=out)
    return 0


def run_presets(args: argparse.Namespace, out: TextIO) -> int:
    if args.name:
        try:
            out.write(presets.text(args.name))
        except KeyError as exc:
            raise TesseraError(exc.args[0]) from exc
        return 0
    found = presets.describe()
    width = max(len(name) for name in found)
    for name, about in found.items():
        print(f"{name:<{width}}  {about}", file=out)
    return 0


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    stream = out or sys.stdout
    try:
        if args.command == "validate":
            return run_validate(args, stream)
        if args.command == "presets":
            return run_presets(args, stream)
        if args.command == "mcp":
            from tessera.server import main as serve

            serve()
            return 0
        return asyncio.run(run_grade(args, stream))
    except (TesseraError, ValueError, FileNotFoundError) as exc:
        print(f"tessera: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
