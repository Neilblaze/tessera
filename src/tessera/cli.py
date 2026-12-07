"""Command line entry point, ``tessera grade``, ``tessera report`` and friends."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO, cast

from tessera import presets
from tessera.cache import Cache, CachedJudge
from tessera.errors import TesseraError
from tessera.graders import Batched, Decision, Grader, Holistic, Jury, PerCriterion
from tessera.judges import FunctionJudge, Judge, decision_model, from_spec, is_decision_spec
from tessera.lint import lint
from tessera.results import GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.runner import UNEXPECTED, Report, Sample, SampleResult, evaluate, load_samples
from tessera.runs import compare_runs, delta, load_report
from tessera.scoring import ERROR_POLICIES, ErrorPolicy

GRADERS: dict[str, type[Grader]] = {
    "per-criterion": PerCriterion,
    "batched": Batched,
    "holistic": Holistic,
}

_MARKS = {Verdict.MET: "met", Verdict.UNMET: "unmet", Verdict.NA: "n/a", Verdict.ERROR: "error"}


def build_parser() -> argparse.ArgumentParser:
    # --traceback works before or after the command name
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--traceback",
        action="store_true",
        default=argparse.SUPPRESS,
        help="print the whole traceback when something goes wrong",
    )
    parser = argparse.ArgumentParser(prog="tessera", description=__doc__, parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    grade = sub.add_parser(
        "grade", parents=[common], help="grade one response or a jsonl file of them"
    )
    grade.add_argument("rubric", help="rubric file, yaml, json or toml, or preset:NAME")
    source = grade.add_mutually_exclusive_group(required=True)
    source.add_argument("-r", "--response", help="response text, or - to read stdin")
    source.add_argument("-i", "--input", type=Path, help="jsonl file with one sample per line")
    grade.add_argument("-q", "--query", help="the question the response answers")
    grade.add_argument(
        "-j",
        "--judge",
        action="append",
        help="judge spec, like ollama:qwen3:4b or jev:jev-latest, repeat it to have several "
        "judges vote",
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
    grade.add_argument(
        "--min-coverage",
        type=float,
        help="share of the rubric's weight that has to be graded, 0 to 1. Samples below it "
        "count as not graded, and the exit status is 1",
    )
    grade.add_argument(
        "--on-error",
        choices=ERROR_POLICIES,
        default="exclude",
        help="what a criterion the judge failed on does to the score, exclude leaves it out, "
        "fail counts it as failed, fail-critical does that only for critical ones",
    )
    grade.add_argument(
        "--row-rubrics",
        choices=ROW_RUBRICS,
        help="what to do with rows of --input that carry their own rubric. allow grades them "
        "with it, ignore grades every row with the rubric given here, error refuses the file. "
        "allow when not given, with a note on stderr",
    )

    sub.add_parser(
        "mcp", parents=[common], help="run an MCP server over stdio, needs the mcp extra"
    )

    report = sub.add_parser(
        "report", parents=[common], help="compare graded runs saved with grade -o, as markdown"
    )
    report.add_argument("runs", nargs="+", help="jsonl files, or name=file to pick the name")
    report.add_argument("-b", "--baseline", help="run to compare against, the first by default")
    report.add_argument("-t", "--title", default="Eval report")
    report.add_argument("-o", "--output", type=Path, help="write the markdown here")
    report.add_argument(
        "--fail-if-worse",
        action="store_true",
        help="exit with status 1 when a run is clearly worse than the baseline",
    )
    report.add_argument(
        "--min-coverage",
        type=float,
        help="count samples graded below this share of the rubric's weight as not graded",
    )
    report.add_argument(
        "--min-paired",
        type=int,
        help="exit with status 1 when a run shares fewer graded samples with the baseline",
    )

    shown = sub.add_parser(
        "presets", parents=[common], help="list the preset rubrics, or print one"
    )
    shown.add_argument("name", nargs="?", help="print this preset as yaml")

    linted = sub.add_parser(
        "lint", parents=[common], help="point out criteria a small judge may read two ways"
    )
    linted.add_argument("rubric", help="rubric file or preset:NAME")
    linted.add_argument("--strict", action="store_true", help="fail on notes as well as warnings")

    validate = sub.add_parser(
        "validate", parents=[common], help="load a rubric and show what tessera sees"
    )
    validate.add_argument("rubric", help="rubric file or preset:NAME")
    return parser


ROW_RUBRICS = ("allow", "ignore", "error")


def _no_judge(messages: object) -> str:
    raise TesseraError("this rubric needs a judge, pass --judge")


def make_grader(args: argparse.Namespace) -> Grader:
    cache = Cache(args.cache) if args.cache else None
    cls = GRADERS[args.grader]
    on_error = cast(ErrorPolicy, getattr(args, "on_error", "exclude"))
    graders: list[Grader] = []
    for spec in args.judge or []:
        # decision models get their own grader whatever --grader says
        if is_decision_spec(spec):
            model = decision_model(spec, cache=cache)
            graders.append(
                Decision(
                    model,
                    concurrency=args.concurrency,
                    context_window=args.context_window,
                    on_error=on_error,
                )
            )
            continue
        judge: Judge = from_spec(spec)
        if cache is not None:
            judge = CachedJudge(judge, cache)
        graders.append(
            cls(
                judge,
                concurrency=args.concurrency,
                context_window=args.context_window,
                on_error=on_error,
            )
        )
    if not graders:
        # a rubric made only of checks never calls the judge, so a stub is enough
        stub = FunctionJudge(_no_judge, "none")
        graders.append(
            cls(
                stub,
                concurrency=args.concurrency,
                context_window=args.context_window,
                on_error=on_error,
            )
        )
    if len(graders) == 1:
        return graders[0]
    return Jury(graders, concurrency=args.concurrency, on_error=on_error)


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


class Progress:
    """Writes each result as it lands, so a crash halfway keeps what was graded."""

    def __init__(self, total: int, path: Path | None, err: TextIO | None = None) -> None:
        self.total = total
        self.done = 0
        self.scores: list[float] = []
        self.err = err or sys.stderr
        self.handle = path.open("w", encoding="utf-8") if path else None
        self.live = self.err.isatty()

    def __call__(self, result: SampleResult) -> None:
        self.done += 1
        if result.score is not None:
            self.scores.append(result.score)
        if self.handle is not None:
            self.handle.write(result.model_dump_json(exclude_none=True) + "\n")
            self.handle.flush()
        if self.live:
            mean = sum(self.scores) / len(self.scores) if self.scores else 0.0
            print(f"\rgraded {self.done}/{self.total}, mean {mean:.3f}", end="", file=self.err)

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
        if self.live and self.done:
            print(file=self.err)


async def run_grade(args: argparse.Namespace, out: TextIO) -> int:
    if args.min_coverage is not None and not 0 <= args.min_coverage <= 1:
        raise ValueError("--min-coverage is a share of the criteria weight, between 0 and 1")
    rubric = Rubric.load(args.rubric)
    needs_judge = any(c.check is None for c in rubric.criteria)
    if args.input:
        if needs_judge and not args.judge:
            raise TesseraError("this rubric needs a judge, pass --judge")
        grader = make_grader(args)
        samples = _row_rubrics(load_samples(args.input), args.rubric, args.row_rubrics)
        progress = Progress(len(samples), args.output)
        try:
            report = await evaluate(
                samples,
                grader,
                rubric=rubric,
                parallel=args.parallel,
                on_result=progress,
                min_coverage=args.min_coverage,
            )
        finally:
            progress.close()
        if args.output:
            # rewrite in input order now that everything is in
            report.to_jsonl(args.output)
        print(json.dumps(finite(report.summary()), indent=2), file=out)
        _warn_ungraded(report)
        code = _below(report.mean if report.scored else 0.0, args.min_score)
        code = max(code, _short_of_coverage(report, args.min_coverage))
        return max(code, _crashed(report))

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
    code = _below(result.score, args.min_score)
    if args.min_coverage is not None and result.coverage < args.min_coverage:
        print(
            f"tessera: coverage {result.coverage:.2f} is below {args.min_coverage:g}",
            file=sys.stderr,
        )
        code = 1
    return code


def finite(value: Any) -> Any:
    """``value`` with NaN and infinities as None, so the JSON it turns into is valid."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def _row_rubrics(samples: list[Sample], rubric: str, mode: str | None) -> list[Sample]:
    """Applies --row-rubrics, rows with their own rubric would otherwise grade with it."""
    own = [s for s in samples if s.rubric is not None]
    if not own:
        return samples
    if mode == "error":
        raise ValueError(
            f"{len(own)} rows carry their own rubric, the first is {own[0].id!r}. "
            "Pass --row-rubrics allow to grade them with it, or ignore to use "
            f"{rubric} for every row"
        )
    if mode == "ignore":
        return [s.model_copy(update={"rubric": None}) for s in samples]
    if mode is None:
        print(
            f"tessera: {len(own)} of {len(samples)} rows carry their own rubric and are graded "
            f"with it, not {rubric}. --row-rubrics ignore grades every row with {rubric}, "
            "error refuses such files, allow keeps this without the note",
            file=sys.stderr,
        )
    return samples


def _warn_ungraded(report: Report) -> None:
    failed, incomplete = len(report.failed), len(report.incomplete)
    parts = []
    if failed:
        parts.append(f"{failed} of {len(report.samples)} samples were not graded")
    if incomplete:
        parts.append(
            f"{incomplete} were scored with some criteria ungraded, --min-coverage can "
            "turn those away"
        )
    if parts:
        print(f"tessera: {', '.join(parts)}", file=sys.stderr)


def _short_of_coverage(report: Report, min_coverage: float | None) -> int:
    if min_coverage is None:
        return 0
    # a sample that failed outright had nothing graded
    low = [s for s in report.samples if s.result is None or s.result.coverage < min_coverage]
    return 1 if low else 0


def _crashed(report: Report) -> int:
    """2 when a sample hit an error tessera didn't expect, which used to stop the run."""
    found = [s for s in report.samples if s.error and s.error.startswith(UNEXPECTED)]
    if not found:
        return 0
    first = found[0]
    detail = (first.error or "").removeprefix(UNEXPECTED)
    print(
        f"tessera: {len(found)} of {len(report.samples)} samples stopped on an error tessera "
        f"didn't expect, {first.id!r} with {detail}",
        file=sys.stderr,
    )
    return 2


def run_names(specs: Sequence[str]) -> dict[str, Path]:
    """Name each run by its file stem, or by the parent folder too when stems clash."""
    pairs: list[tuple[str | None, Path]] = []
    for spec in specs:
        label, sep, rest = spec.partition("=")
        if sep and not Path(spec).exists():
            pairs.append((label, Path(rest)))
        else:
            pairs.append((None, Path(spec)))
    stems = [p.stem for n, p in pairs if n is None]
    out: dict[str, Path] = {}
    for given, path in pairs:
        name = given
        if name is None:
            clash = stems.count(path.stem) > 1
            name = f"{path.parent.name}/{path.stem}" if clash else path.stem
        if name in out:
            raise TesseraError(f"two runs are called {name!r}, name them with name=file")
        out[name] = path
    return out


def run_report(args: argparse.Namespace, out: TextIO) -> int:
    runs = {name: load_report(path) for name, path in run_names(args.runs).items()}
    min_coverage = getattr(args, "min_coverage", None)
    if min_coverage is not None:
        if not 0 <= min_coverage <= 1:
            raise ValueError("--min-coverage is a share of the criteria weight, between 0 and 1")
        runs = {name: report.require_coverage(min_coverage) for name, report in runs.items()}
    baseline = args.baseline or next(iter(runs))
    text = compare_runs(runs, baseline=baseline, title=args.title)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        out.write(text)
    code = 0
    min_paired = getattr(args, "min_paired", None)
    worse, unpaired, few = [], [], []
    for name, report in runs.items():
        if name == baseline:
            continue
        found = delta(runs[baseline], report, name)
        if found.comparison is None:
            unpaired.append(name)
        elif found.comparison.significant and found.comparison.difference.estimate < 0:
            worse.append(name)
        if min_paired is not None and found.paired < min_paired:
            few.append(f"{name} ({found.paired})")
    if args.fail_if_worse and unpaired:
        print(
            f"tessera: too few shared graded samples to compare {', '.join(unpaired)} "
            f"with {baseline}",
            file=sys.stderr,
        )
    if args.fail_if_worse and worse:
        print(f"tessera: worse than {baseline}, {', '.join(worse)}", file=sys.stderr)
        code = 1
    if few:
        print(
            f"tessera: fewer than {min_paired} graded samples shared with {baseline}, "
            f"{', '.join(few)}",
            file=sys.stderr,
        )
        code = 1
    return code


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


def run_lint(args: argparse.Namespace, out: TextIO) -> int:
    issues = lint(Rubric.load(args.rubric))
    for issue in issues:
        print(issue, file=out)
    warnings = sum(1 for i in issues if i.level == "warning")
    notes = len(issues) - warnings
    print(f"{warnings} warnings, {notes} notes" if issues else "looks fine", file=out)
    return 1 if warnings or (args.strict and notes) else 0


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
        if args.command == "lint":
            return run_lint(args, stream)
        if args.command == "report":
            return run_report(args, stream)
        if args.command == "mcp":
            from tessera.server import main as serve

            serve()
            return 0
        return asyncio.run(run_grade(args, stream))
    except (TesseraError, ValueError, FileNotFoundError) as exc:
        print(f"tessera: {exc}", file=sys.stderr)
        if getattr(args, "traceback", False):
            traceback.print_exc()
        return 2
    except Exception as exc:
        # status 2 like any other error, so it can't pass for a low score's 1
        print(f"tessera: unexpected error, {type(exc).__name__}: {exc}", file=sys.stderr)
        if getattr(args, "traceback", False):
            traceback.print_exc()
        else:
            print("tessera: run again with --traceback for the details", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
