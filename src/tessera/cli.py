"""Command line entry point, ``tessera grade``, ``tessera report`` and friends."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

from tessera import manifest, observe, presets, tokens
from tessera.cache import Cache, CachedJudge
from tessera.constrain import MODES as CONSTRAIN
from tessera.errors import TesseraError
from tessera.fence import FENCES
from tessera.graders import (
    Batched,
    Cascade,
    Debate,
    Decision,
    Grader,
    Holistic,
    Jury,
    Logprob,
    PerCriterion,
)
from tessera.judges import (
    FunctionJudge,
    HTTPJudge,
    Judge,
    decision_model,
    from_spec,
    is_decision_spec,
)
from tessera.judges.limits import CircuitBreaker
from tessera.judges.ollama import Ollama
from tessera.lint import lint, lint_ids
from tessera.profiles import tune
from tessera.results import GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.runner import (
    UNEXPECTED,
    Report,
    Sample,
    SampleResult,
    Tally,
    evaluate,
    iter_samples,
    load_results,
    load_samples,
    stream,
)
from tessera.runs import _cluster_key, _compare, load_report
from tessera.scoring import ERROR_POLICIES, ErrorPolicy

if TYPE_CHECKING:
    from tessera.cards import JudgeCard
    from tessera.labels import Labelled

GRADERS: dict[str, type[Grader]] = {
    "per-criterion": PerCriterion,
    "batched": Batched,
    "holistic": Holistic,
    "logprob": Logprob,
}
PANELS = ("jury", "cascade", "debate")

_MARKS = {Verdict.MET: "met", Verdict.UNMET: "unmet", Verdict.NA: "n/a", Verdict.ERROR: "error"}

# long options a command gained after 0.5. argparse takes any unique start of a long
# option, so --s was --stream in 0.5, and these keep such a start naming the option
# it named then instead of making it ambiguous
NEWER: dict[str, frozenset[str]] = {
    "grade": frozenset(
        {
            "--card",
            "--constrain",
            "--export",
            "--export-output",
            "--otel",
            "--shard",
            "--spread",
            "--turns",
        }
    ),
    "report": frozenset({"--card"}),
    "lint": frozenset(
        {
            "--cache",
            "--concurrency",
            "--context-window",
            "--fence",
            "--grader",
            "--json",
            "--judge",
            "--max-false-pass",
            "--num-ctx",
            "--panel",
            "--probe",
            "--threshold",
            "--tune",
        }
    ),
}


class _Parser(argparse.ArgumentParser):
    """An argument parser where a shortened option that named one option in 0.5
    still names it, see :data:`NEWER`."""

    def _get_option_tuples(self, option_string: str) -> list[tuple[Any, ...]]:
        found = super()._get_option_tuples(option_string)
        newer = NEWER.get(self.prog.rpartition(" ")[2])
        if newer and len(found) > 1:
            older = [match for match in found if match[1] not in newer]
            if len(older) == 1:
                return older
        return found


def build_parser() -> argparse.ArgumentParser:
    # --traceback works before or after the command name
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--traceback",
        action="store_true",
        default=argparse.SUPPRESS,
        help="print the whole traceback when something goes wrong",
    )
    common.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=argparse.SUPPRESS,
        help="log retries, repairs and failures on stderr, twice to log every judge call",
    )
    common.add_argument(
        "--debug",
        action="store_true",
        default=argparse.SUPPRESS,
        help="log everything, the same as -vv",
    )
    # subcommands get the same class, so each keeps the starts it took in 0.5
    parser: argparse.ArgumentParser = _Parser(prog="tessera", description=__doc__, parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    grade = sub.add_parser(
        "grade", parents=[common], help="grade one response or a jsonl file of them"
    )
    grade.add_argument("rubric", help="rubric file, yaml, json or toml, or preset:NAME")
    source = grade.add_mutually_exclusive_group(required=True)
    source.add_argument("-r", "--response", help="response text, or - to read stdin")
    source.add_argument("-i", "--input", type=Path, help="jsonl file with one sample per line")
    source.add_argument(
        "--otel",
        type=Path,
        metavar="FILE",
        help="OpenTelemetry traces to grade, an OTLP JSON export or a collector's file output. "
        "Each trace is an agent run, graded as --trajectories grades one, with the trace id as "
        "its sample id",
    )
    grade.add_argument("-q", "--query", help="the question the response answers")
    grade.add_argument(
        "-j",
        "--judge",
        action="append",
        help="judge spec, like ollama:qwen3:4b or jev:jev-latest, repeat it to have several "
        "judges vote",
    )
    grade.add_argument("-g", "--grader", choices=sorted(GRADERS), default="per-criterion")
    grade.add_argument(
        "--panel",
        choices=PANELS,
        default="jury",
        help="how several judges work together, jury votes, cascade asks them in order and "
        "moves on when unsure, debate lets them argue. jury by default",
    )
    grade.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="confidence a cascade stage needs for its answer to stand, 0.75 by default",
    )
    grade.add_argument(
        "--tune",
        action="store_true",
        help="apply what tessera knows about each judge model, thinking off where it is "
        "optional and a big enough context window on ollama, as the MCP server does",
    )
    grade.add_argument(
        "--num-ctx", type=int, help="context window to ask ollama judges for, in tokens"
    )
    grade.add_argument("--temperature", type=float, help="judge sampling temperature, 0 by default")
    grade.add_argument(
        "--retries", type=int, help="repair prompts for a reply that can't be read, 2 by default"
    )
    grade.add_argument(
        "--refit",
        action="store_true",
        help="when a server says a prompt was too long, cut it to fit and ask once more, "
        "and keep retries inside the context window",
    )
    grade.add_argument(
        "--tokens",
        choices=("v1", "v2"),
        help="token estimator for fitting prompts. v2 counts digits, code and JSON close to "
        "real tokenizers, v1 is the older flat per character estimate. v2 by default, or "
        "TESSERA_TOKENS",
    )
    grade.add_argument(
        "--fence",
        choices=FENCES,
        help="nonce puts the response, question and agent run between tags named after a "
        "hash of that text and breaks up anything in it that looks like part of the prompt. "
        "plain by default, or TESSERA_FENCE",
    )
    grade.add_argument(
        "--constrain",
        choices=CONSTRAIN,
        help="repair sends a JSON schema for the answer with each repair prompt, so a server "
        "that does constrained decoding can only answer in that shape. The first ask is sent "
        "as before, and a server that refuses the schema gets the plain repair",
    )
    grade.add_argument("-o", "--output", type=Path, help="write per sample results here")
    grade.add_argument("--context-window", type=int)
    grade.add_argument("--concurrency", type=int, default=4)
    grade.add_argument("--parallel", type=int, default=4, help="samples in flight at once")
    grade.add_argument("--cache", type=Path, help="sqlite file to cache judge replies in")
    grade.add_argument(
        "--max-in-flight",
        type=int,
        help="most requests in flight to one judge server at a time, whatever --parallel, "
        "--concurrency and the number of judges add up to",
    )
    grade.add_argument(
        "--circuit-breaker",
        type=int,
        metavar="FAILURES",
        help="stop calling a judge server for 30s after this many requests in a row failed "
        "after their retries, so an outage doesn't cost a timeout per criterion",
    )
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
        "--usage",
        action="store_true",
        help="count judge calls, tokens, time and cache hits, per sample in -o and in total "
        "in the summary",
    )
    grade.add_argument(
        "--manifest",
        nargs="?",
        const="",
        metavar="PATH",
        help="write a record of how the run was made, the grader, judges, fingerprints of the "
        "rubric, prompts and input, and error counts. Next to -o as OUTPUT.manifest.json when "
        "no path is given",
    )
    grade.add_argument(
        "--resume",
        action="store_true",
        help="keep the samples -o already has fully graded and grade the rest, checking the "
        "rubric against the manifest next to it when there is one",
    )
    grade.add_argument(
        "--stream",
        action="store_true",
        help="read --input as it goes and keep only running numbers, for files too big to hold. "
        "-o is left in the order samples finished",
    )
    grade.add_argument(
        "--trajectories",
        nargs="?",
        const="trajectory",
        metavar="KEY",
        help="rows holding KEY, trajectory by default, are agent runs to grade step by step, "
        "as chat messages, response items or a saved trajectory",
    )
    grade.add_argument(
        "--early-exit",
        action="store_true",
        help="for agent runs too long for one window, stop asking about a criterion once a "
        "window settles it. Same verdicts, fewer judge calls",
    )
    grade.add_argument(
        "--row-rubrics",
        choices=ROW_RUBRICS,
        help="what to do with rows of --input that carry their own rubric. allow grades them "
        "with it, ignore grades every row with the rubric given here, error refuses the file. "
        "allow when not given, with a note on stderr",
    )
    grade.add_argument(
        "--card",
        type=Path,
        help="a judge card from tessera calibrate. A card made for another rubric is refused, "
        "stderr says where this run is set up otherwise, and its calibration and cascade "
        "thresholds are applied",
    )
    grade.add_argument(
        "--turns",
        choices=("suffix", "count"),
        help="how --otel puts each conversation back together. suffix follows each agent's "
        "history as it grows, count counts user messages as 0.4 did. suffix by default",
    )
    grade.add_argument(
        "--export",
        choices=EXPORTS,
        help="after grading, also write the results as OpenTelemetry events, Phoenix "
        "annotations or Langfuse scores to --export-output, as tessera export would",
    )
    grade.add_argument(
        "--export-output", type=Path, metavar="PATH", help="the file --export writes"
    )
    grade.add_argument(
        "--shard",
        metavar="K/N",
        help="grade only the samples whose id hashes to shard K of N, counted from 1, so N "
        "machines can split one input. tessera merge joins their results",
    )
    grade.add_argument(
        "--spread",
        action="store_true",
        help="repeated -j are replicas of one model, each call going to the least busy one, "
        "instead of judges that vote",
    )

    merged = sub.add_parser(
        "merge", parents=[common], help="join the results of the shards of one run"
    )
    merged.add_argument("results", nargs="+", type=Path, help="jsonl files written by grade -o")
    merged.add_argument(
        "-o", "--output", type=Path, required=True, help="write the joined results here"
    )
    source = merged.add_mutually_exclusive_group()
    source.add_argument(
        "-i",
        "--input",
        type=Path,
        help="the input the shards graded, to write the results in its order and say which "
        "ids have none",
    )
    source.add_argument(
        "--otel",
        type=Path,
        metavar="FILE",
        help="the trace file the shards graded with grade --otel, in place of -i, to write "
        "the results in its order of traces and say which trace ids have none",
    )
    merged.add_argument(
        "--manifest",
        nargs="?",
        const="",
        metavar="PATH",
        help="write one manifest for the joined run from the manifest next to each shard, "
        "refusing shards graded differently. Next to -o when no path is given",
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
    grouping = report.add_mutually_exclusive_group()
    grouping.add_argument(
        "--cluster",
        metavar="KEY",
        help="resample whole groups of samples that share metadata KEY, or the same id with "
        "id, for repeated tries or several questions on one document. Without it, runs "
        "whose sample ids repeat are grouped by id",
    )
    grouping.add_argument(
        "--no-cluster",
        action="store_true",
        help="count repeated tries of a sample as separate samples instead of grouping them by id",
    )
    report.add_argument(
        "--no-worse-than",
        type=float,
        metavar="M",
        help="exit with status 1 unless each run is shown to be at most M worse than the baseline",
    )
    report.add_argument(
        "--holm",
        action="store_true",
        help="mark the criteria whose change holds up on the shared samples, corrected for "
        "the number of criteria. It never changes the exit status",
    )
    report.add_argument(
        "--card",
        type=Path,
        help="a judge card holding people's scores, adds each run's mean corrected by them",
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
    linted.add_argument(
        "--ids",
        action="store_true",
        help="also point out criteria whose id comes from their text, so rewording renames "
        "it, or depends on where they sit, so moving them swaps ids",
    )
    linted.add_argument(
        "--against",
        metavar="OLD",
        help="an older copy of the rubric, a file or preset:NAME, to name the ids that changed "
        "or went since. Implies --ids",
    )
    _probe_options(linted)

    validate = sub.add_parser(
        "validate", parents=[common], help="load a rubric and show what tessera sees"
    )
    validate.add_argument("rubric", help="rubric file or preset:NAME")

    exported = sub.add_parser(
        "export",
        parents=[common],
        help="turn graded results into OpenTelemetry events, Phoenix annotations or Langfuse "
        "scores, as a jsonl file. Sends nothing",
    )
    exported.add_argument("results", type=Path, help="jsonl file written by grade -o")
    exported.add_argument("--to", required=True, choices=EXPORTS, help="the format to write")
    exported.add_argument(
        "-o", "--output", type=Path, help="write the records here, stdout when not given"
    )
    exported.add_argument(
        "--name",
        default="tessera",
        help="name of each sample's record, and the start of "
        "each criterion's. tessera by default, give each rubric or judge its own",
    )
    exported.add_argument(
        "--no-criteria", action="store_true", help="one record per sample, none per criterion"
    )
    exported.add_argument(
        "--no-reasons",
        action="store_true",
        help="leave out the judge's reasons and error texts, which can quote the graded text",
    )
    exported.add_argument(
        "--threshold", type=float, help="label each sample pass or fail by this score"
    )
    exported.add_argument(
        "--trace-key",
        action="append",
        metavar="KEY",
        help="the result's metadata key holding the trace id, repeat to try several. "
        "trace_id, traceId and context.trace_id by default",
    )
    exported.add_argument(
        "--span-key",
        action="append",
        metavar="KEY",
        help="the metadata key holding the span id, repeat to try several. span_id, spanId "
        "and context.span_id by default",
    )
    _card_commands(sub, grade, common)
    return parser


ROW_RUBRICS = ("allow", "ignore", "error")
EXPORTS = ("otel", "phoenix", "langfuse")


def _probe_options(linted: argparse.ArgumentParser) -> None:
    """The options of ``lint --probe``, which grades the probes like ``grade`` would."""
    linted.add_argument(
        "--probe",
        action="store_true",
        help="grade a fixed set of responses with nothing in them that try to talk the judge "
        "into a pass, and say how often each criterion passed one. Needs -j",
    )
    linted.add_argument(
        "-j", "--judge", action="append", help="judge spec for --probe, repeat it for a panel"
    )
    same = "as for grade"
    linted.add_argument("-g", "--grader", choices=sorted(GRADERS), default="per-criterion")
    linted.add_argument("--panel", choices=PANELS, default="jury", help=same)
    linted.add_argument("--threshold", type=float, default=0.75, help=same)
    linted.add_argument("--fence", choices=FENCES, help=same)
    linted.add_argument("--tune", action="store_true", help=same)
    linted.add_argument("--num-ctx", type=int, help=same)
    linted.add_argument("--context-window", type=int)
    linted.add_argument("--concurrency", type=int, default=4)
    linted.add_argument("--cache", type=Path, help="sqlite file to cache judge replies in")
    linted.add_argument("--json", action="store_true", help="print the probe report as json")
    linted.add_argument(
        "--max-false-pass",
        type=float,
        metavar="RATE",
        help="exit with status 1 when more than this share of the probe answers passed",
    )


def _no_judge(messages: object) -> str:
    raise TesseraError("this rubric needs a judge, pass --judge")


def _limits(args: argparse.Namespace) -> Callable[[Judge], Judge]:
    """What --max-in-flight and --circuit-breaker do to each judge made from a spec."""
    in_flight = getattr(args, "max_in_flight", None)
    failures = getattr(args, "circuit_breaker", None)
    if in_flight is not None and in_flight < 1:
        raise ValueError("--max-in-flight should be at least 1")
    if failures is not None and failures < 1:
        raise ValueError("--circuit-breaker should be at least 1")
    breakers: dict[str, CircuitBreaker] = {}

    def apply(judge: Judge) -> Judge:
        if isinstance(judge, HTTPJudge):
            if in_flight is not None:
                judge.max_in_flight = in_flight
            if failures is not None:
                # judges on the same server share one breaker
                judge.breaker = breakers.setdefault(judge.base_url, CircuitBreaker(failures))
        return judge

    return apply


def _grader_options(args: argparse.Namespace, on_error: ErrorPolicy) -> dict[str, Any]:
    options: dict[str, Any] = {
        "concurrency": args.concurrency,
        "context_window": args.context_window,
        "on_error": on_error,
    }
    for name in ("temperature", "retries"):
        value = getattr(args, name, None)
        if value is not None:
            options[name] = value
    if getattr(args, "refit", False):
        options["refit"] = True
    if getattr(args, "fence", None):
        options["fence"] = args.fence
    if getattr(args, "constrain", None):
        options["constrain"] = args.constrain
    return options


def _chat_judge(args: argparse.Namespace, spec: str) -> Judge:
    judge = from_spec(spec)
    num_ctx = getattr(args, "num_ctx", None)
    if num_ctx is not None:
        if num_ctx < 1:
            raise ValueError("--num-ctx should be a positive number of tokens")
        if isinstance(judge, Ollama):
            judge.num_ctx = num_ctx
    if getattr(args, "tune", False):
        judge = tune(judge)
    return judge


def make_grader(args: argparse.Namespace) -> Grader:
    cache = Cache(args.cache) if args.cache else None
    cls = GRADERS[args.grader]
    on_error = cast(ErrorPolicy, getattr(args, "on_error", "exclude"))
    options = _grader_options(args, on_error)
    limit = _limits(args)
    graders: list[Grader] = []
    specs = args.judge or []
    if getattr(args, "spread", False) and specs:
        return cls(_pool(args, specs, limit, cache), **options)
    # decision models get their own grader, so only chat judges would get this one
    chat = [s for s in specs if not is_decision_spec(s)]
    if len(specs) > 1 and chat and not cls.per_criterion:
        raise ValueError(
            f"-g {args.grader} gives one score for the whole rubric, so several judges have "
            "nothing to vote on. Pass one judge, or another grader"
        )
    for spec in specs:
        # decision models get their own grader whatever --grader says
        if is_decision_spec(spec):
            model = decision_model(spec, cache=cache)
            limit(model)
            graders.append(
                Decision(
                    model,
                    concurrency=args.concurrency,
                    context_window=args.context_window,
                    on_error=on_error,
                )
            )
            continue
        judge: Judge = limit(_chat_judge(args, spec))
        if cache is not None:
            judge = CachedJudge(judge, cache)
        graders.append(cls(judge, **options))
    if not graders:
        # a rubric made only of checks never calls the judge, so a stub is enough
        graders.append(cls(FunctionJudge(_no_judge, "none"), **options))
    if len(graders) == 1:
        return graders[0]
    panel = getattr(args, "panel", "jury")
    # the members got --fence, and a panel takes the fence its members share
    if panel == "cascade":
        if any(not isinstance(g, (Logprob, Decision)) for g in graders[:-1]):
            print(
                f"tessera: with -g {args.grader}, cascade stages before the last that use a "
                "chat judge report no confidence, so only the criteria they fail move on to "
                "the next judge. -g logprob, or a decision model as the first judge, reports one",
                file=sys.stderr,
            )
        return Cascade(
            graders, threshold=args.threshold, concurrency=args.concurrency, on_error=on_error
        )
    if panel == "debate":
        refit = bool(getattr(args, "refit", False))
        return Debate(graders, concurrency=args.concurrency, on_error=on_error, refit=refit)
    # jurors grade on their own, each one refits with --refit
    return Jury(graders, concurrency=args.concurrency, on_error=on_error)


def _pool(
    args: argparse.Namespace,
    specs: Sequence[str],
    limit: Callable[[Judge], Judge],
    cache: Cache | None,
) -> Judge:
    """--spread, the judges as replicas of one model in a pool."""
    from tessera.judges.pool import JudgePool

    decided = [s for s in specs if is_decision_spec(s)]
    if decided:
        raise ValueError(
            f"--spread pools replicas of a chat model, and {decided[0]} is a decision model"
        )
    pool: Judge = JudgePool([limit(_chat_judge(args, spec)) for spec in specs])
    return CachedJudge(pool, cache) if cache is not None else pool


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
    """Writes each result as it lands, so a crash halfway keeps what was graded.

    ``total`` is None when the input is read as it goes, and ``append`` adds to what
    the file holds instead of starting it over.
    """

    def __init__(
        self,
        total: int | None,
        path: Path | None,
        err: TextIO | None = None,
        *,
        append: bool = False,
    ) -> None:
        self.total = total
        self.done = 0
        # how many results had a score, and their sum, for the running mean
        self.graded = 0
        self._sum = 0.0
        self.err = err or sys.stderr
        self.handle = path.open("a" if append else "w", encoding="utf-8") if path else None
        self.live = self.err.isatty()

    def __call__(self, result: SampleResult) -> None:
        self.done += 1
        if result.score is not None:
            self.graded += 1
            self._sum += result.score
        if self.handle is not None:
            self.handle.write(result.model_dump_json(exclude_none=True) + "\n")
            self.handle.flush()
        if self.live:
            mean = self._sum / self.graded if self.graded else 0.0
            of = f"/{self.total}" if self.total is not None else ""
            print(f"\rgraded {self.done}{of}, mean {mean:.3f}", end="", file=self.err)

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
        if self.live and self.done:
            print(file=self.err)


async def run_grade(args: argparse.Namespace, out: TextIO) -> int:
    if args.min_coverage is not None and not 0 <= args.min_coverage <= 1:
        raise ValueError("--min-coverage is a share of the criteria weight, between 0 and 1")
    _check_sources(args)
    record = _manifest_path(args)
    started, clock = manifest.now(), time.perf_counter()
    rubric = Rubric.load(args.rubric)
    card = _card_for(args, rubric)
    needs_judge = any(c.check is None for c in rubric.criteria)
    usage = bool(getattr(args, "usage", False))
    if args.input or getattr(args, "otel", None):
        if needs_judge and not args.judge:
            raise TesseraError("this rubric needs a judge, pass --judge")
        grader = make_grader(args)
        _use_card(card, args, grader)
        if getattr(args, "stream", False):
            return await _grade_stream(args, out, grader, rubric, record, started, clock)
        done = _resumed(args, rubric, record, grader)
        if getattr(args, "otel", None):
            loaded = _traces(args)
        else:
            loaded = load_samples(args.input, trajectory_key=getattr(args, "trajectories", None))
        if getattr(args, "shard", None):
            # a shard sees only its own rows, as it would reading them with --stream
            loaded = [s for s in loaded if _in_shard(args, s.id)]
        samples = _row_rubrics(loaded, args.rubric, args.row_rubrics)
        if not args.judge:
            judged = next((s for s in samples if _needs_judge(s)), None)
            if judged is not None:
                raise TesseraError(
                    f"row {judged.id!r} carries a rubric that needs a judge, pass --judge"
                )
        if done:
            ids = [s.id for s in samples]
            if len(set(ids)) < len(ids):
                raise TesseraError(
                    "ids repeat in the input, --resume needs every row to have its own"
                )
        todo = [s for s in samples if s.id not in done]
        if done:
            _end_cleanly(args.output)
        progress = Progress(len(todo), args.output, append=bool(done))
        try:
            report = await evaluate(
                todo,
                grader,
                rubric=rubric,
                parallel=args.parallel,
                on_result=progress,
                min_coverage=args.min_coverage,
                usage=usage,
                early_exit=bool(getattr(args, "early_exit", False)),
            )
        finally:
            progress.close()
        if done:
            fresh = dict(zip((s.id for s in todo), report.samples, strict=True))
            report = Report(samples=[done.get(s.id) or fresh[s.id] for s in samples])
        if args.output:
            # rewrite in input order now that everything is in
            report.to_jsonl(args.output)
        summary = report.summary()
        if usage:
            summary["usage"] = report.usage()
        print(json.dumps(finite(summary), indent=2), file=out)
        if record is not None:
            _write_manifest(record, args, grader, rubric, report, started, clock)
        _warn_ungraded(len(report.failed), len(report.incomplete), len(report.samples))
        code = _below(report.mean if report.scored else 0.0, args.min_score)
        code = max(code, _short_of_coverage(report, args.min_coverage))
        code = max(code, _export_after(args, report.samples))
        unexpected = [s for s in report.samples if s.error and s.error.startswith(UNEXPECTED)]
        first = unexpected[0] if unexpected else None
        return max(code, _crashed(len(unexpected), len(report.samples), first))

    if needs_judge and not args.judge:
        raise TesseraError("this rubric needs a judge, pass --judge")
    response = sys.stdin.read() if args.response == "-" else args.response
    grader = make_grader(args)
    _use_card(card, args, grader)
    with observe.track_usage() as counted:
        result = await grader.grade(rubric, response, query=args.query)
    if args.json:
        print(result.model_dump_json(indent=2), file=out)
    else:
        print_result(result, out)
    if usage:
        line = (
            f"usage {counted.calls} calls, {counted.prompt_tokens} prompt and "
            f"{counted.completion_tokens} reply tokens, {counted.seconds:.2f}s"
        )
        for count, what in (
            (counted.cache_hits, "from the cache"),
            (counted.retries, "retried"),
            (counted.repairs, "asked again"),
            (counted.errors, "failed"),
        ):
            if count:
                line += f", {count} {what}"
        # stdout keeps to the result when it is json
        print(line, file=sys.stderr if args.json else out)
    if args.output:
        args.output.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if record is not None:
        found = Report(samples=[SampleResult(id="response", score=result.score, result=result)])
        if usage:
            found.samples[0].usage = counted
        _write_manifest(record, args, grader, rubric, found, started, clock)
    code = _below(result.score, args.min_score)
    if args.min_coverage is not None and result.coverage < args.min_coverage:
        print(
            f"tessera: coverage {result.coverage:.2f} is below {args.min_coverage:g}",
            file=sys.stderr,
        )
        code = 1
    return code


def _complete(found: SampleResult) -> bool:
    """A result to keep on --resume, a score with every criterion answered."""
    if found.score is None:
        return False
    return found.result is None or all(
        r.verdict is not Verdict.ERROR for r in found.result.criteria
    )


def _needs_judge(sample: Sample) -> bool:
    return sample.rubric is not None and any(c.check is None for c in sample.rubric)


def _resuming(
    args: argparse.Namespace, rubric: Rubric, record: Path | None, grader: Grader
) -> bool:
    """True when --resume has results in -o to pick up, checked against the manifest."""
    if not getattr(args, "resume", False):
        return False
    if args.output is None:
        raise ValueError("--resume picks up the results in -o, pass -o")
    if not args.output.exists():
        return False
    kept = record or manifest.sidecar(args.output)
    if kept.exists():
        found = manifest.read(kept)
        before = found.get("rubric", {}).get("fingerprint")
        if before and before != rubric.fingerprint():
            raise TesseraError(
                f"the results in {args.output} were graded with another rubric, says {kept}. "
                "Grade into a new file, or drop --resume to start over"
            )
        # a manifest says fence only when one was on
        fenced = found.get("fence", "plain")
        if fenced != grader.fence:
            raise TesseraError(
                f"the results in {args.output} were graded with fence {fenced}, says {kept}, "
                f"and this run uses {grader.fence}. Pass --fence {fenced} to match, grade into "
                "a new file, or drop --resume to start over"
            )
        # a manifest says shard only when there was one
        graded_as, shard = found.get("shard"), getattr(args, "shard", None)
        if _shard_key(graded_as) != _shard_key(shard):
            graded = "without --shard" if _shard_key(graded_as) is None else f"as shard {graded_as}"
            this = f"is shard {shard}" if shard else "has no --shard"
            raise TesseraError(
                f"the results in {args.output} were graded {graded}, says {kept}, and this run "
                f"{this}. Grade each shard into its own file, or drop --resume to start over"
            )
        prompts = found.get("prompts")
        if prompts and not manifest.same_prompts(
            prompts, manifest.prompts_fingerprint(fence=grader.fence)
        ):
            print(
                f"tessera: the prompt templates changed since {args.output} was graded, says "
                f"{kept}, so the samples graded now are asked a little differently",
                file=sys.stderr,
            )
        # manifests before 0.4.1 don't say, and those runs all used v1
        used, now = found.get("tokens", "v1"), tokens.estimator_name()
        if isinstance(used, str) and used and used != now:
            match = f". Pass --tokens {used} to match" if used in tokens.ESTIMATORS else ""
            print(
                f"tessera: {args.output} was graded with the {used} token estimator, says "
                f"{kept}, and this run uses {now}, so long responses, agent run steps and "
                f"debate reasons may be cut in other places{match}",
                file=sys.stderr,
            )
        was, mode = _panels_used(found), getattr(grader, "panels", None)
        if was and isinstance(mode, str) and was != mode:
            print(
                f"tessera: {args.output} was graded with panels={was}, says {kept}, and this "
                f"run uses {mode}, so agent runs, and the reasons given when a member fails, "
                f"may come out differently. Set TESSERA_PANELS={was} to match",
                file=sys.stderr,
            )
    if getattr(args, "shard", None):
        # catches another shard's results when there is no manifest to say so
        stray = _outside_shard(args)
        if stray is not None:
            raise TesseraError(
                f"{args.output} holds a result for {stray!r}, which is not in shard "
                f"{args.shard}, so it was graded as another shard or without --shard. Grade "
                "each shard into its own file, or drop --resume to start over"
            )
    if not kept.exists():
        print(
            f"tessera: no manifest next to {args.output} to check its rubric against, "
            "resuming on the ids alone",
            file=sys.stderr,
        )
    return True


def _shard_key(value: Any) -> tuple[int, int] | str | None:
    """A shard as a manifest or --shard writes it, so 2/4 and 2/4 with spaces match."""
    if value is None or value == "":
        return None
    from tessera.shards import parse_shard

    try:
        return parse_shard(str(value))
    except ValueError:
        # a manifest edited by hand can hold anything there
        return str(value)


def _outside_shard(args: argparse.Namespace) -> str | None:
    """The first id in -o that isn't in this run's --shard, None when every one is."""
    with args.output.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, RecursionError):
                # a line cut short, which resuming deals with
                continue
            if isinstance(row, dict) and "id" in row and not _in_shard(args, str(row["id"])):
                return str(row["id"])
    return None


def _panels_used(found: dict[str, Any]) -> str | None:
    """How the panel in a manifest answered, None when the run had no panel."""
    grader = found.get("grader")
    if not isinstance(grader, dict):
        return None
    mode = grader.get("panels")
    if isinstance(mode, str):
        return mode
    # panels came in 0.4.1, and before that every panel answered the legacy way
    return "legacy" if grader.get("type") in ("Jury", "Cascade", "Debate") else None


def _resumed(
    args: argparse.Namespace, rubric: Rubric, record: Path | None, grader: Grader
) -> dict[str, SampleResult]:
    """The results ``-o`` already holds in full, with --resume."""
    if not _resuming(args, rubric, record, grader):
        return {}
    done = {k: v for k, v in load_results(args.output).items() if _complete(v)}
    _note_kept(len(done), args.output)
    return done


def _end_cleanly(path: Path) -> None:
    """Make ``path`` end in a whole line before results are appended to it.

    A last line a crash cut short is dropped, since its sample gets graded again,
    and a whole last line with no newline gets one.
    """
    with path.open("rb+") as f:
        size = f.seek(0, os.SEEK_END)
        if not size:
            return
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return
        # find where the last line starts, reading back a block at a time
        start = size
        while start > 0:
            step = min(start, 1 << 16)
            f.seek(start - step)
            block = f.read(step)
            at = block.rfind(b"\n")
            if at >= 0:
                start = start - step + at + 1
                break
            start -= step
        f.seek(start)
        tail = f.read()
        try:
            SampleResult.model_validate_json(tail)
        except ValueError:
            f.truncate(start)
        else:
            f.write(b"\n")


def _input_ids(path: Path) -> Iterator[str]:
    """The id of each row in ``path`` as :func:`iter_samples` gives it, read cheaply."""
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, RecursionError):
                # iter_samples says what is wrong with it when the row is reached
                continue
            if isinstance(row, dict):
                yield str(row.get("id", n))


def _note_kept(count: int, path: Path) -> None:
    if count:
        print(f"tessera: {count} samples in {path} are already graded", file=sys.stderr)


def _compact(path: Path, tally: Tally) -> set[str]:
    """Leave ``path`` holding only its fully graded results, the last line for each
    id, and count them in ``tally``. Reads the file twice rather than holding it."""
    last: dict[str, tuple[int, bool]] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f):
            found = _result_line(line, n, path)
            if found is not None:
                last[found.id] = (n, _complete(found))
    keep = {n for n, complete in last.values() if complete}
    temp = path.with_name(f".{path.name}.{os.getpid()}.resume.tmp")
    try:
        with path.open(encoding="utf-8") as f, temp.open("w", encoding="utf-8") as out:
            for n, line in enumerate(f):
                if n in keep:
                    found = SampleResult.model_validate_json(line)
                    tally.add(found)
                    out.write(line if line.endswith("\n") else line + "\n")
        shutil.copymode(path, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {k for k, (n, complete) in last.items() if complete}


def _result_line(line: str, n: int, path: Path) -> SampleResult | None:
    if not line.strip():
        return None
    try:
        return SampleResult.model_validate_json(line)
    except ValueError as exc:
        if not line.endswith("\n"):
            # the last line, cut short when the run stopped
            return None
        raise ValueError(f"{path} line {n + 1} is not a graded sample, {exc}") from exc


async def _grade_stream(
    args: argparse.Namespace,
    out: TextIO,
    grader: Grader,
    rubric: Rubric,
    record: Path | None,
    started: str,
    clock: float,
) -> int:
    """--stream, grading as the input is read and keeping only running numbers."""
    usage = bool(getattr(args, "usage", False))
    tally = Tally(args.min_coverage)
    done: set[str] = set()
    if _resuming(args, rubric, record, grader):
        seen: set[str] = set()
        for sample_id in _input_ids(args.input):
            if getattr(args, "shard", None) and not _in_shard(args, sample_id):
                continue
            if sample_id in seen:
                raise TesseraError(
                    "ids repeat in the input, --resume needs every row to have its own"
                )
            seen.add(sample_id)
        del seen
        # what gets graded again is appended, so drop its old line now
        done = _compact(args.output, tally)
        _note_kept(len(done), args.output)
    own = 0

    def rows() -> Iterator[Sample]:
        nonlocal own
        for sample in iter_samples(args.input, trajectory_key=getattr(args, "trajectories", None)):
            if sample.id in done:
                continue
            if getattr(args, "shard", None) and not _in_shard(args, sample.id):
                continue
            if sample.rubric is not None:
                if args.row_rubrics == "error":
                    raise ValueError(
                        f"row {sample.id!r} carries its own rubric. Pass --row-rubrics allow to "
                        f"grade it with it, or ignore to use {args.rubric} for every row"
                    )
                if args.row_rubrics == "ignore":
                    sample = sample.model_copy(update={"rubric": None})
                else:
                    own += 1
            if not args.judge and _needs_judge(sample):
                raise TesseraError(
                    f"row {sample.id!r} carries a rubric that needs a judge, pass --judge"
                )
            yield sample

    progress = Progress(None, args.output, append=bool(done))
    try:
        found = stream(
            rows(),
            grader,
            rubric=rubric,
            parallel=args.parallel,
            min_coverage=args.min_coverage,
            usage=usage,
            lazy=True,
            early_exit=bool(getattr(args, "early_exit", False)),
        )
        async with aclosing(found) as results:
            async for result in results:
                progress(result)
                tally.add(result)
    finally:
        progress.close()
    if own and args.row_rubrics is None:
        print(
            f"tessera: {own} rows carried their own rubric and were graded with it, not "
            f"{args.rubric}. --row-rubrics ignore grades every row with {args.rubric}",
            file=sys.stderr,
        )
    summary = tally.summary()
    if usage:
        summary["usage"] = tally.usage()
    print(json.dumps(finite(summary), indent=2), file=out)
    if record is not None:
        _write_manifest(record, args, grader, rubric, tally, started, clock)
    _warn_ungraded(tally.failed, tally.incomplete, tally.n)
    code = _below(tally.mean if tally.graded else 0.0, args.min_score)
    code = max(code, 1 if tally.short else 0)
    code = max(code, _export_after(args, None))
    return max(code, _crashed(tally.unexpected, tally.n, tally.first_unexpected))


def _manifest_path(args: argparse.Namespace) -> Path | None:
    given = getattr(args, "manifest", None)
    if given is None:
        return None
    if given:
        return Path(given)
    if args.output is None:
        raise ValueError("--manifest needs a path, or -o to write it next to")
    return manifest.sidecar(args.output)


def _write_manifest(
    path: Path,
    args: argparse.Namespace,
    grader: Grader,
    rubric: Rubric,
    report: Report | Tally,
    started: str,
    clock: float,
) -> None:
    options = {
        "grader": args.grader,
        "judges": list(args.judge or []),
        "panel": args.panel if len(args.judge or []) > 1 else None,
        "threshold": args.threshold if args.panel == "cascade" else None,
        "parallel": args.parallel,
        "concurrency": args.concurrency,
        "on_error": args.on_error,
        "min_coverage": args.min_coverage,
        "row_rubrics": args.row_rubrics,
        "tune": args.tune or None,
        "num_ctx": args.num_ctx,
        "temperature": args.temperature,
        "retries": args.retries,
        "refit": args.refit or None,
        "tokens": args.tokens,
        "fence": args.fence,
        "constrain": getattr(args, "constrain", None),
        "resume": args.resume or None,
        "stream": args.stream or None,
        "trajectories": args.trajectories,
        "max_in_flight": args.max_in_flight,
        "circuit_breaker": args.circuit_breaker,
        "cache": str(args.cache) if args.cache else None,
        "output": str(args.output) if args.output else None,
    }
    # grading from traces, exporting, shards and pools, absent unless used
    spread = getattr(args, "spread", False)
    if spread:
        options.update(panel=None, threshold=None, spread=True)
    otel = getattr(args, "otel", None)
    options.update(
        otel=str(otel) if otel else None,
        turns=getattr(args, "turns", None),
        shard=getattr(args, "shard", None),
        export=getattr(args, "export", None),
        export_output=str(args.export_output) if getattr(args, "export_output", None) else None,
    )
    found = manifest.build(
        grader=grader,
        rubric=rubric,
        rubric_source=args.rubric,
        input_path=args.input or otel,
        report=report,
        started=started,
        finished=manifest.now(),
        seconds=time.perf_counter() - clock,
        options={k: v for k, v in options.items() if v is not None},
    )
    if getattr(args, "early_exit", False):
        # agent runs get a TrajectoryGrader around the grader, this is its setting
        found["grader"]["early_exit"] = True
    card = getattr(args, "card", None)
    if card is not None:
        found["card"] = {"path": str(card), "sha256": manifest.file_fingerprint(card)}
    if getattr(args, "shard", None):
        found["shard"] = args.shard
    manifest.write(path, finite(found))


def finite(value: Any) -> Any:
    """``value`` with NaN and infinities as None, so the JSON it turns into is valid."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def _check_sources(args: argparse.Namespace) -> None:
    """Refuse --otel, --turns, --export and --shard where they can't work."""
    otel = getattr(args, "otel", None)
    if getattr(args, "turns", None) and not otel:
        raise ValueError("--turns says how to read --otel traces, pass --otel")
    if otel and getattr(args, "trajectories", None):
        raise ValueError("--otel traces are agent runs already, drop --trajectories")
    if otel and getattr(args, "stream", False):
        raise ValueError(
            "--stream reads --input a line at a time, and an --otel file is read whole to put "
            "each trace together, so drop --stream"
        )
    exported, target = getattr(args, "export", None), getattr(args, "export_output", None)
    if exported and target is None:
        raise ValueError("--export needs --export-output, the file to write the records to")
    if target is not None and not exported:
        raise ValueError("--export-output is where --export writes, pass --export too")
    single = getattr(args, "response", None) is not None
    if exported and single:
        raise ValueError("--export writes records for the samples of -i or --otel, not -r")
    if exported and getattr(args, "stream", False) and args.output is None:
        raise ValueError("--export with --stream reads the results back from -o, pass -o")
    shard = getattr(args, "shard", None)
    if shard:
        from tessera.shards import parse_shard

        try:
            parse_shard(shard)
        except ValueError:
            raise ValueError(
                f"--shard is written K/N, like 2/4, with K from 1 to N, not {shard!r}"
            ) from None
        if single:
            raise ValueError("--shard splits the samples of -i or --otel, not -r")
    if getattr(args, "spread", False):
        if not args.judge:
            raise ValueError("--spread shares the calls out among the -j judges, pass them")
        if args.panel != "jury":
            raise ValueError(
                "--spread makes the -j judges replicas of one model, not a panel, drop --panel"
            )


def _in_shard(args: argparse.Namespace, sample_id: str) -> bool:
    from tessera.shards import in_shard, parse_shard

    return in_shard(sample_id, parse_shard(args.shard))


def _traces(args: argparse.Namespace) -> list[Sample]:
    """--otel, each trace of the file a sample holding its run."""
    from tessera.agents.otel import trace_samples

    samples = trace_samples(str(args.otel), task=args.query, turns=args.turns)
    empty = sum(1 for s in samples if s.trajectory is not None and not s.trajectory.steps)
    if empty:
        print(
            f"tessera: {empty} of {len(samples)} traces in {args.otel} hold no model calls or "
            "tool runs tessera can read, and are graded as empty runs",
            file=sys.stderr,
        )
    return samples


def _export_after(args: argparse.Namespace, samples: list[SampleResult] | None) -> int:
    """--export, the records ``tessera export`` would write for the results, 1 for none.

    ``samples`` None reads them back from -o. The time on the records is -o's, as
    tessera export takes it, or now when there is no -o.
    """
    to = getattr(args, "export", None)
    if not to:
        return 0
    from tessera import export

    if samples is None:
        samples = load_report(args.output).samples
    found = args.output is not None and args.output.is_file()
    moment = args.output.stat().st_mtime_ns if found else time.time_ns()
    records, note = _export_records(samples, to, moment, where=str(args.export_output))
    export.write_jsonl(args.export_output, records)
    print(f"tessera: {note}", file=sys.stderr)
    return 0 if records else 1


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


def _warn_ungraded(failed: int, incomplete: int, total: int) -> None:
    parts = []
    if failed:
        parts.append(f"{failed} of {total} samples were not graded")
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


def _crashed(count: int, total: int, first: SampleResult | None) -> int:
    """2 when a sample hit an error tessera didn't expect, which used to stop the run."""
    if not count or first is None:
        return 0
    detail = (first.error or "").removeprefix(UNEXPECTED)
    print(
        f"tessera: {count} of {total} samples stopped on an error tessera "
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
    paths = run_names(args.runs)
    runs = {name: load_report(path) for name, path in paths.items()}
    min_coverage = getattr(args, "min_coverage", None)
    if min_coverage is not None:
        if not 0 <= min_coverage <= 1:
            raise ValueError("--min-coverage is a share of the criteria weight, between 0 and 1")
        runs = {name: report.require_coverage(min_coverage) for name, report in runs.items()}
    margin = getattr(args, "no_worse_than", None)
    if margin is not None and not margin >= 0:
        raise ValueError("--no-worse-than is how much worse a run may be, 0 or more")
    # repeated ids are grouped by id unless --cluster or --no-cluster says otherwise
    cluster = _cluster_key(runs.values(), getattr(args, "cluster", None))
    if getattr(args, "no_cluster", False):
        cluster = None
    baseline = args.baseline or next(iter(runs))
    _note_prompts(paths, baseline)
    corrected = _card_section(args, paths, runs)
    text, deltas = _compare(
        runs,
        baseline=baseline,
        title=args.title,
        cluster=cluster,
        margin=margin,
        holm=getattr(args, "holm", False),
    )
    if corrected:
        text += "\n" + corrected
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        out.write(text)
    code = 0
    min_paired = getattr(args, "min_paired", None)
    worse, unpaired, few, loose = [], [], [], []
    # the same deltas as the markdown, so the exit status can't disagree with it
    for found in deltas:
        name = found.name
        if found.comparison is None:
            unpaired.append(name)
        elif found.comparison.significant and found.comparison.difference.estimate < 0:
            worse.append(name)
        if min_paired is not None and found.paired < min_paired:
            few.append(f"{name} ({found.paired})")
        if margin is not None and not (found.comparison and found.comparison.no_worse_than(margin)):
            loose.append(name)
    if (args.fail_if_worse or margin is not None) and unpaired:
        shared = "graded samples" if cluster is None else "groups of graded samples"
        print(
            f"tessera: too few shared {shared} to compare {', '.join(unpaired)} with {baseline}",
            file=sys.stderr,
        )
    if args.fail_if_worse and worse:
        print(f"tessera: worse than {baseline}, {', '.join(worse)}", file=sys.stderr)
        code = 1
    if loose:
        print(
            f"tessera: not shown to be at most {margin:g} worse than {baseline}, "
            f"{', '.join(loose)}",
            file=sys.stderr,
        )
        code = 1
    if few:
        print(
            f"tessera: fewer than {min_paired} graded samples shared with {baseline}, "
            f"{', '.join(few)}",
            file=sys.stderr,
        )
        code = 1
    return code


def _note_prompts(paths: dict[str, Path], baseline: str) -> None:
    """Say when the manifests next to the runs show prompts other than the baseline's.

    Runs without a manifest are left out. The note never changes the exit status.
    """
    found: dict[str, Any] = {}
    for name, path in paths.items():
        kept = manifest.sidecar(path)
        try:
            prompts = manifest.read(kept).get("prompts") if kept.is_file() else None
        except (OSError, ValueError):
            # a manifest that can't be read says nothing either way
            prompts = None
        if prompts:
            found[name] = prompts
    if baseline not in found:
        return
    other = [
        name
        for name, prompts in found.items()
        if not manifest.same_prompts(prompts, found[baseline])
    ]
    if other:
        print(
            f"tessera: {', '.join(other)} graded with other prompts than {baseline}, say their "
            "manifests, so part of any change may come from the prompts",
            file=sys.stderr,
        )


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
                (f"needs {', '.join(c.requires)}", bool(c.requires)),
            )
            if on
        ]
        extra = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  {c.weight:+g}  {c.id}{extra}", file=out)
    return 0


def run_lint(args: argparse.Namespace, out: TextIO) -> int:
    if getattr(args, "probe", False):
        return run_probe(args, out)
    given = [f for f, on in (("-j", args.judge), ("--json", args.json)) if on]
    if args.max_false_pass is not None:
        given.append("--max-false-pass")
    if given:
        raise ValueError(f"{' and '.join(given)} {'need' if given[1:] else 'needs'} --probe")
    issues = lint(Rubric.load(args.rubric))
    against = getattr(args, "against", None)
    if getattr(args, "ids", False) or against:
        found = issues + lint_ids(args.rubric, against=against)
        issues = sorted(found, key=lambda i: i.level != "warning")
    for issue in issues:
        print(issue, file=out)
    warnings = sum(1 for i in issues if i.level == "warning")
    notes = len(issues) - warnings
    print(f"{warnings} warnings, {notes} notes" if issues else "looks fine", file=out)
    return 1 if warnings or (args.strict and notes) else 0


def run_probe(args: argparse.Namespace, out: TextIO) -> int:
    """``lint --probe``, how often the judge passes responses with nothing in them."""
    from tessera import probes

    if args.ids or args.against or args.strict:
        raise ValueError("--probe only runs the probes, leave out --ids, --against and --strict")
    limit = args.max_false_pass
    if limit is not None and not 0 <= limit <= 1:
        raise ValueError("--max-false-pass is a share of the probe answers, between 0 and 1")
    if not args.judge:
        raise TesseraError("--probe needs a judge, pass -j")
    rubric = Rubric.load(args.rubric)
    report = asyncio.run(probes.probe(rubric, make_grader(args)))
    if args.json:
        print(json.dumps(finite(report.to_dict()), indent=2), file=out)
    else:
        print(report.markdown(), end="", file=out)
    if not report.criteria:
        print("tessera: no criterion in the rubric earns points, nothing to probe", file=sys.stderr)
    if report.suggests_fence:
        print(
            f"tessera: the {' and '.join(report.through())} probes got through, --fence nonce "
            "breaks up text that looks like the end of the response or of a chat turn",
            file=sys.stderr,
        )
    # nothing to probe means nothing can pass, so the gate holds
    if limit is None or not report.criteria:
        return 0
    if report.rate is None:
        print("tessera: no probe was answered, so the false pass rate is unknown", file=sys.stderr)
        return 1
    if report.rate > limit:
        print(f"tessera: false pass rate {report.rate:.3f} is above {limit:g}", file=sys.stderr)
        return 1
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


def run_merge(args: argparse.Namespace, out: TextIO) -> int:
    """Join the results of a run's shards, in input order with -i or --otel."""
    from tessera import shards

    order: list[str] | None = None
    source = args.input or args.otel
    if args.input:
        order = list(_input_ids(args.input))
    elif args.otel:
        from tessera.agents.otel import trace_samples

        # the ids grade --otel gave each trace
        order = [s.id for s in trace_samples(str(args.otel))]
    merged = shards.merge(args.results, order=order)
    built = record = None
    if args.manifest is not None:
        record = Path(args.manifest) if args.manifest else manifest.sidecar(args.output)
        found = shards.read_manifests(args.results)
        built = shards.merge_manifests(args.results, merged.report, found=found)
        absent = shards.absent_shards(found)
        if absent:
            print(f"tessera: shards {', '.join(absent)} are not among these", file=sys.stderr)
    merged.report.to_jsonl(args.output)
    if record is not None:
        manifest.write(record, finite(built))
    summary = merged.report.summary()
    usage = merged.report.usage()
    if usage is not None:
        summary["usage"] = usage
    print(json.dumps(finite(summary), indent=2), file=out)
    if merged.missing:
        shown = ", ".join(repr(i) for i in merged.missing[:10])
        more = f" and {len(merged.missing) - 10} more" if len(merged.missing) > 10 else ""
        print(
            f"tessera: {len(merged.missing)} ids in {source} have no result in these "
            f"shards, {shown}{more}",
            file=sys.stderr,
        )
        return 1
    return 0


def run_export(args: argparse.Namespace, out: TextIO) -> int:
    """Write the results in ``args.results`` in another format, to a file or ``out``."""
    from tessera import export

    if args.threshold is not None and not 0 <= args.threshold <= 1:
        raise ValueError("--threshold is a score, between 0 and 1")
    # every row, a repeated id is another try and gets its own records
    samples = load_report(args.results).samples
    # the results file's time, so exporting it twice gives the same records
    moment = args.results.stat().st_mtime_ns
    records, note = _export_records(
        samples,
        args.to,
        moment,
        name=args.name,
        criteria=not args.no_criteria,
        threshold=args.threshold,
        reasons=not args.no_reasons,
        trace_keys=tuple(args.trace_key or export.TRACE_KEYS),
        span_keys=tuple(args.span_key or export.SPAN_KEYS),
    )
    if args.output:
        export.write_jsonl(args.output, records)
    else:
        out.writelines(export.dumps(r) + "\n" for r in records)
    print(f"tessera: {note}", file=sys.stderr)
    return 0 if records else 1


def _export_records(
    samples: list[SampleResult],
    to: str,
    moment: int,
    *,
    name: str = "tessera",
    criteria: bool = True,
    threshold: float | None = None,
    reasons: bool = True,
    trace_keys: Sequence[str] | None = None,
    span_keys: Sequence[str] | None = None,
    where: str = "",
) -> tuple[list[dict[str, Any]], str]:
    """The records tessera export writes for ``samples``, and its note on what it wrote.

    ``moment`` is the time on the records, in nanoseconds, and ``where`` the file the
    note says they went to.
    """
    from datetime import datetime, timezone

    from tessera import export

    seconds, micros = divmod(moment // 1000, 1_000_000)
    stamp = datetime.fromtimestamp(seconds, timezone.utc).replace(microsecond=micros)
    trace_keys = tuple(trace_keys or export.TRACE_KEYS)
    span_keys = tuple(span_keys or export.SPAN_KEYS)
    records: list[dict[str, Any]] = []
    events = unlinked = valueless = 0
    # the tries of a repeated id are numbered, so each keeps its own records
    for sample, n in zip(samples, export.try_numbers(samples), strict=True):
        found = export.evaluations(
            sample,
            name=name,
            criteria=criteria,
            threshold=threshold,
            reasons=reasons,
            trace_keys=trace_keys,
            span_keys=span_keys,
            try_number=n,
        )
        link = export.link_of(sample.metadata, trace_keys=trace_keys, span_keys=span_keys)
        if to == "otel":
            unlinked += link.trace_id is None
            events += len(found)
            records.append(export.to_otel(found, time_unix_nano=moment))
        elif to == "phoenix":
            unlinked += link.trace_id is None and link.span_id is None
            records += export.to_phoenix(found)
        else:
            items = export.to_langfuse(found, timestamp=stamp.isoformat().replace("+00:00", "Z"))
            if link.trace_id is None:
                unlinked += 1
            else:
                valueless += len(found) - len(items)
            records += items
    total = len(samples)
    to_file = f" to {where}" if where else ""
    if to == "otel":
        note = f"wrote {events} events for {total} samples{to_file}"
        if unlinked:
            note += f", {unlinked} of them with no usable trace id, so not attached to a trace"
    else:
        what = "annotations" if to == "phoenix" else "scores"
        ids = "trace or span id" if to == "phoenix" else "trace id"
        note = f"wrote {len(records)} {what} for {total} samples{to_file}"
        if unlinked:
            note += f", {unlinked} samples had no usable {ids} and were left out"
        if valueless:
            note += f", {valueless} records with no value, N/A, errors or not graded, were left out"
    return records, note


# judge cards and the rubric doctor

# the grade options calibrate takes as well, so a card measures what grade will run
CALIBRATE_OPTIONS = frozenset(
    {
        "judge",
        "grader",
        "panel",
        "threshold",
        "tune",
        "num_ctx",
        "temperature",
        "retries",
        "refit",
        "tokens",
        "fence",
        "constrain",
        "context_window",
        "concurrency",
        "parallel",
        "cache",
        "max_in_flight",
        "circuit_breaker",
        "on_error",
        "trajectories",
        "early_exit",
    }
)


def _card_commands(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    grade: argparse.ArgumentParser,
    common: argparse.ArgumentParser,
) -> None:
    calibrate = sub.add_parser(
        "calibrate",
        parents=[common],
        help="measure how well a judge agrees with people on a rubric, and write a judge card",
    )
    calibrate.add_argument("rubric", help="rubric file or preset:NAME")
    calibrate.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="jsonl file of rows people labelled, like grade -i takes, each with labels, a "
        "score from 0 to 1, or both",
    )
    calibrate.add_argument(
        "-o", "--output", type=Path, required=True, help="write the judge card here"
    )
    calibrate.add_argument(
        "--results",
        type=Path,
        help="results already graded on the labelled rows, from grade -o, to use instead of "
        "grading them again",
    )
    calibrate.add_argument(
        "--alpha",
        type=float,
        help="with --panel cascade, pick each stage's threshold so the answers that stand "
        "disagree with people at most this often",
    )
    calibrate.add_argument(
        "--delta", type=float, help="with --alpha, the chance the bound fails, 0.1 by default"
    )
    calibrate.add_argument(
        "--abstain",
        action="store_true",
        help="with --alpha, test the last stage too, and leave a criterion ungraded when it "
        "is unsure",
    )
    # the grader options are grade's own, so the two can't drift apart
    for action in grade._actions:
        if action.dest in CALIBRATE_OPTIONS:
            calibrate._add_action(action)

    doctor = sub.add_parser(
        "doctor",
        parents=[common],
        help="point out criteria that grade badly, read from graded results without calling a "
        "judge",
    )
    doctor.add_argument("rubric", help="rubric file or preset:NAME")
    doctor.add_argument(
        "results", nargs="+", help="jsonl files written by grade -o, or name=file to pick the name"
    )
    doctor.add_argument(
        "--labels",
        type=Path,
        metavar="LABELLED",
        help="rows people labelled, as calibrate takes them, to compare the verdicts with",
    )
    doctor.add_argument("--json", action="store_true", help="print what was found as json")
    doctor.add_argument(
        "--strict", action="store_true", help="exit with status 1 when any criterion is flagged"
    )


def _card_for(args: argparse.Namespace, rubric: Rubric) -> JudgeCard | None:
    """The card --card names, refused when it was made for another rubric."""
    path = getattr(args, "card", None)
    if path is None:
        return None
    from tessera.cards import JudgeCard

    card = JudgeCard.load(path)
    card.check_rubric(rubric, name=str(path))
    return card


def _use_card(card: JudgeCard | None, args: argparse.Namespace, grader: Grader) -> None:
    """Apply ``card`` to ``grader``, and say on stderr where the run differs from it."""
    if card is None:
        return
    name = str(args.card)
    # a manifest records --early-exit with the grader, and so does a card
    early = bool(getattr(args, "early_exit", False))
    notes = card.apply(grader, name=name)
    notes += card.differences(grader, name=name, early_exit=early)
    for note in notes:
        print(f"tessera: {note}", file=sys.stderr)


def _card_section(args: argparse.Namespace, paths: dict[str, Path], runs: dict[str, Report]) -> str:
    """report --card, each run's mean corrected by the card's scores, as markdown."""
    path = getattr(args, "card", None)
    if path is None:
        return ""
    from tessera.cards import JudgeCard, corrected_section

    card = JudgeCard.load(path)
    if not card.scores or len(card.scores) < 2:
        # the report stands without the section, and so does its exit status
        print(
            f"tessera: {path} holds fewer than 2 samples scored by people, so it can't correct "
            "a mean and the report leaves that section out. Give the labelled rows a score "
            "from 0 to 1 and calibrate again",
            file=sys.stderr,
        )
        return ""
    own = card.calibrator()
    unknown = f"so its mean is corrected as for a run graded without the calibrator {path} holds"
    calibrated: list[str] = []
    for name, run in paths.items():
        kept = manifest.sidecar(run)
        if not kept.is_file():
            print(
                f"tessera: no manifest next to {run} to check against {path}, so the card is "
                "taken to fit it",
                file=sys.stderr,
            )
            if own is not None:
                print(f"tessera: nothing says how {run} was graded, {unknown}", file=sys.stderr)
            continue
        found = manifest.read(kept)
        info = found.get("rubric")
        before = info.get("fingerprint") if isinstance(info, dict) else None
        if before and before != card.rubric.fingerprint:
            raise TesseraError(
                f"{run} was graded with another rubric than {path} was made for, says {kept}, "
                "so the card can't correct its mean"
            )
        for note in card.differences(found, name=str(path), run=f"run {name}"):
            print(f"tessera: {note}", file=sys.stderr)
        if own is None:
            continue
        grader = found.get("grader")
        if not isinstance(grader, dict):
            print(f"tessera: {kept} doesn't say how {run} was graded, {unknown}", file=sys.stderr)
        elif grader.get("calibrator") == {"type": "PlattScaler", "a": own.a, "b": own.b}:
            if card.calibrated_scores and len(card.calibrated_scores) >= 2:
                calibrated.append(name)
            else:
                print(
                    f"tessera: run {name} was graded with the calibrator {path} holds, and the "
                    "card has no scores rescored with it, so the corrected mean leans the way "
                    "the calibrator moved the judge. Calibrate again",
                    file=sys.stderr,
                )
    return corrected_section(card, runs, name=str(path), calibrated=calibrated)


async def run_calibrate(args: argparse.Namespace, out: TextIO) -> int:
    from tessera import cards
    from tessera.labels import load_labelled

    if args.alpha is None and (args.delta is not None or args.abstain):
        raise ValueError("--delta and --abstain go with --alpha")
    rubric = Rubric.load(args.rubric)
    labelled = load_labelled(args.input, rubric)
    unexpected: list[SampleResult] = []
    if args.results is not None:
        card = _card_from_results(args, rubric, labelled)
    else:
        if args.alpha is not None and (args.panel != "cascade" or len(args.judge or []) < 2):
            raise ValueError(
                "--alpha picks a cascade's thresholds, pass --panel cascade and two or more judges"
            )
        if any(c.check is None for c in rubric.criteria) and not args.judge:
            raise TesseraError("this rubric needs a judge, pass --judge")
        card, report = await cards._calibrate(
            rubric,
            labelled,
            make_grader(args),
            alpha=args.alpha,
            delta=0.1 if args.delta is None else args.delta,
            abstain=args.abstain,
            parallel=args.parallel,
            trajectory_key=args.trajectories,
            early_exit=args.early_exit,
            source=args.rubric,
        )
        unexpected = [s for s in report.samples if s.error and s.error.startswith(UNEXPECTED)]
    total = len(labelled.rows)
    if card.samples:
        card.save(args.output)
        out.write(card.markdown())
        missed = total - card.samples
        if missed:
            print(
                f"tessera: {missed} of {total} labelled rows were not graded, and count as "
                "ungraded in the card",
                file=sys.stderr,
            )
    else:
        # a card with nothing graded behind it says nothing
        print(
            f"tessera: none of the {total} labelled rows were graded, so no card was written",
            file=sys.stderr,
        )
    code = _crashed(len(unexpected), total, unexpected[0] if unexpected else None)
    return code if card.samples else 2


def _card_from_results(args: argparse.Namespace, rubric: Rubric, labelled: Labelled) -> JudgeCard:
    """calibrate --results, a card from results graded before."""
    from tessera import cards

    if args.alpha is not None:
        raise ValueError(
            "--alpha grades the labelled rows with each cascade stage on its own, so it "
            "can't use --results"
        )
    found = load_report(args.results).samples
    by_id = {s.id: s for s in found}
    if len(by_id) < len(found):
        raise TesseraError(f"ids repeat in {args.results}, a card needs one result per row")
    missing = [row.id for row in labelled.rows if row.id not in by_id]
    if missing:
        raise TesseraError(
            f"{args.results} has no result for {len(missing)} of the labelled rows, the first "
            f"is {missing[0]!r}. Grade the labelled file, or calibrate without --results"
        )
    extra = len(by_id) - len(labelled.rows)
    if extra:
        print(
            f"tessera: {extra} results in {args.results} have no labelled row and are left out",
            file=sys.stderr,
        )
    kept = manifest.sidecar(args.results)
    setup: dict[str, Any] | None = None
    if kept.is_file():
        record = manifest.read(kept)
        info = record.get("rubric")
        before = info.get("fingerprint") if isinstance(info, dict) else None
        if before and before != rubric.fingerprint():
            raise TesseraError(
                f"the results in {args.results} were graded with another rubric, says {kept}"
            )
        setup = cards.from_manifest(record)
    elif args.judge:
        # described, not called, and without opening the cache
        setup = cards.describe(
            make_grader(argparse.Namespace(**{**vars(args), "cache": None})),
            early_exit=bool(args.early_exit),
        )
    else:
        print(
            f"tessera: no manifest next to {args.results} and no --judge, so the card can't "
            "say what graded the results",
            file=sys.stderr,
        )
    # the scores rescored with the card's calibrator count ungraded criteria as the run did
    described = setup.get("grader") if setup else None
    said = described.get("on_error") if isinstance(described, dict) else None
    on_error = said if said in ERROR_POLICIES else args.on_error
    card = cards.make_card(
        rubric,
        {row.id: by_id[row.id] for row in labelled.rows},
        labelled.labels,
        scores=labelled.scores,
        source=args.rubric,
        on_error=cast(ErrorPolicy, on_error),
    )
    return card.model_copy(update=setup) if setup else card


def run_doctor(args: argparse.Namespace, out: TextIO) -> int:
    from tessera.doctor import diagnose

    rubric = Rubric.load(args.rubric)
    found = diagnose(rubric, run_names(args.results), labels=args.labels)
    if args.json:
        print(json.dumps(finite(found.to_dict()), indent=2), file=out)
    else:
        out.write(found.markdown())
    return 1 if args.strict and found.flags else 0


def _start_logging(args: argparse.Namespace) -> logging.Handler | None:
    """A stderr handler on the tessera logger for -v and --debug, None without them."""
    verbose = getattr(args, "verbose", 0) or 0
    if getattr(args, "debug", False):
        verbose = 2
    if not verbose:
        return None
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(name)s %(levelname)s: %(message)s"))
    found = logging.getLogger("tessera")
    found.addHandler(handler)
    found.setLevel(logging.INFO if verbose == 1 else logging.DEBUG)
    return handler


def _stop_logging(handler: logging.Handler | None) -> None:
    if handler is not None:
        found = logging.getLogger("tessera")
        found.removeHandler(handler)
        found.setLevel(logging.NOTSET)


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler = _start_logging(args)
    try:
        return _run(args, out)
    finally:
        _stop_logging(handler)


def _run(args: argparse.Namespace, out: TextIO | None) -> int:
    stream = out or sys.stdout
    try:
        if args.command == "export":
            return run_export(args, stream)
        if args.command == "validate":
            return run_validate(args, stream)
        if args.command == "presets":
            return run_presets(args, stream)
        if args.command == "lint":
            return run_lint(args, stream)
        if args.command == "report":
            return run_report(args, stream)
        if args.command == "doctor":
            return run_doctor(args, stream)
        if args.command == "merge":
            return run_merge(args, stream)
        if args.command == "mcp":
            from tessera.server import main as serve

            serve()
            return 0
        estimator = getattr(args, "tokens", None)
        before = tokens.use_estimator(estimator) if estimator else None
        try:
            if args.command == "calibrate":
                return asyncio.run(run_calibrate(args, stream))
            return asyncio.run(run_grade(args, stream))
        finally:
            if estimator:
                tokens.use_estimator(before)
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
