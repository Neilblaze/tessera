"""How often does blame name the agent and the step that broke a failed run?

Runs tessera's ``Blamer`` on Who&When, from Zhang et al. 2025, "Which Agent Causes Task
Failures and When?" (https://arxiv.org/abs/2505.00212), whose ways of asking blame
follows. Each case is a failed multi agent run with the agent and the step that people
said decided the failure.

    https://github.com/ag2ai/Agents_Failure_Attribution (folder Who&When)
    https://huggingface.co/datasets/Kevin355/Who_and_When

The GitHub folder holds two subsets, ``Hand-Crafted`` with 58 runs of Magentic-One and
``Algorithm-Generated`` with 126 runs of agent teams built by CaptainAgent, as one JSON
file per case named by number, ``1.json`` and on. A hand-crafted case looks like this.

    {"history": [{"content": "...", "role": "human"},
                 {"content": "...", "role": "Orchestrator (thought)"},
                 {"content": "...", "role": "Orchestrator (-> WebSurfer)"},
                 {"content": "...", "role": "WebSurfer"}, ...],
     "question": "...", "ground_truth": "...", "is_corrected": false,
     "question_ID": "...", "mistake_agent": "WebSurfer", "mistake_step": "12",
     "mistake_reason": "..."}

An algorithm-generated case names the speaker in ``name``, its ``role`` being
``assistant`` or ``user``, and also has ``level`` and ``system_prompt``, a mapping from
agent to prompt.

    {"is_correct": false, "question": "...", "question_ID": "...", "level": "2",
     "ground_truth": "...",
     "history": [{"content": "...", "name": "Excel_Expert", "role": "assistant"},
                 {"content": "...", "name": "Computer_terminal", "role": "user"}, ...],
     "mistake_agent": "Excel_Expert", "mistake_step": "0", "mistake_reason": "...",
     "system_prompt": {"Excel_Expert": "..."}}

The Hugging Face copy has the same cases as one parquet file per subset, with the same
fields except ``level`` and ``system_prompt``, and with ``groundtruth`` and a
``mistake_type`` in the hand-crafted one. Parquet needs a library to read, so export it
to ``Hand-Crafted.jsonl`` and ``Algorithm-Generated.jsonl``, one case per line, and
those are read in place of the folders.

``mistake_step`` is a string counting ``history`` entries from 0, which is how the
paper's own scripts read it, and the agent is the speaker, ``role`` in hand-crafted cases
and ``name`` in algorithm-generated ones. Each entry becomes a step here. ``human``
is the user, ``Computer_terminal`` and ``ComputerTerminal`` only run code and become
tool results, and every other speaker is an agent, named without a part in brackets
like ``(thought)``, which is kept at the start of the step's text. Agents are compared
with case ignored, since the labels write both ``WebSurfer`` and ``Websurfer``.

The paper's scripts put the right answer in the prompt, and so does this one, as what
should have happened. ``--no-answer`` leaves it out.

    python benchmarks/blame.py -j ollama:qwen3:4b
    python benchmarks/blame.py -j ollama:qwen3:4b -d Who\\&When -m binary_search -m auto
    python benchmarks/blame.py -j vllm:Qwen/Qwen3-4B-Instruct-2507 -d Who\\&When -o blame.md

The sample data is two made up cases for each subset, in the GitHub layout. It is
enough to see the script work and says nothing about any judge.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, get_args

from tessera import PerCriterion
from tessera.agents import Blamer, Step, Trajectory
from tessera.agents.adapters import text_of
from tessera.agents.blame import Method
from tessera.judges import from_spec
from tessera.profiles import tune

HERE = Path(__file__).parent
METHODS: tuple[str, ...] = ("all_at_once", "step_by_step", "binary_search", "hybrid", "auto")
SUBSETS = {"hand-crafted": "Hand-Crafted", "algorithm-generated": "Algorithm-Generated"}
TERMINALS = {"computerterminal"}


@dataclass
class Case:
    id: str
    subset: str
    run: Trajectory
    # the right answer to the task, when the case has one
    answer: str | None
    agent: str
    # the step people blamed, counted from 1 as tessera counts
    step: int


def to_step(entry: Mapping[str, Any]) -> Step:
    """One history entry as a step, see the module docstring."""
    speaker = str(entry.get("name") or entry.get("role") or "").strip()
    content = text_of(entry.get("content"))
    if speaker.lower() == "human":
        return Step(role="user", content=content)
    if re.sub(r"[^a-z]", "", speaker.lower()) in TERMINALS:
        return Step(role="tool", name=speaker, content=content)
    agent, _, rest = speaker.partition(" (")
    note = rest.removesuffix(")").strip()
    text = f"({note}) {content}" if note else content
    return Step(
        role="assistant", agent=agent.strip() or None, content=text, metadata={"speaker": speaker}
    )


def to_case(case_id: str, subset: str, data: Mapping[str, Any]) -> Case:
    history = data.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError(f"{subset} case {case_id} has no history")
    answer = data.get("ground_truth", data.get("groundtruth"))
    question = data.get("question")
    return Case(
        id=case_id,
        subset=subset,
        run=Trajectory(
            steps=[to_step(e) for e in history],
            task=str(question) if question else None,
        ),
        answer=str(answer) if answer not in (None, "") else None,
        agent=str(data["mistake_agent"]).strip(),
        step=int(str(data["mistake_step"]).strip()) + 1,
    )


def _number(path: Path) -> int:
    digits = "".join(filter(str.isdigit, path.stem))
    return int(digits) if digits else 0


def load(root: Path, subset: str, limit: int | None = None) -> list[Case]:
    """The cases of one subset, from its folder or its JSON lines file."""
    name = SUBSETS[subset]
    folder = root / name
    rows: list[tuple[str, Any]] = []
    if folder.is_dir():
        files = sorted(folder.glob("*.json"), key=_number)
        rows = [(f.stem, json.loads(f.read_text(encoding="utf-8"))) for f in files]
    else:
        lines = root / f"{name}.jsonl"
        if not lines.exists():
            raise FileNotFoundError(f"no {name} folder or {name}.jsonl in {root}")
        found = [line for line in lines.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [(str(n), json.loads(line)) for n, line in enumerate(found, 1)]
    cases = [to_case(case_id, subset, data) for case_id, data in rows]
    return cases[:limit] if limit is not None else cases


@dataclass(frozen=True)
class Outcome:
    agent: bool = False
    # how far the blamed step was from the labelled one, None when no step was named
    distance: int | None = None
    calls: int = 0
    unknown: bool = False
    error: str | None = None


async def blame_case(blamer: Blamer, case: Case, method: str, answer: bool) -> Outcome:
    try:
        found = await blamer.blame(
            case.run, method=_method(method), expected=case.answer if answer else None
        )
    except Exception as exc:
        # one case that breaks costs that case, not the whole run
        return Outcome(error=f"{type(exc).__name__}: {exc}")
    named = found.agent is not None and found.agent.casefold() == case.agent.casefold()
    distance = abs(found.step - case.step) if found.step is not None else None
    return Outcome(agent=named, distance=distance, calls=found.calls, unknown=found.unknown)


def _method(name: str) -> Method:
    if name not in get_args(Method):
        raise ValueError(f"unknown method {name!r}")
    return cast(Method, name)


@dataclass(frozen=True)
class Row:
    method: str
    outcomes: tuple[Outcome, ...]

    def share(self, hit: Callable[[Outcome], bool]) -> float:
        n = len(self.outcomes)
        return sum(1 for o in self.outcomes if hit(o)) / n if n else math.nan

    def within(self, steps: int) -> float:
        return self.share(lambda o: o.distance is not None and o.distance <= steps)

    @property
    def calls(self) -> float:
        n = len(self.outcomes)
        return sum(o.calls for o in self.outcomes) / n if n else math.nan

    @property
    def errors(self) -> int:
        return sum(1 for o in self.outcomes if o.error is not None)


@dataclass
class Run:
    judge: str
    seconds: float
    # subset to its rows, one per method
    rows: dict[str, list[Row]]


async def run_judge(
    spec: str, cases: Mapping[str, Sequence[Case]], args: argparse.Namespace
) -> Run:
    blamer = Blamer(PerCriterion(tune(from_spec(spec)), concurrency=args.concurrency))
    gate = asyncio.Semaphore(args.parallel)

    async def one(case: Case, method: str) -> Outcome:
        async with gate:
            return await blame_case(blamer, case, method, not args.no_answer)

    started = time.perf_counter()
    rows: dict[str, list[Row]] = {}
    for subset, found in cases.items():
        for method in args.method:
            outcomes = await asyncio.gather(*(one(c, method) for c in found))
            rows.setdefault(subset, []).append(Row(method, tuple(outcomes)))
    return Run(spec, time.perf_counter() - started, rows)


def _f(value: float, digits: int = 2) -> str:
    return "" if math.isnan(value) else f"{value:.{digits}f}"


def report(runs: Sequence[Run], cases: Mapping[str, Sequence[Case]], answer: bool) -> str:
    sizes = " and ".join(f"{len(found)} {subset}" for subset, found in cases.items())
    given = "was" if answer else "was not"
    out = [
        "# Blame on Who&When",
        "",
        f"{sizes} failed runs. The right answer {given} in the prompt.",
        "",
        "Agent and step are the share of runs where blame named the labelled agent and the "
        "labelled step, within 1 and within 3 allow that many steps either way, calls is "
        "the mean judge calls a run took, and unknown the share where none of the judge's "
        "replies could be read.",
    ]
    for run in runs:
        out += ["", f"## {run.judge}", "", f"{run.seconds:.1f} seconds."]
        for subset, rows in run.rows.items():
            out += [
                "",
                f"### {subset}",
                "",
                "| method | n | agent | step | within 1 | within 3 | calls | unknown | errors |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for row in rows:
                out.append(
                    f"| {row.method} | {len(row.outcomes)} | {_f(row.share(lambda o: o.agent))} "
                    f"| {_f(row.within(0))} | {_f(row.within(1))} | {_f(row.within(3))} "
                    f"| {_f(row.calls, 1)} | {_f(row.share(lambda o: o.unknown))} "
                    f"| {row.errors} |"
                )
    return "\n".join(out) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-j", "--judge", action="append", required=True, help="judge spec, repeat it"
    )
    parser.add_argument(
        "-d",
        "--data",
        type=Path,
        default=HERE / "data" / "who_and_when",
        help="the Who&When folder, holding Hand-Crafted and Algorithm-Generated",
    )
    parser.add_argument(
        "-m", "--method", action="append", choices=METHODS, help="repeat it, all of them by default"
    )
    parser.add_argument(
        "-s", "--subset", action="append", choices=sorted(SUBSETS), help="both by default"
    )
    parser.add_argument(
        "--no-answer", action="store_true", help="leave the right answer out of the prompt"
    )
    parser.add_argument("--limit", type=int, help="blame only the first this many runs of each")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("-o", "--output", type=Path, help="write the report here")
    args = parser.parse_args(argv)
    args.method = args.method or list(METHODS)
    args.subset = args.subset or list(SUBSETS)
    return args


async def main(argv: Sequence[str] | None = None) -> str:
    args = parse_args(argv)
    cases = {subset: load(args.data, subset, args.limit) for subset in args.subset}
    # one judge at a time, so the timings aren't fighting over the same machine
    runs = [await run_judge(spec, cases, args) for spec in args.judge]
    text = report(runs, cases, not args.no_answer)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    return text


def _cli(argv: Any = None) -> None:
    print(asyncio.run(main(argv)), end="")


if __name__ == "__main__":
    _cli()
