"""Step level verdicts for an agent run.

Instead of asking whether the run as a whole met a rubric, ask the judge about each
move the agent made. That gives a process score, the share of good steps, and the
first step that went wrong, which is usually where to start reading a failed run.

The run is walked in windows that fit the judge, and each window asks for a label
on several steps at once so a long run doesn't cost one call per step.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

from tessera.agents.trajectory import Trajectory, render_step
from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge, Message
from tessera.prompts import render
from tessera.tokens import estimate_messages, estimate_tokens

STEP_SYSTEM = """\
You check an agent's run one step at a time. For each step you are asked about, decide \
whether it was a sound move given the task and what the agent knew at that point.

A step is BAD when it calls the wrong tool, passes wrong arguments, ignores an error a \
tool returned, states something the transcript does not support, repeats earlier work \
for no reason, or gives up too early. Otherwise it is GOOD. Earlier steps are shown for \
context, judge only the steps you are asked about."""

STEP_USER = """\
{{task_block}}<transcript>
{{transcript}}
</transcript>

Label these steps: {{targets}}
One line each, like this.
{{example}}"""

STEP_REPAIR = """\
I could not read labels in that reply. Answer again with one line per step, like this.
{{example}}"""

_LINE = re.compile(
    r"^[ \t>*#-]*(?:s|step[ \t]*)?\[?(\d+)\]?[ \t*]*[:.)=-]+[ \t*]*"
    r"(good|bad|ok|okay|fine|wrong|error|yes|no)\b[ \t*]*(?:[|:,.-]+[ \t]*)?(?P<reason>[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
_GOOD = {"good", "ok", "okay", "fine", "yes"}


@dataclass(frozen=True)
class StepVerdict:
    step: int
    ok: bool | None
    reason: str = ""
    agent: str | None = None


@dataclass
class StepReport:
    verdicts: list[StepVerdict] = field(default_factory=list)

    @property
    def judged(self) -> list[StepVerdict]:
        return [v for v in self.verdicts if v.ok is not None]

    @property
    def score(self) -> float:
        """Share of judged steps that were good."""
        judged = self.judged
        return sum(1 for v in judged if v.ok) / len(judged) if judged else 0.0

    @property
    def first_error(self) -> StepVerdict | None:
        bad = [v for v in self.verdicts if v.ok is False]
        return min(bad, key=lambda v: v.step) if bad else None

    @property
    def errors(self) -> list[StepVerdict]:
        return [v for v in self.verdicts if v.ok is False]


def parse_steps(text: str, wanted: set[int]) -> dict[int, tuple[bool, str]]:
    found: dict[int, tuple[bool, str]] = {}
    for match in _LINE.finditer(text):
        index = int(match.group(1))
        if index in wanted:
            found[index] = (match.group(2).lower() in _GOOD, match.group("reason").strip(" |*"))
    return found


class StepGrader:
    """Labels every agent step GOOD or BAD.

    ``targets`` picks which roles get a label, assistant turns by default since
    those are the agent's decisions. ``overlap`` steps from the previous window are
    repeated so the judge sees what led up to the next step, but each step is only
    labelled once.
    """

    def __init__(
        self,
        grader: Grader | Judge | str,
        *,
        max_step_tokens: int = 300,
        overlap: int = 2,
        max_targets: int = 6,
    ) -> None:
        self.grader = grader if isinstance(grader, Grader) else PerCriterion(grader)
        self.max_step_tokens = max_step_tokens
        self.overlap = overlap
        self.max_targets = max_targets

    def messages(
        self, trajectory: Trajectory, steps: list[int], targets: list[int]
    ) -> list[Message]:
        text = "\n".join(
            render_step(i, trajectory.steps[i - 1], self.max_step_tokens) for i in steps
        )
        task = trajectory.question
        user = render(
            STEP_USER,
            task_block=f"<task>\n{task.strip()}\n</task>\n\n" if task else "",
            transcript=text,
            targets=", ".join(f"S{i}" for i in targets),
            example=_example(targets),
        )
        return [{"role": "system", "content": STEP_SYSTEM}, {"role": "user", "content": user}]

    def plan(self, trajectory: Trajectory) -> list[tuple[list[int], list[int]]]:
        """Windows as ``(steps shown, steps to label)`` pairs."""
        shown = [i for i, s in enumerate(trajectory.steps, 1) if s.role != "system"]
        targets = {i for i in shown if trajectory.steps[i - 1].role == "assistant"}
        empty = estimate_messages(self.messages(trajectory, [], []))
        room = self.grader.budget(64 + 40 * self.max_targets).prompt_tokens - empty
        cost = {
            i: estimate_tokens(render_step(i, trajectory.steps[i - 1], self.max_step_tokens)) + 1
            for i in shown
        }
        out: list[tuple[list[int], list[int]]] = []
        # steps already labelled come back in the next window as context only
        done: set[int] = set()
        start = 0
        while start < len(shown):
            used, end, picked = 0, start, 0
            while end < len(shown):
                i = shown[end]
                fresh = i in targets and i not in done
                over = used + cost[i] > room or (fresh and picked == self.max_targets)
                if end > start and over:
                    break
                used += cost[i]
                picked += fresh
                end += 1
            window = shown[start:end]
            labelled = [i for i in window if i in targets and i not in done]
            done.update(labelled)
            if labelled:
                out.append((window, labelled))
            if end >= len(shown):
                break
            start = max(start + 1, end - self.overlap)
        return out

    async def grade(self, trajectory: Trajectory) -> StepReport:
        gate = asyncio.Semaphore(self.grader.concurrency)

        async def run(steps: list[int], targets: list[int]) -> list[StepVerdict]:
            wanted = set(targets)
            repair = render(STEP_REPAIR, example=_example(targets))

            def parse(text: str) -> dict[int, tuple[bool, str]] | None:
                return parse_steps(text, wanted) or None

            async with gate:
                parsed, _, _, _ = await self.grader.ask(
                    self.messages(trajectory, steps, targets),
                    parse,
                    repair,
                    max_tokens=self.grader.max_tokens + 40 * len(targets),
                )
            labels = parsed or {}
            return [
                StepVerdict(
                    step=i,
                    ok=labels[i][0] if i in labels else None,
                    reason=labels[i][1] if i in labels else "",
                    agent=trajectory.steps[i - 1].agent,
                )
                for i in targets
            ]

        parts = await asyncio.gather(*(run(s, t) for s, t in self.plan(trajectory)))
        verdicts = [v for part in parts for v in part]
        return StepReport(verdicts=sorted(verdicts, key=lambda v: v.step))


def _example(targets: list[int]) -> str:
    sample = targets[:2] or [1]
    lines = [f"S{sample[0]}: GOOD | short reason"]
    if len(sample) > 1:
        lines.append(f"S{sample[1]}: BAD | short reason")
    return "\n".join(lines)
