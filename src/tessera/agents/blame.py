"""Which agent, and which step, broke a failed run.

Follows the three ways of asking from Zhang et al. 2025, "Which Agent Causes Task
Failures and When?".

    all_at_once     show the whole run, ask for the step and the agent
    step_by_step    walk forward and ask, for each step, whether this is the one
    binary_search   ask which half holds the mistake until one step is left

All at once is one call but needs the whole run in context. Binary search needs
about log2 of the number of steps and only ever shows part of the run, which is what
makes it practical for a small judge. ``auto`` picks between the two by size.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from tessera.agents.trajectory import Trajectory, render_step
from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge, Message
from tessera.parsing import parse_verdict
from tessera.prompts import render
from tessera.tokens import estimate_messages, estimate_tokens

Method = Literal["auto", "all_at_once", "step_by_step", "binary_search"]

BLAME_SYSTEM = """\
This agent run failed at its task. Your job is to find the decisive mistake, the \
earliest step that, had it been done right, would most likely have led to success.

Only steps by an agent can be the mistake. Tool results and user messages are what the \
agents saw."""

ALL_USER = """\
{{context}}<transcript>
{{transcript}}
</transcript>

Reply with three lines.
reason: one short sentence
step: the number of the step with the decisive mistake
agent: the name of the agent that made it, or none"""

STEP_USER = """\
{{context}}<transcript>
{{transcript}}
</transcript>

Is step {{step}} the decisive mistake?
Reply with two lines.
reason: one short sentence
verdict: YES or NO"""

HALF_USER = """\
{{context}}<transcript>
{{transcript}}
</transcript>

The decisive mistake is somewhere in steps {{lo}} to {{hi}}. Is it in steps {{lo}} to \
{{mid}}, or in steps {{next}} to {{hi}}?
Reply with two lines.
reason: one short sentence
answer: FIRST or SECOND"""

_STEP = re.compile(r"\bstep\b[\"'*\s]*[:=][\"'*\s]*\[?(\d+)", re.IGNORECASE)
_AGENT = re.compile(r"\bagent\b[\"'*\s]*[:=][\"'*\s]*([^\n*\"']+)", re.IGNORECASE)
_HALF = re.compile(
    r"\banswer\b[\"'*\s]*[:=][\"'*\s]*(first|second|1|2|a|b)\b|^\W*(first|second)\W*$",
    re.IGNORECASE | re.MULTILINE,
)
_REASON = re.compile(r"\breason\b[\"'*\s]*[:=]\s*([^\n]+)", re.IGNORECASE)


@dataclass(frozen=True)
class Blame:
    step: int | None
    agent: str | None
    reason: str
    method: str
    calls: int


class Blamer:
    """Finds the decisive mistake in a failed run.

    ``failure`` describes what went wrong, and ``expected`` what the right outcome
    would have been. Either helps the judge a lot, small ones especially.
    """

    def __init__(self, grader: Grader | Judge | str, *, max_step_tokens: int = 250) -> None:
        self.grader = grader if isinstance(grader, Grader) else PerCriterion(grader)
        self.max_step_tokens = max_step_tokens

    def _context(self, trajectory: Trajectory, failure: str | None, expected: str | None) -> str:
        parts = []
        if trajectory.question:
            parts.append(f"<task>\n{trajectory.question.strip()}\n</task>")
        if failure:
            parts.append(f"<failure>\n{failure.strip()}\n</failure>")
        if expected:
            parts.append(f"<expected>\n{expected.strip()}\n</expected>")
        return "\n\n".join(parts) + "\n\n" if parts else ""

    def _render(self, trajectory: Trajectory, steps: list[int], room: int) -> str:
        """Render ``steps``, shrinking each one until the lot fits ``room`` tokens."""
        per_step = self.max_step_tokens
        while True:
            text = "\n".join(render_step(i, trajectory.steps[i - 1], per_step) for i in steps)
            if estimate_tokens(text) <= room or per_step <= 30:
                return text
            per_step = max(30, per_step * 2 // 3)

    def _room(self, template: str, context: str, **slots: str) -> int:
        empty = render(template, context=context, transcript="", **slots)
        messages: list[Message] = [
            {"role": "system", "content": BLAME_SYSTEM},
            {"role": "user", "content": empty},
        ]
        return self.grader.budget().prompt_tokens - estimate_messages(messages)

    def _messages(self, user: str) -> list[Message]:
        return [{"role": "system", "content": BLAME_SYSTEM}, {"role": "user", "content": user}]

    async def blame(
        self,
        trajectory: Trajectory,
        *,
        method: Method = "auto",
        failure: str | None = None,
        expected: str | None = None,
    ) -> Blame:
        candidates = [i for i, s in enumerate(trajectory.steps, 1) if s.role == "assistant"]
        if not candidates:
            return Blame(None, None, "no agent steps to blame", method, 0)
        context = self._context(trajectory, failure, expected)
        shown = [i for i, s in enumerate(trajectory.steps, 1) if s.role != "system"]
        if method == "auto":
            room = self._room(ALL_USER, context)
            full = "\n".join(
                render_step(i, trajectory.steps[i - 1], self.max_step_tokens) for i in shown
            )
            method = "all_at_once" if estimate_tokens(full) <= room else "binary_search"
        if method == "all_at_once":
            return await self._all_at_once(trajectory, shown, candidates, context)
        if method == "step_by_step":
            return await self._step_by_step(trajectory, shown, candidates, context)
        return await self._binary_search(trajectory, candidates, context)

    async def _all_at_once(
        self, trajectory: Trajectory, shown: list[int], candidates: list[int], context: str
    ) -> Blame:
        text = self._render(trajectory, shown, self._room(ALL_USER, context))
        user = render(ALL_USER, context=context, transcript=text)

        def parse(reply: str) -> tuple[int, str] | None:
            found = _STEP.findall(reply)
            if not found:
                return None
            return int(found[-1]), _reason(reply)

        parsed, completion, calls, _ = await self.grader.ask(
            self._messages(user),
            parse,
            "Answer again with the three lines, reason, step and agent.",
        )
        if parsed is None:
            return Blame(None, None, "could not read an answer", "all_at_once", calls)
        step, reason = parsed
        step = _nearest(step, candidates)
        agent = trajectory.steps[step - 1].agent
        if agent is None and completion is not None:
            named = _AGENT.findall(completion.text)
            agent = named[-1].strip() if named and named[-1].strip().lower() != "none" else None
        return Blame(step, agent, reason, "all_at_once", calls)

    async def _step_by_step(
        self, trajectory: Trajectory, shown: list[int], candidates: list[int], context: str
    ) -> Blame:
        calls = 0
        for step in candidates:
            visible = [i for i in shown if i <= step]
            room = self._room(STEP_USER, context, step=str(step))
            # keep the most recent steps when the history no longer fits
            while (
                len(visible) > 1
                and estimate_tokens(self._render(trajectory, visible, 10**9)) > room
            ):
                visible = visible[1:]
            text = self._render(trajectory, visible, room)
            user = render(STEP_USER, context=context, transcript=text, step=str(step))
            parsed, _, used, _ = await self.grader.ask(
                self._messages(user), parse_verdict, "Answer again. verdict: YES or NO"
            )
            calls += used
            if parsed is not None and parsed.label == "yes":
                agent = trajectory.steps[step - 1].agent
                return Blame(step, agent, parsed.reason, "step_by_step", calls)
        return Blame(None, None, "no step was singled out", "step_by_step", calls)

    async def _binary_search(
        self, trajectory: Trajectory, candidates: list[int], context: str
    ) -> Blame:
        lo, hi = 0, len(candidates) - 1
        calls = 0
        reason = ""
        asked = answered = 0
        while lo < hi:
            mid = (lo + hi) // 2
            first, last = candidates[lo], candidates[hi]
            # show everything between the two ends, tool results included
            steps = [i for i in range(first, last + 1) if trajectory.steps[i - 1].role != "system"]
            slots = {
                "lo": str(first),
                "hi": str(last),
                "mid": str(candidates[mid]),
                "next": str(candidates[mid + 1]),
            }
            text = self._render(trajectory, steps, self._room(HALF_USER, context, **slots))
            user = render(HALF_USER, context=context, transcript=text, **slots)
            parsed, _, used, _ = await self.grader.ask(
                self._messages(user), _parse_half, "Answer again. answer: FIRST or SECOND"
            )
            calls += used
            asked += 1
            if parsed is None:
                # no answer, assume the earlier half, mistakes tend to come early
                hi = mid
                continue
            answered += 1
            half, reason = parsed
            if half == 1:
                hi = mid
            else:
                lo = mid + 1
        if asked and not answered:
            # every step of the search was a guess, so there is no finding
            return Blame(None, None, "could not read an answer", "binary_search", calls)
        step = candidates[lo]
        return Blame(step, trajectory.steps[step - 1].agent, reason, "binary_search", calls)


def _parse_half(reply: str) -> tuple[int, str] | None:
    found = _HALF.findall(reply)
    if not found:
        return None
    word = next(w for w in reversed(found[-1]) if w).lower()
    return (1 if word in ("first", "1", "a") else 2), _reason(reply)


def _reason(reply: str) -> str:
    found = _REASON.search(reply)
    return found.group(1).strip() if found else ""


def _nearest(step: int, candidates: list[int]) -> int:
    """Judges sometimes name a tool result step, move to the agent step that caused it."""
    earlier = [c for c in candidates if c <= step]
    return earlier[-1] if earlier else candidates[0]


async def blame(
    trajectory: Trajectory,
    judge: Grader | Judge | str,
    *,
    method: Method = "auto",
    failure: str | None = None,
    expected: str | None = None,
) -> Blame:
    """Shortcut for ``Blamer(judge).blame(...)``."""
    return await Blamer(judge).blame(trajectory, method=method, failure=failure, expected=expected)
