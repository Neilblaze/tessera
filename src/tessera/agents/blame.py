"""Which agent, and which step, broke a failed run.

Follows the three ways of asking from Zhang et al. 2025, "Which Agent Causes Task
Failures and When?".

    all_at_once     show the whole run, ask for the step and the agent
    step_by_step    walk forward and ask, for each step, whether this is the one
    binary_search   ask which half holds the mistake until one step is left

All at once is one call but needs the whole run in context. Binary search needs
about log2 of the number of steps and only ever shows part of the run, which is what
makes it practical for a small judge. ``auto`` picks between the two by size.

``hybrid`` asks all at once which agent made the mistake, then walks that agent's
steps one at a time, the mix the paper found best at naming the exact step.
"""

from __future__ import annotations

import re
import warnings
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

from tessera.agents.trajectory import Step, Trajectory, render_step
from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Completion, Judge, Message
from tessera.parsing import parse_verdict
from tessera.prompts import render
from tessera.tokens import estimate_messages, estimate_tokens, truncate_middle

Method = Literal["auto", "all_at_once", "step_by_step", "binary_search", "hybrid"]
T = TypeVar("T")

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

WINDOW_USER = """\
{{context}}<transcript>
{{transcript}}
</transcript>

Is the decisive mistake one of steps {{lo}} to {{hi}}?
Reply with two lines.
reason: one short sentence
verdict: YES or NO"""

_STEP = re.compile(r"\bstep\b[\"'*\s]*[:=][\"'*\s]*\[?(\d+)", re.IGNORECASE)
_AGENT = re.compile(r"\bagent\b[\"'*\s]*[:=][\"'*\s]*([^\n*\"']+)", re.IGNORECASE)
_HALF = re.compile(
    r"\banswer\b[\"'*\s]*[:=][\"'*\s]*(first|second|1|2|a|b)\b|^\W*(first|second)\W*$",
    re.IGNORECASE | re.MULTILINE,
)
_REASON = re.compile(r"\breason\b[\"'*\s]*[:=]\s*([^\n]+)", re.IGNORECASE)
# the smallest room for transcript text worth asking about
_MIN_ROOM = 64
_warned = False


@dataclass(frozen=True)
class Blame:
    """The step and agent blamed for a failed run, and how sure the search was.

    ``step`` is None when nothing was singled out. ``asked`` counts the questions
    put to the judge and ``answered`` the ones whose reply could be read, so
    :attr:`unknown` tells a judge that never answered from one that cleared every
    step. ``candidates`` lists the steps worth reading, in the order to read them.
    """

    step: int | None
    agent: str | None
    reason: str
    method: str
    calls: int
    # questions put to the judge, and how many got an answer it could read
    asked: int = 0
    answered: int = 0
    # steps worth reading, most likely first
    candidates: tuple[int, ...] = ()

    @property
    def unknown(self) -> bool:
        """True when the judge was asked and none of its replies could be read."""
        return self.asked > 0 and self.answered == 0

    @property
    def guessed(self) -> bool:
        """True when some questions went without a readable answer."""
        return self.answered < self.asked


@dataclass
class _Count:
    calls: int = 0
    asked: int = 0
    answered: int = 0


class Blamer:
    """Finds the decisive mistake in a failed run.

    ``failure`` describes what went wrong, and ``expected`` what the right outcome
    would have been. Either helps the judge a lot, small ones especially.

    ``bounded=True`` keeps every prompt inside the judge's context window, for every
    method. A run too long to show whole, even with every step cut short, is first
    split into windows that are asked in order whether they hold the mistake, and
    the search runs inside the first one that does. A step too big to show even on
    its own, like a tool call with a long argument, is cut down the middle, and when
    the task, failure and expected text leave too little room to show any of the
    run a ``ValueError`` is raised. ``None``, the default in 0.4, sends a prompt too
    big as before, with a ``FutureWarning`` the first time, and ``False`` does the
    same without the warning. ``True`` becomes the default in 0.5.
    """

    def __init__(
        self,
        grader: Grader | Judge | str,
        *,
        max_step_tokens: int = 250,
        bounded: bool | None = None,
    ) -> None:
        self.grader = grader if isinstance(grader, Grader) else PerCriterion(grader)
        self.max_step_tokens = max_step_tokens
        self.bounded = bounded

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

    def _cut(self, trajectory: Trajectory, steps: list[int], room: int) -> str:
        """``steps`` made to fit ``room`` tokens, for a bounded prompt.

        Each step is shrunk as :meth:`_render` does first. Tool calls and errors are
        never shrunk there, so a step still too big, like a call with a long argument,
        is then cut down the middle to its share of the room.
        """
        text = self._render(trajectory, steps, room)
        if estimate_tokens(text) <= room:
            return text
        if room < _MIN_ROOM:
            raise self._too_small()
        parts = [
            render_step(i, trajectory.steps[i - 1], min(self.max_step_tokens, 30)) for i in steps
        ]
        costs = [estimate_tokens(p) for p in parts]
        limit = room
        for _ in range(16):
            share = _share(costs, limit)
            text = "\n".join(truncate_middle(p, share)[0] for p in parts)
            over = estimate_tokens(text) - room
            if over <= 0:
                return text
            # the estimate of the joined text can come out over the sum of its parts
            limit -= over
        text, _ = truncate_middle(text, room)
        return text

    def _user(
        self,
        template: str,
        context: str,
        trajectory: Trajectory,
        steps: list[int],
        room: int,
        text: str,
        **slots: str,
    ) -> str:
        """``template`` filled in with ``text``, cut to fit the window when bounded."""
        if self.bounded and estimate_tokens(text) > room:
            text = self._cut(trajectory, steps, room)
        user = render(template, context=context, transcript=text, **slots)
        if self.bounded:
            limit = self.grader.budget().prompt_tokens
            # the whole prompt can come out a token or two over its parts
            while (over := estimate_messages(self._messages(user)) - limit) > 0:
                room -= over
                text = self._cut(trajectory, steps, room)
                user = render(template, context=context, transcript=text, **slots)
        return user

    def _too_small(self) -> ValueError:
        return ValueError(
            f"the judge's context window ({self.grader.context_window}) is too small "
            "to show any part of the run"
        )

    def _room(self, template: str, context: str, **slots: str) -> int:
        empty = render(template, context=context, transcript="", **slots)
        messages: list[Message] = [
            {"role": "system", "content": BLAME_SYSTEM},
            {"role": "user", "content": empty},
        ]
        return self.grader.budget().prompt_tokens - estimate_messages(messages)

    def _messages(self, user: str) -> list[Message]:
        return [{"role": "system", "content": BLAME_SYSTEM}, {"role": "user", "content": user}]

    async def _ask(
        self, user: str, parse: Callable[[str], T | None], repair: str, count: _Count
    ) -> tuple[T | None, Completion | None]:
        messages = self._messages(user)
        if self.bounded is not False:
            size = estimate_messages(messages)
            limit = self.grader.budget().prompt_tokens
            if size > limit and self.bounded:
                raise ValueError(
                    f"the judge's context window ({self.grader.context_window}) is too small "
                    f"for a blame prompt of {size} tokens, the budget is {limit}"
                )
            if size > limit:
                _warn_size()
        parsed, completion, used, _ = await self.grader.ask(messages, parse, repair)
        count.calls += used
        count.asked += 1
        if parsed is not None:
            count.answered += 1
        return parsed, completion

    async def blame(
        self,
        trajectory: Trajectory,
        *,
        method: Method = "auto",
        failure: str | None = None,
        expected: str | None = None,
        top_k: int = 1,
    ) -> Blame:
        """Find the decisive mistake in ``trajectory``.

        ``top_k`` makes ``step_by_step`` and ``hybrid`` keep asking until that many
        steps were named, the first of them still being ``step``, and lists them in
        ``candidates``. Steps marked ``context_only``, as :func:`by_agent` makes
        them, are shown to the judge but never blamed.
        """
        if top_k < 1:
            raise ValueError("top_k should be at least 1")
        candidates = [i for i, s in enumerate(trajectory.steps, 1) if _blamable(s)]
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
            return await self._step_by_step(trajectory, shown, candidates, context, top_k)
        if method == "hybrid":
            return await self._hybrid(trajectory, shown, candidates, context, top_k)
        return await self._binary_search(trajectory, candidates, context)

    async def _all_at_once(
        self,
        trajectory: Trajectory,
        shown: list[int],
        candidates: list[int],
        context: str,
    ) -> Blame:
        count = _Count()
        room = self._room(ALL_USER, context)
        text = self._render(trajectory, shown, room)
        if self.bounded and estimate_tokens(text) > room:
            window = await self._narrow(trajectory, shown, candidates, context, room, count)
            if window is None:
                return _nothing("all_at_once", count)
            shown = window
            candidates = [c for c in candidates if window[0] <= c <= window[-1]]
            text = self._render(trajectory, shown, room)
        user = self._user(ALL_USER, context, trajectory, shown, room, text)

        def parse(reply: str) -> tuple[int, str] | None:
            found = _STEP.findall(reply)
            if not found:
                return None
            return int(found[-1]), _reason(reply)

        parsed, completion = await self._ask(
            user, parse, "Answer again with the three lines, reason, step and agent.", count
        )
        if parsed is None:
            return _blame(None, None, "could not read an answer", "all_at_once", count)
        step, reason = parsed
        step = _nearest(step, candidates)
        agent = trajectory.steps[step - 1].agent
        if agent is None and completion is not None:
            named = _AGENT.findall(completion.text)
            agent = named[-1].strip() if named and named[-1].strip().lower() != "none" else None
        return _blame(step, agent, reason, "all_at_once", count, (step,))

    async def _step_by_step(
        self,
        trajectory: Trajectory,
        shown: list[int],
        candidates: list[int],
        context: str,
        top_k: int = 1,
    ) -> Blame:
        count = _Count()
        found = await self._walk(trajectory, shown, candidates, context, top_k, count)
        if not found:
            return _blame(None, None, "no step was singled out", "step_by_step", count)
        step, reason = found[0]
        agent = trajectory.steps[step - 1].agent
        return _blame(step, agent, reason, "step_by_step", count, tuple(s for s, _ in found))

    async def _walk(
        self,
        trajectory: Trajectory,
        shown: list[int],
        steps: list[int],
        context: str,
        top_k: int,
        count: _Count,
    ) -> list[tuple[int, str]]:
        """Ask about each of ``steps`` in turn, with the run up to it, until ``top_k`` YES.

        Each step is rendered once, and the start of the history shown only moves
        forward as the walk does, so a long run takes time in proportion to its
        length. The history is cut on the same text by the same test as before, so
        the prompts come out the same. That holds while adding text never lowers
        the token estimate, true of both built in estimators.
        """
        rendered: dict[int, str] = {}

        def joined(visible: list[int]) -> str:
            for i in visible:
                if i not in rendered:
                    rendered[i] = render_step(i, trajectory.steps[i - 1], self.max_step_tokens)
            return "\n".join(rendered[i] for i in visible)

        yes: list[tuple[int, str]] = []
        start = 0
        before: int | None = None
        for step in steps:
            end = bisect_right(shown, step)
            room = self._room(STEP_USER, context, step=str(step))
            if before is not None and room > before:
                # more room than the step before, so an earlier start may fit again
                start = 0
            before = room
            # keep the most recent steps when the history no longer fits
            while end - start > 1 and estimate_tokens(joined(shown[start:end])) > room:
                start += 1
            visible = shown[start:end]
            text = joined(visible)
            if estimate_tokens(text) > room:
                text = self._render(trajectory, visible, room)
            user = self._user(STEP_USER, context, trajectory, visible, room, text, step=str(step))
            parsed, _ = await self._ask(
                user, parse_verdict, "Answer again. verdict: YES or NO", count
            )
            if parsed is not None and parsed.label == "yes":
                yes.append((step, parsed.reason))
                if len(yes) >= top_k:
                    break
        return yes

    async def _hybrid(
        self,
        trajectory: Trajectory,
        shown: list[int],
        candidates: list[int],
        context: str,
        top_k: int,
    ) -> Blame:
        first = await self._all_at_once(trajectory, shown, candidates, context)
        count = _Count(first.calls, first.asked, first.answered)
        agent = first.agent if first.step is not None else None
        # the named agent's steps, or every step when that names none of them
        walk = [c for c in candidates if agent and trajectory.steps[c - 1].agent == agent]
        found = await self._walk(trajectory, shown, walk or candidates, context, top_k, count)
        picked = [s for s, _ in found]
        if first.step is not None and first.step not in picked:
            picked.append(first.step)
        if found:
            step, reason = found[0]
            return _blame(
                step, trajectory.steps[step - 1].agent, reason, "hybrid", count, tuple(picked)
            )
        if first.step is not None:
            return _blame(first.step, first.agent, first.reason, "hybrid", count, tuple(picked))
        reason = "could not read an answer" if not count.answered else "no step was singled out"
        return _blame(None, None, reason, "hybrid", count)

    async def _binary_search(
        self, trajectory: Trajectory, candidates: list[int], context: str
    ) -> Blame:
        count = _Count()
        if self.bounded and len(candidates) > 1:
            first, last = candidates[0], candidates[-1]
            steps = [i for i in range(first, last + 1) if trajectory.steps[i - 1].role != "system"]
            mid = (len(candidates) - 1) // 2
            slots = {
                "lo": str(first),
                "hi": str(last),
                "mid": str(candidates[mid]),
                "next": str(candidates[mid + 1]),
            }
            room = self._room(HALF_USER, context, **slots)
            if estimate_tokens(self._render(trajectory, steps, room)) > room:
                # the halvings inside a window never name a later step than these
                widest = {k: str(last) for k in slots}
                inner = self._room(HALF_USER, context, **widest)
                window = await self._narrow(trajectory, steps, candidates, context, inner, count)
                if window is None:
                    return _nothing("binary_search", count)
                candidates = [c for c in candidates if window[0] <= c <= window[-1]]
        lo, hi = 0, len(candidates) - 1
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
            room = self._room(HALF_USER, context, **slots)
            text = self._render(trajectory, steps, room)
            user = self._user(HALF_USER, context, trajectory, steps, room, text, **slots)
            parsed, _ = await self._ask(
                user, _parse_half, "Answer again. answer: FIRST or SECOND", count
            )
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
            return _blame(None, None, "could not read an answer", "binary_search", count)
        step = candidates[lo]
        agent = trajectory.steps[step - 1].agent
        return _blame(step, agent, reason, "binary_search", count, (step,))

    def _windows(self, trajectory: Trajectory, steps: list[int], room: int) -> list[list[int]]:
        """``steps`` packed into windows of at most ``room`` tokens, one step of overlap."""
        cost = [
            estimate_tokens(render_step(i, trajectory.steps[i - 1], self.max_step_tokens)) + 1
            for i in steps
        ]
        out: list[list[int]] = []
        start = 0
        while start < len(steps):
            used, end = 0, start
            while end < len(steps):
                if end > start and used + cost[end] > room:
                    break
                used += cost[end]
                end += 1
            out.append(steps[start:end])
            if end >= len(steps):
                break
            # step back for the overlap, but always move forward by at least one step
            start = max(start + 1, end - 1)
        return out

    async def _narrow(
        self,
        trajectory: Trajectory,
        steps: list[int],
        candidates: list[int],
        context: str,
        room: int,
        count: _Count,
    ) -> list[int] | None:
        """The window of ``steps`` the judge says holds the mistake, asked in order.

        Windows are packed to fit ``room`` as well as the window question, so the
        search that runs inside the one picked fits too. None when no window got a
        YES.
        """
        widest = str(steps[-1])
        room = min(room, self._room(WINDOW_USER, context, lo=widest, hi=widest))
        if room < _MIN_ROOM:
            raise self._too_small()
        for window in self._windows(trajectory, steps, room):
            if not any(window[0] <= c <= window[-1] for c in candidates):
                continue
            slots = {"lo": str(window[0]), "hi": str(window[-1])}
            asked = self._room(WINDOW_USER, context, **slots)
            text = self._render(trajectory, window, asked)
            user = self._user(WINDOW_USER, context, trajectory, window, asked, text, **slots)
            parsed, _ = await self._ask(
                user, parse_verdict, "Answer again. verdict: YES or NO", count
            )
            if parsed is not None and parsed.label == "yes":
                return window
        return None


def _blamable(step: Step) -> bool:
    return step.role == "assistant" and not (step.metadata or {}).get("context_only")


def _blame(
    step: int | None,
    agent: str | None,
    reason: str,
    method: str,
    count: _Count,
    candidates: tuple[int, ...] = (),
) -> Blame:
    return Blame(step, agent, reason, method, count.calls, count.asked, count.answered, candidates)


def _nothing(method: str, count: _Count) -> Blame:
    """No window of a bounded search held the mistake, or none could be read."""
    reason = "no part of the run was singled out" if count.answered else "could not read an answer"
    return _blame(None, None, reason, method, count)


def _share(costs: list[int], room: int) -> int:
    """The most each step may take so that, cut to it, the steps fit ``room`` together."""
    left = room
    ordered = sorted(costs)
    for k, cost in enumerate(ordered):
        share = left // (len(ordered) - k)
        if cost > share:
            return max(share, 0)
        left -= cost
    return ordered[-1]


def _warn_size() -> None:
    global _warned
    if _warned:
        return
    _warned = True
    warnings.warn(
        "Blamer sent a prompt too big for the judge's context window, as 0.4 does. Pass "
        "bounded=True to keep every prompt inside the window, which narrows a long run down "
        "to the part that holds the mistake first and cuts a step too big to show, and "
        "becomes the default in 0.5, or bounded=False to keep this without the warning",
        FutureWarning,
        stacklevel=4,
    )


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
    bounded: bool | None = None,
    top_k: int = 1,
) -> Blame:
    """Shortcut for ``Blamer(judge, bounded=bounded).blame(...)``."""
    return await Blamer(judge, bounded=bounded).blame(
        trajectory, method=method, failure=failure, expected=expected, top_k=top_k
    )
