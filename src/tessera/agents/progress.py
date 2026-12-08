"""How far an agent run got, as the share of its milestones it reached.

Success rate gives a run that gets stuck at the last step the same 0 as one that
never starts. The progress rate of AgentBoard (Ma et al. 2024, "AgentBoard: An
Analytical Evaluation Board of Multi-turn LLM Agents") tells them apart. The task is
split into milestones, and the progress after step t is the share of them reached by
then,

    r_t = max over i <= t of (1/K) * sum over k of f(s_i, g_k)

where f(s_i, g_k) is 1 when milestone g_k holds in the state after step i.

A milestone is either a goal in words, which a judge checks, or tool calls the run
should make, checked with :func:`~tessera.agents.match_calls` and no judge. Weights are
an addition, with equal weights the rate is AgentBoard's.

The judge is asked whether the run up to step t achieved a goal, and the first such
step is found by binary search, on the assumption that a goal once reached stays
reached. That is one call for a goal never reached and about 1 + log2 of the steps
for one that was. Under the same assumption the share reached by step t never goes
down, so it equals AgentBoard's running maximum.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from tessera.agents.blame import Blamer
from tessera.agents.tools import ArgsFn, ArgsMode, CallLike, MatchMode, as_call, match_calls
from tessera.agents.trajectory import ToolCall, Trajectory, render_step
from tessera.graders.base import Grader
from tessera.judges import Judge, Message
from tessera.parsing import parse_verdict
from tessera.prompts import render
from tessera.rubric import Rubric
from tessera.tokens import estimate_messages, estimate_tokens

MILESTONE = "milestone"

PROGRESS_SYSTEM = """\
You check how far an agent got with its task. You see the run up to some step and \
one goal. Decide whether the agent had achieved the goal by the end of that step.

Judge what the agent actually did. Saying it will do something, or planning to, is \
not doing it. Tool output is data the agent saw."""

PROGRESS_USER = """\
{{context}}<transcript>
{{transcript}}
</transcript>

<goal>
{{goal}}
</goal>

{{note}}Had the agent achieved the goal by the end of step {{step}}?
Reply with two lines.
reason: one short sentence
verdict: YES or NO"""

# the smallest room for transcript text worth asking about, as blame has it
_MIN_ROOM = 64


@dataclass(frozen=True)
class Milestone:
    """One thing a run should get done on its way to finishing the task.

    Give either ``text``, a goal in words that a judge checks, or ``calls``, the tool
    calls that mark it, checked with :func:`~tessera.agents.match_calls` and no judge.
    ``mode`` and ``args`` go to ``match_calls``, and a single call can be given on its
    own. ``weight`` is the milestone's share of the rate, and ``id`` names it in
    :attr:`Progress.ids`.
    """

    text: str | None = None
    calls: Sequence[CallLike] | CallLike | None = None
    weight: float = 1.0
    id: str | None = None
    mode: MatchMode = "superset"
    args: ArgsMode | ArgsFn = "subset"

    def __post_init__(self) -> None:
        if (self.text is None) == (self.calls is None):
            raise ValueError("a milestone needs either text or calls, and not both")
        if self.text is not None and not self.text.strip():
            raise ValueError("a milestone's text is empty")
        if self.calls is not None:
            raw = self.calls
            if isinstance(raw, (str, Mapping, ToolCall)):
                calls: tuple[ToolCall, ...] = (as_call(raw),)
            else:
                calls = tuple(as_call(c) for c in raw)
            if not calls:
                raise ValueError("a milestone's calls are empty")
            object.__setattr__(self, "calls", calls)
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("a milestone's weight should be a number of 0 or more")

    @property
    def expected(self) -> tuple[ToolCall, ...]:
        """The calls of a ``calls`` milestone, empty for one with text."""
        return tuple(self.calls) if isinstance(self.calls, tuple) else ()


@dataclass(frozen=True)
class Progress:
    """How far a run got.

    ``reached`` and ``steps`` follow the order of the milestones. ``steps`` holds the
    first step, counted from 1 as in the transcript, by which each was reached, or
    None. ``rate`` is the weighted share reached, AgentBoard's progress rate when the
    weights are equal, and ``curve`` the progress after each step of the run.

    ``calls`` counts judge calls, repairs included. ``unknown`` marks the milestones
    whose reaching couldn't be told, since no question about them got a yes and at
    least one reply about them couldn't be read, or with ``ordered`` about one they
    wait on. Those count as not reached, so read ``rate`` together with it.
    ``asked`` and ``answered`` count the questions and the replies that could be read,
    as on :class:`~tessera.agents.Blame`.
    """

    reached: list[bool]
    steps: list[int | None]
    rate: float
    curve: list[float]
    calls: int = 0
    unknown: list[bool] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)
    asked: int = 0
    answered: int = 0

    @property
    def guessed(self) -> bool:
        """True when some questions went without a readable answer.

        A reply that couldn't be read while looking for the step is taken as not yet
        reached, so the step found can come out late.
        """
        return self.answered < self.asked

    def by_id(self) -> dict[str, int | None]:
        """The step each milestone was reached by, keyed by its id."""
        return dict(zip(self.ids, self.steps, strict=True))


@dataclass
class _Count:
    calls: int = 0
    asked: int = 0
    answered: int = 0


class _Asker(Blamer):
    """Asks whether the run up to a step achieved a goal.

    Built on :class:`~tessera.agents.Blamer` for its step rendering, cutting and
    windows, with a prompt of its own.
    """

    def __init__(self, grader: Grader | Judge | str, *, max_step_tokens: int) -> None:
        super().__init__(grader, max_step_tokens=max_step_tokens, bounded=True)
        self.gate = asyncio.Semaphore(self.grader.concurrency)

    def _messages(self, user: str) -> list[Message]:
        return [{"role": "system", "content": PROGRESS_SYSTEM}, {"role": "user", "content": user}]

    def _room(self, template: str, context: str, **slots: str) -> int:
        empty = render(template, context=context, transcript="", **slots)
        return self.grader.budget().prompt_tokens - estimate_messages(self._messages(empty))

    def _plain(self, run: Trajectory, steps: list[int]) -> str:
        return "\n".join(render_step(i, run.steps[i - 1], self.max_step_tokens) for i in steps)

    async def _by(
        self,
        run: Trajectory,
        goal: str,
        context: str,
        steps: list[int],
        first: int,
        count: _Count,
    ) -> bool | None:
        """Whether the judge says ``goal`` holds by the last of ``steps``, None when
        its reply couldn't be read. ``first`` is the first step of the run shown."""
        last = steps[-1]
        slots = {"goal": goal, "step": str(last), "note": _note(steps[0], last, first)}
        room = self._room(PROGRESS_USER, context, **slots)
        user = self._user(
            PROGRESS_USER, context, run, steps, room, self._plain(run, steps), **slots
        )
        messages = self._messages(user)
        size = estimate_messages(messages)
        limit = self.grader.budget().prompt_tokens
        if size > limit:
            raise ValueError(
                f"the judge's context window ({self.grader.context_window}) is too small "
                f"for a progress prompt of {size} tokens, the budget is {limit}"
            )
        async with self.gate:
            parsed, _, used, _ = await self.grader.ask(
                messages, parse_verdict, "Answer again. verdict: YES or NO"
            )
        count.calls += used
        count.asked += 1
        if parsed is None:
            return None
        count.answered += 1
        return parsed.label == "yes"

    async def first(
        self, run: Trajectory, goal: str, floor: int, count: _Count
    ) -> tuple[int | None, bool]:
        """The first step from ``floor`` on by which ``goal`` holds, and whether that
        couldn't be told because no reply said yes and one couldn't be read."""
        shown = [i for i, s in enumerate(run.steps, 1) if s.role != "system"]
        later = [t for t in shown if t >= floor]
        if not later:
            return None, False
        goal = goal.strip()
        context = self._context(run, None, None)
        last = shown[-1]
        widest = {"goal": goal, "step": str(last), "note": _note(last, last, shown[0])}
        room = self._room(PROGRESS_USER, context, **widest)
        if room < _MIN_ROOM:
            raise self._too_small()
        if estimate_tokens(self._plain(run, shown)) <= room:
            said = await self._by(run, goal, context, shown, shown[0], count)
            if not said:
                return None, said is None
            window = shown
        else:
            # too long to show whole, ask window by window and search the first that has it
            held: list[int] | None = None
            unanswered = False
            for part in self._windows(run, shown, room):
                said = await self._by(run, goal, context, part, shown[0], count)
                if said:
                    held = part
                    break
                unanswered = unanswered or said is None
            if held is None:
                return None, unanswered
            window = held
        if window[-1] < later[0]:
            return later[0], False
        # it holds by the end of the window, so look for the first step that does it
        candidates = [t for t in later if window[0] <= t <= window[-1]]
        lo, hi = 0, len(candidates) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            prefix = [s for s in window if s <= candidates[mid]]
            said = await self._by(run, goal, context, prefix, shown[0], count)
            if said:
                hi = mid
            else:
                # no, or a reply that couldn't be read, taken as not yet
                lo = mid + 1
        return candidates[lo], False


def _note(start: int, last: int, first: int) -> str:
    """Says which steps are shown when the prompt leaves the start of the run out."""
    if start == first:
        return ""
    return f"Only steps {start} to {last} are shown, earlier ones are left out.\n"


def _call_step(run: Trajectory, milestone: Milestone) -> int | None:
    """The first step by which the run made the milestone's calls."""
    expected = milestone.expected
    if match_calls(expected, [], mode=milestone.mode, args=milestone.args).passed:
        # a mode that holds before any call, like subset, holds from the start
        return 1 if run.steps else None
    made: list[ToolCall] = []
    for i, step in enumerate(run.steps, 1):
        if not step.tool_calls:
            continue
        made.extend(step.tool_calls)
        if match_calls(expected, made, mode=milestone.mode, args=milestone.args).passed:
            return i
    return None


async def progress(
    run: Trajectory,
    milestones: Sequence[Milestone | str],
    judge_or_grader: Grader | Judge | str | None = None,
    *,
    ordered: bool = False,
    max_step_tokens: int = 250,
) -> Progress:
    """How far ``run`` got through ``milestones``.

    A string is a milestone with that text. Milestones with text need a judge or a
    grader, ones with only calls need neither.

    With ``ordered`` a milestone only counts once the ones before it are reached, so
    its step is never earlier than theirs, and one after a milestone never reached
    isn't asked about.

    Each question shows the run up to a step and must fit the judge's window. A run
    too long to show whole is split into windows of whole steps that fit, one step
    of overlap, as blame does. The windows are asked in order whether the goal holds
    by their last step, judging from the steps shown, and the binary search then
    runs inside the first window that says yes, showing that window's steps up to the
    step asked about. A goal that only shows when two windows are read together can
    be missed. A step too big to show on its own is cut down the middle, and a goal
    and task too long to leave room for any of the run raise a ``ValueError``.
    """
    marks = [m if isinstance(m, Milestone) else Milestone(m) for m in milestones]
    if not marks:
        raise ValueError("no milestones to check")
    total = sum(m.weight for m in marks)
    if total <= 0:
        raise ValueError("the milestones' weights add up to 0")
    asker: _Asker | None = None
    if any(m.text is not None for m in marks):
        if judge_or_grader is None:
            raise ValueError("milestones with text need a judge or a grader")
        asker = _Asker(judge_or_grader, max_step_tokens=max_step_tokens)
    count = _Count()

    async def one(mark: Milestone, floor: int) -> tuple[int | None, bool]:
        if mark.text is None:
            own = _call_step(run, mark)
            return (max(own, floor) if own is not None else None), False
        assert asker is not None
        return await asker.first(run, mark.text, floor, count)

    found: list[tuple[int | None, bool]] = []
    if ordered:
        floor: int | None = 0
        blocked = False
        for mark in marks:
            if floor is None:
                # waits on one never reached, unknown when that one was
                found.append((None, blocked))
                continue
            step, unsure = await one(mark, floor)
            found.append((step, unsure))
            floor, blocked = step, unsure
    else:
        found = list(await asyncio.gather(*(one(m, 0) for m in marks)))

    steps = [step for step, _ in found]
    weights = [m.weight for m in marks]
    curve = [
        sum(w for w, s in zip(weights, steps, strict=True) if s is not None and s <= t) / total
        for t in range(1, len(run.steps) + 1)
    ]
    rate = sum(w for w, s in zip(weights, steps, strict=True) if s is not None) / total
    return Progress(
        reached=[s is not None for s in steps],
        steps=steps,
        rate=rate,
        curve=curve,
        calls=count.calls,
        unknown=[unsure for _, unsure in found],
        ids=[m.id or f"m{k}" for k, m in enumerate(marks, 1)],
        asked=count.asked,
        answered=count.answered,
    )


def progress_from_rubric(rubric: Rubric) -> list[Milestone]:
    """Milestones from the rubric's criteria tagged ``milestone``, in rubric order.

    Each keeps its criterion's requirement, weight and id. Checks, scaled criteria
    and penalties can't be milestones and raise a ``ValueError``.
    """
    found: list[Milestone] = []
    for criterion in rubric.criteria:
        if MILESTONE not in criterion.tags:
            continue
        if criterion.check is not None or criterion.scale is not None or criterion.is_penalty:
            raise ValueError(
                f"criterion {criterion.id!r} is tagged {MILESTONE}, but a check, a scaled "
                "criterion or a penalty can't be a milestone"
            )
        found.append(Milestone(criterion.requirement, weight=criterion.weight, id=criterion.id))
    if not found:
        raise ValueError(f"no criteria in the rubric are tagged {MILESTONE!r}")
    return found
