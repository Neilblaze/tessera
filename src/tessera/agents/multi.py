"""Structure of multi agent runs, who handed off to whom and where it went in circles.

Small agents loop. Two of them will politely hand a task back and forth until the
step limit, or one will call the same tool with the same arguments five times in a
row. None of that needs a judge to spot, so it is all computed from the trajectory.
"""

from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from tessera.agents.trajectory import Step, ToolCall, Trajectory

# handoff tools as the common frameworks name them, transfer_to_billing and friends
_HANDOFF_TOOL = re.compile(r"^(?:transfer|handoff|hand_off|delegate|route)_?to_(?P<target>\w+)$")
_GENERIC_HANDOFF = {"transfer_to_agent", "handoff", "delegate", "route_to_agent"}
_TARGET_KEYS = ("agent_name", "agent", "target", "to", "name", "assistant")
# what the agents sdk does to an agent's name to make its handoff tool name
_NOT_NAME = re.compile(r"[^a-zA-Z0-9_]")
_warned = False


@dataclass(frozen=True)
class Handoff:
    """Control moving from ``source`` to ``target`` at a 1 based step."""

    source: str | None
    target: str
    step: int
    explicit: bool = False


def handoff_target(call: ToolCall) -> str | None:
    """The agent a tool call hands off to, if it is a handoff at all."""
    name = call.name.lower()
    if name in _GENERIC_HANDOFF:
        for key in _TARGET_KEYS:
            value = call.arguments.get(key)
            if isinstance(value, str) and value:
                return value
        return None
    match = _HANDOFF_TOOL.match(name)
    if match and match.group("target") != "agent":
        return match.group("target")
    return None


def handoffs(trajectory: Trajectory, *, match_names: bool | None = None) -> list[Handoff]:
    """Every change of speaker, plus handoff tool calls and ``handoff_to`` metadata.

    An explicit handoff followed by the target speaking counts once. Handoff tools
    name their target the way a tool name allows, so the Agents SDK hands off to
    ``Billing Agent`` with ``transfer_to_billing_agent``. ``match_names=True``
    reads such a target as the one agent speaking in the run whose name, with
    spaces and other characters a tool name can't hold turned into ``_`` and
    lowercased, is the same. When no agent or more than one matches, the target
    stays as it is.

    ``None``, the default in 0.4, keeps the targets as they are, with a
    ``FutureWarning`` the first time matching would have changed the result, and
    ``False`` does the same without it. Matching becomes the default in 0.5.
    """
    if match_names:
        return _handoffs(trajectory, match=True)
    if match_names is False:
        return _handoffs(trajectory, match=False)
    return _unmatched(trajectory, lambda found, matched: found != matched)


def _unmatched(
    trajectory: Trajectory, changed: Callable[[list[Handoff], list[Handoff]], bool]
) -> list[Handoff]:
    """The 0.4 reading, with the warning when ``changed`` says matching would differ.

    The run is read again with names matched only when that can rename a target,
    so a run whose targets are all speakers, or match none, is read once.
    """
    targets: set[str] = set()
    found = _handoffs(trajectory, match=False, targets=targets)
    if not _warned and _renames(trajectory, targets):
        if changed(found, _handoffs(trajectory, match=True)):
            _warn_names()
    return found


def _renames(trajectory: Trajectory, targets: set[str]) -> bool:
    """Whether matching names would rename any of ``targets``, as ``_handoffs`` does."""
    if not targets:
        return False
    speakers = {s.agent for s in trajectory.steps if s.role == "assistant" and s.agent}
    keys = Counter(_name_key(name) for name in speakers)
    return any(t not in speakers and keys[_name_key(t)] == 1 for t in targets)


def _name_key(name: str) -> str:
    return _NOT_NAME.sub("_", name).lower()


def _handoffs(
    trajectory: Trajectory, *, match: bool, targets: set[str] | None = None
) -> list[Handoff]:
    """Handoffs as read with or without matching names, and the explicit targets seen."""
    names: dict[str, set[str]] = {}
    if match:
        for step in trajectory.steps:
            if step.role == "assistant" and step.agent:
                names.setdefault(_name_key(step.agent), set()).add(step.agent)
    out: list[Handoff] = []
    current: str | None = None
    pending: str | None = None
    for index, step in enumerate(trajectory.steps, start=1):
        if step.role == "assistant" and step.agent:
            if current is not None and step.agent != current and step.agent != pending:
                out.append(Handoff(current, step.agent, index))
            current = step.agent
            pending = None
        target = step.metadata.get("handoff_to") if step.metadata else None
        for call in step.tool_calls:
            target = handoff_target(call) or target
        if targets is not None and isinstance(target, str) and target:
            targets.add(target)
        if match and isinstance(target, str) and target:
            speakers = names.get(_name_key(target), set())
            # an exact name stays, and only one agent may match, no guessing
            if target not in speakers and len(speakers) == 1:
                target = next(iter(speakers))
        if isinstance(target, str) and target and target != current:
            out.append(Handoff(current, target, index, explicit=True))
            pending = target
    return out


def _warn_names() -> None:
    global _warned
    if _warned:
        return
    _warned = True
    warnings.warn(
        "handoffs kept a handoff tool's target as the tool names it, as 0.4 does, though an "
        "agent by that name with spaces or capitals speaks in the run, so the handoff counts "
        "twice and adds an agent that doesn't exist. Pass match_names=True to read it as that "
        "agent, which becomes the default in 0.5, or match_names=False to keep this",
        FutureWarning,
        stacklevel=3,
    )


@dataclass
class HandoffGraph:
    """Agents as nodes and handoffs as counted edges."""

    edges: Counter[tuple[str | None, str]] = field(default_factory=Counter)
    turns: Counter[str] = field(default_factory=Counter)
    order: list[str] = field(default_factory=list)

    @classmethod
    def of(cls, trajectory: Trajectory, *, match_names: bool | None = None) -> HandoffGraph:
        """The graph of ``trajectory``, with ``match_names`` as in :func:`handoffs`."""
        return cls._build(trajectory, handoffs(trajectory, match_names=match_names))

    @classmethod
    def _build(cls, trajectory: Trajectory, found: list[Handoff]) -> HandoffGraph:
        graph = cls()
        for h in found:
            graph.edges[(h.source, h.target)] += 1
        for step in trajectory.steps:
            if step.role == "assistant" and step.agent:
                graph.turns[step.agent] += 1
                if not graph.order or graph.order[-1] != step.agent:
                    graph.order.append(step.agent)
        return graph

    @property
    def agents(self) -> list[str]:
        seen = dict.fromkeys(self.order)
        for source, target in self.edges:
            if source:
                seen.setdefault(source)
            seen.setdefault(target)
        return list(seen)

    def bounces(self) -> int:
        """How often control went A to B and straight back to A."""
        return sum(
            1
            for a, b, c in zip(self.order, self.order[1:], self.order[2:], strict=False)
            if a == c and a != b
        )

    def unused(self, roster: Iterable[str]) -> list[str]:
        """Agents in ``roster`` that never took a turn."""
        return [name for name in roster if self.turns[name] == 0]

    def to_mermaid(self) -> str:
        lines = ["graph LR"]
        for (source, target), n in sorted(self.edges.items(), key=lambda e: str(e[0])):
            label = f"|{n}|" if n > 1 else ""
            lines.append(f"    {source or 'start'} -->{label} {target}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Loop:
    """A pattern that repeated back to back. ``unit`` is one period of it."""

    kind: str
    unit: tuple[str, ...]
    repeats: int
    start: int


def find_period(sequence: list[str], min_repeats: int = 3, max_period: int = 4) -> Loop | None:
    """The longest stretch where a short pattern repeats at least ``min_repeats`` times."""
    best: Loop | None = None
    for period in range(1, max_period + 1):
        for start in range(len(sequence) - period * min_repeats + 1):
            unit = sequence[start : start + period]
            if period > 1 and len(set(unit)) == 1:
                continue
            repeats = 1
            while sequence[start + repeats * period : start + (repeats + 1) * period] == unit:
                repeats += 1
            longer = best is None or repeats * period > best.repeats * len(best.unit)
            if repeats >= min_repeats and longer:
                best = Loop("", tuple(unit), repeats, start)
    return best


def _call_key(call: ToolCall) -> str:
    return f"{call.name}({json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)})"


def find_loops(trajectory: Trajectory, *, min_repeats: int = 3) -> list[Loop]:
    """Repeated identical tool calls and agents cycling through the same handoffs."""
    loops: list[Loop] = []
    calls: list[str] = []
    call_steps: list[int] = []
    for index, step in enumerate(trajectory.steps, start=1):
        for call in step.tool_calls:
            calls.append(_call_key(call))
            call_steps.append(index)
    found = find_period(calls, min_repeats)
    if found is not None:
        loops.append(Loop("tool_calls", found.unit, found.repeats, call_steps[found.start]))
    # the order of speakers doesn't depend on how handoff targets are read
    order = HandoffGraph.of(trajectory, match_names=False).order
    cycle = find_period(order, min_repeats, max_period=3) if len(set(order)) > 1 else None
    if cycle is not None and len(cycle.unit) > 1:
        loops.append(Loop("agents", cycle.unit, cycle.repeats, _turn_step(trajectory, cycle.start)))
    return loops


def _turn_step(trajectory: Trajectory, turn: int) -> int:
    """1 based step where the ``turn``-th change of speaker starts."""
    count, last = -1, None
    for index, step in enumerate(trajectory.steps, start=1):
        if step.role == "assistant" and step.agent and step.agent != last:
            count += 1
            last = step.agent
            if count == turn:
                return index
    return 1


def by_agent(trajectory: Trajectory, agent: str, *, context: int = 0) -> Trajectory:
    """The part of a run one agent was responsible for, its turns and their tool results.

    ``context`` also keeps up to that many steps right before each stretch of the
    agent's part, like the user message it answers or the handoff that brought it
    in. They are copies marked ``context_only`` in their metadata, which
    :class:`~tessera.agents.StepGrader` and :class:`~tessera.agents.Blamer` show
    but never label or blame.
    """
    if context < 0:
        raise ValueError("context can't be negative")
    kept: set[int] = set()
    calls: set[str] = set()
    for index, step in enumerate(trajectory.steps):
        if step.role == "assistant" and step.agent == agent:
            kept.add(index)
            calls.update(c.id for c in step.tool_calls if c.id)
        elif step.role == "tool" and (step.agent == agent or step.tool_call_id in calls):
            kept.add(index)
    extra: set[int] = set()
    if context:
        for index in kept:
            # walk back from the start of each stretch, past system steps
            before, took = index - 1, 0
            while before >= 0 and took < context and before not in kept:
                if trajectory.steps[before].role != "system":
                    extra.add(before)
                    took += 1
                before -= 1
    keep: list[Step] = []
    for index, step in enumerate(trajectory.steps):
        if index in kept:
            keep.append(step)
        elif index in extra:
            keep.append(
                step.model_copy(update={"metadata": {**step.metadata, "context_only": True}})
            )
    return Trajectory(steps=keep, task=trajectory.question, metadata={"agent": agent})
