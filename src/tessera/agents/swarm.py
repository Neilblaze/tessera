"""Numbers about how a team of agents worked together, no judge needed.

A rubric says whether the run got the job done. These say how. Whether one agent
did all the work while the rest passed messages around, how much of the run was
agents talking to each other rather than doing anything, and whether two agents
looked up the same thing.

Token and latency numbers are read from step metadata when the run recorded them,
under ``tokens`` (or ``input_tokens`` plus ``output_tokens``) and ``latency_ms``.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from tessera.agents.multi import (
    HandoffGraph,
    _call_key,
    _unmatched,
    find_loops,
    handoff_target,
)
from tessera.agents.trajectory import Step, Trajectory


@dataclass
class AgentStats:
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    handoffs_out: int = 0
    tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class SwarmStats:
    """How the work was spread across the agents of one run.

    ``balance`` is 1 when every agent took the same number of turns and 0 when one
    took them all. ``chatter`` is the share of agent turns that called no tool other
    than a handoff, leaving out the final answer. ``duplicates`` counts tool calls a
    different agent had already made with the same arguments.
    """

    agents: dict[str, AgentStats] = field(default_factory=dict)
    handoffs: int = 0
    bounces: int = 0
    loops: int = 0
    duplicates: int = 0
    chatter: float = 0.0
    balance: float = 1.0
    unused: list[str] = field(default_factory=list)
    tokens: int = 0
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokens(step: Step) -> int:
    meta = step.metadata or {}
    if isinstance(meta.get("tokens"), (int, float)):
        return int(meta["tokens"])
    found = [meta.get(k) for k in ("input_tokens", "output_tokens")]
    return int(sum(v for v in found if isinstance(v, (int, float))))


def _latency(step: Step) -> float:
    value = (step.metadata or {}).get("latency_ms")
    return float(value) if isinstance(value, (int, float)) else 0.0


def balance(counts: Sequence[int]) -> float:
    """Normalised entropy of the counts, 1 for an even split and 0 for one doing it all."""
    total = sum(counts)
    used = [c for c in counts if c > 0]
    if len(counts) < 2 or total == 0:
        return 1.0
    entropy = -sum(c / total * math.log(c / total) for c in used)
    return entropy / math.log(len(counts))


def swarm_stats(
    trajectory: Trajectory,
    roster: Iterable[str] | None = None,
    *,
    match_names: bool | None = None,
) -> SwarmStats:
    """Work, talk and waste per agent in one run.

    ``roster`` lists every agent that could have taken part, so the ones that never
    did show up in ``unused`` and pull ``balance`` down. ``match_names`` reads
    handoff tool names as in :func:`~tessera.agents.handoffs`. Only the number of
    handoffs depends on it, so the ``FutureWarning`` comes only when matching would
    change that number.
    """
    stats = SwarmStats()
    names = list(dict.fromkeys([*(roster or []), *trajectory.agents()]))
    stats.agents = {name: AgentStats() for name in names}
    by_call: dict[str, str] = {}
    seen: dict[str, str] = {}
    talk = 0
    assistant_turns = 0

    for step in trajectory.steps:
        stats.tokens += _tokens(step)
        stats.latency_ms += _latency(step)
        if step.role == "assistant" and step.agent:
            agent = stats.agents.setdefault(step.agent, AgentStats())
            agent.turns += 1
            agent.tokens += _tokens(step)
            agent.latency_ms += _latency(step)
            assistant_turns += 1
            work = [c for c in step.tool_calls if handoff_target(c) is None]
            agent.tool_calls += len(work)
            agent.handoffs_out += len(step.tool_calls) - len(work)
            if not work:
                talk += 1
            for call in work:
                if call.id:
                    by_call[call.id] = step.agent
                key = _call_key(call)
                first = seen.setdefault(key, step.agent)
                if first != step.agent:
                    stats.duplicates += 1
        elif step.role == "tool" and step.failed:
            owner = by_call.get(step.tool_call_id or "") or step.agent
            if owner in stats.agents:
                stats.agents[owner].tool_errors += 1

    if match_names is None:
        # only the count is kept, so warn only when matching names would change it
        found = _unmatched(trajectory, lambda found, matched: len(found) != len(matched))
        graph = HandoffGraph._build(trajectory, found)
    else:
        graph = HandoffGraph.of(trajectory, match_names=match_names)
    stats.handoffs = sum(graph.edges.values())
    stats.bounces = graph.bounces()
    stats.loops = len(find_loops(trajectory))
    stats.unused = graph.unused(names)
    # the final answer is talk too, but it is the job, so it doesn't count as chatter
    stats.chatter = max(0, talk - 1) / assistant_turns if assistant_turns else 0.0
    stats.balance = balance([a.turns for a in stats.agents.values()])
    return stats


def summarize(runs: Iterable[SwarmStats]) -> dict[str, float]:
    """Means over many runs, plus how often each agent went unused."""
    runs = list(runs)
    if not runs:
        return {}
    keys = ("handoffs", "bounces", "loops", "duplicates", "chatter", "balance", "tokens")
    out = {key: sum(float(getattr(r, key)) for r in runs) / len(runs) for key in keys}
    out["runs"] = float(len(runs))
    idle: Counter[str] = Counter(name for r in runs for name in r.unused)
    for name, n in sorted(idle.items()):
        out[f"unused_rate.{name}"] = n / len(runs)
    return out


def share_of_work(runs: Iterable[SwarmStats]) -> dict[str, float]:
    """Each agent's share of all tool calls over many runs."""
    calls: dict[str, int] = defaultdict(int)
    for run in runs:
        for name, agent in run.agents.items():
            calls[name] += agent.tool_calls
    total = sum(calls.values())
    return {name: n / total if total else 0.0 for name, n in sorted(calls.items())}
