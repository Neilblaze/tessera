import json
import warnings
from pathlib import Path

import pytest

from tessera.agents import (
    Step,
    ToolCall,
    Trajectory,
    from_any,
    multi,
    share_of_work,
    summarize,
    swarm_stats,
)
from tessera.agents.swarm import balance


def say(agent, text="", calls=(), **meta):
    return Step(role="assistant", agent=agent, content=text, tool_calls=list(calls), metadata=meta)


def test_example_run():
    data = json.loads((Path(__file__).parent.parent / "examples/data/swarm_run.json").read_text())
    stats = swarm_stats(from_any(data), roster=["triage", "billing", "refunds", "fraud"])
    assert stats.handoffs == 2
    assert stats.unused == ["fraud"]
    assert stats.agents["billing"].tool_calls == 1
    assert stats.agents["billing"].handoffs_out == 1
    assert stats.agents["refunds"].tool_calls == 1
    assert stats.duplicates == 0
    assert stats.balance < 1
    # its handoff tools name the agents exactly, so matching changes nothing
    assert swarm_stats(from_any(data), match_names=True) == swarm_stats(from_any(data))


def test_duplicates_errors_and_tokens():
    run = Trajectory(
        steps=[
            Step(role="user", content="find the order"),
            say(
                "a",
                calls=[ToolCall(name="lookup", arguments={"id": 7}, id="1")],
                tokens=120,
                latency_ms=300,
            ),
            Step(role="tool", tool_call_id="1", content="timeout", error="timeout"),
            say(
                "b",
                calls=[ToolCall(name="lookup", arguments={"id": 7}, id="2")],
                input_tokens=50,
                output_tokens=10,
            ),
            Step(role="tool", tool_call_id="2", content="found"),
            say("b", "Order 7 ships tomorrow."),
        ]
    )
    stats = swarm_stats(run)
    assert stats.duplicates == 1
    assert stats.agents["a"].tool_errors == 1
    assert stats.agents["b"].tool_errors == 0
    assert stats.tokens == 180
    assert stats.agents["a"].latency_ms == 300
    assert stats.chatter == 0.0


def test_chatter_and_bounces():
    steps = [Step(role="user", content="help")]
    for _ in range(3):
        steps += [say("sales", "not mine"), say("support", "not mine either")]
    stats = swarm_stats(Trajectory(steps=steps))
    assert stats.chatter == pytest.approx(5 / 6)
    assert stats.bounces == 4
    assert stats.loops == 1
    assert stats.balance == pytest.approx(1.0)


def test_balance():
    assert balance([5, 5]) == pytest.approx(1.0)
    assert balance([10, 0, 0]) == 0.0
    assert 0 < balance([8, 1, 1]) < 0.7
    assert balance([3]) == 1.0


def test_summaries():
    one = swarm_stats(Trajectory(steps=[say("a", calls=[ToolCall(name="f")])]), roster=["a", "b"])
    two = swarm_stats(
        Trajectory(
            steps=[say("b", calls=[ToolCall(name="g")]), say("b", calls=[ToolCall(name="h")])]
        ),
        roster=["a", "b"],
    )
    found = summarize([one, two])
    assert found["runs"] == 2
    assert found["unused_rate.a"] == 0.5
    assert found["unused_rate.b"] == 0.5
    assert share_of_work([one, two]) == {"a": pytest.approx(1 / 3), "b": pytest.approx(2 / 3)}
    assert summarize([]) == {}


def handed_on(*speakers):
    """Triage hands off to Billing Agent by tool, then ``speakers`` take their turns."""
    call = ToolCall(name="transfer_to_billing_agent")
    steps = [Step(role="user", content="My card was charged twice.")]
    steps += [say("Triage", "Passing you on.", calls=[call]), *(say(s, "...") for s in speakers)]
    return Trajectory(steps=steps)


def test_swarm_stats_warns_only_when_the_count_would_change(monkeypatch):
    # support speaks before billing, so matching renames the target but counts the same
    later = handed_on("Support", "Billing Agent")
    monkeypatch.setattr(multi, "_warned", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = swarm_stats(later)
    assert found == swarm_stats(later, match_names=True) == swarm_stats(later, match_names=False)
    assert found.handoffs == 3
    # billing speaks straight after, so 0.4 counts the handoff twice
    at_once = handed_on("Billing Agent")
    with pytest.warns(FutureWarning, match="match_names=True"):
        found = swarm_stats(at_once)
    assert found == swarm_stats(at_once, match_names=False)
    assert (found.handoffs, swarm_stats(at_once, match_names=True).handoffs) == (2, 1)
