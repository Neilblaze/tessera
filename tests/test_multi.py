from tessera.agents import Step, ToolCall, Trajectory
from tessera.agents.multi import (
    HandoffGraph,
    by_agent,
    find_loops,
    find_period,
    handoff_target,
    handoffs,
)


def say(agent, text="", calls=()):
    return Step(role="assistant", agent=agent, content=text, tool_calls=list(calls))


def tool(content, call_id=None, name=None):
    return Step(role="tool", content=content, tool_call_id=call_id, name=name)


def test_handoff_tool_names():
    assert handoff_target(ToolCall(name="transfer_to_billing")) == "billing"
    assert (
        handoff_target(ToolCall(name="transfer_to_agent", arguments={"agent_name": "refunds"}))
        == "refunds"
    )
    assert handoff_target(ToolCall(name="delegate_to_researcher")) == "researcher"
    assert handoff_target(ToolCall(name="search")) is None


def test_handoffs_from_tools_and_speakers():
    run = Trajectory(
        steps=[
            Step(role="user", content="I was double charged"),
            say("triage", calls=[ToolCall(name="transfer_to_billing", id="h1")]),
            tool("ok", "h1"),
            say("billing", "Let me check."),
            say("refunds", "Refund issued."),
        ]
    )
    found = handoffs(run)
    assert [(h.source, h.target, h.explicit) for h in found] == [
        ("triage", "billing", True),
        ("billing", "refunds", False),
    ]
    graph = HandoffGraph.of(run)
    assert graph.agents == ["triage", "billing", "refunds"]
    assert graph.unused(["triage", "billing", "fraud"]) == ["fraud"]
    assert "triage --> billing" in graph.to_mermaid()


def test_bounces_and_agent_loops():
    steps = [Step(role="user", content="help")]
    for _ in range(4):
        steps += [say("sales", "not mine"), say("support", "not mine either")]
    run = Trajectory(steps=steps)
    graph = HandoffGraph.of(run)
    assert graph.bounces() == 6
    loops = find_loops(run)
    assert loops[0].kind == "agents"
    assert set(loops[0].unit) == {"sales", "support"}
    assert loops[0].repeats >= 3
    assert loops[0].start == 2


def test_repeated_tool_calls():
    steps = [Step(role="user", content="find it")]
    for n in range(4):
        steps += [
            say("a", calls=[ToolCall(name="search", arguments={"q": "x"}, id=str(n))]),
            tool("nothing"),
        ]
    loops = find_loops(Trajectory(steps=steps))
    assert loops[0].kind == "tool_calls"
    assert loops[0].repeats == 4
    assert loops[0].start == 2


def test_no_loop_in_varied_calls():
    steps = [say("a", calls=[ToolCall(name="search", arguments={"q": str(i)})]) for i in range(5)]
    assert find_loops(Trajectory(steps=steps)) == []


def test_find_period():
    assert find_period(list("abababx")).unit == ("a", "b")
    assert find_period(list("aaab")).unit == ("a",)
    assert find_period(list("abcabd")) is None


def test_by_agent_keeps_its_tool_results():
    run = Trajectory(
        steps=[
            Step(role="user", content="q"),
            say("a", calls=[ToolCall(name="f", id="1")]),
            tool("ra", "1"),
            say("b", calls=[ToolCall(name="g", id="2")]),
            tool("rb", "2"),
        ]
    )
    part = by_agent(run, "b")
    assert [s.content for s in part.steps] == ["", "rb"]
    assert part.question == "q"
