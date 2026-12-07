import random
import warnings

import pytest

from tessera.agents import Step, ToolCall, Trajectory, multi
from tessera.agents.multi import (
    HandoffGraph,
    by_agent,
    find_loops,
    find_period,
    handoff_target,
    handoffs,
)
from tessera.agents.swarm import swarm_stats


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


# ---------------------------------------------------------------------------
# handoff tools named the way the agents sdk names them


@pytest.fixture
def fresh_warning(monkeypatch):
    monkeypatch.setattr(multi, "_warned", False)


def sdk_run(*speakers):
    return Trajectory(
        steps=[
            Step(role="user", content="I was double charged"),
            say("Triage Agent", calls=[ToolCall(name="transfer_to_billing_agent", id="h1")]),
            tool('{"assistant": "Billing Agent"}', "h1"),
            *(say(name, "Let me check.") for name in speakers),
        ]
    )


def test_matching_names_counts_the_handoff_once():
    run = sdk_run("Billing Agent")
    found = handoffs(run, match_names=True)
    assert [(h.source, h.target, h.explicit) for h in found] == [
        ("Triage Agent", "Billing Agent", True)
    ]
    graph = HandoffGraph.of(run, match_names=True)
    assert graph.agents == ["Triage Agent", "Billing Agent"]
    assert swarm_stats(run, match_names=True).handoffs == 1


def test_by_default_the_tool_name_stays_with_one_warning(fresh_warning):
    run = sdk_run("Billing Agent")
    with pytest.warns(FutureWarning, match="match_names=True") as caught:
        found = handoffs(run)
        assert swarm_stats(run).handoffs == 2
    assert len([w for w in caught if w.category is FutureWarning]) == 1
    assert [(h.target, h.explicit) for h in found] == [
        ("billing_agent", True),
        ("Billing Agent", False),
    ]
    assert "billing_agent" in HandoffGraph.of(run).agents


def test_no_warning_when_matching_changes_nothing(fresh_warning):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = Trajectory(
            steps=[
                say("triage", calls=[ToolCall(name="transfer_to_billing", id="h1")]),
                say("billing", "Let me check."),
            ]
        )
        assert len(handoffs(run)) == 1
        assert handoffs(run, match_names=False) == handoffs(run, match_names=True)
        handoffs(sdk_run("Billing Agent"), match_names=False)
        swarm_stats(sdk_run("Billing Agent"), match_names=True)


def test_two_agents_with_the_same_key_keep_the_raw_target():
    run = sdk_run("Billing Agent", "billing-agent")
    targets = [h.target for h in handoffs(run, match_names=True)]
    assert targets[0] == "billing_agent"


def test_generic_handoff_arguments_are_matched_too():
    run = Trajectory(
        steps=[
            say(
                "Triage Agent",
                calls=[
                    ToolCall(name="transfer_to_agent", arguments={"agent_name": "billing agent"})
                ],
            ),
            say("Billing Agent", "Let me check."),
        ]
    )
    assert [h.target for h in handoffs(run, match_names=True)] == ["Billing Agent"]


@pytest.fixture
def reads(monkeypatch):
    """How many times the run was read, matching names or not."""
    found: list[bool] = []
    plain = multi._handoffs

    def counting(trajectory, *, match, **kwargs):
        found.append(match)
        return plain(trajectory, match=match, **kwargs)

    monkeypatch.setattr(multi, "_handoffs", counting)
    return found


def test_the_default_reads_the_run_once_when_matching_cannot_rename(fresh_warning, reads):
    exact = Trajectory(
        steps=[
            say("triage", calls=[ToolCall(name="transfer_to_billing", id="h1")]),
            say("billing", "Let me check."),
        ]
    )
    speakers = Trajectory(steps=[say("Triage Agent", "hi"), say("Billing Agent", "hello")])
    # billing_agent matches two speakers, so it stays as it is
    two = sdk_run("Billing Agent", "billing-agent")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for run in (exact, speakers, two):
            reads.clear()
            assert handoffs(run) == handoffs(run, match_names=False)
            assert reads == [False, False]
            HandoffGraph.of(run)
    # a target matching could rename takes the second read, and the warning
    reads.clear()
    with pytest.warns(FutureWarning):
        handoffs(sdk_run("Billing Agent"))
    assert reads == [False, True]
    # once warned there is nothing left to say, so no second read
    reads.clear()
    handoffs(sdk_run("Billing Agent"))
    assert reads == [False]


def random_handoff_run(rng) -> Trajectory:
    names = ["Billing Agent", "billing_agent", "billing-agent", "triage", "Triage", "Refunds"]
    steps = [Step(role="user", content="help")]
    for _ in range(rng.randint(1, 12)):
        target = rng.choice([*names, "billing", "refunds", "nobody"])
        key = target.lower().replace(" ", "_").replace("-", "_")
        calls = rng.choice(
            [
                [],
                [ToolCall(name=f"transfer_to_{key}")],
                [ToolCall(name="transfer_to_agent", arguments={"agent_name": target})],
            ]
        )
        meta = {"handoff_to": target} if rng.random() < 0.1 else {}
        steps.append(
            Step(
                role=rng.choice(["assistant", "assistant", "tool"]),
                agent=rng.choice([*names, None]),
                tool_calls=calls,
                metadata=meta,
            )
        )
    return Trajectory(steps=steps)


def test_the_default_gives_what_reading_both_ways_did(monkeypatch):
    rng = random.Random("handoffs")
    for _ in range(400):
        run = random_handoff_run(rng)
        plain = multi._handoffs(run, match=False)
        changes = plain != multi._handoffs(run, match=True)
        monkeypatch.setattr(multi, "_warned", False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert handoffs(run) == plain
        assert bool([w for w in caught if w.category is FutureWarning]) == changes


# ---------------------------------------------------------------------------
# what an agent was answering


def billing_run():
    return Trajectory(
        steps=[
            Step(role="user", content="What's my balance?"),
            say("triage", calls=[ToolCall(name="transfer_to_billing", id="h1")]),
            tool("transferred", "h1"),
            say("billing", "It is 40 EUR."),
            Step(role="system", content="be brief"),
            Step(role="user", content="And can I pay it in two parts?"),
            say("billing", "Yes."),
        ]
    )


def test_by_agent_context_zero_is_what_it_was():
    run = billing_run()
    part = by_agent(run, "billing")
    assert part == by_agent(run, "billing", context=0)
    assert [s.content for s in part.steps] == ["It is 40 EUR.", "Yes."]
    assert all(s is run.steps[i] for s, i in zip(part.steps, (3, 6), strict=True))


def test_by_agent_keeps_what_each_stretch_answers():
    run = billing_run()
    part = by_agent(run, "billing", context=1)
    assert [s.content for s in part.steps] == [
        "transferred",
        "It is 40 EUR.",
        "And can I pay it in two parts?",
        "Yes.",
    ]
    assert [bool(s.metadata.get("context_only")) for s in part.steps] == [True, False, True, False]
    # the run itself is left as it was
    assert not any(s.metadata for s in run.steps)
    wider = by_agent(run, "billing", context=3)
    assert [s.content for s in wider.steps][:4] == [
        "What's my balance?",
        "",
        "transferred",
        "It is 40 EUR.",
    ]
    with pytest.raises(ValueError, match="negative"):
        by_agent(run, "billing", context=-1)
