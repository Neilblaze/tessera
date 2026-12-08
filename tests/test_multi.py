import contextlib
import hashlib
import json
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


@contextlib.contextmanager
def quiet():
    """Fails on any warning, since no setting of ``match_names`` gives one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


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
    for options in ({}, {"match_names": None}, {"match_names": True}):
        found = handoffs(run, **options)
        assert [(h.source, h.target, h.explicit) for h in found] == [
            ("Triage Agent", "Billing Agent", True)
        ]
        graph = HandoffGraph.of(run, **options)
        assert graph.agents == ["Triage Agent", "Billing Agent"]
        assert swarm_stats(run, **options).handoffs == 1


def test_match_names_false_keeps_the_tool_name():
    run = sdk_run("Billing Agent")
    with quiet():
        found = handoffs(run, match_names=False)
        # the handoff counts twice and adds an agent, as 0.4 did
        assert swarm_stats(run, match_names=False).handoffs == 2
        assert "billing_agent" in HandoffGraph.of(run, match_names=False).agents
    assert [(h.target, h.explicit) for h in found] == [
        ("billing_agent", True),
        ("Billing Agent", False),
    ]


def test_no_setting_warns():
    run = Trajectory(
        steps=[
            say("triage", calls=[ToolCall(name="transfer_to_billing", id="h1")]),
            say("billing", "Let me check."),
        ]
    )
    with quiet():
        assert len(handoffs(run)) == 1
        assert handoffs(run, match_names=False) == handoffs(run, match_names=True)
        for options in ({}, {"match_names": None}, {"match_names": False}):
            handoffs(sdk_run("Billing Agent"), **options)
            HandoffGraph.of(sdk_run("Billing Agent"), **options)
            swarm_stats(sdk_run("Billing Agent"), **options)


def test_two_agents_with_the_same_key_keep_the_raw_target():
    run = sdk_run("Billing Agent", "billing-agent")
    targets = [h.target for h in handoffs(run)]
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
    assert [h.target for h in handoffs(run)] == ["Billing Agent"]
    unmatched = handoffs(run, match_names=False)
    assert [h.target for h in unmatched] == ["billing agent", "Billing Agent"]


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


def test_each_setting_reads_the_run_once(reads):
    run = sdk_run("Billing Agent")
    handoffs(run)
    handoffs(run, match_names=None)
    handoffs(run, match_names=False)
    HandoffGraph.of(run)
    assert reads == [True, True, False, True]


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


def test_each_setting_reads_one_way():
    rng = random.Random("handoffs")
    with quiet():
        for _ in range(400):
            run = random_handoff_run(rng)
            matched = multi._handoffs(run, match=True)
            assert handoffs(run) == handoffs(run, match_names=None) == matched
            assert handoffs(run, match_names=False) == multi._handoffs(run, match=False)


def reading(run, **options):
    """What the handoff tools say about ``run``."""
    graph = HandoffGraph.of(run, **options)
    return [
        [[h.source, h.target, h.step, h.explicit] for h in handoffs(run, **options)],
        sorted([str(source), target, n] for (source, target), n in graph.edges.items()),
        graph.agents,
        swarm_stats(run, roster=["Billing Agent", "fraud"], **options).to_dict(),
    ]


def readings(**options) -> str:
    """A digest of the readings of 400 random runs."""
    rng = random.Random("handoffs-0.4.2")
    found = [reading(random_handoff_run(rng), **options) for _ in range(400)]
    # python 3.12 adds floats up a little differently, so round them
    text = json.dumps(found, sort_keys=True)
    rounded = json.loads(text, parse_float=lambda x: round(float(x), 9))
    return hashlib.sha256(json.dumps(rounded, sort_keys=True).encode()).hexdigest()[:16]


# what tessera 0.4.2 read with match_names left out, and with match_names=True
UNMATCHED_042 = "9c594f26fccdb781"
MATCHED_042 = "8cc8333080d71976"


def test_match_names_false_reads_as_0_4_2_did():
    with quiet():
        assert readings(match_names=False) == UNMATCHED_042


def test_the_default_reads_as_matching_did_in_0_4_2():
    with quiet():
        assert readings() == readings(match_names=None) == MATCHED_042
    assert MATCHED_042 != UNMATCHED_042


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
