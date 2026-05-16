import re

import pytest

from tessera import FunctionJudge, PerCriterion
from tessera.agents import Step, ToolCall, Trajectory
from tessera.agents.blame import Blamer, blame


def failed_run(filler: int = 0) -> Trajectory:
    steps = [
        Step(role="user", content="Book the cheapest flight to Lisbon."),
        Step(role="assistant", agent="planner", content="I will search first."),
        Step(
            role="assistant",
            agent="searcher",
            tool_calls=[ToolCall(name="search", arguments={"to": "LIS"})],
        ),
        Step(role="tool", name="search", content="TP1234 120 EUR, FR88 95 EUR"),
    ]
    steps += [
        Step(role="assistant", agent="planner", content=f"checking option {i} " * 10)
        for i in range(filler)
    ]
    steps += [
        Step(role="assistant", agent="booker", content="Booking TP1234, the cheapest."),
        Step(
            role="assistant",
            agent="booker",
            tool_calls=[ToolCall(name="book", arguments={"f": "TP1234"})],
        ),
        Step(role="tool", name="book", content="confirmed"),
        Step(role="assistant", agent="planner", content="Done."),
    ]
    return Trajectory(steps=steps)


def culprit(run: Trajectory) -> int:
    return next(i for i, s in enumerate(run.steps, 1) if "Booking TP1234" in s.content)


def oracle(run: Trajectory):
    """A judge that knows where the mistake is and answers in the format asked."""
    target = culprit(run)
    calls = []

    def fn(messages):
        content = messages[-1]["content"]
        calls.append(content)
        if "step: the number" in content:
            return f"reason: booked the pricier flight\nstep: {target}\nagent: booker"
        asked = re.search(r"Is step (\d+) the decisive mistake", content)
        if asked:
            return "verdict: YES" if int(asked.group(1)) == target else "verdict: NO"
        halves = re.search(r"Is it in steps (\d+) to (\d+), or in steps (\d+) to (\d+)", content)
        first = int(halves.group(1)) <= target <= int(halves.group(2))
        return f"reason: look there\nanswer: {'FIRST' if first else 'SECOND'}"

    return FunctionJudge(fn), calls


@pytest.mark.parametrize("method", ["all_at_once", "step_by_step", "binary_search"])
async def test_methods_find_the_mistake(method):
    run = failed_run()
    judge, _ = oracle(run)
    found = await blame(run, judge, method=method, expected="FR88 at 95 EUR")
    assert found.step == culprit(run)
    assert found.agent == "booker"
    assert found.method == method


async def test_binary_search_is_cheap_on_long_runs():
    run = failed_run(filler=40)
    judge, calls = oracle(run)
    found = await Blamer(PerCriterion(judge, context_window=2048)).blame(run)
    assert found.method == "binary_search"
    assert found.step == culprit(run)
    assert len(calls) <= 7


async def test_auto_uses_one_call_when_it_fits():
    run = failed_run()
    judge, calls = oracle(run)
    found = await blame(run, judge)
    assert found.method == "all_at_once"
    assert len(calls) == 1
    assert found.reason == "booked the pricier flight"


async def test_tool_steps_move_to_the_agent_step():
    run = failed_run()
    judge = FunctionJudge(lambda m: "step: 4\nagent: none")
    found = await blame(run, judge, method="all_at_once")
    assert found.step == 3
    assert found.agent == "searcher"


async def test_no_agent_steps():
    found = await blame(Trajectory(steps=[Step(role="user", content="hi")]), FunctionJudge(str))
    assert found.step is None
    assert found.calls == 0
