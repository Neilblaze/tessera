import re

from tessera import FunctionJudge, PerCriterion
from tessera.agents import Step, ToolCall, Trajectory
from tessera.agents.steps import StepGrader, parse_steps


def run(filler: int = 0) -> Trajectory:
    steps = [
        Step(role="system", content="You book flights."),
        Step(role="user", content="Cheapest flight to Lisbon please."),
        Step(role="assistant", tool_calls=[ToolCall(name="search", arguments={"to": "LIS"})]),
        Step(role="tool", name="search", content="TP1234 120 EUR, FR88 95 EUR"),
    ]
    steps += [Step(role="assistant", content=f"note {i} " * 30) for i in range(filler)]
    steps += [
        Step(
            role="assistant",
            agent="booker",
            tool_calls=[ToolCall(name="book", arguments={"f": "TP1234"})],
        ),
        Step(role="tool", name="book", content="ok"),
        Step(role="assistant", content="Booked TP1234."),
    ]
    return Trajectory(steps=steps)


def labeller():
    calls = []

    def fn(messages):
        content = messages[-1]["content"]
        calls.append(content)
        targets = re.search(r"Label these steps: (.*)", content).group(1).split(", ")
        lines = []
        for t in targets:
            n = int(t[1:])
            block = re.search(rf"^\[{n}\] (.*?)(?=^\[\d+\]|\Z)", content, re.S | re.M).group(1)
            bad = "book(" in block and "TP1234" in block
            lines.append(f"{t}: {'BAD | booked the pricier flight' if bad else 'GOOD | fine'}")
        return "\n".join(lines)

    return FunctionJudge(fn), calls


async def test_labels_assistant_steps_and_finds_first_error():
    judge, calls = labeller()
    report = await StepGrader(judge).grade(run())
    assert [v.step for v in report.verdicts] == [3, 5, 7]
    assert [v.ok for v in report.verdicts] == [True, False, True]
    assert report.first_error.step == 5
    assert report.first_error.agent == "booker"
    assert report.first_error.reason == "booked the pricier flight"
    assert len(calls) == 1
    assert "You book flights" not in calls[0]


async def test_long_runs_are_split():
    judge, calls = labeller()
    grader = StepGrader(PerCriterion(judge, context_window=1500), max_targets=4)
    report = await grader.grade(run(filler=12))
    assert len(calls) > 1
    assert report.first_error.step == 17
    assert 0 < report.score < 1


async def test_unlabelled_steps_are_unknown():
    judge = FunctionJudge(lambda m: "S3: GOOD | fine")
    report = await StepGrader(PerCriterion(judge, retries=0)).grade(run())
    assert [v.ok for v in report.verdicts] == [True, None, None]
    assert report.score == 1.0
    assert report.first_error is None


def test_parse_steps_formats():
    text = "**S3**: GOOD - fine\nStep 5: bad | wrong flight\n[7]: OK\nS9: GOOD"
    assert parse_steps(text, {3, 5, 7}) == {
        3: (True, "fine"),
        5: (False, "wrong flight"),
        7: (True, ""),
    }
