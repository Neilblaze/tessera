import re

import pytest

from tessera import FunctionJudge, PerCriterion
from tessera.agents import Step, ToolCall, Trajectory
from tessera.agents.steps import StepGrader, parse_steps
from tessera.errors import JudgeError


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


async def test_overlap_steps_are_labelled_once():
    judge, calls = labeller()
    steps = [Step(role="user", content="Cheapest flight to Lisbon please.")]
    steps += [Step(role="assistant", content=f"step {i} " * 40) for i in range(10)]
    grader = StepGrader(PerCriterion(judge, context_window=1200), max_targets=3, overlap=2)
    plan = grader.plan(Trajectory(steps=steps))
    assert len(plan) > 1
    labelled = [i for _, targets in plan for i in targets]
    assert sorted(labelled) == list(range(2, 12))
    # the overlap is still shown, just not asked about again
    assert any(set(shown) - set(targets) - {1} for shown, targets in plan[1:])
    report = await grader.grade(Trajectory(steps=steps))
    assert [v.step for v in report.verdicts] == list(range(2, 12))
    assert len(calls) == len(plan)


async def test_failed_step_in_overlap_counts_once():
    judge, _ = labeller()
    grader = StepGrader(PerCriterion(judge, context_window=1500), max_targets=4, overlap=3)
    report = await grader.grade(run(filler=12))
    assert [v.step for v in report.errors] == [17]
    steps = [v.step for v in report.verdicts]
    assert len(steps) == len(set(steps))


async def test_coverage_and_calls():
    judge, calls = labeller()
    report = await StepGrader(PerCriterion(judge, context_window=1500), max_targets=4).grade(
        run(filler=12)
    )
    assert report.coverage == 1.0
    assert report.unlabelled == []
    assert report.calls == len(calls) > 1
    assert all(v.error is None for v in report.verdicts)


async def test_a_dead_judge_leaves_every_step_unlabelled(caplog):
    def dead(messages):
        raise JudgeError("server down")

    report = await StepGrader(FunctionJudge(dead)).grade(run())
    assert report.coverage == 0.0
    assert report.score == 0.0
    assert report.calls == 1
    assert len(report.unlabelled) == 3
    assert all(v.error.startswith("judge failed") for v in report.verdicts)
    assert "3 of 3 steps got no label" in caplog.text


async def test_a_partial_reply_says_which_steps_it_left_out():
    judge = FunctionJudge(lambda m: "S3: GOOD | fine")
    report = await StepGrader(PerCriterion(judge, retries=0)).grade(run())
    assert report.coverage == pytest.approx(1 / 3)
    assert [v.error for v in report.verdicts] == [
        None,
        "the reply left this step out",
        "the reply left this step out",
    ]
    assert report.calls == 1
    unreadable = await StepGrader(PerCriterion(FunctionJudge(lambda m: "hmm"), retries=1)).grade(
        run()
    )
    assert unreadable.calls == 2
    assert {v.error for v in unreadable.verdicts} == {"could not read an answer from the reply"}


async def test_no_steps_is_full_coverage():
    report = await StepGrader(FunctionJudge(str)).grade(
        Trajectory(steps=[Step(role="user", content="hi")])
    )
    assert report.verdicts == []
    assert report.coverage == 1.0


async def test_context_steps_are_shown_but_not_labelled():
    judge, calls = labeller()
    base = run()
    steps = [
        s.model_copy(update={"metadata": {"context_only": True}}) if i == 2 else s
        for i, s in enumerate(base.steps)
    ]
    report = await StepGrader(judge).grade(Trajectory(steps=steps))
    assert [v.step for v in report.verdicts] == [5, 7]
    assert "[3] assistant" in calls[0]
    assert "Label these steps: S5, S7" in calls[0]
