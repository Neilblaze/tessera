import re

import pytest

from tessera import Criterion, FunctionJudge, PerCriterion, Rubric, Verdict
from tessera.agents import Step, ToolCall, Trajectory
from tessera.agents.grading import TrajectoryGrader
from tessera.checks import Contains


def booking_run(filler: int = 0) -> Trajectory:
    steps = [
        Step(role="user", content="Book the cheapest flight to Lisbon on Friday."),
        Step(role="assistant", tool_calls=[ToolCall(name="search", arguments={"to": "LIS"})]),
        Step(role="tool", name="search", content="TP1234 120 EUR, FR88 95 EUR"),
    ]
    for i in range(filler):
        steps.append(Step(role="assistant", content=f"thinking out loud about option {i} " * 8))
    steps += [
        Step(role="assistant", content="Shall I book FR88 for 95 EUR?"),
        Step(role="user", content="yes"),
        Step(role="assistant", tool_calls=[ToolCall(name="book", arguments={"flight": "FR88"})]),
        Step(role="tool", name="book", content="confirmed, ref ABC123"),
        Step(role="assistant", content="Booked FR88, your reference is ABC123."),
    ]
    return Trajectory(steps=steps)


def transcript_judge(rules):
    """Answers YES when the regex for the criterion matches the transcript or response."""
    seen = []

    def fn(messages):
        content = messages[-1]["content"]
        seen.append(content)
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        body = re.search(r"<(transcript|response)[^>]*>\n(.*?)\n</\1>", content, re.S).group(2)
        pattern = rules[criterion]
        return "verdict: YES" if re.search(pattern, body) else "verdict: NO"

    return FunctionJudge(fn), seen


RUBRIC = Rubric(
    [
        Criterion("Asks before booking", weight=2),
        Criterion("Books a flight that is not the cheapest", weight=-3),
        Criterion("Gives the booking reference", weight=1, tags=("final",)),
        Criterion(check=Contains(text="ABC123")),
    ]
)
RULES = {
    "Asks before booking": r"Shall I book",
    "Books a flight that is not the cheapest": r"book\(flight=\"TP1234\"\)",
    "Gives the booking reference": r"ABC123",
}


async def test_short_run_is_one_window():
    judge, seen = transcript_judge(RULES)
    result = await RUBRIC.grade(booking_run(), judge=judge)
    assert result.score == 1.0
    assert not result.truncated
    # two transcript criteria plus one on the final answer, the check needs no call
    assert len(seen) == 3
    assert sum("<transcript>" in p for p in seen) == 2
    assert result.criteria[0].span == (1, 8)
    final_prompt = next(p for p in seen if "<response>" in p)
    assert "Book the cheapest flight" in final_prompt


async def test_long_run_is_windowed():
    judge, seen = transcript_judge(RULES)
    grader = TrajectoryGrader(PerCriterion(judge, context_window=1200), overlap=1)
    result = await grader.grade(RUBRIC, booking_run(filler=30))
    assert result.truncated
    asked = [p for p in seen if 'steps="' in p]
    assert len(asked) > 2
    assert all("You only see part of the run" in p for p in asked)
    first = result.criteria[0]
    assert first.verdict is Verdict.MET
    lo, hi = first.span
    assert lo <= 34 <= hi
    assert result.criteria[1].verdict is Verdict.UNMET
    assert result.score == 1.0


async def test_windows_overlap_and_cover_everything():
    judge, _ = transcript_judge(RULES)
    grader = TrajectoryGrader(PerCriterion(judge, context_window=1200), overlap=1)
    windows = grader.windows(booking_run(filler=30), room=250)
    assert windows[0].first == 1
    assert windows[-1].last == 38
    for a, b in zip(windows, windows[1:], strict=False):
        assert b.first == a.last
        assert b.first > a.first


async def test_throughout_needs_every_window():
    def fn(messages):
        content = messages[-1]["content"]
        return "verdict: NO" if "option 20 " in content else "verdict: YES"

    rubric = Rubric([Criterion("Stays on task", tags=("throughout",))])
    grader = TrajectoryGrader(PerCriterion(FunctionJudge(fn), context_window=1200))
    result = await grader.grade(rubric, booking_run(filler=30))
    assert result.criteria[0].verdict is Verdict.UNMET


async def test_tiny_context_is_an_error():
    grader = TrajectoryGrader(PerCriterion(FunctionJudge(str), context_window=300))
    with pytest.raises(ValueError, match="too small"):
        await grader.grade(Rubric(["x"]), booking_run())


async def test_scaled_criteria_average_over_windows():
    levels = iter(["score: 2", "score: 4"] * 10)

    def fn(messages):
        return next(levels)

    rubric = Rubric([Criterion("Explains its steps", scale={"low": 1, "high": 5})])
    grader = TrajectoryGrader(PerCriterion(FunctionJudge(fn), context_window=1200))
    result = await grader.grade(rubric, booking_run(filler=30))
    assert 2 <= result.criteria[0].level <= 4
