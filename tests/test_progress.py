import importlib
import math
import re

import pytest

from tessera import Criterion, FunctionJudge, PerCriterion, Rubric
from tessera.agents import (
    Milestone,
    Progress,
    Step,
    ToolCall,
    Trajectory,
    progress,
    progress_from_rubric,
)
from tessera.tokens import estimate_messages

# the package hands out the progress function under the module's name
progress_module = importlib.import_module("tessera.agents.progress")


def numbered_run(agent_steps: int = 15, words: int = 3) -> Trajectory:
    """A system prompt, a task, then agent steps 3 onwards, so 16 steps are shown."""
    steps = [
        Step(role="system", content="You are a booking agent."),
        Step(role="user", content="Book a table for two on Friday."),
    ]
    steps += [
        Step(role="assistant", content=f"step body {i} " + "filler " * words)
        for i in range(agent_steps)
    ]
    return Trajectory(steps=steps)


def asked_step(content: str) -> int:
    return int(re.search(r"by the end of step (\d+)\?", content).group(1))


def asked_goal(content: str) -> str:
    return re.search(r"<goal>\n(.*?)\n</goal>", content, re.S).group(1)


def question(messages) -> str:
    """The question asked, also when the last message is a repair."""
    return next(m["content"] for m in messages if m["role"] == "user")


def by_step(reached_at: dict[str, int], seen: list[str] | None = None) -> FunctionJudge:
    """A judge that says a goal holds once the step asked about is past its step."""

    def fn(messages):
        content = question(messages)
        if seen is not None:
            seen.append(content)
        at = reached_at.get(asked_goal(content))
        held = at is not None and asked_step(content) >= at
        return f"reason: looked\nverdict: {'YES' if held else 'NO'}"

    return FunctionJudge(fn)


def tool_run() -> Trajectory:
    return Trajectory(
        steps=[
            Step(role="user", content="Fly me to Lisbon."),
            Step(
                role="assistant",
                tool_calls=[ToolCall(name="search", arguments={"to": "LIS", "day": "fri"})],
            ),
            Step(role="tool", name="search", content="TP1 120 EUR"),
            Step(role="assistant", tool_calls=[ToolCall(name="book", arguments={"f": "TP1"})]),
            Step(role="tool", name="book", content="booked"),
            Step(role="assistant", content="Booked TP1."),
        ]
    )


# ---------------------------------------------------------------------------
# milestones checked with match_calls, no judge


async def test_call_milestones_need_no_judge():
    found = await progress(
        tool_run(),
        [
            Milestone(calls="search"),
            Milestone(calls=[{"name": "book", "arguments": {"f": "TP1"}}]),
            Milestone(calls=["pay"]),
        ],
    )
    assert isinstance(found, Progress)
    assert found.steps == [2, 4, None]
    assert found.reached == [True, True, False]
    assert found.rate == pytest.approx(2 / 3)
    assert found.curve == pytest.approx([0, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3])
    assert found.calls == 0
    assert found.unknown == [False, False, False]
    assert found.ids == ["m1", "m2", "m3"]


async def test_call_milestones_pass_mode_and_args():
    run = tool_run()
    # booked before searching, which this run didn't do
    backwards = Milestone(calls=["book", "search"], mode="ordered")
    forwards = Milestone(calls=["search", "book"], mode="ordered")
    wrong_args = Milestone(calls=[{"name": "book", "arguments": {"f": "FR8"}}])
    any_args = Milestone(calls=[{"name": "book", "arguments": {"f": "FR8"}}], args="ignore")
    exact = Milestone(calls=[{"name": "search", "arguments": {"to": "LIS"}}], args="exact")
    found = await progress(run, [backwards, forwards, wrong_args, any_args, exact])
    assert found.steps == [None, 4, None, 4, None]


async def test_a_mode_that_holds_before_any_call_holds_from_the_start():
    found = await progress(tool_run(), [Milestone(calls=["search", "book"], mode="subset")])
    assert found.steps == [1]
    assert found.curve[0] == 1.0


# ---------------------------------------------------------------------------
# milestones a judge checks


async def test_judge_milestone_found_by_binary_search():
    run = numbered_run()
    seen: list[str] = []
    judge = by_step({"Books the table": 11}, seen)
    found = await progress(run, ["Books the table"], judge)
    assert found.steps == [11]
    assert found.reached == [True]
    assert found.rate == 1.0
    # the whole run once, then log2 of the 16 steps shown
    assert found.calls == 1 + 4 == len(seen)
    assert found.asked == found.answered == 5
    assert not found.guessed
    # progress is 0 until step 11 and 1 from there
    assert found.curve == [0.0] * 10 + [1.0] * 7
    # each prompt shows the run up to the step asked about and no further
    for content in seen:
        shown = [int(n) for n in re.findall(r"^\[(\d+)\]", content, re.M)]
        assert max(shown) == asked_step(content)
        assert min(shown) == 2


@pytest.mark.parametrize("target", [2, 3, 9, 16, 17])
async def test_binary_search_finds_every_step(target):
    found = await progress(
        numbered_run(), ["Books the table"], by_step({"Books the table": target})
    )
    assert found.steps == [target]
    assert found.calls == 5


async def test_goal_never_reached_costs_one_call():
    seen: list[str] = []
    found = await progress(numbered_run(), ["Books the table"], by_step({}, seen))
    assert found.steps == [None]
    assert found.rate == 0.0
    assert found.calls == 1
    assert asked_step(seen[0]) == 17


async def test_calls_grow_with_the_log_of_the_run():
    for agent_steps, most in [(6, 1 + 3), (62, 1 + 6), (126, 1 + 7)]:
        run = numbered_run(agent_steps)
        found = await progress(run, ["goal"], by_step({"goal": len(run.steps) - 1}))
        assert found.steps == [len(run.steps) - 1]
        assert found.calls <= most


async def test_text_and_calls_together():
    run = tool_run()
    judge = by_step({"Tells the customer the flight is booked": 6})
    found = await progress(
        run, [Milestone(calls="search"), "Tells the customer the flight is booked"], judge
    )
    assert found.steps == [2, 6]
    assert found.curve == pytest.approx([0, 0.5, 0.5, 0.5, 0.5, 1.0])


async def test_milestones_are_asked_about_one_by_one():
    run = numbered_run()
    judge = by_step({"a": 4, "b": 12, "c": 17})
    found = await progress(run, ["a", "b", "c", "d"], judge)
    assert found.steps == [4, 12, 17, None]
    assert found.rate == pytest.approx(0.75)
    assert found.calls == 5 + 5 + 5 + 1


# ---------------------------------------------------------------------------
# ordered


async def test_ordered_counts_a_milestone_once_the_ones_before_it_are_reached():
    run = numbered_run()
    reached = {"Finds a free table": 9, "Confirms the time": 5}
    loose = await progress(run, list(reached), by_step(reached))
    assert loose.steps == [9, 5]
    strict = await progress(run, list(reached), by_step(reached), ordered=True)
    assert strict.steps == [9, 9]
    assert strict.curve[7] == 0.0
    assert strict.curve[8] == 1.0
    # a milestone after the one it waits on keeps its own step
    later = {"Finds a free table": 5, "Confirms the time": 9}
    found = await progress(run, list(later), by_step(later), ordered=True)
    assert found.steps == [5, 9]


async def test_ordered_skips_what_waits_on_a_milestone_never_reached():
    seen: list[str] = []
    judge = by_step({"second": 4, "third": 6}, seen)
    found = await progress(numbered_run(), ["first", "second", "third"], judge, ordered=True)
    assert found.steps == [None, None, None]
    assert found.unknown == [False, False, False]
    # only the first was asked about, once
    assert found.calls == 1
    assert {asked_goal(c) for c in seen} == {"first"}


async def test_ordered_works_with_calls_milestones():
    run = tool_run()
    judge = by_step({"Says which flight it found": 3})
    marks = [Milestone(calls="book"), "Says which flight it found"]
    found = await progress(run, marks, judge, ordered=True)
    assert found.steps == [4, 4]
    found = await progress(run, list(reversed(marks)), judge, ordered=True)
    assert found.steps == [3, 4]


# ---------------------------------------------------------------------------
# weights and ids


async def test_weights_set_each_milestones_share():
    run = numbered_run()
    judge = by_step({"small": 3, "big": 10})
    marks = [Milestone("small", weight=1), Milestone("big", weight=3), Milestone("none")]
    found = await progress(run, marks, judge)
    assert found.rate == pytest.approx(4 / 5)
    assert found.curve[2] == pytest.approx(1 / 5)
    assert found.curve[9] == pytest.approx(4 / 5)
    # a weight of 0 is tracked but never counts
    found = await progress(run, [Milestone("small", weight=0), "big"], judge)
    assert found.steps == [3, 10]
    assert found.rate == 1.0
    assert found.curve[2] == 0.0


async def test_ids_name_the_milestones():
    found = await progress(
        tool_run(), [Milestone(calls="search", id="searched"), Milestone(calls="x")]
    )
    assert found.ids == ["searched", "m2"]
    assert found.by_id() == {"searched": 2, "m2": None}


def test_milestone_checks_what_it_is_given():
    with pytest.raises(ValueError, match="either text or calls"):
        Milestone()
    with pytest.raises(ValueError, match="either text or calls"):
        Milestone("x", calls=["y"])
    with pytest.raises(ValueError, match="empty"):
        Milestone("  ")
    with pytest.raises(ValueError, match="empty"):
        Milestone(calls=[])
    for weight in (-1, math.inf, math.nan):
        with pytest.raises(ValueError, match="weight"):
            Milestone("x", weight=weight)
    single = Milestone(calls={"name": "refund", "arguments": {"id": "ch_2"}})
    assert [c.name for c in single.expected] == ["refund"]
    assert Milestone(calls=ToolCall(name="refund")).expected == (ToolCall(name="refund"),)
    assert Milestone("x").expected == ()


async def test_progress_checks_its_inputs():
    with pytest.raises(ValueError, match="no milestones"):
        await progress(tool_run(), [])
    with pytest.raises(ValueError, match="add up to 0"):
        await progress(tool_run(), [Milestone(calls="search", weight=0)])
    with pytest.raises(ValueError, match="need a judge"):
        await progress(tool_run(), ["Books it"])


async def test_an_empty_run_reaches_nothing():
    judge = by_step({"goal": 1})
    found = await progress(Trajectory(), ["goal", Milestone(calls="search")], judge)
    assert found.steps == [None, None]
    assert found.curve == []
    assert found.rate == 0.0
    assert found.calls == 0
    only_system = Trajectory(steps=[Step(role="system", content="hi")])
    found = await progress(only_system, ["goal"], judge)
    assert found.steps == [None]
    assert found.curve == [0.0]


# ---------------------------------------------------------------------------
# runs too long for the window


def long_run(agent_steps: int = 24, target: int = 18) -> Trajectory:
    steps = [Step(role="user", content="Find and book a quiet restaurant.")]
    for i in range(2, agent_steps + 2):
        text = f"looked at place {i} " + "menu details " * 40
        if i == target:
            text = "BOOKED a table at the quiet place. " + text
        steps.append(Step(role="assistant", content=text))
    return Trajectory(steps=steps)


def seeing_judge(marker: str, seen: list[list[dict]]) -> FunctionJudge:
    """Says YES only when the step holding ``marker`` is in what it was shown."""

    def fn(messages):
        seen.append(messages)
        transcript = re.search(r"<transcript>\n(.*?)\n</transcript>", messages[-1]["content"], re.S)
        return f"verdict: {'YES' if marker in transcript.group(1) else 'NO'}"

    return FunctionJudge(fn)


async def test_a_run_too_long_for_the_window_is_asked_in_windows():
    run = long_run()
    seen: list[list[dict]] = []
    grader = PerCriterion(seeing_judge("BOOKED", seen), context_window=1200)
    found = await progress(run, ["Books a table"], grader)
    assert found.steps == [18]
    # every prompt fits the window, and some of them only show part of the run
    limit = grader.budget().prompt_tokens
    assert all(estimate_messages(m) <= limit for m in seen)
    assert any("Only steps" in m[-1]["content"] for m in seen)
    assert found.calls == len(seen)
    # windows until the one that holds it, then a search inside it
    assert found.calls < len(run.steps)


async def test_a_long_run_that_never_gets_there():
    run = long_run(target=0)
    seen: list[list[dict]] = []
    grader = PerCriterion(seeing_judge("BOOKED", seen), context_window=1200)
    found = await progress(run, ["Books a table"], grader)
    assert found.steps == [None]
    assert found.unknown == [False]
    assert len(seen) > 1


async def test_ordered_in_windows_still_sees_a_goal_met_early():
    run = long_run(target=3)
    seen: list[list[dict]] = []
    grader = PerCriterion(seeing_judge("BOOKED", seen), context_window=1200)
    marks = [Milestone(calls="nothing", mode="subset"), "Books a table"]
    # the first holds from step 1, the goal at step 3
    found = await progress(run, marks, grader, ordered=True)
    assert found.steps == [1, 3]


async def test_a_step_too_big_on_its_own_is_cut_to_fit():
    steps = [Step(role="user", content="Summarise the report.")]
    steps += [Step(role="assistant", content="reading part " + str(i)) for i in range(3)]
    steps.append(Step(role="assistant", content="DONE " + "word " * 3000 + " end"))
    run = Trajectory(steps=steps)
    seen: list[list[dict]] = []
    grader = PerCriterion(seeing_judge("DONE", seen), context_window=1200)
    found = await progress(run, ["Writes the summary"], grader)
    assert found.steps == [5]
    limit = grader.budget().prompt_tokens
    assert all(estimate_messages(m) <= limit for m in seen)


async def test_a_window_with_no_room_for_the_run_is_refused():
    run = numbered_run()
    run.task = "Book a table. " * 400
    grader = PerCriterion(by_step({"goal": 3}), context_window=1200)
    with pytest.raises(ValueError, match="too small"):
        await progress(run, ["goal"], grader)


# ---------------------------------------------------------------------------
# replies that can't be read


async def test_a_judge_that_never_answers_leaves_the_milestone_unknown():
    found = await progress(numbered_run(), ["goal"], FunctionJudge(lambda m: "hmm"))
    assert found.reached == [False]
    assert found.unknown == [True]
    assert found.rate == 0.0
    assert found.asked == 1
    assert found.answered == 0
    # the question and two repairs
    assert found.calls == 3
    assert found.guessed


async def test_an_unreadable_reply_mid_search_is_taken_as_not_yet():
    reached = {"goal": 11}
    answer = by_step(reached)

    async def fn(messages):
        if asked_step(question(messages)) == 13:
            return "no idea"
        return (await answer.complete(messages)).text

    found = await progress(numbered_run(), ["goal"], FunctionJudge(fn))
    # step 13 read as not yet, so the search settles later than 11
    assert found.steps == [14]
    assert found.unknown == [False]
    assert found.guessed
    assert found.asked == found.answered + 1


async def test_unknown_carries_to_what_waits_on_it():
    def fn(messages):
        content = question(messages)
        if asked_goal(content) == "first":
            return "unclear"
        return "verdict: YES"

    found = await progress(numbered_run(), ["first", "second"], FunctionJudge(fn), ordered=True)
    assert found.unknown == [True, True]
    assert found.reached == [False, False]
    loose = await progress(numbered_run(), ["first", "second"], FunctionJudge(fn))
    assert loose.unknown == [True, False]
    assert loose.steps == [None, 2]


async def test_windows_with_no_readable_reply_are_unknown():
    run = long_run()
    grader = PerCriterion(FunctionJudge(lambda m: "maybe"), context_window=1200, retries=0)
    found = await progress(run, ["Books a table"], grader)
    assert found.unknown == [True]
    assert found.answered == 0
    assert found.asked > 1


async def test_one_unreadable_window_among_noes_is_unknown():
    unread: list[str] = []

    def fn(messages):
        content = messages[-1]["content"]
        # the first window that leaves the start out can't be read, the rest say no
        if "Only steps" in content and (not unread or unread[0] == content):
            unread.append(content)
            return "no idea"
        return "verdict: NO"

    grader = PerCriterion(FunctionJudge(fn), context_window=1200, retries=0)
    found = await progress(long_run(target=0), ["Books a table"], grader)
    # no yes, and one reply couldn't be read, so the goal may be in that window
    assert found.reached == [False] and found.unknown == [True]
    assert found.answered >= 2 and found.asked == found.answered + 1


# ---------------------------------------------------------------------------
# milestones from a rubric


def test_progress_from_rubric_takes_criteria_tagged_milestone():
    rubric = Rubric(
        [
            Criterion("Finds the order", tags=("milestone",)),
            Criterion("Stays polite"),
            Criterion("Refunds the duplicate charge", weight=2, id="refund", tags=("milestone",)),
        ]
    )
    marks = progress_from_rubric(rubric)
    assert [m.text for m in marks] == ["Finds the order", "Refunds the duplicate charge"]
    assert [m.weight for m in marks] == [1.0, 2.0]
    assert [m.id for m in marks] == [rubric.criteria[0].id, "refund"]


async def test_rubric_milestones_run():
    rubric = Rubric(
        [
            Criterion("Finds a table", id="find", tags=("milestone",)),
            Criterion("Books it", id="book", weight=3, tags=("milestone",)),
        ]
    )
    judge = by_step({"Finds a table": 4})
    found = await progress(numbered_run(), progress_from_rubric(rubric), judge)
    assert found.by_id() == {"find": 4, "book": None}
    assert found.rate == pytest.approx(0.25)


@pytest.mark.parametrize(
    "criterion",
    [
        Criterion("Makes up a booking", weight=-1, tags=("milestone",)),
        Criterion("Rate the tone", scale={"low": 1, "high": 5}, tags=("milestone",)),
        Criterion(check={"type": "contains", "text": "booked"}, tags=("milestone",)),
    ],
)
def test_progress_from_rubric_refuses_what_cant_be_a_milestone(criterion):
    with pytest.raises(ValueError, match="can't be a milestone"):
        progress_from_rubric(Rubric([criterion]))


def test_progress_from_rubric_needs_a_tagged_criterion():
    with pytest.raises(ValueError, match="tagged 'milestone'"):
        progress_from_rubric(Rubric(["Finds the order"]))


def test_the_prompt_says_what_is_asked():
    assert "{{goal}}" in progress_module.PROGRESS_USER
    assert "verdict: YES or NO" in progress_module.PROGRESS_USER
