import asyncio
import warnings

import pytest

from tessera import Cascade, Debate, FunctionJudge, Holistic, Jury, PerCriterion, Rubric
from tessera.agents import Trajectory
from tessera.agents.grading import TrajectoryGrader
from tessera.errors import JudgeError
from tessera.graders import panels
from tessera.pairwise import Pairwise
from tessera.parsing import parse_verdict
from tessera.results import Verdict

RUBRIC = Rubric(["Asks before booking"])
RUN = Trajectory.model_validate(
    {
        "steps": [
            {"role": "user", "content": "book me a flight"},
            {"role": "assistant", "content": "Shall I book the 9am one?"},
        ]
    }
)


@pytest.fixture(autouse=True)
def fresh_warnings(monkeypatch):
    monkeypatch.setattr(panels, "_warned", set())
    monkeypatch.delenv("TESSERA_PANELS", raising=False)


def says(word, name=None):
    return FunctionJudge(lambda m: f"reason: {word.lower()} it is\nverdict: {word}", name or word)


def broken(name="broken"):
    def fn(messages):
        raise JudgeError("server down")

    return FunctionJudge(fn, name)


async def grade_run(grader):
    return (await TrajectoryGrader(grader).grade(RUBRIC, RUN)).criteria[0]


async def test_debate_on_an_agent_run_asks_every_debater():
    debaters = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    full = await grade_run(Debate(debaters, panels="full"))
    assert full.verdict is Verdict.UNMET
    with pytest.warns(FutureWarning, match="Debate asks only its first debater"):
        legacy = await grade_run(Debate(debaters))
    # up to 0.4.0 only the first debater was asked
    assert legacy.verdict is Verdict.MET


async def test_legacy_warns_once_and_not_when_chosen():
    debaters = [says("YES", "a"), says("NO", "b")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await grade_run(Debate(debaters))
        await grade_run(Debate(debaters))
        await grade_run(Debate(debaters, panels="legacy"))
    assert sum(issubclass(w.category, FutureWarning) for w in caught) == 1


async def test_jury_on_an_agent_run_pools_with_its_method():
    jurors = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    found = await grade_run(Jury(jurors, method="mean", panels="full"))
    assert found.value == pytest.approx(1 / 3)
    assert found.confidence == pytest.approx(2 / 3)
    assert found.span == (1, 2)
    with pytest.warns(FutureWarning, match="Jury answers agent runs"):
        legacy = await grade_run(Jury(jurors, method="mean"))
    assert legacy.value == 0.0 and legacy.confidence is None


async def test_cascade_on_an_agent_run_escalates_when_unsure():
    split = Jury([says("YES", "a"), says("NO", "b")], panels="full")
    cascade = Cascade([split, says("YES", "big")], threshold=0.75, panels="full")
    found = await grade_run(cascade)
    assert found.verdict is Verdict.MET
    assert found.reason.startswith("stage 2")
    assert cascade.decided[1] == 1


async def test_cascade_legacy_keeps_an_unsure_answer():
    split = Jury([says("NO", "a"), says("YES", "b")], panels="full")
    cascade = Cascade([split, says("YES", "big")], threshold=0.75)
    with pytest.warns(FutureWarning, match="Cascade escalates"):
        found = await grade_run(cascade)
    assert found.verdict is Verdict.UNMET


async def test_env_turns_full_panels_on(monkeypatch):
    monkeypatch.setenv("TESSERA_PANELS", "full")
    debaters = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = await grade_run(Debate(debaters))
    assert found.verdict is Verdict.UNMET
    monkeypatch.setenv("TESSERA_PANELS", "everything")
    with pytest.raises(ValueError, match="panels should be one of"):
        Debate(debaters)


async def test_jury_reason_says_how_many_failed():
    jury = Jury([says("YES", "a"), broken("b"), broken("c")])
    found = await jury.judge_one(RUBRIC.criteria[0], "ok")
    assert found.verdict is Verdict.MET
    assert found.reason.startswith("1 of 1 jurors said yes, 2 of 3 failed")
    assert found.confidence == 1.0


async def test_confidence_all_counts_failed_jurors():
    jury = Jury([says("YES", "a"), broken("b"), broken("c")], confidence="all")
    found = await jury.judge_one(RUBRIC.criteria[0], "ok")
    assert found.confidence == pytest.approx(1 / 3)


async def test_quorum_leaves_a_thin_vote_ungraded():
    jury = Jury([says("YES", "a"), broken("b"), broken("c")], quorum=2)
    found = await jury.judge_one(RUBRIC.criteria[0], "ok")
    assert found.verdict is Verdict.ERROR
    assert found.error.startswith("only 1 of 3 jurors answered, the quorum is 2")
    result = await jury.grade(RUBRIC, "ok")
    assert result.coverage == 0


async def test_a_juror_that_raises_stops_the_grade_without_a_quorum():
    def bug(messages):
        raise TypeError("bad juror")

    jurors = [says("YES", "a"), says("YES", "b"), FunctionJudge(bug, "c")]
    with pytest.raises(TypeError):
        await Jury(jurors).grade(RUBRIC, "ok")
    found = await Jury(jurors, quorum=2).grade(RUBRIC, "ok")
    assert found.criteria[0].verdict is Verdict.MET
    assert "2 of 2 jurors said yes, 1 of 3 failed" in found.criteria[0].reason


async def test_a_slow_juror_times_out():
    async def slow(messages):
        await asyncio.sleep(5)
        return "verdict: YES"

    jury = Jury([says("NO", "a"), says("NO", "b"), FunctionJudge(slow, "slow")], timeout=0.05)
    rubric = Rubric(["Asks before booking", {"check": {"type": "contains", "text": "ok"}}])
    found = await jury.grade(rubric, "ok")
    assert found.criteria[0].verdict is Verdict.UNMET
    assert "1 of 3 failed" in found.criteria[0].reason
    # the check comes out the same whoever failed
    assert found.criteria[1].verdict is Verdict.MET


def test_jury_settings_are_checked():
    jurors = [says("YES", "a"), says("NO", "b")]
    with pytest.raises(ValueError, match="quorum"):
        Jury(jurors, quorum=3)
    with pytest.raises(ValueError, match="timeout"):
        Jury(jurors, timeout=0)
    with pytest.raises(ValueError, match="confidence"):
        Jury(jurors, confidence="some")


def test_holistic_graders_cannot_vote():
    with pytest.raises(TypeError, match="can't sit on a jury"):
        Jury([Holistic(says("YES")), says("NO")])
    with pytest.raises(TypeError, match="can't be a cascade stage"):
        Cascade([Holistic(says("YES")), says("NO")])


def picks(*letters):
    return [
        FunctionJudge(lambda m, x=x: f"reason: because\nwinner: {x}", f"j{i}")
        for i, x in enumerate(letters)
    ]


async def test_full_jury_votes_on_pairwise_picks():
    jurors = picks("A", "B", "B")
    found = await Pairwise(Jury(jurors, panels="full"), swap=False).compare("x", "y")
    assert found.winner == "b"
    # legacy takes the first juror's pick
    legacy = await Pairwise(Jury(jurors), swap=False).compare("x", "y")
    assert legacy.winner == "a"


async def test_full_jury_calls_a_split_pick_a_tie():
    found = await Pairwise(Jury(picks("A", "B"), panels="full"), swap=False).compare("x", "y")
    assert found.winner == "tie"


async def test_full_debate_votes_on_pairwise_picks():
    debate = Debate(picks("A", "B", "B"), panels="full")
    found = await Pairwise(debate, swap=False).compare("x", "y")
    assert found.winner == "b"
    with pytest.warns(FutureWarning, match="Debate"):
        legacy = await Pairwise(Debate(picks("A", "B", "B")), swap=False).compare("x", "y")
    assert legacy.winner == "a"


async def test_full_ties_do_not_depend_on_juror_order():
    messages = [{"role": "user", "content": "Reply with two lines."}]
    one = Jury([says("NA", "a"), says("NO", "b")], panels="full")
    two = Jury([says("NO", "b"), says("NA", "a")], panels="full")
    first, *_ = await one.ask(messages, parse_verdict, "")
    second, *_ = await two.ask(messages, parse_verdict, "")
    assert first.label == second.label == "no"


async def test_full_panels_leave_plain_grades_alone():
    jurors = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    legacy = await Jury(jurors).grade(RUBRIC, "ok")
    full = await Jury(jurors, panels="full").grade(RUBRIC, "ok")
    assert legacy.model_dump() == full.model_dump()


async def test_base_grader_reads_scaled_answers_from_messages():
    criterion = Rubric([{"requirement": "Clear", "scale": {"low": 1, "high": 5}}]).criteria[0]
    grader = PerCriterion(FunctionJudge(lambda m: "reason: fine\nscore: 4"))
    found = await grader.judge_messages(criterion, [{"role": "user", "content": "rate it"}])
    assert found.level == 4 and found.value == 0.75
