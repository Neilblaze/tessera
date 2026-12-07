import asyncio
import warnings

import pytest

from tessera import (
    Batched,
    Cascade,
    Debate,
    FunctionJudge,
    Holistic,
    Jury,
    PerCriterion,
    Rubric,
)
from tessera.agents import Trajectory
from tessera.agents.grading import TrajectoryGrader
from tessera.errors import ContextLengthError, JudgeError
from tessera.graders import panels
from tessera.pairwise import Pairwise
from tessera.parsing import parse_verdict
from tessera.results import Verdict
from tessera.tokens import estimate_v2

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


async def test_full_cascade_escalates_unscored_agent_run_answers_when_asked():
    # a plain judge gives an agent run window no confidence, so its answer stands
    found = await grade_run(Cascade([says("NO", "small"), says("YES", "big")], panels="full"))
    assert found.verdict is Verdict.UNMET and found.stage is None
    cascade = Cascade(
        [says("NO", "small"), says("YES", "big")], panels="full", escalate_unscored=True
    )
    found = await grade_run(cascade)
    assert found.verdict is Verdict.MET
    assert found.stage == 1 and found.reason.startswith("stage 2")
    assert cascade.decided == {1: 1}


async def test_full_cascade_abstains_on_an_agent_run():
    split = Jury([says("YES", "a"), says("NO", "b")], panels="full")
    cascade = Cascade(
        [says("NO", "small"), split], panels="full", escalate_unscored=True, abstain=0.75
    )
    found = await grade_run(cascade)
    assert found.verdict is Verdict.ERROR
    assert found.error.startswith("abstained, stage 2 said ")
    assert found.error.endswith("with confidence 0.5, below 0.75")
    assert cascade.decided == {}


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
    jury = Jury([says("YES", "a"), broken("b"), broken("c")], panels="full")
    found = await jury.judge_one(RUBRIC.criteria[0], "ok")
    assert found.verdict is Verdict.MET
    assert found.reason.startswith("1 of 1 jurors said yes, 2 of 3 failed")
    assert found.confidence == 1.0


async def test_default_jury_reason_is_as_it_was():
    # result files from 0.4 don't change unless one of the newer options is on
    jury = Jury([says("YES", "a"), says("YES", "b"), broken("c")])
    found = await jury.judge_one(RUBRIC.criteria[0], "ok")
    assert found.reason == "2 of 2 jurors said yes. yes it is"
    debate = Debate([says("YES", "a"), says("YES", "b"), broken("c")], rounds=1)
    result = await debate.grade(RUBRIC, "ok")
    assert "failed" not in result.criteria[0].reason


async def test_a_juror_that_times_out_itself_counts_as_failed_with_a_quorum():
    async def gives_up(messages):
        raise TimeoutError("its own deadline")

    jurors = [says("YES", "a"), says("YES", "b"), FunctionJudge(gives_up, "c")]
    found = await Jury(jurors, quorum=2).grade(RUBRIC, "ok")
    assert found.criteria[0].verdict is Verdict.MET
    assert "1 of 3 failed" in found.criteria[0].reason
    with pytest.raises(TimeoutError):
        await Jury(jurors).grade(RUBRIC, "ok")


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


async def test_holistic_graders_cannot_vote_on_a_rubric():
    jury = Jury([Holistic(says("YES")), says("NO")])
    with pytest.raises(TypeError, match="a jury can't grade a rubric with it"):
        await jury.grade(RUBRIC, "ok")
    cascade = Cascade([Holistic(says("YES")), says("NO")])
    with pytest.raises(TypeError, match="a cascade can't grade a rubric with it"):
        await cascade.grade(RUBRIC, "ok")


async def test_holistic_graders_still_answer_prompts_made_elsewhere():
    # as in 0.4, a panel of holistic graders can still grade an agent run
    jury = Jury([Holistic(says("YES", "a")), Holistic(says("YES", "b"))], panels="legacy")
    found = await TrajectoryGrader(jury).grade(RUBRIC, RUN)
    assert found.criteria[0].verdict is Verdict.MET


def picks(*letters):
    return [
        FunctionJudge(lambda m, x=x: f"reason: because\nwinner: {x}", f"j{i}")
        for i, x in enumerate(letters)
    ]


async def test_full_jury_votes_on_pairwise_picks():
    jurors = picks("A", "B", "B")
    found = await Pairwise(Jury(jurors, panels="full"), swap=False).compare("x", "y")
    assert found.winner == "b"
    # legacy takes the first juror's pick, and says the whole panel would differ
    with pytest.warns(FutureWarning, match="Jury took its first juror's pick"):
        legacy = await Pairwise(Jury(jurors), swap=False).compare("x", "y")
    assert legacy.winner == "a"
    # nothing to say when the panel agrees
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agreed = await Pairwise(Jury(picks("B", "B", "B")), swap=False).compare("x", "y")
    assert agreed.winner == "b"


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


def overflowing(limit, calls):
    """A judge whose server refuses prompts past ``limit`` and says how long they were."""

    def fn(messages, **options):
        real = sum(estimate_v2(m["content"]) + 6 for m in messages) + 3
        calls.append(real)
        if real + options.get("max_tokens", 0) > limit:
            raise ContextLengthError(
                "prompt too long for the judge", status=400, limit=limit, prompt_tokens=real
            )
        return "verdict: YES"

    return FunctionJudge(fn, "judge")


DIGITS = "1 2 3 " * 1500 + "THE END"


async def test_batched_refits():
    calls = []
    grader = Batched(overflowing(4096, calls), context_window=4096, refit=True)
    result = await grader.grade(Rubric(["Mentions the end", "Is short"]), DIGITS)
    assert all(r.verdict is Verdict.MET for r in result.criteria)
    assert result.truncated
    assert calls[0] > 4096 > calls[-1]


async def test_cascade_stages_refit():
    small, big = [], []
    stages = [
        PerCriterion(overflowing(4096, small), context_window=4096, refit=True),
        PerCriterion(overflowing(4096, big), context_window=4096, refit=True),
    ]
    result = await Cascade(stages).grade(Rubric(["Mentions the end"]), DIGITS)
    assert result.criteria[0].verdict is Verdict.MET
    assert result.truncated
    # the first stage settled it after cutting, so the second was never asked
    assert len(small) == 2 and big == []
