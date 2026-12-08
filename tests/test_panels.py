import asyncio
import contextlib
import warnings

import pytest
from test_snapshots import CRITERIA, TRAJECTORY, TRAJECTORY_RUBRIC, Oracle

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
def no_panels_env(monkeypatch):
    monkeypatch.delenv("TESSERA_PANELS", raising=False)


@contextlib.contextmanager
def quiet():
    """Fails on any warning, since no panel mode gives one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def says(word, name=None):
    return FunctionJudge(lambda m: f"reason: {word.lower()} it is\nverdict: {word}", name or word)


def broken(name="broken"):
    def fn(messages):
        raise JudgeError("server down")

    return FunctionJudge(fn, name)


def picks(*letters):
    return [
        FunctionJudge(lambda m, x=x: f"reason: because\nwinner: {x}", f"j{i}")
        for i, x in enumerate(letters)
    ]


async def grade_run(grader):
    return (await TrajectoryGrader(grader).grade(RUBRIC, RUN)).criteria[0]


def test_panels_are_full_by_default(monkeypatch):
    members = [says("YES", "a"), says("NO", "b")]
    for make in (Jury, Cascade, Debate):
        assert make(members).panels == "full"
        assert make(members, panels=None).panels == "full"
        assert make(members, panels="legacy").panels == "legacy"
    monkeypatch.setenv("TESSERA_PANELS", "legacy")
    for make in (Jury, Cascade, Debate):
        assert make(members).panels == "legacy"
        assert make(members, panels=None).panels == "legacy"
        assert make(members, panels="full").panels == "full"


async def test_no_panel_mode_warns(monkeypatch):
    pair = [says("YES", "a"), says("NO", "b")]
    three = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    with quiet():
        for panels in (None, "legacy", "full"):
            await grade_run(Debate(three, panels=panels))
            await grade_run(Jury(three, method="mean", panels=panels))
            await grade_run(Cascade([Jury(pair, panels=panels), says("YES")], panels=panels))
            await Pairwise(Jury(picks("A", "B", "B"), panels=panels)).compare("x", "y")
            await Pairwise(Debate(picks("A", "B", "B"), panels=panels)).compare("x", "y")
        monkeypatch.setenv("TESSERA_PANELS", "legacy")
        await grade_run(Debate(three))
        await Pairwise(Jury(picks("A", "B", "B"))).compare("x", "y")


async def test_debate_on_an_agent_run_asks_every_debater():
    debaters = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    found = await grade_run(Debate(debaters))
    assert found.verdict is Verdict.UNMET
    assert found == await grade_run(Debate(debaters, panels="full"))
    with quiet():
        legacy = await grade_run(Debate(debaters, panels="legacy"))
    # legacy asks only the first debater, as 0.4 did
    assert legacy.verdict is Verdict.MET


async def test_jury_on_an_agent_run_pools_with_its_method():
    jurors = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    found = await grade_run(Jury(jurors, method="mean"))
    assert found.value == pytest.approx(1 / 3)
    assert found.confidence == pytest.approx(2 / 3)
    assert found.span == (1, 2)
    assert found == await grade_run(Jury(jurors, method="mean", panels="full"))
    with quiet():
        legacy = await grade_run(Jury(jurors, method="mean", panels="legacy"))
    # legacy takes a plain vote and gives no confidence, as 0.4 did
    assert legacy.value == 0.0 and legacy.confidence is None


async def test_cascade_on_an_agent_run_escalates_when_unsure():
    split = Jury([says("YES", "a"), says("NO", "b")])
    cascade = Cascade([split, says("YES", "big")], threshold=0.75)
    found = await grade_run(cascade)
    assert found.verdict is Verdict.MET
    assert found.reason.startswith("stage 2")
    assert cascade.decided[1] == 1


async def test_cascade_legacy_keeps_an_unsure_answer():
    split = Jury([says("NO", "a"), says("YES", "b")], panels="full")
    cascade = Cascade([split, says("YES", "big")], threshold=0.75, panels="legacy")
    with quiet():
        found = await grade_run(cascade)
    # legacy escalates only failed answers, as 0.4 did
    assert found.verdict is Verdict.UNMET
    assert cascade.decided == {}


async def test_full_cascade_escalates_unscored_agent_run_answers_when_asked():
    # a plain judge gives an agent run window no confidence, so its answer stands
    found = await grade_run(Cascade([says("NO", "small"), says("YES", "big")]))
    assert found.verdict is Verdict.UNMET and found.stage is None
    cascade = Cascade([says("NO", "small"), says("YES", "big")], escalate_unscored=True)
    found = await grade_run(cascade)
    assert found.verdict is Verdict.MET
    assert found.stage == 1 and found.reason.startswith("stage 2")
    assert cascade.decided == {1: 1}


async def test_full_cascade_abstains_on_an_agent_run():
    split = Jury([says("YES", "a"), says("NO", "b")])
    cascade = Cascade([says("NO", "small"), split], escalate_unscored=True, abstain=0.75)
    found = await grade_run(cascade)
    assert found.verdict is Verdict.ERROR
    assert found.error.startswith("abstained, stage 2 said ")
    assert found.error.endswith("with confidence 0.5, below 0.75")
    assert cascade.decided == {}


async def test_env_keeps_legacy_panels(monkeypatch):
    debaters = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    monkeypatch.setenv("TESSERA_PANELS", "legacy")
    with quiet():
        found = await grade_run(Debate(debaters))
        # a mode passed in wins over the env
        full = await grade_run(Debate(debaters, panels="full"))
    assert found.verdict is Verdict.MET
    assert full.verdict is Verdict.UNMET
    monkeypatch.setenv("TESSERA_PANELS", "full")
    assert (await grade_run(Debate(debaters))).verdict is Verdict.UNMET
    monkeypatch.setenv("TESSERA_PANELS", "everything")
    with pytest.raises(ValueError, match="panels should be one of"):
        Debate(debaters)


async def test_jury_reason_says_how_many_failed():
    jury = Jury([says("YES", "a"), broken("b"), broken("c")])
    found = await jury.judge_one(RUBRIC.criteria[0], "ok")
    assert found.verdict is Verdict.MET
    assert found.reason.startswith("1 of 1 jurors said yes, 2 of 3 failed")
    assert found.confidence == 1.0
    debate = Debate([says("YES", "a"), says("YES", "b"), broken("c")], rounds=1)
    result = await debate.grade(RUBRIC, "ok")
    assert result.criteria[0].reason.startswith("2 of 2 jurors said yes, 1 of 3 failed")


async def test_legacy_jury_reason_is_as_it_was():
    # legacy reasons read as in 0.4 unless one of the newer options is on
    jury = Jury([says("YES", "a"), says("YES", "b"), broken("c")], panels="legacy")
    found = await jury.judge_one(RUBRIC.criteria[0], "ok")
    assert found.reason == "2 of 2 jurors said yes. yes it is"
    debate = Debate([says("YES", "a"), says("YES", "b"), broken("c")], rounds=1, panels="legacy")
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
    for panels in (None, "legacy"):
        jury = Jury([Holistic(says("YES", "a")), Holistic(says("YES", "b"))], panels=panels)
        found = await TrajectoryGrader(jury).grade(RUBRIC, RUN)
        assert found.criteria[0].verdict is Verdict.MET


async def test_jury_votes_on_pairwise_picks():
    jurors = picks("A", "B", "B")
    found = await Pairwise(Jury(jurors), swap=False).compare("x", "y")
    assert found.winner == "b"
    # legacy takes the first juror's pick, as 0.4 did
    with quiet():
        legacy = await Pairwise(Jury(jurors, panels="legacy"), swap=False).compare("x", "y")
    assert legacy.winner == "a"
    agreed = Jury(picks("B", "B", "B"), panels="legacy")
    assert (await Pairwise(agreed, swap=False).compare("x", "y")).winner == "b"


async def test_jury_calls_a_split_pick_a_tie():
    found = await Pairwise(Jury(picks("A", "B")), swap=False).compare("x", "y")
    assert found.winner == "tie"
    legacy = await Pairwise(Jury(picks("A", "B"), panels="legacy"), swap=False).compare("x", "y")
    assert legacy.winner == "a"


async def test_debate_votes_on_pairwise_picks():
    found = await Pairwise(Debate(picks("A", "B", "B")), swap=False).compare("x", "y")
    assert found.winner == "b"
    with quiet():
        legacy = Debate(picks("A", "B", "B"), panels="legacy")
        legacy_found = await Pairwise(legacy, swap=False).compare("x", "y")
    # legacy asks only the first debater, as 0.4 did
    assert legacy_found.winner == "a"


async def test_cascade_on_pairwise_picks():
    # a pick carries no confidence, so a stage passes on only what it failed to answer
    for panels in (None, "legacy"):
        cascade = Cascade([broken("small"), *picks("B")], panels=panels)
        assert (await Pairwise(cascade, swap=False).compare("x", "y")).winner == "b"
    # a jury stage votes on its pick, or takes its first juror's in legacy mode
    voted = Cascade([Jury(picks("A", "B", "B")), *picks("A")])
    assert (await Pairwise(voted, swap=False).compare("x", "y")).winner == "b"
    first = Cascade([Jury(picks("A", "B", "B"), panels="legacy"), *picks("B")], panels="legacy")
    with quiet():
        legacy = await Pairwise(first, swap=False).compare("x", "y")
    assert legacy.winner == "a"


async def test_ties_do_not_depend_on_juror_order():
    messages = [{"role": "user", "content": "Reply with two lines."}]
    one = Jury([says("NA", "a"), says("NO", "b")])
    two = Jury([says("NO", "b"), says("NA", "a")])
    first, *_ = await one.ask(messages, parse_verdict, "")
    second, *_ = await two.ask(messages, parse_verdict, "")
    assert first.label == second.label == "no"
    # legacy breaks the tie by juror order, as 0.4 did
    one = Jury([says("NA", "a"), says("NO", "b")], panels="legacy")
    two = Jury([says("NO", "b"), says("NA", "a")], panels="legacy")
    first, *_ = await one.ask(messages, parse_verdict, "")
    second, *_ = await two.ask(messages, parse_verdict, "")
    assert (first.label, second.label) == ("na", "no")


async def test_panel_modes_leave_plain_grades_alone():
    jurors = [says("YES", "a"), says("NO", "b"), says("NO", "c")]
    legacy = await Jury(jurors, panels="legacy").grade(RUBRIC, "ok")
    full = await Jury(jurors).grade(RUBRIC, "ok")
    assert legacy.model_dump() == full.model_dump()


async def test_base_grader_reads_scaled_answers_from_messages():
    criterion = Rubric([{"requirement": "Clear", "scale": {"low": 1, "high": 5}}]).criteria[0]
    grader = PerCriterion(FunctionJudge(lambda m: "reason: fine\nscore: 4"))
    found = await grader.judge_messages(criterion, [{"role": "user", "content": "rate it"}])
    assert found.level == 4 and found.value == 0.75


def overflowing(limit, calls):
    """A judge whose server refuses prompts past ``limit`` and says how long they were."""

    def fn(messages, **options):
        # its tokenizer counts more than the estimate does, so prompts that fit overflow
        real = sum(2 * estimate_v2(m["content"]) + 6 for m in messages) + 3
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


# ---------------------------------------------------------------------------
# scripted panels, pinned to what tessera 0.4.2 answered


def scripted(kind, **options):
    """A panel of judges that answer every prompt format, and the judges."""
    judges = [Oracle(seed, name=f"oracle-{seed}") for seed in "abc"]
    if kind == "jury":
        return Jury(judges, method="mean", **options), judges
    if kind == "cascade":
        return Cascade([Jury(judges[:2], **options), PerCriterion(judges[2])], **options), judges
    return Debate(judges, rounds=2, **options), judges


async def scripted_answers(kind, **options):
    """What a scripted panel says about an agent run and a pairwise pick, and the calls."""
    panel, judges = scripted(kind, **options)
    run = await TrajectoryGrader(panel).grade(TRAJECTORY_RUBRIC, TRAJECTORY)
    picker, pickers = scripted(kind, **options)
    pick = await Pairwise(picker).compare(
        "Paris is the capital.", "Lyon is the capital.", query="Capital?", rubric=CRITERIA[:3]
    )

    def rounded(x):
        return None if x is None else round(x, 4)

    return {
        "run": [r.verdict.value for r in run.criteria],
        "values": [rounded(r.value) for r in run.criteria],
        "confidences": [rounded(r.confidence) for r in run.criteria],
        "pick": [pick.winner, *[f"{c.first} {c.second}" for c in pick.criteria]],
        "calls": [len(j.calls) for j in judges + pickers],
    }


# what tessera 0.4.2 gave with panels left out, which was legacy
LEGACY_042 = {
    "jury": {
        "run": ["unmet", "unmet", "unmet", "met"],
        "values": [0.0, 0.0, 0.3333, 1.0],
        "confidences": [None, None, 0.6667, None],
        "pick": ["b", "b a", "b b", "tie a"],
        "calls": [4, 4, 4, 6, 6, 6],
    },
    "cascade": {
        "run": ["unmet", "unmet", "unmet", "unmet"],
        "values": [0.0, 0.0, 0.0, 0.0],
        "confidences": [None, None, None, None],
        "pick": ["b", "b a", "b b", "tie a"],
        "calls": [4, 4, 1, 6, 6, 0],
    },
    "debate": {
        "run": ["met", "unmet", "met", "unmet"],
        "values": [1.0, 0.0, 1.0, 0.0],
        "confidences": [None, None, 0.6667, None],
        "pick": ["b", "b a", "b b", "tie a"],
        "calls": [5, 2, 2, 6, 0, 0],
    },
}
# what tessera 0.4.2 gave with panels="full"
FULL_042 = {
    "jury": {
        "run": ["unmet", "unmet", "unmet", "met"],
        "values": [0.3333, 0.3333, 0.3333, 0.6667],
        "confidences": [0.6667, 0.6667, 0.6667, 0.6667],
        "pick": ["b", "b tie", "b b", "a tie"],
        "calls": [4, 4, 4, 6, 6, 6],
    },
    "cascade": {
        "run": ["unmet", "unmet", "unmet", "met"],
        "values": [0.0, 0.0, 0.0, 1.0],
        "confidences": [None, None, None, None],
        "pick": ["b", "tie tie", "b b", "tie tie"],
        "calls": [4, 4, 4, 6, 6, 0],
    },
    "debate": {
        "run": ["unmet", "unmet", "met", "met"],
        "values": [0.0, 0.0, 1.0, 1.0],
        "confidences": [0.6667, 1.0, 0.6667, 1.0],
        "pick": ["b", "b tie", "b b", "a tie"],
        "calls": [8, 8, 8, 6, 6, 6],
    },
}


@pytest.mark.parametrize("kind", ["jury", "cascade", "debate"])
async def test_legacy_answers_as_0_4_2_did(kind, monkeypatch):
    with quiet():
        assert await scripted_answers(kind, panels="legacy") == LEGACY_042[kind]
        monkeypatch.setenv("TESSERA_PANELS", "legacy")
        assert await scripted_answers(kind) == LEGACY_042[kind]


@pytest.mark.parametrize("kind", ["jury", "cascade", "debate"])
async def test_the_default_answers_as_full_did_in_0_4_2(kind):
    with quiet():
        assert await scripted_answers(kind) == FULL_042[kind]
        assert await scripted_answers(kind, panels=None) == FULL_042[kind]
    assert FULL_042[kind] != LEGACY_042[kind]
