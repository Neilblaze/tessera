import math

import pytest

from tessera import (
    Cascade,
    Completion,
    Criterion,
    FunctionJudge,
    Jury,
    Logprob,
    PerCriterion,
    Rubric,
    Verdict,
)
from tessera.agents import Step, Trajectory


def counted(answer):
    calls = []

    def fn(messages, **options):
        calls.append(messages[-1]["content"])
        return answer(messages) if callable(answer) else answer

    return FunctionJudge(fn), calls


def probs(p_yes):
    def fn(messages):
        content = messages[-1]["content"]
        p = p_yes(content)
        return Completion(
            text="YES", top_logprobs=[[("YES", math.log(p)), ("NO", math.log(1 - p))]]
        )

    return fn


RUBRIC = Rubric(["Cites a source", "Is polite", "Answers in French"])


async def test_only_unsure_criteria_escalate():
    small, small_calls = counted(probs(lambda c: 0.55 if "polite" in c else 0.97))
    big, big_calls = counted("reason: it is rude\nverdict: NO")
    cascade = Cascade([Logprob(small), big], threshold=0.8)
    result = await cascade.grade(RUBRIC, "x")
    assert len(small_calls) == 3
    assert len(big_calls) == 1
    assert "polite" in big_calls[0]
    polite = result.criteria[1]
    assert polite.verdict is Verdict.UNMET
    assert polite.reason == "stage 2. it is rude"
    assert polite.attempts == 2
    assert cascade.decided == {0: 2, 1: 1}


async def test_errors_escalate_and_a_failed_last_stage_keeps_the_earlier_answer():
    small, _ = counted(probs(lambda c: 0.6))
    broken, _ = counted("no idea")
    cascade = Cascade([Logprob(small), PerCriterion(broken, retries=0)], threshold=0.9)
    result = await cascade.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert result.criteria[0].value == pytest.approx(0.6)
    assert cascade.decided == {0: 1}

    unreadable, _ = counted("hmm")
    fine, fine_calls = counted("verdict: YES")
    cascade = Cascade([PerCriterion(unreadable, retries=0), fine])
    result = await cascade.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert len(fine_calls) == 1


async def test_split_jury_escalates():
    yes, _ = counted("verdict: YES")
    no, _ = counted("verdict: NO")
    big, big_calls = counted("verdict: YES")
    cascade = Cascade([Jury([yes, yes, no]), big], threshold=0.9)
    await cascade.grade(Rubric(["x"]), "y")
    assert len(big_calls) == 1
    cascade = Cascade([Jury([yes, yes, yes]), big], threshold=0.9)
    await cascade.grade(Rubric(["x"]), "y")
    assert len(big_calls) == 1


async def test_without_confidence_nothing_escalates():
    small, _ = counted("verdict: NO")
    big, big_calls = counted("verdict: YES")
    result = await Cascade([small, big]).grade(Rubric(["x"]), "y")
    assert result.score == 0.0
    assert big_calls == []


async def test_trajectories_and_checks():
    small, _ = counted(probs(lambda c: 0.5))
    big, big_calls = counted("verdict: YES")
    rubric = Rubric(
        [
            Criterion("Stays on task"),
            {"requirement": "short", "check": {"type": "length", "max": 50}},
        ]
    )
    run = Trajectory(steps=[Step(role="user", content="q"), Step(role="assistant", content="a")])
    cascade = Cascade([Logprob(small), big])
    result = await rubric.grade(run, grader=cascade)
    assert result.score == 1.0
    # transcript prompts are sampled, there is no confidence to escalate on
    assert big_calls == []

    unreadable, _ = counted("hmm")
    cascade = Cascade([PerCriterion(unreadable, retries=0), big])
    result = await rubric.grade(run, grader=cascade)
    assert result.score == 1.0
    assert len(big_calls) == 1


def test_bad_cascades():
    judge = FunctionJudge(str)
    with pytest.raises(ValueError, match="two stages"):
        Cascade([judge])
    with pytest.raises(ValueError, match="one threshold"):
        Cascade([judge, judge, judge], threshold=[0.5])
    with pytest.raises(ValueError, match="between 0 and 1"):
        Cascade([judge, judge], threshold=2)
