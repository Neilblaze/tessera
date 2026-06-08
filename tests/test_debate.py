import pytest

from tessera import Criterion, Debate, FunctionJudge, PerCriterion, Rubric, Scale, Verdict
from tessera.graders.debate import views
from tessera.results import CriterionResult


def debater(first, later=None, seen=None):
    """Answers ``first`` alone, and ``later`` once it has read the others."""

    def fn(messages):
        content = messages[-1]["content"]
        if "Other graders read the same response" in content:
            if seen is not None:
                seen.append(content)
            return later or first
        return first

    return FunctionJudge(fn)


async def test_a_good_reason_changes_minds():
    seen = []
    debate = Debate(
        [
            debater("reason: the second paragraph has no source\nverdict: NO"),
            debater("verdict: YES", "reason: grader A is right\nverdict: NO", seen),
            debater("verdict: YES", "verdict: NO"),
        ]
    )
    result = await debate.grade(Rubric(["Every claim has a source"]), "x")
    found = result.criteria[0]
    assert found.verdict is Verdict.UNMET
    assert found.confidence == 1.0
    assert found.attempts == 6
    assert "grader A said NO, because the second paragraph has no source" in seen[0]
    assert "grader B" not in seen[0]
    assert seen[0].index("Other graders") < seen[0].index("Reply with two lines.")


async def test_one_round_is_a_jury():
    debate = Debate(
        [debater("verdict: YES"), debater("verdict: YES"), debater("verdict: NO")], rounds=1
    )
    result = await debate.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert result.criteria[0].attempts == 3


async def test_unreadable_later_round_keeps_the_first_answer():
    debate = Debate(
        [
            PerCriterion(debater("verdict: YES", "uhh"), retries=0),
            debater("verdict: YES"),
        ]
    )
    result = await debate.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET


async def test_scaled_criteria():
    rubric = Rubric([Criterion("Clarity", scale=Scale(low=1, high=5))])
    debate = Debate(
        [debater("score: 2", "score: 4"), debater("score: 4"), debater("score: 5", "score: 4")]
    )
    result = await debate.grade(rubric, "y")
    assert result.criteria[0].level == 4


def test_views_skip_self_and_errors():
    c = Criterion("x")
    votes = [
        CriterionResult.from_verdict(c, Verdict.MET, "fine"),
        CriterionResult.failure(c, "broken"),
        CriterionResult.from_verdict(c, Verdict.UNMET, "word " * 200),
    ]
    text = views(votes, 0)
    assert "grader A" not in text and "grader B" not in text
    assert text.startswith("- grader C said NO, because word")
    assert len(text) < 600


def test_bad_debates():
    with pytest.raises(ValueError, match="two debaters"):
        Debate([FunctionJudge(str)])
    with pytest.raises(ValueError, match="rounds"):
        Debate([FunctionJudge(str), FunctionJudge(str)], rounds=0)


async def test_agreement_skips_the_next_round():
    seen = []
    debate = Debate(
        [debater("verdict: NO", seen=seen), debater("verdict: NO", seen=seen)], rounds=3
    )
    result = await debate.grade(Rubric(["x"]), "y")
    assert result.criteria[0].attempts == 2
    assert seen == []
    debate = Debate(
        [debater("verdict: NO", seen=seen), debater("verdict: NO", seen=seen)],
        rounds=3,
        stop_early=False,
    )
    result = await debate.grade(Rubric(["x"]), "y")
    assert result.criteria[0].attempts == 6


async def test_stops_once_they_converge():
    seen = []
    debate = Debate(
        [
            debater("reason: no source\nverdict: NO", seen=seen),
            debater("verdict: YES", "verdict: NO", seen),
            debater("verdict: NO", seen=seen),
        ],
        rounds=5,
    )
    result = await debate.grade(Rubric(["x"]), "y")
    # one round apart, one together, then done
    assert result.criteria[0].attempts == 6
    assert len(seen) == 3


def test_settled():
    from tessera.graders.debate import settled

    c = Criterion("x")
    met = CriterionResult.from_verdict(c, Verdict.MET)
    assert settled([met, met, CriterionResult.failure(c, "x")])
    assert not settled([met, CriterionResult.failure(c, "x")])
    assert not settled([met, CriterionResult.from_verdict(c, Verdict.UNMET)])
