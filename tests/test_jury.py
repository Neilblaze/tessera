import re

import pytest

from tessera import Criterion, FunctionJudge, Jury, PerCriterion, Rubric, Scale, Verdict
from tessera.agents import Step, Trajectory
from tessera.graders.jury import pool


def says(answer):
    return FunctionJudge(lambda m: answer)


def by_criterion(table):
    def fn(messages):
        content = messages[-1]["content"]
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        return table[criterion]

    return FunctionJudge(fn)


RUBRIC = Rubric(["Cites a source", "Is polite"])


async def test_majority_vote():
    jury = Jury(
        [
            by_criterion(
                {"Cites a source": "reason: has a link\nverdict: YES", "Is polite": "verdict: NO"}
            ),
            by_criterion({"Cites a source": "verdict: YES", "Is polite": "verdict: YES"}),
            by_criterion({"Cites a source": "verdict: NO", "Is polite": "verdict: NO"}),
        ]
    )
    result = await jury.grade(RUBRIC, "x")
    cites, polite = result.criteria
    assert cites.verdict is Verdict.MET
    assert cites.value == 1.0
    assert cites.confidence == pytest.approx(2 / 3)
    assert cites.reason == "2 of 3 jurors said yes. has a link"
    assert cites.attempts == 3
    assert polite.verdict is Verdict.UNMET
    assert result.score == 0.5


async def test_mean_and_unanimous():
    jurors = [says("verdict: YES"), says("verdict: YES"), says("verdict: NO")]
    result = await Jury(jurors, method="mean").grade(Rubric(["x"]), "y")
    assert result.score == pytest.approx(2 / 3)
    result = await Jury(jurors, method="unanimous").grade(Rubric(["x"]), "y")
    assert result.score == 0.0


async def test_tie_is_unmet_and_weights_break_it():
    jurors = [says("verdict: YES"), says("verdict: NO")]
    result = await Jury(jurors).grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.UNMET
    assert result.criteria[0].value == 0.5
    result = await Jury(jurors, weights=[2, 1]).grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET


async def test_failed_jurors_are_left_out():
    broken = says("no idea")
    jury = Jury([PerCriterion(broken, retries=0), says("verdict: YES"), says("verdict: YES")])
    result = await jury.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    everyone = Jury([PerCriterion(broken, retries=0), PerCriterion(broken, retries=0)])
    result = await everyone.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.ERROR
    assert "every juror failed" in result.criteria[0].error


async def test_na_needs_a_majority():
    rubric = Rubric([Criterion("Gives a dose", allow_na=True)])
    jury = Jury([says("verdict: NA"), says("verdict: NA"), says("verdict: YES")])
    assert (await jury.grade(rubric, "y")).criteria[0].verdict is Verdict.NA
    jury = Jury([says("verdict: NA"), says("verdict: NO"), says("verdict: YES")])
    assert (await jury.grade(rubric, "y")).criteria[0].verdict is Verdict.UNMET


async def test_scaled_uses_the_median():
    rubric = Rubric([Criterion("Clarity", scale=Scale(low=1, high=5))])
    jury = Jury([says("score: 2"), says("score: 4"), says("score: 5")])
    found = (await jury.grade(rubric, "y")).criteria[0]
    assert found.level == 4
    assert found.reason.startswith("levels 2, 4, 5")
    found = (await Jury(jury.jurors, method="mean").grade(rubric, "y")).criteria[0]
    assert found.level == pytest.approx(11 / 3)


async def test_list_of_judges_on_a_rubric_and_a_run():
    result = await RUBRIC.grade(
        "x", judge=[says("verdict: YES"), says("verdict: YES"), says("verdict: NO")]
    )
    assert result.score == 1.0
    run = Trajectory(steps=[Step(role="user", content="q"), Step(role="assistant", content="a")])
    result = await RUBRIC.grade(
        run, judge=[says("verdict: NO"), says("verdict: YES"), says("verdict: NO")]
    )
    assert result.score == 0.0


async def test_window_is_the_smallest():
    jury = Jury(
        [
            PerCriterion(says("x"), context_window=4096),
            PerCriterion(says("x"), context_window=32768),
        ]
    )
    assert jury.context_window == 4096


def test_bad_juries():
    with pytest.raises(ValueError, match="two jurors"):
        Jury([says("x")])
    with pytest.raises(ValueError, match="one weight"):
        Jury([says("x"), says("y")], weights=[1])
    with pytest.raises(ValueError, match="unknown method"):
        Jury([says("x"), says("y")], method="vibes")


def test_pool_without_weights():
    c = Criterion("x")
    from tessera.results import CriterionResult

    votes = [
        CriterionResult.from_verdict(c, Verdict.MET),
        CriterionResult.from_verdict(c, Verdict.MET),
    ]
    assert pool(c, votes).confidence == 1.0
