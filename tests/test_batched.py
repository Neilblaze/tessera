import re

import pytest

from tessera import Batched, Criterion, FunctionJudge, Rubric, Verdict

RUBRIC = Rubric(
    [
        Criterion("Names the capital", weight=2),
        Criterion("Mentions the river", weight=1),
        Criterion("Insults the reader", weight=-1),
        Criterion("Uses metric units", weight=1),
    ]
)


async def test_batches_and_scores():
    calls = []

    answers = {"capital": "YES", "river": "NO", "Insults": "NO", "metric": "YES"}

    def fn(messages):
        calls.append(messages[-1]["content"])
        lines = re.findall(r"^(C\d+)\. (.*)$", messages[-1]["content"], re.M)
        out = []
        for label, text in lines:
            answer = next(v for k, v in answers.items() if k in text)
            out.append(f"{label}: {answer} | ok")
        return "\n".join(out)

    grader = Batched(FunctionJudge(fn), max_criteria=2)
    result = await grader.grade(RUBRIC, "Paris, 3 km from the Seine")
    assert len(calls) == 2
    assert [r.verdict for r in result.criteria] == [
        Verdict.MET,
        Verdict.UNMET,
        Verdict.UNMET,
        Verdict.MET,
    ]
    assert result.score == pytest.approx(0.75)


async def test_missing_lines_are_asked_again_one_by_one():
    calls = []

    def fn(messages):
        prompt = messages[-1]["content"]
        calls.append(prompt)
        if "<criteria>" in prompt:
            return "C1: YES | fine"
        return "reason: asked alone\nverdict: NO"

    result = await Batched(FunctionJudge(fn), max_criteria=4).grade(RUBRIC, "x")
    assert len(calls) == 4
    assert result.criteria[0].reason == "fine"
    assert result.criteria[1].reason == "asked alone"


def test_max_criteria_must_be_positive():
    with pytest.raises(ValueError):
        Batched(FunctionJudge(lambda m: ""), max_criteria=0)
