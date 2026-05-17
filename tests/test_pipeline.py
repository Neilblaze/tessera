import re

import pytest

from tessera import FunctionJudge, Rubric
from tessera.agents import Step, Trajectory
from tessera.agents.pipeline import Stage, StageOutput, grade_pipeline, stages_from_trajectory


def judge_by_response(rules):
    def fn(messages):
        content = messages[-1]["content"]
        body = re.search(r"<(response|transcript)[^>]*>\n(.*?)\n</\1>", content, re.S).group(2)
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        return "verdict: YES" if re.search(rules[criterion], body) else "verdict: NO"

    return FunctionJudge(fn)


STAGES = [
    Stage("retrieve", Rubric(["Includes the refund policy"]), threshold=1.0),
    Stage("summarise", Rubric(["Mentions the 30 day window"]), weight=2),
    Stage("answer", Rubric(["Tells the user they can get a refund"])),
]
RULES = {
    "Includes the refund policy": r"policy",
    "Mentions the 30 day window": r"30 days",
    "Tells the user they can get a refund": r"you can get a refund",
}


async def test_first_failing_stage_is_reported():
    outputs = {
        "retrieve": "shipping faq, nothing else",
        "summarise": ("shipping faq", "Shipping takes a week."),
        "answer": StageOutput(output="Sorry, no idea.", input="Can I get a refund?"),
    }
    result = await grade_pipeline(STAGES, outputs, judge_by_response(RULES), task="refund?")
    assert result.first_failure == "retrieve"
    assert not result.passed
    assert result.score == 0.0


async def test_weighted_score():
    outputs = {
        "retrieve": "refund policy text",
        "summarise": "Refunds within 30 days.",
        "answer": "Nope.",
    }
    result = await grade_pipeline(STAGES, outputs, judge_by_response(RULES))
    assert result.score == pytest.approx((1 + 2 * 1 + 0) / 4)
    assert result.first_failure == "answer"
    assert result["summarise"].passed


async def test_missing_and_empty_outputs():
    result = await grade_pipeline(
        STAGES, {"retrieve": "policy", "summarise": "  "}, judge_by_response(RULES)
    )
    assert result["summarise"].error == "empty output"
    assert result["answer"].error == "no output"


async def test_bad_inputs():
    with pytest.raises(ValueError, match="unknown stages"):
        await grade_pipeline(STAGES, {"nope": "x"}, FunctionJudge(str))
    with pytest.raises(ValueError, match="unique"):
        await grade_pipeline(STAGES + STAGES[:1], {}, FunctionJudge(str))


async def test_agents_as_stages():
    run = Trajectory(
        steps=[
            Step(role="user", content="refund?"),
            Step(role="assistant", agent="retriever", content="Found the refund policy."),
            Step(role="assistant", agent="writer", content="Sorry, no idea."),
        ]
    )
    stages = [
        Stage("retriever", Rubric(["Includes the refund policy"])),
        Stage("writer", Rubric(["Tells the user they can get a refund"])),
    ]
    result = await grade_pipeline(stages, stages_from_trajectory(run), judge_by_response(RULES))
    assert result.first_failure == "writer"
