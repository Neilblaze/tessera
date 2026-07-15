import json
import re

import pytest

from tessera import Criterion, FunctionJudge, PerCriterion, Rubric
from tessera.agents import RubricTool

RUBRIC = Rubric(
    [
        Criterion("Gives the refund window", weight=2),
        Criterion("Links the returns page"),
        Criterion("Blames the customer", weight=-2),
    ]
)


def judge_for(draft_rules):
    def fn(messages):
        content = messages[-1]["content"]
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        response = re.search(r"<response>\n(.*?)\n</response>", content, re.S).group(1)
        hit = re.search(draft_rules[criterion], response)
        return f"reason: checked\nverdict: {'YES' if hit else 'NO'}"

    return FunctionJudge(fn)


RULES = {
    "Gives the refund window": r"30 days",
    "Links the returns page": r"http",
    "Blames the customer": r"your fault",
}


async def test_feedback_lists_what_to_fix():
    tool = RubricTool(RUBRIC, judge_for(RULES), max_calls=2)
    text = await tool.run('{"draft": "It is your fault, but you have 30 days."}')
    assert text.startswith("score 0.00, passing is 0.80")
    assert "- missing: Links the returns page (checked)" in text
    assert "- avoid: Blames the customer (checked)" in text
    assert "1 checks left" in text
    text = await tool.run({"draft": "You have 30 days, see https://shop/returns"})
    assert "The draft passes" in text
    text = await tool.run({"draft": "anything"})
    assert "used all 2 checks" in text
    tool.reset()
    assert "score" in await tool.run({"draft": "anything"})


async def test_bad_arguments_dont_use_a_check():
    tool = RubricTool(RUBRIC, judge_for(RULES), max_calls=1)
    assert "not valid JSON" in await tool.run("{draft:")
    assert "draft was empty" in await tool.run({"draft": "  "})
    assert "object" in await tool.run(json.dumps(["x"]))
    assert tool.calls == 0


async def test_gated_draft_cannot_pass():
    rubric = Rubric([Criterion("Gives the refund window", critical=True), "Links the returns page"])
    tool = RubricTool(rubric, PerCriterion(judge_for(RULES)), threshold=0.4)
    text = await tool.run({"draft": "see https://shop/returns"})
    assert "must have criterion failed" in text


def test_schemas():
    tool = RubricTool(RUBRIC, "ollama:qwen3:4b", name="check")
    chat = tool.chat_schema()
    assert chat["function"]["name"] == "check"
    assert chat["function"]["parameters"]["required"] == ["draft"]
    assert tool.responses_schema()["parameters"] is chat["function"]["parameters"]
    assert tool.input_schema()["input_schema"]["type"] == "object"
    with pytest.raises(ValueError):
        RubricTool(RUBRIC, "ollama:qwen3:4b", max_calls=0)


def test_sync_and_smolagents():
    tool = RubricTool(RUBRIC, judge_for(RULES))
    assert "passing" in tool.run_sync({"draft": "30 days"})
    smolagents = pytest.importorskip("smolagents")
    wrapped = tool.to_smolagents()
    assert isinstance(wrapped, smolagents.Tool)
    assert "passing" in wrapped(draft="30 days")
