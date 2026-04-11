import pytest

from tessera import Batched, Criterion, FunctionJudge, PerCriterion, Rubric, Scale, Verdict
from tessera.parsing import parse_score

CLARITY = Criterion(
    "The explanation is clear",
    weight=2,
    scale=Scale(levels={1: "confusing", 3: "mostly clear", 5: "crystal clear"}),
)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("reason: fine\nscore: 4", 4.0),
        ('{"score": 3, "reason": "ok"}', 3.0),
        ("Feedback here. [RESULT] 5", 5.0),
        ("Score: 2 out of 5", 2.0),
        ("**Rating:** 4/5", 4.0),
        ("I'd say\n3", 3.0),
        ("score: 3.5", 3.5),
    ],
)
def test_parse_score(text, value):
    parsed = parse_score(text, 1, 5)
    assert parsed is not None
    assert parsed.value == value


@pytest.mark.parametrize("text", ["score: 7", "score: 8/10", "no number", '{"score": true}', "0"])
def test_parse_score_rejects(text):
    assert parse_score(text, 1, 5) is None


def test_scale_validation():
    with pytest.raises(ValueError):
        Scale(low=5, high=1)
    with pytest.raises(ValueError):
        Scale(levels={9: "too high"})
    assert Scale().normalize(3) == 0.5
    assert Scale(low=0, high=10).normalize(11) == 1.0


def test_scale_loads_from_yaml():
    rubric = Rubric.from_yaml(
        """
criteria:
  - requirement: Clear
    scale:
      low: 1
      high: 3
      levels: {"1": bad, "3": good}
"""
    )
    assert rubric[0].scale.levels == {1: "bad", 3: "good"}


async def test_scaled_criterion_is_graded():
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "reason: mostly clear\nscore: 4"

    result = await PerCriterion(FunctionJudge(fn)).grade(Rubric([CLARITY]), "x")
    r = result.criteria[0]
    assert r.level == 4
    assert r.value == 0.75
    assert r.verdict is Verdict.MET
    assert result.score == 0.75
    assert "3. mostly clear" in seen[0]


async def test_batched_sends_scaled_criteria_alone():
    prompts = []

    def fn(messages):
        prompt = messages[-1]["content"]
        prompts.append(prompt)
        if "<scale>" in prompt:
            return "score: 2"
        return "C1: YES | ok"

    rubric = Rubric([Criterion("Mentions X"), CLARITY])
    result = await Batched(FunctionJudge(fn)).grade(rubric, "x")
    assert len(prompts) == 2
    assert [r.id for r in result.criteria] == [c.id for c in rubric]
    assert result.criteria[1].value == 0.25


@pytest.mark.parametrize(
    ("text", "value", "reason"),
    [
        ("Feedback: covers both points but no example. [RESULT] 4", 4, "covers both points"),
        ("<feedback>\nmisses the date\n</feedback>\n<score>\n2\n</score>", 2, "misses the date"),
        ("**Reasoning:** clear and correct\n\n**Result:** 5", 5, "clear and correct"),
        ("<reasoning>ok</reasoning><highlight>x</highlight><score>3</score>", 3, "ok"),
    ],
)
def test_small_judge_formats(text, value, reason):
    parsed = parse_score(text, 1, 5)
    assert parsed.value == value
    assert reason in parsed.reason
