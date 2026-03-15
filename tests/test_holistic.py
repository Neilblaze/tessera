import pytest

from tessera import Criterion, FunctionJudge, Holistic, Rubric
from tessera.errors import GradingError

RUBRIC = Rubric(
    [
        Criterion("Answers the question", weight=3),
        Criterion("Cites a source", weight=1),
        Criterion("Contains a factual error", weight=-2),
    ]
)


async def test_holistic_score():
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "reason: answers but cites nothing\nscore: 7"

    result = await Holistic(FunctionJudge(fn)).grade(RUBRIC, "x")
    assert result.level == 7
    assert result.score == pytest.approx(6 / 9)
    assert result.raw_score == pytest.approx(6 / 9 * 4)
    assert result.criteria == []
    assert result.reason == "answers but cites nothing"
    assert "[mistake] (weight 2) Contains a factual error" in seen[0]


async def test_holistic_custom_scale_and_failure():
    result = await Holistic(FunctionJudge(lambda m: "score: 5"), low=1, high=5).grade(RUBRIC, "x")
    assert result.score == 1.0

    bad = Holistic(FunctionJudge(lambda m: "hmm"), retries=0)
    out = await bad.grade(RUBRIC, "x")
    assert out.coverage == 0.0
    assert out.score == 0.0
    with pytest.raises(GradingError):
        await Holistic(FunctionJudge(lambda m: "hmm"), retries=0, on_error="raise").grade(
            RUBRIC, "x"
        )


async def test_penalty_only_raw_score():
    rubric = Rubric([Criterion("Is rude", weight=-2), Criterion("Lies", weight=-2)])
    result = await Holistic(FunctionJudge(lambda m: "score: 4"), low=0, high=8).grade(rubric, "x")
    assert result.score == 0.5
    assert result.raw_score == pytest.approx(-2.0)
