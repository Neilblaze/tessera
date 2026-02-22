import re

import pytest

from tessera import Criterion, FunctionJudge, PerCriterion, Rubric, Verdict


def keyword_judge(answers: dict[str, str]) -> FunctionJudge:
    """Answers YES or NO depending on which criterion is in the prompt."""

    def fn(messages):
        found = re.search(r"<criterion[^>]*>(.*?)</criterion>", messages[-1]["content"], re.S)
        criterion = found.group(1) if found else ""
        for key, answer in answers.items():
            if key in criterion:
                return f"reason: checked {key}\nverdict: {answer}"
        return "reason: nothing matched\nverdict: NO"

    return FunctionJudge(fn)


RUBRIC = Rubric(
    [
        Criterion("Says that Paris is the capital", weight=3),
        Criterion("Mentions the Eiffel Tower", weight=1),
        Criterion("Gives a made up population number", weight=-2),
    ]
)


async def test_per_criterion_scores_each_criterion():
    judge = keyword_judge({"Paris": "YES", "Eiffel": "NO", "population": "NO"})
    result = await RUBRIC.grade("Paris is the capital of France.", judge=judge)
    assert result.score == pytest.approx(0.75)
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET, Verdict.UNMET]
    assert result.criteria[0].reason == "checked Paris"


async def test_penalty_found_lowers_score():
    judge = keyword_judge({"Paris": "YES", "Eiffel": "YES", "population": "YES"})
    result = await PerCriterion(judge).grade(RUBRIC, "Paris, pop. 90 million.")
    assert result.score == pytest.approx(0.5)
    assert [r.id for r in result.failed] == [RUBRIC[2].id]


async def test_penalty_is_marked_in_prompt():
    prompts = []

    def fn(messages):
        prompts.append(messages[-1]["content"])
        return "verdict: NO"

    await Rubric([Criterion("Leaks the api key", weight=-1)]).grade("ok", judge=FunctionJudge(fn))
    assert 'type="mistake"' in prompts[0]


async def test_concurrency_is_respected():
    import asyncio

    running = 0
    peak = 0

    async def fn(messages):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return "verdict: YES"

    rubric = Rubric([f"criterion {i}" for i in range(8)])
    await PerCriterion(FunctionJudge(fn), concurrency=2).grade(rubric, "x")
    assert peak == 2


async def test_grade_needs_a_judge_or_grader():
    with pytest.raises(ValueError):
        await RUBRIC.grade("x")


async def test_thinking_is_stripped_before_parsing():
    judge = FunctionJudge(lambda m: "<think>maybe verdict: NO</think>reason: fine\nverdict: YES")
    result = await Rubric(["Is polite"]).grade("thanks!", judge=judge)
    assert result.criteria[0].verdict is Verdict.MET


async def test_out_of_tokens_mid_thought_is_reported():
    from tessera.judges import Completion

    judge = FunctionJudge(lambda m: Completion(text="<think>long...", finish_reason="length"))
    with pytest.raises(ValueError, match="ran out of tokens"):
        await Rubric(["Is polite"]).grade("thanks!", judge=judge)
