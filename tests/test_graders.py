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


async def test_out_of_tokens_mid_thought_gets_more_room():
    from tessera.judges import Completion

    budgets = []

    def fn(messages, **options):
        budgets.append(options["max_tokens"])
        if len(budgets) < 3:
            return Completion(text="<think>long...", finish_reason="length")
        return Completion(text="<think>done</think>verdict: YES", finish_reason="stop")

    result = await Rubric(["Is polite"]).grade("thanks!", judge=FunctionJudge(fn))
    assert budgets == [200, 400, 800]
    assert result.criteria[0].verdict is Verdict.MET
    assert result.criteria[0].attempts == 3


async def test_unreadable_reply_gets_a_repair_prompt():
    replies = iter(["I think it is fine overall.", "reason: polite\nverdict: YES"])
    seen = []

    def fn(messages):
        seen.append(messages)
        return next(replies)

    result = await Rubric(["Is polite"]).grade("thanks!", judge=FunctionJudge(fn))
    assert result.criteria[0].verdict is Verdict.MET
    assert len(seen[1]) == 4
    assert seen[1][2] == {"role": "assistant", "content": "I think it is fine overall."}


async def test_hopeless_judge_gives_error_verdicts():
    rubric = Rubric([Criterion("Is polite", weight=2), Criterion("Is short", weight=1)])
    judge = FunctionJudge(lambda m: "no idea" if "polite" in m[1]["content"] else "verdict: YES")
    result = await PerCriterion(judge, retries=1).grade(rubric, "thanks!")
    assert result.criteria[0].verdict is Verdict.ERROR
    assert result.criteria[0].attempts == 2
    assert result.criteria[0].raw == "no idea"
    assert result.errors == [result.criteria[0]]
    # excluded by default, so only the graded criterion counts
    assert result.score == 1.0
    assert result.coverage == pytest.approx(1 / 3)


async def test_error_policies():
    from tessera.errors import GradingError

    rubric = Rubric([Criterion("Is polite", weight=2), Criterion("Is short", weight=1)])
    judge = FunctionJudge(lambda m: "no idea" if "polite" in m[1]["content"] else "verdict: YES")
    failed = await PerCriterion(judge, retries=0, on_error="fail").grade(rubric, "x")
    assert failed.score == pytest.approx(1 / 3)
    with pytest.raises(GradingError):
        await PerCriterion(judge, retries=0, on_error="raise").grade(rubric, "x")


async def test_backend_failure_is_an_error_verdict():
    from tessera.errors import JudgeError

    def fn(messages):
        raise JudgeError("server down", status=500)

    result = await Rubric(["Is polite"]).grade("x", judge=FunctionJudge(fn))
    assert result.criteria[0].verdict is Verdict.ERROR
    assert "server down" in result.criteria[0].error


async def test_na_allowed_drops_criterion():
    def fn(messages):
        if "NA" in messages[-1]["content"]:
            return "reason: not about medicine\nverdict: NA"
        return "verdict: YES"

    rubric = Rubric(
        [
            Criterion("Answers the question", weight=2),
            Criterion("Warns about drug interactions", weight=3, allow_na=True),
        ]
    )
    result = await rubric.grade("Boil the pasta for 9 minutes.", judge=FunctionJudge(fn))
    assert result.criteria[1].verdict is Verdict.NA
    assert [r.id for r in result.not_applicable] == [rubric[1].id]
    assert result.score == 1.0
    assert result.coverage == 1.0


async def test_na_not_allowed_is_asked_again():
    replies = iter(["verdict: NA", "verdict: NO"])
    seen = []

    def fn(messages):
        seen.append(messages)
        return next(replies)

    result = await Rubric(["Cites a source"]).grade("x", judge=FunctionJudge(fn))
    assert result.criteria[0].verdict is Verdict.UNMET
    assert result.criteria[0].attempts == 2
    # the plain prompt never offers NA
    assert "NA" not in seen[0][-1]["content"]
    assert "YES or NO" in seen[1][-1]["content"]
