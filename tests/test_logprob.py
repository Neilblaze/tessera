import math

import httpx
import pytest

from tessera import Completion, Criterion, FunctionJudge, Logprob, OpenAICompatible, Rubric, Verdict


def lp(*pairs):
    return [[(token, math.log(p)) for token, p in pairs]]


def fixed(top, text="YES"):
    return FunctionJudge(lambda m, **o: Completion(text=text, top_logprobs=top))


async def test_soft_value_from_probabilities():
    rubric = Rubric([Criterion("Cites a source", weight=2), Criterion("Is short", weight=2)])
    judge = fixed(lp(("YES", 0.6), ("NO", 0.2), ("The", 0.1)))
    result = await Logprob(judge).grade(rubric, "x")
    first = result.criteria[0]
    assert first.value == pytest.approx(0.75)
    assert first.confidence == pytest.approx(0.75)
    assert first.verdict is Verdict.MET
    assert result.score == pytest.approx(0.75)


async def test_na_wins_when_most_likely():
    judge = fixed(lp(("NA", 0.7), ("NO", 0.2), ("YES", 0.1)))
    result = await Logprob(judge).grade(Rubric([Criterion("Gives a dose", allow_na=True)]), "x")
    assert result.criteria[0].verdict is Verdict.NA


async def test_falls_back_to_text_then_to_sampling():
    judge = fixed(None, text="NO")
    result = await Logprob(judge).grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.UNMET
    assert result.criteria[0].confidence is None

    replies = iter(
        [Completion(text="Well", top_logprobs=lp(("Well", 0.9))), Completion(text="verdict: YES")]
    )
    judge = FunctionJudge(lambda m, **o: next(replies))
    result = await Logprob(judge).grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET


async def test_prompt_asks_for_one_word():
    seen = {}

    def fn(messages, **options):
        seen.update(options)
        seen["prompt"] = messages[-1]["content"]
        return Completion(text="YES", top_logprobs=lp(("YES", 0.9), ("NO", 0.1)))

    await Logprob(FunctionJudge(fn), top_logprobs=5).grade(Rubric(["x"]), "y")
    assert seen["prompt"].endswith("Reply with one word, YES or NO.")
    assert "reason:" not in seen["prompt"]
    assert seen["logprobs"] is True and seen["top_logprobs"] == 5


def test_refuses_models_that_always_think():
    with pytest.raises(ValueError, match="always thinks"):
        Logprob(OpenAICompatible("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"))


async def test_openai_compatible_parses_logprobs():
    def handler(request):
        body = {
            "choices": [
                {
                    "message": {"content": "YES"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "YES",
                                "logprob": -0.1,
                                "top_logprobs": [
                                    {"token": "YES", "logprob": -0.1},
                                    {"token": "NO", "logprob": -2.4},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        return httpx.Response(200, json=body)

    judge = OpenAICompatible("m", transport=httpx.MockTransport(handler))
    result = await Logprob(judge).grade(Rubric(["x"]), "y")
    expected = math.exp(-0.1) / (math.exp(-0.1) + math.exp(-2.4))
    assert result.criteria[0].value == pytest.approx(expected)


def test_spellings_add_up_in_any_order():
    from tessera.graders.logprob import label_probabilities

    # unsorted, the way mlx returns them
    mass = label_probabilities(
        [
            ("Ġno", math.log(0.1)),
            ("Yes", math.log(0.3)),
            ("▁YES", math.log(0.2)),
            ("yes.", math.log(0.1)),
        ]
    )
    assert mass["yes"] == pytest.approx(0.6)
    assert mass["no"] == pytest.approx(0.1)


def test_leading_newline_and_bold_are_skipped():
    from tessera.graders.logprob import answer_probabilities

    positions = [
        [("Ċ", math.log(0.8)), ("YES", math.log(0.1))],
        [("**", math.log(0.9))],
        [("YES", math.log(0.7)), ("NO", math.log(0.3))],
    ]
    # the first position already has some yes mass, so it is used as is
    assert answer_probabilities(positions)["no"] == 0.0
    mass = answer_probabilities(positions[1:])
    assert mass["yes"] == pytest.approx(0.7)
    assert answer_probabilities([[("The", math.log(0.9))], [("YES", 0.0)]]) is None


async def test_variants_through_the_grader():
    judge = fixed([[("ĠYes", math.log(0.45)), ("ĠNo", math.log(0.15)), ("Ġyes", math.log(0.15))]])
    result = await Logprob(judge).grade(Rubric(["x"]), "y")
    assert result.criteria[0].value == pytest.approx(0.6 / 0.75)
