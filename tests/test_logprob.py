import math
from decimal import Decimal
from fractions import Fraction

import httpx
import pytest

from tessera import (
    Completion,
    Criterion,
    FunctionJudge,
    Logprob,
    OpenAICompatible,
    Rubric,
    Scale,
    Verdict,
)
from tessera.metrics import PlattScaler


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


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


async def test_a_calibrator_moves_value_verdict_and_confidence():
    scaler = PlattScaler(a=0.5, b=1.0)
    rubric = Rubric([Criterion("Cites a source", id="cites"), Criterion("Is polite", id="polite")])

    def answer(messages, **options):
        p = 0.1 if "Cites a source" in messages[-1]["content"] else 0.4
        return Completion(text="NO", top_logprobs=lp(("YES", p), ("NO", 1 - p)))

    result = await Logprob(FunctionJudge(answer), calibrator=scaler).grade(rubric, "x")
    cites, polite = result.criteria
    q = sigmoid(0.5 * math.log(0.1 / 0.9) + 1)
    assert cites.value == pytest.approx(q)
    assert cites.verdict is Verdict.UNMET
    assert cites.confidence == pytest.approx(1 - q)
    # p(yes) 0.4 maps above a half, so the verdict flips
    assert polite.value == pytest.approx(sigmoid(0.5 * math.log(0.4 / 0.6) + 1))
    assert polite.verdict is Verdict.MET
    assert result.score == pytest.approx((cites.value + polite.value) / 2)


async def test_an_identity_calibrator_changes_nothing():
    judge = fixed(lp(("YES", 0.6), ("NO", 0.3)))
    rubric = Rubric(["Cites a source", Criterion("Gives a dose", allow_na=True)])
    plain = await Logprob(judge).grade(rubric, "x")
    same = await Logprob(judge, calibrator=lambda p: p).grade(rubric, "x")
    assert same == plain


async def test_na_and_text_verdicts_are_not_calibrated():
    seen = []

    def calibrator(p):
        seen.append(p)
        return 1.0

    na = fixed(lp(("NA", 0.7), ("NO", 0.2), ("YES", 0.1)))
    result = await Logprob(na, calibrator=calibrator).grade(
        Rubric([Criterion("Gives a dose", allow_na=True)]), "x"
    )
    assert result.criteria[0].verdict is Verdict.NA
    text = fixed(None, text="NO")
    result = await Logprob(text, calibrator=calibrator).grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.UNMET
    assert result.criteria[0].value == 0.0 and result.criteria[0].confidence is None
    assert seen == []


@pytest.mark.parametrize(
    "bad",
    [1.5, -0.1, float("nan"), "0.5", True, Decimal("0.3"), Fraction(3, 2), Fraction(10**400)],
)
async def test_a_calibrator_that_gives_no_probability_raises(bad):
    judge = fixed(lp(("YES", 0.6), ("NO", 0.4)))
    with pytest.raises(ValueError, match="not a probability"):
        await Logprob(judge, calibrator=lambda p: bad).grade(Rubric(["x"]), "y")
    with pytest.raises(TypeError, match="calibrator"):
        Logprob(judge, calibrator=0.5)


@pytest.mark.parametrize(("given", "q"), [(Fraction(1, 3), 1 / 3), (1, 1.0), (0, 0.0)])
async def test_a_calibrator_can_give_any_real_number(given, q):
    judge = fixed(lp(("YES", 0.6), ("NO", 0.4)))
    found = (await Logprob(judge, calibrator=lambda p: given).grade(Rubric(["x"]), "y")).criteria
    assert type(found[0].value) is float and found[0].value == q
    assert found[0].verdict is (Verdict.MET if q >= 0.5 else Verdict.UNMET)
    assert found[0].confidence == max(q, 1 - q)


async def test_a_calibrator_can_give_a_numpy_float():
    np = pytest.importorskip("numpy")
    judge = fixed(lp(("YES", 0.6), ("NO", 0.4)))
    for given in (np.float32(0.7), np.float16(0.25), np.float64(0.6)):
        grader = Logprob(judge, calibrator=lambda p, given=given: given)
        found = (await grader.grade(Rubric(["x"]), "y")).criteria[0]
        assert type(found.value) is float and found.value == float(given)
    with pytest.raises(ValueError, match="not a probability"):
        await Logprob(judge, calibrator=lambda p: np.float32("nan")).grade(Rubric(["x"]), "y")


async def test_a_calibrator_sends_the_same_prompts():
    sent = []

    def fn(messages, **options):
        sent.append((messages, options))
        return Completion(text="YES", top_logprobs=lp(("YES", 0.7), ("NO", 0.3)))

    rubric = Rubric(["Cites a source", Criterion("Clear", scale=Scale(low=1, high=3))])

    def scaled(messages, **options):
        if not options.get("logprobs"):
            sent.append((messages, options))
            return "reason: fine\nscore: 2"
        return fn(messages, **options)

    await Logprob(FunctionJudge(scaled)).grade(rubric, "x", query="q")
    plain = sorted(map(repr, sent))
    assert len(plain) == 2
    sent.clear()
    await Logprob(FunctionJudge(scaled), calibrator=PlattScaler(0.5, 1.0)).grade(
        rubric, "x", query="q"
    )
    assert sorted(map(repr, sent)) == plain
