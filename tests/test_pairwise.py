import asyncio
import re

import pytest

from tessera import Criterion, FunctionJudge, Pairwise, PerCriterion, Rubric, compare
from tessera.pairwise import parse_winner, round_robin


def shown(content):
    a = re.search(r"<response_a>\n(.*?)\n</response_a>", content, re.S).group(1)
    b = re.search(r"<response_b>\n(.*?)\n</response_b>", content, re.S).group(1)
    return a, b


def prefers(good):
    """A fair judge that picks whichever response contains ``good``."""

    def fn(messages):
        a, b = shown(messages[-1]["content"])
        if good in a and good not in b:
            return "reason: has it\nwinner: A"
        if good in b and good not in a:
            return "winner: B"
        return "winner: TIE"

    return FunctionJudge(fn)


FIRST = FunctionJudge(lambda m: "winner: A")


async def test_fair_judge_wins_both_ways():
    result = await compare("Paris, with a source", "Paris", prefers("source"))
    assert result.winner == "a"
    assert result.preference == 1.0
    assert result.consistency == 1.0
    assert result.calls == 2
    result = await compare("Paris", "Paris, with a source", prefers("source"))
    assert result.winner == "b"


async def test_position_bias_becomes_a_tie():
    result = await compare("x", "y", FIRST)
    assert result.winner == "tie"
    assert result.consistency == 0.0
    v = result.criteria[0]
    assert (v.first, v.second) == ("a", "b")
    result = await Pairwise(FIRST, swap=False).compare("x", "y")
    assert result.winner == "a"
    assert result.calls == 1


async def test_rubric_weights_and_penalties():
    def fn(messages):
        content = messages[-1]["content"]
        a, b = shown(content)
        if "has less of it" in content:
            # the penalty, a made up number
            return "winner: A" if "42%" in b else "winner: B"
        return "winner: A" if "source" in a else "winner: B"

    rubric = Rubric(
        [Criterion("Cites a source", weight=3), Criterion("Makes up statistics", weight=-1)]
    )
    result = await compare("source", "source? 42%", FunctionJudge(fn), rubric=rubric)
    by_id = {v.id: v for v in result.criteria}
    assert by_id["makes-up-statistics"].winner == "a"
    assert result.preference == pytest.approx(1 / 4)
    assert result.winner == "a"
    assert (
        await Pairwise(FunctionJudge(fn), margin=0.5).compare(
            "source", "source? 42%", rubric=rubric
        )
    ).winner == "tie"


async def test_one_unreadable_order_trusts_the_other():
    replies = iter(["hmm", "winner: B"])
    judge = PerCriterion(FunctionJudge(lambda m: next(replies)), retries=0, concurrency=1)
    result = await compare("x", "y", judge)
    assert result.criteria[0].first is None
    assert result.winner == "a"


async def test_long_responses_get_equal_room():
    seen = []

    def fn(messages):
        seen.append(shown(messages[-1]["content"]))
        return "winner: TIE"

    judge = PerCriterion(FunctionJudge(fn), context_window=2048)
    await compare("a " * 3000, "b " * 300, judge)
    a, b = seen[0]
    assert len(a) < 2500
    assert b.count("b") == 300


async def test_round_robin_can_share_one_limit():
    in_flight = peak = 0

    async def fn(messages):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.001)
        in_flight -= 1
        a, b = shown(messages[-1]["content"])
        return "winner: A" if len(a) > len(b) else "winner: B"

    responses = {f"r{i}": "x" * (i + 1) for i in range(6)}
    rubric = ["Is detailed", "Is complete", "Is on topic"]
    found = await round_robin(responses, FunctionJudge(fn), rubric=rubric)
    unlimited, peak = peak, 0
    shared = await round_robin(responses, FunctionJudge(fn), rubric=rubric, concurrency=2)
    assert shared == found
    assert len(found) == 15
    # two criteria at a time, each asked both ways round
    assert peak <= 4 < unlimited
    with pytest.raises(ValueError, match="at least 1"):
        await round_robin(responses, FunctionJudge(fn), concurrency=0)


@pytest.mark.parametrize(
    ("text", "winner"),
    [
        ("reason: x\nwinner: A", "a"),
        ("**Winner:** Response B", "b"),
        ("winner: both are fine", "tie"),
        ("B", "b"),
        ("winner: A\nwait, winner: B", "b"),
        ("I like them", None),
    ],
)
def test_parse_winner(text, winner):
    found = parse_winner(text)
    assert (found.winner if found else None) == winner
