import pytest

from tessera import FunctionJudge
from tessera.metrics import bradley_terry, elo, matches_from, win_matrix
from tessera.pairwise import round_robin


def season():
    # strong beats mid 3 of 4, mid beats weak 3 of 4, strong beats weak every time
    return (
        [("strong", "mid", 1.0)] * 3
        + [("strong", "mid", 0.0)]
        + [("mid", "weak", 1.0)] * 3
        + [("weak", "mid", 1.0)]
        + [("strong", "weak", 1.0)] * 4
    )


def test_bradley_terry_order_and_odds():
    ratings = bradley_terry(season())
    assert [name for name, _ in ratings.ranking()] == ["strong", "mid", "weak"]
    assert sum(ratings.scores.values()) / 3 == pytest.approx(1000)
    assert 0.5 < ratings.win_prob("strong", "mid") < 0.85
    assert ratings.win_prob("mid", "strong") == pytest.approx(1 - ratings.win_prob("strong", "mid"))
    assert ratings.games["strong"] == 8


def test_bradley_terry_ignores_order():
    forward = bradley_terry(season())
    backward = bradley_terry(list(reversed(season())))
    for name in forward.scores:
        assert forward[name] == pytest.approx(backward[name])


def test_perfect_record_stays_finite():
    ratings = bradley_terry([("a", "b", 1.0)] * 5)
    assert ratings["a"] > ratings["b"]
    assert ratings["a"] < 2000
    # without a prior the loser's strength runs off towards zero
    loose = bradley_terry([("a", "b", 1.0)] * 5, prior=0)
    assert loose["a"] - loose["b"] > 2000


def test_ties_keep_ratings_equal():
    ratings = bradley_terry([("a", "b", 0.5)] * 6)
    assert ratings["a"] == pytest.approx(ratings["b"])


def test_elo_and_shuffles():
    plain = elo(season())
    assert plain["strong"] > plain["mid"] > plain["weak"]
    assert sum(plain.scores.values()) == pytest.approx(3000)
    shuffled = elo(season(), shuffles=50)
    assert shuffled["strong"] > shuffled["weak"]
    assert elo(season(), shuffles=20, seed=1).scores == elo(season(), shuffles=20, seed=1).scores


def test_bad_matches():
    with pytest.raises(ValueError, match="itself"):
        bradley_terry([("a", "a", 1.0)])
    with pytest.raises(ValueError, match="between 0 and 1"):
        elo([("a", "b", 2.0)])
    with pytest.raises(ValueError, match="a, b or tie"):
        matches_from([("a", "b", "draw")])
    assert bradley_terry([]).scores == {}


def test_win_matrix():
    table = win_matrix(season())
    assert table["strong"]["mid"] == 0.75
    assert table["weak"]["strong"] == 0.0
    assert "weak" not in table["weak"]


async def test_round_robin_into_ratings():
    responses = {
        "tiny": "ok",
        "small": "ok, with a source",
        "big": "ok, with a source and an example",
    }

    def fn(messages):
        content = messages[-1]["content"]
        a = content.split("<response_a>\n")[1].split("\n</response_a>")[0]
        b = content.split("<response_b>\n")[1].split("\n</response_b>")[0]
        return "winner: A" if len(a) > len(b) else "winner: B"

    results = await round_robin(responses, FunctionJudge(fn))
    assert len(results) == 3
    ratings = bradley_terry(matches_from(results))
    assert [n for n, _ in ratings.ranking()] == ["big", "small", "tiny"]
