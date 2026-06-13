"""Turning pairwise wins into one rating per system.

Bradley Terry fits a strength per system so that

$$P(i \text{ beats } j) = \frac{p_i}{p_i + p_j}$$

matches the observed wins as closely as possible. It doesn't care about the order of
the matches, which makes it the better choice for offline comparisons. Elo is the
online version and is here because people know the numbers. Both report on the Elo
scale, where a 400 point gap means 10 to 1 odds.

A match is ``(a, b, outcome)`` with outcome 1 when ``a`` won, 0 when ``b`` won and
0.5 for a tie.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

Match = tuple[str, str, float]

_OUTCOME = {"a": 1.0, "b": 0.0, "tie": 0.5}


@dataclass(frozen=True)
class Ratings:
    """Ratings on the Elo scale, ``base`` for an average system."""

    scores: dict[str, float]
    scale: float = 400.0
    games: Mapping[str, int] | None = None

    def ranking(self) -> list[tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda kv: (-kv[1], kv[0]))

    def win_prob(self, a: str, b: str) -> float:
        """Chance that ``a`` beats ``b`` according to the ratings."""
        return 1.0 / (1.0 + 10 ** ((self.scores[b] - self.scores[a]) / self.scale))

    def __getitem__(self, name: str) -> float:
        return self.scores[name]


def _check(matches: Sequence[Match]) -> None:
    for a, b, outcome in matches:
        if a == b:
            raise ValueError(f"{a!r} is matched against itself")
        if not 0.0 <= outcome <= 1.0:
            raise ValueError(f"outcome {outcome} for {a} vs {b} is not between 0 and 1")


def _games(matches: Sequence[Match]) -> dict[str, int]:
    games: dict[str, int] = defaultdict(int)
    for a, b, _ in matches:
        games[a] += 1
        games[b] += 1
    return dict(games)


def bradley_terry(
    matches: Iterable[Match],
    *,
    prior: float = 1.0,
    base: float = 1000.0,
    scale: float = 400.0,
    iterations: int = 500,
    tol: float = 1e-8,
) -> Ratings:
    """Fit Bradley Terry strengths with the MM algorithm (Hunter 2004).

    Ties count as half a win for each side. ``prior`` adds that many tied games
    against an average system for everyone, which keeps a system that won or lost
    every match at a finite rating. Set it to 0 to turn that off.
    """
    matches = list(matches)
    _check(matches)
    players = sorted({p for a, b, _ in matches for p in (a, b)})
    if not players:
        return Ratings({}, scale, {})
    wins: dict[str, float] = defaultdict(float)
    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for a, b, outcome in matches:
        wins[a] += outcome
        wins[b] += 1.0 - outcome
        pairs[(a, b)] += 1
        pairs[(b, a)] += 1
    opponents: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (a, b), n in pairs.items():
        opponents[a].append((b, n))

    strength = dict.fromkeys(players, 1.0)
    for _ in range(iterations):
        updated = {}
        for p in players:
            # the prior is a set of ties against a fixed opponent of strength 1
            numerator = wins[p] + prior / 2
            denominator = sum(n / (strength[p] + strength[o]) for o, n in opponents[p])
            denominator += prior / (strength[p] + 1.0)
            updated[p] = numerator / denominator if denominator else strength[p]
            if updated[p] <= 0:
                updated[p] = 1e-12
        # pin the geometric mean to 1, only ratios are identified
        mean = math.exp(sum(math.log(v) for v in updated.values()) / len(updated))
        updated = {p: v / mean for p, v in updated.items()}
        change = max(abs(math.log(updated[p] / strength[p])) for p in players)
        strength = updated
        if change < tol:
            break
    scores = {p: base + scale * math.log10(strength[p]) for p in players}
    return Ratings(scores, scale, _games(matches))


def elo(
    matches: Iterable[Match],
    *,
    k: float = 16.0,
    base: float = 1000.0,
    scale: float = 400.0,
    shuffles: int = 0,
    seed: int | None = 0,
) -> Ratings:
    """Plain Elo, in the order given.

    Elo depends on the order of the matches. With ``shuffles`` the matches are
    replayed that many times in random orders and the ratings averaged, which takes
    most of that away.
    """
    matches = list(matches)
    _check(matches)

    def play(order: Sequence[Match]) -> dict[str, float]:
        rating: dict[str, float] = defaultdict(lambda: base)
        for a, b, outcome in order:
            expected = 1.0 / (1.0 + 10 ** ((rating[b] - rating[a]) / scale))
            rating[a] += k * (outcome - expected)
            rating[b] -= k * (outcome - expected)
        return dict(rating)

    if shuffles <= 0:
        return Ratings(play(matches), scale, _games(matches))
    rng = random.Random(seed)
    totals: dict[str, float] = defaultdict(float)
    for _ in range(shuffles):
        order = matches[:]
        rng.shuffle(order)
        for name, value in play(order).items():
            totals[name] += value
    return Ratings({n: v / shuffles for n, v in totals.items()}, scale, _games(matches))


def matches_from(results: Iterable[tuple[str, str, str]]) -> list[Match]:
    """Matches from ``(a, b, winner)`` with winner ``"a"``, ``"b"`` or ``"tie"``."""
    out = []
    for a, b, winner in results:
        if winner not in _OUTCOME:
            raise ValueError(f"winner should be a, b or tie, got {winner!r}")
        out.append((a, b, _OUTCOME[winner]))
    return out


def win_matrix(matches: Iterable[Match]) -> dict[str, dict[str, float]]:
    """Share of points ``row`` took off ``column``, ties as half."""
    points: dict[tuple[str, str], float] = defaultdict(float)
    games: dict[tuple[str, str], int] = defaultdict(int)
    for a, b, outcome in matches:
        points[(a, b)] += outcome
        points[(b, a)] += 1.0 - outcome
        games[(a, b)] += 1
        games[(b, a)] += 1
    names = sorted({a for a, _ in games})
    return {
        row: {col: points[(row, col)] / games[(row, col)] for col in names if games[(row, col)]}
        for row in names
    }
