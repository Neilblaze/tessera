"""Which of two responses is better, asked both ways round.

Small judges lean hard towards whichever response comes first, or second, depending
on the model. So every comparison is asked twice with the order swapped, and only an
answer that survives the swap counts. One that flips is a tie.

With a rubric each criterion is compared on its own and the weights decide. A
penalty criterion asks which response has less of the problem.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal

from tessera import constrain as constraining
from tessera import prompts
from tessera.criterion import Criterion
from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge, Message
from tessera.rubric import Rubric
from tessera.tokens import estimate_messages, estimate_tokens, truncate_middle

Winner = Literal["a", "b", "tie"]

PAIR_SYSTEM = """\
You compare two responses to the same request on a single criterion. Judge only \
that criterion. Ignore which response comes first and how long each one is, unless \
the criterion is about length."""

PAIR_USER = """\
{{query}}<response_a>
{{a}}
</response_a>

<response_b>
{{b}}
</response_b>

<criterion>
{{criterion}}
</criterion>

{{question}}
Reply with two lines.
reason: one short sentence
winner: A, B or TIE"""

BETTER = "Which response meets the criterion better?"
LESS = "The criterion describes a problem. Which response has less of it?"
OVERALL = "Responds to the request accurately, completely and helpfully"

REPAIR_PAIR = """\
I could not read a winner. Reply again with two lines.
reason: one short sentence
winner: A, B or TIE"""

_WINNER = re.compile(
    r"\b(?:winner|better|answer|verdict)\b[\"'*\s]*[:=][\"'*\s]*(?:response\s*)?"
    r"\b(a|b|tie|both|neither|equal|same)\b",
    re.IGNORECASE,
)
_LONE = re.compile(r"^\W*(?:response\s*)?(a|b|tie)\W*$", re.IGNORECASE | re.MULTILINE)
_REASON = re.compile(r"\breason\b[\"'*\s]*[:=]\s*([^\n]+)", re.IGNORECASE)
_TIES = {"tie", "both", "neither", "equal", "same"}


@dataclass(frozen=True)
class Pick:
    winner: Winner
    reason: str = ""


def parse_winner(text: str) -> Pick | None:
    found = _WINNER.findall(text) or _LONE.findall(text)
    if not found:
        return None
    word = found[-1].lower()
    reason = _REASON.search(text)
    winner: Winner = "tie" if word in _TIES else "a" if word == "a" else "b"
    return Pick(winner, reason.group(1).strip() if reason else "")


def _read_pick(text: str) -> Pick | None:
    """A reply that is one JSON object with a winner, as a constrained repair sends,
    read as JSON, and anything else as :func:`parse_winner` reads it."""
    try:
        found = json.loads(text.strip())
    except (ValueError, RecursionError):
        found = None
    if isinstance(found, dict) and isinstance(found.get("winner"), str):
        word = found["winner"].strip().lower()
        if word in ("a", "b") or word in _TIES:
            winner: Winner = "tie" if word in _TIES else "a" if word == "a" else "b"
            reason = found.get("reason")
            return Pick(winner, reason.strip() if isinstance(reason, str) else "")
    return parse_winner(text)


@dataclass(frozen=True)
class PairVerdict:
    """One criterion compared both ways round.

    ``first`` is the answer with ``a`` shown first, ``second`` the answer with the
    order swapped, already mapped back to ``a`` and ``b``.
    """

    id: str
    requirement: str
    weight: float
    winner: Winner
    first: Winner | None
    second: Winner | None
    reason: str = ""

    @property
    def consistent(self) -> bool:
        return self.second is None or self.first == self.second


@dataclass
class PairwiseResult:
    """``preference`` runs from -1, b wins everything, to 1, a wins everything."""

    winner: Winner
    preference: float
    criteria: list[PairVerdict] = field(default_factory=list)
    calls: int = 0

    @property
    def consistency(self) -> float:
        """Share of criteria whose answer survived the swap."""
        asked = [c for c in self.criteria if c.first is not None and c.second is not None]
        if not asked:
            return 1.0
        return sum(c.consistent for c in asked) / len(asked)


_FLIP: dict[Winner, Winner] = {"a": "b", "b": "a", "tie": "tie"}
_SIGN: dict[Winner, int] = {"a": 1, "b": -1, "tie": 0}


class Pairwise:
    """Compares two responses with a judge.

    ``swap`` asks every question in both orders, which doubles the calls and is
    worth it on anything under about 30b. ``margin`` is how far ``preference`` has
    to lean before one response is called the winner.
    """

    def __init__(
        self, grader: Grader | Judge | str, *, swap: bool = True, margin: float = 0.0
    ) -> None:
        self.grader = grader if isinstance(grader, Grader) else PerCriterion(grader)
        self.swap = swap
        if not 0 <= margin < 1:
            raise ValueError("margin should be at least 0 and below 1")
        self.margin = margin

    def messages(self, criterion: Criterion, a: str, b: str, query: str | None) -> list[Message]:
        user = prompts.render(
            PAIR_USER,
            query=prompts.query_block(query),
            a=a,
            b=b,
            criterion=criterion.requirement,
            question=LESS if criterion.is_penalty else BETTER,
        )
        return [{"role": "system", "content": PAIR_SYSTEM}, {"role": "user", "content": user}]

    def fit(
        self, criteria: Sequence[Criterion], a: str, b: str, query: str | None
    ) -> tuple[str, str, str | None]:
        """Trim both responses to an equal share of the window, so neither gains by it."""
        longest = max(criteria, key=lambda c: len(c.requirement))
        overhead = estimate_messages(self.messages(longest, "", "", query))
        room = self.grader.budget().prompt_tokens - overhead
        if room < 128 and query:
            query, _ = truncate_middle(query, max(32, room // 4))
            overhead = estimate_messages(self.messages(longest, "", "", query))
            room = self.grader.budget().prompt_tokens - overhead
        if estimate_tokens(a) + estimate_tokens(b) <= room:
            return a, b, query
        half = max(32, room // 2)
        a, _ = truncate_middle(a, half)
        b, _ = truncate_middle(b, half)
        return a, b, query

    async def _ask(self, messages: list[Message]) -> tuple[Pick | None, int]:
        if self.grader.constrain == "repair":
            # a constrained repair answers in json, read so its reason comes out clean
            pick, _, calls, _ = await self.grader.ask(
                messages, _read_pick, REPAIR_PAIR, constraint=constraining.pick()
            )
            return pick, calls
        pick, _, calls, _ = await self.grader.ask(messages, parse_winner, REPAIR_PAIR)
        return pick, calls

    async def compare_one(
        self, criterion: Criterion, a: str, b: str, query: str | None = None
    ) -> tuple[PairVerdict, int]:
        asks = [self._ask(self.messages(criterion, a, b, query))]
        if self.swap:
            asks.append(self._ask(self.messages(criterion, b, a, query)))
        answers = await asyncio.gather(*asks)
        calls = sum(n for _, n in answers)
        first = answers[0][0]
        second = answers[1][0] if self.swap else None
        one = first.winner if first else None
        two = _FLIP[second.winner] if second else None
        if one is None and two is None:
            winner: Winner = "tie"
        elif one is None or two is None:
            # only one order was readable, trust it
            winner = one or two or "tie"
        else:
            winner = one if one == two else "tie"
        reason = next((p.reason for p in (first, second) if p and p.reason), "")
        verdict = PairVerdict(
            criterion.id, criterion.requirement, criterion.weight, winner, one, two, reason
        )
        return verdict, calls

    async def compare(
        self,
        a: str,
        b: str,
        *,
        query: str | None = None,
        rubric: Rubric | Sequence[str | Criterion] | None = None,
    ) -> PairwiseResult:
        """Compare ``a`` and ``b``, overall or on every criterion of ``rubric``."""
        criteria = _criteria(rubric)
        return await self._compare(
            a, b, query, criteria, asyncio.Semaphore(self.grader.concurrency)
        )

    async def _compare(
        self,
        a: str,
        b: str,
        query: str | None,
        criteria: list[Criterion],
        gate: asyncio.Semaphore,
    ) -> PairwiseResult:
        """:meth:`compare` with criterion comparisons held to ``gate``, which can be shared."""
        a, b, query = self.fit(criteria, a, b, query)

        async def one(criterion: Criterion) -> tuple[PairVerdict, int]:
            async with gate:
                return await self.compare_one(criterion, a, b, query)

        found = await asyncio.gather(*(one(c) for c in criteria))
        verdicts = [v for v, _ in found]
        total = sum(abs(v.weight) for v in verdicts)
        preference = sum(_SIGN[v.winner] * abs(v.weight) for v in verdicts) / total
        winner: Winner = (
            "a" if preference > self.margin else "b" if preference < -self.margin else "tie"
        )
        return PairwiseResult(winner, preference, verdicts, sum(n for _, n in found))


def _criteria(rubric: Rubric | Sequence[str | Criterion] | None) -> list[Criterion]:
    if rubric is None:
        return [Criterion(OVERALL, id="overall")]
    if isinstance(rubric, Rubric):
        return list(rubric.criteria)
    return list(Rubric(list(rubric)).criteria)


async def compare(
    a: str,
    b: str,
    judge: Grader | Judge | str,
    *,
    query: str | None = None,
    rubric: Rubric | Sequence[str | Criterion] | None = None,
    swap: bool = True,
) -> PairwiseResult:
    """Shortcut for ``Pairwise(judge, swap=swap).compare(a, b, ...)``."""
    return await Pairwise(judge, swap=swap).compare(a, b, query=query, rubric=rubric)


async def round_robin(
    responses: Mapping[str, str],
    judge: Pairwise | Grader | Judge | str,
    *,
    query: str | None = None,
    rubric: Rubric | Sequence[str | Criterion] | None = None,
    concurrency: int | None = None,
) -> list[tuple[str, str, Winner]]:
    """Compare every pair of named responses to one request.

    Feed the result, over many requests, to :func:`tessera.metrics.matches_from` and
    then to a rating.

    Each pair gets its own limit of ``grader.concurrency`` criteria in flight, so
    many responses make many calls at once. ``concurrency`` shares one limit across
    every pair instead, at most that many criterion comparisons at a time, which is
    up to twice that many calls with ``swap``. The results are the same.
    """
    pairwise = judge if isinstance(judge, Pairwise) else Pairwise(judge)
    pairs = list(combinations(responses, 2))
    if concurrency is not None and concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    gate = asyncio.Semaphore(concurrency) if concurrency is not None else None
    criteria = _criteria(rubric) if gate is not None else []

    async def one(a: str, b: str) -> PairwiseResult:
        if gate is None:
            return await pairwise.compare(responses[a], responses[b], query=query, rubric=rubric)
        return await pairwise._compare(responses[a], responses[b], query, criteria, gate)

    found = await asyncio.gather(*(one(a, b) for a, b in pairs))
    return [(a, b, result.winner) for (a, b), result in zip(pairs, found, strict=True)]
