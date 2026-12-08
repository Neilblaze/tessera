"""A panel of judges that vote.

A few small judges from different model families tend to agree with people more
often than one bigger judge does, and they don't share the same blind spots (Verga
et al. 2024, "Replacing Judges with Juries"). Each juror grades on its own, with its
own context window and grader, and the verdicts are pooled per criterion.

    majority    the verdict with the most votes wins, a tie counts as unmet
    mean        the weighted mean of the jurors' values, soft scores included
    unanimous   met only when every juror says met

For scaled criteria majority takes the median level, mean the mean and unanimous the
lowest.

A juror that fails leaves the others to decide. ``quorum`` says how many have to
answer, ``timeout`` how long each one gets, and ``confidence="all"`` measures
agreement against every juror rather than only those that answered.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, TypeVar

from tessera import observe, requires
from tessera.constrain import Constrain, Constraint
from tessera.criterion import Criterion
from tessera.fence import Fence
from tessera.graders.base import Grader, Shape, assemble, run_check, shared_constrain
from tessera.graders.panels import PanelMode, member, panel_mode
from tessera.judges import Completion, Judge, Message
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import ErrorPolicy

Method = Literal["majority", "mean", "unanimous"]
Share = Literal["answered", "all"]
T = TypeVar("T")

_log = observe.get_logger("grader")


def _median(pairs: list[tuple[float, float]]) -> float:
    """Weighted median of ``(value, weight)`` pairs, the lower one on a tie."""
    ordered = sorted(pairs)
    half = sum(w for _, w in ordered) / 2
    running = 0.0
    for value, weight in ordered:
        running += weight
        if running >= half:
            return value
    return ordered[-1][0]


def pool(
    criterion: Criterion,
    votes: Sequence[CriterionResult],
    weights: Sequence[float] | None = None,
    method: Method = "majority",
    *,
    quorum: int | None = None,
    confidence: Share = "answered",
    note_failed: bool = False,
) -> CriterionResult:
    """One result for ``criterion`` out of every juror's result.

    With ``quorum``, fewer answers than that leave the criterion ungraded. With
    ``confidence="all"`` the confidence is the weight that agreed over the weight of
    every juror, so jurors that failed count against it. ``note_failed`` adds how
    many jurors failed to the reason.
    """
    weights = list(weights) if weights is not None else [1.0] * len(votes)
    attempts = sum(v.attempts for v in votes)
    truncated = any(v.truncated for v in votes)
    valid = [(v, w) for v, w in zip(votes, weights, strict=True) if v.verdict is not Verdict.ERROR]
    if not valid:
        errors = sorted({v.error or "no answer" for v in votes})
        failed = CriterionResult.failure(
            criterion, "every juror failed, " + ", ".join(errors), attempts=attempts
        )
        return failed.model_copy(update={"truncated": truncated})
    if quorum is not None and len(valid) < quorum:
        errors = sorted({v.error or "no answer" for v in votes if v.verdict is Verdict.ERROR})
        failed = CriterionResult.failure(
            criterion,
            f"only {len(valid)} of {len(votes)} jurors answered, the quorum is {quorum}, "
            + ", ".join(errors),
            attempts=attempts,
        )
        return failed.model_copy(update={"truncated": truncated})
    total = sum(w for _, w in valid)
    everyone = sum(weights)
    na = sum(w for v, w in valid if v.verdict is Verdict.NA)
    voting = [(v, w) for v, w in valid if v.verdict is not Verdict.NA and v.value is not None]
    extra: dict[str, Any] = {"attempts": attempts, "truncated": truncated}
    lost = len(votes) - len(valid)
    failed_note = f", {lost} of {len(votes)} failed" if lost and note_failed else ""

    if not voting or na * 2 > total:
        result = CriterionResult.from_verdict(criterion, Verdict.NA, _reason(valid, Verdict.NA))
        base = everyone if confidence == "all" else total
        return result.model_copy(update={**extra, "confidence": na / base if base else None})

    weight = sum(w for _, w in voting)
    if criterion.scale is not None:
        levels = [(v.level, w) for v, w in voting if v.level is not None]
        if levels:
            if method == "mean":
                level = sum(lv * w for lv, w in levels) / sum(w for _, w in levels)
            elif method == "unanimous":
                level = min(lv for lv, _ in levels)
            else:
                level = _median(levels)
            spread = ", ".join(f"{v.level:g}" for v, _ in voting if v.level is not None)
            reason = f"levels {spread}{failed_note}. {_reason(voting, None)}".strip()
            return CriterionResult.from_level(criterion, level, reason).model_copy(update=extra)

    values = [(v.value or 0.0, w) for v, w in voting]
    yes = sum(w for v, w in voting if v.verdict is Verdict.MET)
    if method == "mean":
        value = sum(x * w for x, w in values) / weight
    elif method == "unanimous":
        value = min(x for x, _ in values)
    else:
        value = 1.0 if yes * 2 > weight else 0.0 if yes * 2 < weight else 0.5
    verdict = Verdict.MET if value > 0.5 else Verdict.UNMET
    agree = sum(w for v, w in voting if (v.verdict is Verdict.MET) == (verdict is Verdict.MET))
    count = sum(1 for v, _ in voting if v.verdict is Verdict.MET)
    said = f"{count} of {len(voting)} jurors said yes{failed_note}"
    reason = f"{said}. {_reason(voting, verdict)}".strip()
    result = CriterionResult.from_verdict(criterion, verdict, reason)
    share = agree / (everyone if confidence == "all" else weight)
    return result.model_copy(update={**extra, "value": value, "confidence": share})


def _reason(votes: list[tuple[CriterionResult, float]], side: Verdict | None) -> str:
    """The first reason given by a juror on the winning side."""
    for vote, _ in votes:
        if vote.reason and (side is None or vote.verdict is side):
            return vote.reason
    return ""


class Jury(Grader):
    """Grades with every juror and pools the verdicts.

    Jurors are graders, or judges and spec strings that get a per criterion grader.
    ``weights`` gives some jurors more say. Pick an odd number of jurors for
    majority votes, and mix model families.

    ``quorum`` is how many jurors have to answer a criterion for it to count, and a
    juror that raises then counts as one that failed instead of stopping the grade.
    ``timeout`` is how many seconds each juror gets for its part of a call.
    ``confidence="all"`` counts failed jurors against the confidence, so a Cascade
    escalates when most of a jury failed. ``panels`` decides how the jury answers
    prompts made elsewhere, like the windows of an agent run, see
    :mod:`tessera.graders.panels`. Each juror fits the response to its own window,
    so ``refit`` goes on the jurors. ``fence`` goes on the jurors built here from
    judges and specs, and jurors passed in as graders have to use the same one.
    ``constrain`` goes on the jurors built here, and jurors passed in as graders keep
    their own, see :mod:`tessera.constrain`.
    """

    takes_decision_models = True

    def __init__(
        self,
        jurors: Sequence[Grader | Judge | str],
        *,
        method: Method = "majority",
        weights: Sequence[float] | None = None,
        concurrency: int = 4,
        on_error: ErrorPolicy = "exclude",
        quorum: int | None = None,
        timeout: float | None = None,
        confidence: Share = "answered",
        panels: PanelMode | None = None,
        fence: Fence | None = None,
        constrain: Constrain | None = None,
    ) -> None:
        if isinstance(jurors, str) or len(jurors) < 2:
            raise ValueError("a jury needs at least two jurors")
        if method not in ("majority", "mean", "unanimous"):
            raise ValueError(f"unknown method {method!r}")
        if confidence not in ("answered", "all"):
            raise ValueError(f"confidence should be answered or all, got {confidence!r}")
        self.jurors = [
            member(j, concurrency=concurrency, fence=fence, constrain=constrain) for j in jurors
        ]
        if weights is not None:
            if len(weights) != len(self.jurors):
                raise ValueError("give one weight per juror")
            if any(w < 0 for w in weights) or not sum(weights):
                raise ValueError("weights must be non negative and not all zero")
        if quorum is not None and not 1 <= quorum <= len(self.jurors):
            raise ValueError(f"quorum should be between 1 and {len(self.jurors)}")
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout should be a positive number of seconds")
        self.weights = list(weights) if weights is not None else [1.0] * len(self.jurors)
        self.method: Method = method
        self.quorum = quorum
        self.timeout = timeout
        self.confidence: Share = confidence
        self.panels: PanelMode = panel_mode(panels)
        first = self.jurors[0]
        super().__init__(
            first.judge,
            concurrency=concurrency,
            max_tokens=max(j.max_tokens for j in self.jurors),
            # trajectory windows are cut once for everyone, so they have to fit the smallest
            context_window=min(j.context_window for j in self.jurors),
            retries=first.retries,
            on_error=on_error,
            fence=fence,
            constrain=shared_constrain(self.jurors, constrain),
        )

    def pool(self, criterion: Criterion, votes: Sequence[CriterionResult]) -> CriterionResult:
        # legacy panels with none of the newer options keep the 0.4 reason
        noted = (
            self.quorum is not None
            or self.timeout is not None
            or self.confidence == "all"
            or self.panels == "full"
        )
        return pool(
            criterion,
            votes,
            self.weights,
            self.method,
            quorum=self.quorum,
            confidence=self.confidence,
            note_failed=noted,
        )

    def _votes_on_criteria(self) -> None:
        """Refuse a rubric when a juror has no per criterion verdicts to vote with."""
        holistic = [j for j in self.jurors if not j.per_criterion]
        if holistic:
            raise TypeError(
                f"{type(holistic[0]).__name__} gives one score for the whole rubric and no "
                "verdicts to vote on, so a jury can't grade a rubric with it"
            )

    async def _each(
        self,
        call: Callable[[Grader], Awaitable[T]],
        failed: Callable[[str], T],
    ) -> list[T]:
        """``call`` for every juror at once. A juror that times out, or raises when
        there is a quorum, gets ``failed`` with what happened."""

        async def one(index: int, juror: Grader) -> T:
            name = f"juror {index + 1} ({juror.judge.name})"
            if self.timeout is not None:
                try:
                    return await asyncio.wait_for(caught(name, juror), self.timeout)
                except asyncio.TimeoutError:
                    _log.warning("%s took longer than %gs", name, self.timeout)
                    return failed(f"{name} took longer than {self.timeout:g}s")
            return await caught(name, juror)

        async def caught(name: str, juror: Grader) -> T:
            try:
                return await call(juror)
            except Exception as exc:
                if self.quorum is None or self.on_error == "raise":
                    raise
                _log.warning("%s raised %s: %s", name, type(exc).__name__, exc)
                return failed(f"{name} raised {type(exc).__name__}: {exc}")

        return list(await asyncio.gather(*(one(i, j) for i, j in enumerate(self.jurors))))

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        if requires.used(rubric):
            # the rule goes by the pooled verdicts, so the jury asks in layers itself
            return await self._grade_with_requires(rubric, response, query)

        def failed(error: str) -> GradeResult:
            results = [
                run_check(c, response)
                if c.check is not None
                else CriterionResult.failure(c, error, attempts=0)
                for c in rubric.criteria
            ]
            return assemble(results, sections=rubric.sections)

        if any(c.check is None for c in rubric.criteria):
            self._votes_on_criteria()
        # each juror fits the response to its own window
        graded = await self._each(lambda j: j.grade(rubric, response, query=query), failed)
        by_juror = [{r.id: r for r in g.criteria} for g in graded]
        results = []
        for criterion in rubric.criteria:
            votes = [found[criterion.id] for found in by_juror]
            # checks give the same answer for everyone
            results.append(votes[0] if criterion.check is not None else self.pool(criterion, votes))
        return assemble(
            results,
            on_error=self.on_error,
            truncated=any(g.truncated for g in graded),
            sections=rubric.sections,
        )

    async def _grade_judged(
        self, criteria: Sequence[Criterion], response: str, query: str | None
    ) -> tuple[list[CriterionResult], bool]:
        # each juror fits the response to its own window, as in grade
        self._votes_on_criteria()
        graded = await self._each(
            lambda j: j._grade_judged(criteria, response, query),
            lambda error: (
                [CriterionResult.failure(c, error, attempts=0) for c in criteria],
                False,
            ),
        )
        pooled = [self.pool(c, [found[i] for found, _ in graded]) for i, c in enumerate(criteria)]
        return pooled, any(cut for _, cut in graded)

    def _asks_in_layers(self, criteria: Sequence[Criterion]) -> bool:
        return any(j._asks_in_layers(criteria) for j in self.jurors)

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        self._votes_on_criteria()
        graded = await self._each(
            lambda j: j.judge_criteria(criteria, response, query=query),
            lambda error: [CriterionResult.failure(c, error, attempts=0) for c in criteria],
        )
        return [self.pool(c, [found[i] for found in graded]) for i, c in enumerate(criteria)]

    async def judge_one(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        votes = await self._each(
            lambda j: j.judge_one(criterion, response, query),
            lambda error: CriterionResult.failure(criterion, error, attempts=0),
        )
        return self.pool(criterion, votes)

    async def judge_scaled(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        votes = await self._each(
            lambda j: j.judge_scaled(criterion, response, query),
            lambda error: CriterionResult.failure(criterion, error, attempts=0),
        )
        return self.pool(criterion, votes)

    async def judge_messages(
        self, criterion: Criterion, messages: list[Message]
    ) -> CriterionResult:
        """Every juror answers and the votes are pooled with ``method``.

        With ``panels="legacy"`` the answer goes through :meth:`ask` instead, as in
        0.4, which drops the confidence and ignores ``method``.
        """
        if self.panels == "legacy":
            return await super().judge_messages(criterion, messages)
        votes = await self._each(
            lambda j: j.judge_messages(criterion, messages),
            lambda error: CriterionResult.failure(criterion, error, attempts=0),
        )
        return self.pool(criterion, votes)

    async def ask(
        self,
        messages: list[Message],
        parse: Callable[[str], T | None],
        repair: str,
        max_tokens: int | None = None,
        *,
        constraint: Constraint | None = None,
    ) -> tuple[T | None, Completion | None, int, str]:
        """Ask every juror the same prompt and return the winning answer.

        Verdicts go by weighted vote, scores by weighted median. Anything else, the
        step labels of a process grade say, comes from the first juror that answered.
        A pairwise pick goes by vote too, and ties are broken the same way whatever
        order the jurors are in. With ``panels="legacy"`` a pick comes from the first
        juror and a tie is broken by juror order, as in 0.4. A ``constraint`` goes to
        every juror.
        """
        shape: Shape = {} if constraint is None else {"constraint": constraint}
        answers = await self._each(
            lambda j: j.ask(messages, parse, repair, max_tokens, **shape),
            lambda error: (None, None, 0, error),
        )
        calls = sum(a[2] for a in answers)
        parsed = [
            (a[0], a[1], w) for a, w in zip(answers, self.weights, strict=True) if a[0] is not None
        ]
        if not parsed:
            return None, answers[-1][1], calls, answers[-1][3]
        if self.quorum is not None and len(parsed) < self.quorum:
            error = (
                f"only {len(parsed)} of {len(answers)} jurors answered, the quorum is {self.quorum}"
            )
            return None, parsed[-1][1], calls, error
        value, completion = _winner(parsed, full=self.panels == "full")
        return value, completion, calls, ""


# on a tie the first of these wins, so a split panel never passes a criterion
_TIE_ORDER = {"no": 0, "tie": 0, "na": 1}


def _winner(
    answers: list[tuple[Any, Completion | None, float]], *, full: bool = False
) -> tuple[Any, Completion | None]:
    labels = [a.label for a, _, _ in answers if isinstance(getattr(a, "label", None), str)]
    if len(labels) == len(answers):
        tally: dict[str, float] = {}
        for label, (_, _, weight) in zip(labels, answers, strict=True):
            tally[label] = tally.get(label, 0.0) + weight
        if full:
            best = min(tally, key=lambda k: (-tally[k], _TIE_ORDER.get(k, 2), k == "yes", k))
        else:
            # on a tie anything beats yes, a split jury should not pass a criterion
            best = max(tally, key=lambda k: (tally[k], k != "yes"))
        found = next(a for a in answers if a[0].label == best)
        return found[0], found[1]
    picks = [getattr(a, "winner", None) for a, _, _ in answers]
    if full and all(isinstance(w, str) for w in picks):
        winners = [str(w) for w in picks]
        votes: dict[str, float] = {}
        for winner, (_, _, weight) in zip(winners, answers, strict=True):
            votes[winner] = votes.get(winner, 0.0) + weight
        top = max(votes.values())
        leaders = sorted(k for k, v in votes.items() if v == top)
        if len(leaders) > 1 and dataclasses.is_dataclass(answers[0][0]):
            # a and b level is a tie, whoever said it first
            tied = next((a for a in answers if a[0].winner == "tie"), None)
            if tied is not None:
                return tied[0], tied[1]
            first: Any = answers[0][0]
            return dataclasses.replace(first, winner="tie", reason=""), None
        found = next(a for a in answers if a[0].winner == leaders[0])
        return found[0], found[1]
    scores = [getattr(a, "value", None) for a, _, _ in answers]
    if all(isinstance(s, (int, float)) for s in scores):
        middle = _median([(float(a.value), w) for a, _, w in answers])
        found = next(a for a in answers if float(a[0].value) == middle)
        return found[0], found[1]
    return answers[0][0], answers[0][1]
