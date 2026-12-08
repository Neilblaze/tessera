"""Judges that read each other's reasons before the final vote.

Every debater grades the criterion alone first. In each later round they see what
the others answered, with reasons, and may change their mind. The last round is
pooled like a jury. After ChatEval (Chan et al. 2023) and Du et al. 2023.

Debate costs ``rounds`` times a jury, so it pays off on the criteria where judges
split for a reason one of them can spell out, like a missed detail in a long answer.
The others' reasons are cut short so the prompt stays small enough for a 4b model.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import TypeVar

from tessera import constrain as constraining
from tessera import prompts
from tessera.constrain import Constrain, Constraint
from tessera.criterion import Criterion
from tessera.fence import Fence
from tessera.graders.base import VERDICTS, Grader, Shape, shared_constrain
from tessera.graders.jury import Method, _winner, pool
from tessera.graders.panels import PanelMode, panel_mode
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Completion, Judge, Message
from tessera.parsing import ParsedScore, ParsedVerdict, parse_score, parse_verdict
from tessera.results import CriterionResult, Verdict
from tessera.scoring import ErrorPolicy
from tessera.tokens import truncate_middle

_SAID = {Verdict.MET: "YES", Verdict.UNMET: "NO", Verdict.NA: "NA"}
T = TypeVar("T")


def views(votes: Sequence[CriterionResult], own: int, *, reason_tokens: int = 60) -> str:
    """What everyone but ``own`` said, one line each, with names that don't give away a model."""
    lines = []
    for index, vote in enumerate(votes):
        if index == own or vote.verdict is Verdict.ERROR:
            continue
        said = f"{vote.level:g}" if vote.level is not None else _SAID[vote.verdict]
        reason, _ = truncate_middle(vote.reason.strip(), reason_tokens)
        name = f"grader {chr(ord('A') + index)}"
        lines.append(f"- {name} said {said}" + (f", because {reason}" if reason else ""))
    return "\n".join(lines)


def settled(votes: Sequence[CriterionResult]) -> bool:
    """True when every debater that answered gave the same verdict, or the same level.

    A debater that failed doesn't hold the others back, but at least two answers
    are needed to call it agreement.
    """
    answered = [v for v in votes if v.verdict is not Verdict.ERROR]
    if len(answered) < 2:
        return False
    if all(v.level is not None for v in answered):
        return len({v.level for v in answered}) == 1
    return len({v.verdict for v in answered}) == 1


class Debate(Grader):
    """A few judges argue each criterion for ``rounds`` rounds, then vote.

    Debaters are graders, or judges and spec strings that get a per criterion grader.
    ``method`` is how the last round is pooled, as for a jury. With ``stop_early``
    there is no next round once everyone gives the same answer, which on most rubrics
    is most criteria.

    ``panels`` decides how the debate answers prompts made elsewhere. By default,
    ``"full"``, the windows of an agent run are debated like any criterion, and other
    prompts, pairwise picks or blame say, go to every debater and the answers are put
    to a vote. With ``"legacy"`` only the first debater answers those, as in 0.4, see
    :mod:`tessera.graders.panels`.

    ``fence`` goes on the debaters built here from judges and specs, and debaters
    passed in as graders have to use the same one. ``constrain`` goes on the debaters
    built here, and each debater's repairs follow its own, see :mod:`tessera.constrain`.
    """

    def __init__(
        self,
        debaters: Sequence[Grader | Judge | str],
        *,
        rounds: int = 2,
        method: Method = "majority",
        stop_early: bool = True,
        concurrency: int = 4,
        on_error: ErrorPolicy = "exclude",
        panels: PanelMode | None = None,
        refit: bool = False,
        fence: Fence | None = None,
        constrain: Constrain | None = None,
    ) -> None:
        if isinstance(debaters, str) or len(debaters) < 2:
            raise ValueError("a debate needs at least two debaters")
        if rounds < 1:
            raise ValueError("rounds must be at least 1")
        self.debaters = [
            d
            if isinstance(d, Grader)
            else PerCriterion(d, concurrency=concurrency, fence=fence, constrain=constrain)
            for d in debaters
        ]
        self.panels: PanelMode = panel_mode(panels)
        self.rounds = rounds
        self.stop_early = stop_early
        self.method: Method = method
        first = self.debaters[0]
        super().__init__(
            first.judge,
            concurrency=concurrency,
            max_tokens=max(d.max_tokens for d in self.debaters),
            context_window=min(d.context_window for d in self.debaters),
            retries=first.retries,
            on_error=on_error,
            refit=refit,
            fence=fence,
            constrain=shared_constrain(self.debaters, constrain),
        )

    def prompt_for_overhead(self, criteria: Sequence[Criterion]) -> list[Message]:
        # leave room for the other debaters' lines in the later rounds
        longest = max(criteria, key=lambda c: len(c.requirement))
        others = range(len(self.debaters) - 1)
        filler = "\n".join(f"- grader {i} said NO, because " + "x " * 60 for i in others)
        empty = prompts.binary(longest, "", query=None, fence=self.fence)
        return prompts.with_views(empty, filler, fence=self.fence)

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        gate = asyncio.Semaphore(self.concurrency)

        async def one(criterion: Criterion) -> CriterionResult:
            async with gate:
                return await self.debate(criterion, response, query)

        return list(await asyncio.gather(*(one(c) for c in criteria)))

    async def judge_one(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        return await self.debate(criterion, response, query)

    async def judge_scaled(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        return await self.debate(criterion, response, query)

    async def debate(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        votes = list(
            await asyncio.gather(*(d.judge_one(criterion, response, query) for d in self.debaters))
        )
        attempts = sum(v.attempts for v in votes)
        for _ in range(1, self.rounds):
            if self.stop_early and settled(votes):
                break
            revised = await asyncio.gather(
                *(
                    self.reconsider(
                        debater, criterion, response, query, views(votes, index), votes[index]
                    )
                    for index, debater in enumerate(self.debaters)
                )
            )
            attempts += sum(v.attempts for v in revised)
            votes = list(revised)
        final = pool(criterion, votes, method=self.method, note_failed=self.panels == "full")
        return final.model_copy(update={"attempts": attempts})

    async def reconsider(
        self,
        debater: Grader,
        criterion: Criterion,
        response: str,
        query: str | None,
        others: str,
        previous: CriterionResult,
    ) -> CriterionResult:
        """One later round for one debater. A failed answer keeps the previous one."""
        if not others:
            return previous.model_copy(update={"attempts": 0})
        if criterion.scale is not None:
            scale = criterion.scale
            asked = prompts.scaled(criterion, response, query=query, fence=self.fence)
            messages = prompts.with_views(asked, others, fence=self.fence)
            repair = prompts.render(prompts.REPAIR_SCALED, low=str(scale.low), high=str(scale.high))
            shape = debater._shape(lambda: constraining.score(scale.low, scale.high))
            score, _, used, _ = await debater.ask(
                messages, lambda text: parse_score(text, scale.low, scale.high), repair, **shape
            )
            if isinstance(score, ParsedScore):
                found = CriterionResult.from_level(criterion, score.value, score.reason)
                return found.model_copy(update={"attempts": used})
            return previous.model_copy(update={"attempts": used})

        def parse(text: str) -> ParsedVerdict | None:
            parsed = parse_verdict(text)
            if parsed is None or (parsed.label == "na" and not criterion.allow_na):
                return None
            return parsed

        asked = prompts.binary(criterion, response, query=query, fence=self.fence)
        messages = prompts.with_views(asked, others, fence=self.fence)
        repair = prompts.render(prompts.REPAIR_BINARY, choices=prompts.choices(criterion))
        shape = debater._shape(lambda: constraining.verdict(criterion))
        verdict, _, used, _ = await debater.ask(messages, parse, repair, **shape)
        if verdict is None:
            return previous.model_copy(update={"attempts": used})
        found = CriterionResult.from_verdict(criterion, VERDICTS[verdict.label], verdict.reason)
        return found.model_copy(update={"attempts": used})

    async def judge_messages(
        self, criterion: Criterion, messages: list[Message]
    ) -> CriterionResult:
        """The criterion is debated over ``messages``.

        With ``panels="legacy"`` only the first debater answers, as in 0.4.
        """
        if self.panels == "legacy":
            return await super().judge_messages(criterion, messages)
        votes = list(
            await asyncio.gather(*(d.judge_messages(criterion, messages) for d in self.debaters))
        )
        attempts = sum(v.attempts for v in votes)
        for _ in range(1, self.rounds):
            if self.stop_early and settled(votes):
                break
            revised = await asyncio.gather(
                *(
                    self._revise(debater, criterion, messages, views(votes, index), votes[index])
                    for index, debater in enumerate(self.debaters)
                )
            )
            attempts += sum(v.attempts for v in revised)
            votes = list(revised)
        final = pool(criterion, votes, method=self.method, note_failed=self.panels == "full")
        return final.model_copy(update={"attempts": attempts})

    async def _revise(
        self,
        debater: Grader,
        criterion: Criterion,
        messages: list[Message],
        others: str,
        previous: CriterionResult,
    ) -> CriterionResult:
        if not others:
            return previous.model_copy(update={"attempts": 0})
        shown = prompts.with_views(messages, others, fence=self.fence)
        found = await debater.judge_messages(criterion, shown)
        if found.verdict is Verdict.ERROR:
            return previous.model_copy(update={"attempts": found.attempts})
        return found

    async def ask(
        self,
        messages: list[Message],
        parse: Callable[[str], T | None],
        repair: str,
        max_tokens: int | None = None,
        *,
        constraint: Constraint | None = None,
    ) -> tuple[T | None, Completion | None, int, str]:
        """Every debater answers and the answers go to a vote.

        With ``panels="legacy"`` only the first debater answers, as in 0.4. A
        ``constraint`` goes to every debater that answers.
        """
        shape: Shape = {} if constraint is None else {"constraint": constraint}
        if self.panels == "legacy":
            return await super().ask(messages, parse, repair, max_tokens, **shape)
        answers = await asyncio.gather(
            *(d.ask(messages, parse, repair, max_tokens, **shape) for d in self.debaters)
        )
        calls = sum(a[2] for a in answers)
        parsed = [(a[0], a[1], 1.0) for a in answers if a[0] is not None]
        if not parsed:
            return None, answers[-1][1], calls, answers[-1][3]
        value, completion = _winner(parsed, full=True)
        return value, completion, calls, ""
