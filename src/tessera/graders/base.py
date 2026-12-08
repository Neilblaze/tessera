"""Shared grader machinery."""

from __future__ import annotations

import dataclasses
import logging
import numbers
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, ClassVar, Literal, TypedDict, TypeVar

from tessera import constrain as constraining
from tessera import observe, prompts, requires
from tessera._sync import run_sync
from tessera.checks import BUILT_IN_CHECKS, FunctionCheck, Outcome
from tessera.constrain import Constrain, Constraint
from tessera.criterion import Criterion
from tessera.errors import ContextLengthError, ContextOverflowError, JudgeError
from tessera.fence import Fence, fence_mode
from tessera.judges import Completion, Judge, Message, resolve
from tessera.judges.base import judge_kind
from tessera.parsing import ParsedVerdict, parse_score, parse_verdict, split_reasoning
from tessera.profiles import for_judge
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import ErrorPolicy, sectioned_score, weighted_score
from tessera.tokens import Budget, estimate_messages, estimate_tokens, truncate_middle

FitPolicy = Literal["truncate", "error"]
T = TypeVar("T")


class Shape(TypedDict, total=False):
    """The keyword :meth:`Grader.ask` takes with ``constrain`` on, empty with it off."""

    constraint: Constraint


# maps the judge's probability that a criterion is met to a better one, a fitted
# PlattScaler say
Calibrator = Callable[[float], float]

# used when neither the grader nor the judge knows the context size
DEFAULT_CONTEXT_WINDOW = 8192

VERDICTS = {"yes": Verdict.MET, "no": Verdict.UNMET, "na": Verdict.NA}

_judge_log = observe.get_logger("judge")
_log = observe.get_logger("grader")

# servers that said a prompt was too long during a grade with refit on
_OVERFLOWS: ContextVar[list[ContextLengthError] | None] = ContextVar(
    "tessera_overflows", default=None
)


class Grader(ABC):
    """Base class. Subclasses decide how criteria are put in front of the judge.

    ``judge`` is a judge object or a spec string like ``"ollama:qwen3:4b"``.

    ``max_tokens`` and ``context_window`` default to what the model's profile
    suggests, when tessera knows the model. ``retries`` is how many times an
    unreadable reply gets a repair prompt.
    ``on_error`` decides what a criterion that still failed does to the score.
    ``refit=True`` keeps every call inside the context window. When the server says a
    prompt was too long, the inputs are cut to fit a smaller window and those criteria
    asked once more. A thinking model that ran out of tokens gets no more room on a
    retry than the window has left, and a repair turn leaves out the reasoning of the
    reply before when keeping it would overflow.
    ``fence="nonce"`` puts the response and the question between tags named after
    them and breaks up anything in them that looks like part of the prompt, see
    :mod:`tessera.fence`. ``TESSERA_FENCE=nonce`` does that for every grader.
    ``constrain="repair"`` sends a JSON schema for the answer with each repair prompt,
    never with the first ask, see :mod:`tessera.constrain`.
    """

    # decision models answer typed questions and write no text, only graders built
    # for them, or that hand the work to other graders, can take one
    takes_decision_models: ClassVar[bool] = False
    # false for graders that score the rubric as a whole and give no per criterion results
    per_criterion: ClassVar[bool] = True
    # false for graders that follow a model's own prompt format, which can't be fenced
    takes_fence: ClassVar[bool] = True
    # what __init__ sets, here for subclasses that never call it
    fence: Fence = "plain"
    constrain: Constrain | None = None

    def __init__(
        self,
        judge: Judge | str,
        *,
        concurrency: int = 4,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        context_window: int | None = None,
        fit: FitPolicy = "truncate",
        retries: int = 2,
        on_error: ErrorPolicy = "exclude",
        refit: bool = False,
        fence: Fence | None = None,
        constrain: Constrain | None = None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if retries < 0:
            raise ValueError("retries can't be negative")
        self.constrain = constraining.mode(constrain)
        self.judge = resolve(judge)
        if judge_kind(self.judge) == "decision" and not self.takes_decision_models:
            raise TypeError(
                f"{self.judge.name} is a decision model and writes no text, grade with "
                f"Decision instead of {type(self).__name__}"
            )
        self.profile = for_judge(self.judge)
        self.concurrency = concurrency
        self.temperature = temperature
        self.max_tokens = max_tokens or (self.profile.max_tokens if self.profile else 200)
        self.fit = fit
        self.retries = retries
        self.on_error = on_error
        self.refit = refit
        self.context_window = (
            context_window
            or getattr(self.judge, "context_window", None)
            or (self.profile.grading_context if self.profile else DEFAULT_CONTEXT_WINDOW)
        )
        self.fence = choose_fence(self, fence)

    def budget(self, max_tokens: int | None = None) -> Budget:
        return Budget(self.context_window, reserve_output=max_tokens or self.max_tokens)

    def prompt_for_overhead(self, criteria: Sequence[Criterion]) -> list[Message]:
        """The emptiest prompt this grader would send, used to size the response."""
        longest = max(criteria, key=lambda c: len(c.requirement))
        return prompts.binary(longest, "", query=None, fence=self.fence)

    def fit_inputs(
        self, criteria: Sequence[Criterion], response: str, query: str | None
    ) -> tuple[str, str | None, bool]:
        """Shrink ``response`` and ``query`` until the prompt fits the context window."""
        overhead = estimate_messages(self.prompt_for_overhead(criteria))
        return self._cut_inputs(response, query, self.budget().prompt_tokens - overhead, overhead)

    def _cut_inputs(
        self, response: str, query: str | None, available: int, overhead: int
    ) -> tuple[str, str | None, bool]:
        """Cut ``response`` and ``query`` down to ``available`` tokens between them."""
        need = estimate_tokens(response) + estimate_tokens(query or "")
        if need <= available:
            return response, query, False
        if self.fit == "error" or available < 64:
            raise ContextOverflowError(
                f"prompt needs about {need + overhead} tokens but the judge has "
                f"{self.context_window}, raise context_window or use fit='truncate'"
            )
        if query and estimate_tokens(query) > available // 3:
            query, _ = truncate_middle(query, available // 3)
        response, _ = truncate_middle(response, available - estimate_tokens(query or ""))
        return response, query, True

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        if requires.used(rubric):
            return await self._grade_with_requires(rubric, response, query)
        # checks see the full response, only the judge gets the truncated one
        checked = {c.id: run_check(c, response) for c in rubric.criteria if c.check is not None}
        judged = [c for c in rubric.criteria if c.check is None]
        truncated = False
        found: list[CriterionResult] = []
        if judged:
            found, truncated = await self._fit_and_judge(judged, response, query)
        by_id = {**checked, **{r.id: r for r in found}}
        results = [by_id[c.id] for c in rubric.criteria]
        return assemble(
            results, on_error=self.on_error, truncated=truncated, sections=rubric.sections
        )

    async def _grade_with_requires(
        self, rubric: Rubric, response: str, query: str | None
    ) -> GradeResult:
        """:meth:`grade` for a rubric whose criteria require others, see
        :mod:`tessera.requires`. The criteria are asked in layers when that saves calls,
        and all at once with the rule applied after when it doesn't."""
        checked = {c.id: run_check(c, response) for c in rubric.criteria if c.check is not None}
        judged = [c for c in rubric.criteria if c.check is None]
        truncated = False

        async def ask(criteria: list[Criterion]) -> list[CriterionResult]:
            nonlocal truncated
            found, cut = await self._grade_judged(criteria, response, query)
            truncated = truncated or cut
            return found

        if judged and not self._asks_in_layers(judged):
            by_id = {**checked, **{r.id: r for r in await ask(judged)}}
            results = requires.apply(rubric, [by_id[c.id] for c in rubric.criteria])
        else:
            results = await requires.in_layers(rubric, checked, ask)
        return assemble(
            results, on_error=self.on_error, truncated=truncated, sections=rubric.sections
        )

    async def _grade_judged(
        self, criteria: Sequence[Criterion], response: str, query: str | None
    ) -> tuple[list[CriterionResult], bool]:
        """What :meth:`grade` does with the criteria the judge reads, for some of them.
        Returns the results and whether the response or query was cut."""
        return await self._fit_and_judge(criteria, response, query)

    def _asks_in_layers(self, criteria: Sequence[Criterion]) -> bool:
        """Whether asking about ``criteria`` a layer at a time saves judge calls."""
        return True

    async def _fit_and_judge(
        self, criteria: Sequence[Criterion], response: str, query: str | None = None
    ) -> tuple[list[CriterionResult], bool]:
        """Cut the inputs to the window and judge ``criteria``, with ``refit`` asking
        once more when the server says the prompt was too long. Returns the results
        and whether the response or query was cut."""
        fitted, fitted_query, truncated = self.fit_inputs(criteria, response, query)
        overflows: list[ContextLengthError] = []
        token = _OVERFLOWS.set(overflows) if self.refit else None
        try:
            found = await self.judge_criteria(criteria, fitted, query=fitted_query)
        finally:
            if token is not None:
                _OVERFLOWS.reset(token)
        if truncated:
            found = [r.model_copy(update={"truncated": True}) for r in found]
        if overflows and self.fit == "truncate":
            sent = estimate_tokens(fitted) + estimate_tokens(fitted_query or "")
            found, cut = await self._refit(criteria, found, overflows, response, query, sent)
            truncated = truncated or cut
        return found, truncated

    async def _refit(
        self,
        criteria: Sequence[Criterion],
        found: list[CriterionResult],
        overflows: Sequence[ContextLengthError],
        response: str,
        query: str | None,
        sent: int,
    ) -> tuple[list[CriterionResult], bool]:
        """Ask again about the criteria the server said were too long, with the inputs
        cut to fit. ``sent`` is the estimate for the response and query that went out.
        Returns the results and whether anything was cut."""
        said = {str(e) for e in overflows}
        failed = {
            r.id
            for r in found
            if r.verdict is Verdict.ERROR and r.error and any(s in r.error for s in said)
        }
        again = [c for c in criteria if c.id in failed]
        if not again:
            return found, False
        overhead = estimate_messages(self.prompt_for_overhead(again))
        window = min([self.context_window, *(e.limit for e in overflows if e.limit)])
        budget = dataclasses.replace(self.budget(), context_window=window)
        counted = [e.prompt_tokens for e in overflows if e.prompt_tokens]
        if counted:
            # the server said how long the prompt was, so scale the estimate to match
            ratio = max(1.0, max(counted) / (sent + overhead))
            available = int(budget.prompt_tokens / ratio) - overhead
        else:
            # no telling how far off the estimate was, halve what went out
            available = min(budget.prompt_tokens - overhead, sent // 2)
        try:
            fitted, fitted_query, cut = self._cut_inputs(response, query, available, overhead)
        except ContextOverflowError:
            return found, False
        if not cut:
            # the same prompt would go out again
            return found, False
        _log.warning(
            "%s said the prompt was too long, asking about %d criteria again with the "
            "response cut to about %d tokens, a lower context_window saves the extra calls",
            self.judge.name,
            len(again),
            available,
        )
        before = {r.id: r for r in found}
        redone = await self.judge_criteria(again, fitted, query=fitted_query)
        by_id = {
            r.id: r.model_copy(
                update={"truncated": True, "attempts": r.attempts + before[r.id].attempts}
            )
            for r in redone
        }
        return [by_id.get(r.id, r) for r in found], True

    def grade_sync(self, rubric: Rubric, response: str, *, query: str | None = None) -> GradeResult:
        """Blocking version of :meth:`grade`."""
        return run_sync(self.grade(rubric, response, query=query))

    @abstractmethod
    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]: ...

    async def judge_one(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        """Ask the judge about a single criterion, repairing bad replies."""
        if criterion.scale is not None:
            return await self.judge_scaled(criterion, response, query)
        messages = prompts.binary(criterion, response, query=query, fence=self.fence)
        repair = prompts.render(prompts.REPAIR_BINARY, choices=prompts.choices(criterion))

        def parse(text: str) -> ParsedVerdict | None:
            parsed = parse_verdict(text)
            # an NA the rubric did not allow is no answer, ask again
            if parsed is None or (parsed.label == "na" and not criterion.allow_na):
                return None
            return parsed

        shape = self._shape(lambda: constraining.verdict(criterion))
        parsed, completion, attempts, error = await self.ask(messages, parse, repair, **shape)
        if parsed is None:
            return CriterionResult.failure(
                criterion, error, raw=completion.text if completion else None, attempts=attempts
            )
        result = CriterionResult.from_verdict(criterion, VERDICTS[parsed.label], parsed.reason)
        return result.model_copy(update={"attempts": attempts})

    def _shape(self, make: Callable[[], Constraint]) -> Shape:
        """``{"constraint": make()}`` with ``constrain`` on, to pass to :meth:`ask`, and
        nothing with it off, so a subclass's own ``ask`` is called as before."""
        return {"constraint": make()} if self.constrain == "repair" else {}

    async def judge_scaled(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        scale = criterion.scale
        assert scale is not None
        messages = prompts.scaled(criterion, response, query=query, fence=self.fence)
        repair = prompts.render(prompts.REPAIR_SCALED, low=str(scale.low), high=str(scale.high))
        shape = self._shape(lambda: constraining.score(scale.low, scale.high))
        parsed, completion, attempts, error = await self.ask(
            messages, lambda text: parse_score(text, scale.low, scale.high), repair, **shape
        )
        if parsed is None:
            return CriterionResult.failure(
                criterion, error, raw=completion.text if completion else None, attempts=attempts
            )
        result = CriterionResult.from_level(criterion, parsed.value, parsed.reason)
        return result.model_copy(update={"attempts": attempts})

    async def judge_messages(
        self, criterion: Criterion, messages: list[Message]
    ) -> CriterionResult:
        """Ask about ``criterion`` with prompts made elsewhere, a window of an agent run say.

        The reply is read as a verdict, or as a level for a scaled criterion. Panels
        answer as a whole panel, unless built with ``panels="legacy"``.
        """
        scale = criterion.scale
        if scale is not None:
            repair = prompts.render(prompts.REPAIR_SCALED, low=str(scale.low), high=str(scale.high))
            shape = self._shape(lambda: constraining.score(scale.low, scale.high))
            score, completion, attempts, error = await self.ask(
                messages, lambda text: parse_score(text, scale.low, scale.high), repair, **shape
            )
            if score is None:
                raw = completion.text if completion else None
                return CriterionResult.failure(criterion, error, raw=raw, attempts=attempts)
            rated = CriterionResult.from_level(criterion, score.value, score.reason)
            return rated.model_copy(update={"attempts": attempts})

        def parse(text: str) -> ParsedVerdict | None:
            parsed = parse_verdict(text)
            # an NA the rubric did not allow is no answer, ask again
            if parsed is None or (parsed.label == "na" and not criterion.allow_na):
                return None
            return parsed

        repair = prompts.render(prompts.REPAIR_BINARY, choices=prompts.choices(criterion))
        shape = self._shape(lambda: constraining.verdict(criterion))
        verdict, completion, attempts, error = await self.ask(messages, parse, repair, **shape)
        if verdict is None:
            raw = completion.text if completion else None
            return CriterionResult.failure(criterion, error, raw=raw, attempts=attempts)
        result = CriterionResult.from_verdict(criterion, VERDICTS[verdict.label], verdict.reason)
        return result.model_copy(update={"attempts": attempts})

    async def ask(
        self,
        messages: list[Message],
        parse: Callable[[str], T | None],
        repair: str,
        max_tokens: int | None = None,
        *,
        constraint: Constraint | None = None,
    ) -> tuple[T | None, Completion | None, int, str]:
        """Call the judge and parse, re asking up to ``retries`` times.

        Returns the parsed value or None, the last completion, the number of calls
        made and the last error message.

        With ``constraint``, each repair asks for JSON with the constraint's prompt and
        sends its schema, see :mod:`tessera.constrain`. The first call never does. A
        judge that refuses the schema gets the plain repair at once, and no schema
        after that, so the call it refused is the only one added.
        """
        tokens = max_tokens or self.max_tokens
        completion: Completion | None = None
        error = ""
        # the repair turns asking for json, while messages keeps the plain ones
        shaped: list[Message] | None = None
        refused = 0
        for attempt in range(1, self.retries + 2):
            if attempt > 1:
                observe.note_repair()
                _log.info("%s, asking %s again (call %d)", error, self.judge.name, attempt)
            try:
                if shaped is not None and not constraining.refused(self.judge):
                    assert constraint is not None
                    try:
                        completion = await self.call_judge(
                            shaped,
                            temperature=self.temperature,
                            max_tokens=tokens,
                            schema=constraint.schema,
                        )
                    except JudgeError as exc:
                        if not constraining.refusal(exc):
                            raise
                        constraining.note_refusal(self.judge, exc)
                        refused += 1
                        completion = await self.call_judge(
                            messages, temperature=self.temperature, max_tokens=tokens
                        )
                else:
                    completion = await self.call_judge(
                        messages, temperature=self.temperature, max_tokens=tokens
                    )
            except JudgeError as exc:
                if self.on_error == "raise":
                    raise
                _log.warning("judge %s failed, %s", self.judge.name, exc)
                return None, completion, attempt + refused, f"judge failed, {exc}"
            answer, _ = split_reasoning(completion.text)
            parsed = parse(answer)
            if parsed is not None:
                return parsed, completion, attempt + refused, ""
            if not answer and completion.finish_reason == "length":
                # spent the whole budget thinking, give it more room next time
                error = "ran out of tokens before answering"
                grown = min(tokens * 2, 4 * (max_tokens or self.max_tokens) + 2048)
                if self.refit:
                    grown = max(tokens, min(grown, self._room(messages)))
                    if grown == tokens:
                        error += ", and the context window has no room for a longer reply"
                        break
                tokens = grown
                continue
            error = "could not read an answer from the reply"
            reply = completion.text
            if self.refit and reply != answer:
                turn: list[Message] = [
                    *messages,
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": repair},
                ]
                if self._room(turn) < tokens:
                    # the reasoning would push the repair turn past the window
                    reply = answer
                elif constraint is not None:
                    shown: list[Message] = [
                        *(shaped or messages),
                        {"role": "assistant", "content": reply},
                        {"role": "user", "content": constraint.repair},
                    ]
                    if self._room(shown) < tokens:
                        reply = answer
            if constraint is not None:
                shaped = [
                    *(messages if shaped is None else shaped),
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": constraint.repair},
                ]
            messages = [
                *messages,
                {"role": "assistant", "content": reply},
                {"role": "user", "content": repair},
            ]
        calls = attempt + refused
        _log.warning("no answer from %s in %d calls, %s", self.judge.name, calls, error)
        return None, completion, calls, error

    def _room(self, messages: Sequence[Message]) -> int:
        """Tokens the window has left for a reply to ``messages``, by the estimate."""
        return Budget(self.context_window, reserve_output=0).prompt_tokens - estimate_messages(
            messages
        )

    async def call_judge(self, messages: Sequence[Message], **options: Any) -> Completion:
        """``self.judge.complete``, with the call logged and counted in the usage."""
        name = self.judge.name
        observe.start_call()
        started = time.perf_counter()
        try:
            completion = await self.judge.complete(messages, **options)
        except Exception as exc:
            observe.note_error()
            overflows = _OVERFLOWS.get()
            if overflows is not None and isinstance(exc, ContextLengthError):
                overflows.append(exc)
            _judge_log.debug("%s failed after %.2fs, %s", name, time.perf_counter() - started, exc)
            raise
        elapsed = time.perf_counter() - started
        cached = observe.was_cached()
        observe.note_call(
            name, elapsed, completion.prompt_tokens, completion.completion_tokens, cached=cached
        )
        if _judge_log.isEnabledFor(logging.DEBUG):
            where = "from the cache" if cached else f"in {elapsed:.2f}s"
            tokens = ""
            if completion.prompt_tokens is not None or completion.completion_tokens is not None:
                tokens = (
                    f", {completion.prompt_tokens or 0} prompt and "
                    f"{completion.completion_tokens or 0} reply tokens"
                )
            finish = f", finished on {completion.finish_reason}" if completion.finish_reason else ""
            _judge_log.debug("%s answered %s%s%s", name, where, tokens, finish)
        return completion


def members(grader: Grader) -> list[Grader] | None:
    """The graders a panel hands its work to, None for a grader that isn't a panel."""
    for name in ("jurors", "stages", "debaters"):
        found = getattr(grader, name, None)
        if found is not None:
            return list(found)
    return None


def writes_prompts(grader: Grader) -> bool:
    """Whether ``grader`` sends tessera's prompts, and so has a fence to choose."""
    if not grader.takes_fence:
        return False
    # a grader built for decision models sends typed questions, a panel what its
    # members send
    return members(grader) is not None or not grader.takes_decision_models


def choose_fence(grader: Grader, given: Fence | None) -> Fence:
    """The fence for ``grader``, from ``given``, ``TESSERA_FENCE`` or its members.

    A panel and the members that send prompts always use the same fence. When none
    is given, the panel takes theirs.
    """
    kind = type(grader).__name__
    team = members(grader)
    if team is None:
        if writes_prompts(grader):
            return fence_mode(given)
        if given is not None and given != "plain":
            raise ValueError(
                f"{kind} follows the model's own prompt format, so it takes no fence={given!r}"
            )
        return "plain"
    found = {m.fence for m in team if writes_prompts(m)}
    if given is not None:
        wanted = fence_mode(given)
        other = sorted(found - {wanted})
        if other:
            raise ValueError(
                f"{kind} has fence={wanted!r} but a member has {other[0]!r}, give the panel "
                "and its members the same fence"
            )
        return wanted
    if len(found) > 1:
        raise ValueError(
            f"the members of this {kind} use different fences, {sorted(found)}, give them "
            "all the same one"
        )
    return found.pop() if found else "plain"


def shared_constrain(team: Sequence[Grader], given: Constrain | None) -> Constrain | None:
    """A panel's ``constrain``, ``given`` or else the one its members that send prompts
    all have. The panel's own only matters for prompts it asks its members itself."""
    if given is not None:
        return constraining.mode(given)
    found = {m.constrain for m in team if writes_prompts(m)}
    return found.pop() if len(found) == 1 else None


def run_check(criterion: Criterion, response: str) -> CriterionResult:
    assert criterion.check is not None
    try:
        outcome = criterion.check.run(response)
    except Exception as exc:
        check = criterion.check
        if isinstance(check, FunctionCheck) or not isinstance(check, BUILT_IN_CHECKS):
            # your own function or a plugin's check, a bug there leaves the criterion ungraded
            return CriterionResult.failure(criterion, f"check raised {exc!r}", attempts=0)
        # the built in checks only raise on something in the response, so a response
        # that breaks one gets the worst outcome rather than dropping out of the score
        worst = 1.0 if criterion.weight < 0 else 0.0
        outcome = Outcome(worst, f"check raised {exc!r}, counted as failed")
    return CriterionResult.from_check(criterion, outcome)


def calibrated(result: CriterionResult, calibrator: Calibrator | None) -> CriterionResult:
    """``result`` with its probability of being met mapped through ``calibrator``.

    Only a met or unmet answer that carries a probability is mapped, one with a value
    and no level. The verdict, value and confidence then follow from the mapped
    probability $q$, met when $q \\ge 0.5$ and with confidence $\\max(q, 1 - q)$. N/A,
    failed and scaled answers come back as they are. The calibrator can give any real
    number from 0 to 1, a numpy float32 or a ``Fraction`` say, and it is kept as a
    float. Anything else, a bool, NaN or a ``Decimal`` among them, raises ValueError.
    """
    if calibrator is None or result.verdict not in (Verdict.MET, Verdict.UNMET):
        return result
    if result.value is None or result.level is not None:
        return result
    found = calibrator(result.value)
    q: float | None = None
    if isinstance(found, numbers.Real) and not isinstance(found, bool):
        try:
            q = float(found)
        except (OverflowError, TypeError, ValueError):
            q = None
    # model_copy skips validation, so check by hand, and nan fails this too
    if q is None or not 0.0 <= q <= 1.0:
        raise ValueError(
            f"the calibrator turned {result.value!r} into {found!r}, which is not a probability"
        )
    verdict = Verdict.MET if q >= 0.5 else Verdict.UNMET
    return result.model_copy(update={"value": q, "verdict": verdict, "confidence": max(q, 1 - q)})


def assemble(
    results: list[CriterionResult],
    *,
    on_error: ErrorPolicy = "exclude",
    truncated: bool = False,
    sections: Mapping[str, float] | None = None,
) -> GradeResult:
    """Score a full set of results, by section when ``sections`` gives their weights."""
    by_section: dict[str, float] | None = None
    if sections:
        score, by_section = sectioned_score(results, sections, on_error=on_error)
    else:
        score = weighted_score(results, on_error=on_error)
    return GradeResult(
        score=score.score,
        raw_score=score.raw,
        max_score=score.max,
        coverage=score.coverage,
        gated=score.gated,
        criteria=results,
        truncated=truncated,
        sections=by_section,
    )


def grade_checks(rubric: Rubric, response: str) -> GradeResult:
    """Score a rubric made only of checks, no judge needed."""
    missing = [c.id for c in rubric.criteria if c.check is None]
    if missing:
        raise ValueError(f"criteria {missing} need a judge, pass judge= or grader=")
    results = [run_check(c, response) for c in rubric.criteria]
    if requires.used(rubric):
        results = requires.apply(rubric, results)
    return assemble(results, sections=rubric.sections)
