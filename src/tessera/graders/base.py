"""Shared grader machinery."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Literal, TypeVar

from tessera import observe, prompts
from tessera._sync import run_sync
from tessera.checks import FunctionCheck, Outcome
from tessera.criterion import Criterion
from tessera.errors import ContextOverflowError, JudgeError
from tessera.judges import Completion, Judge, Message, resolve
from tessera.judges.systemone import SystemOne
from tessera.parsing import ParsedVerdict, parse_score, parse_verdict, split_reasoning
from tessera.profiles import for_judge
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import ErrorPolicy, sectioned_score, weighted_score
from tessera.tokens import Budget, estimate_messages, estimate_tokens, truncate_middle

FitPolicy = Literal["truncate", "error"]
T = TypeVar("T")

# used when neither the grader nor the judge knows the context size
DEFAULT_CONTEXT_WINDOW = 8192

VERDICTS = {"yes": Verdict.MET, "no": Verdict.UNMET, "na": Verdict.NA}

_judge_log = observe.get_logger("judge")
_log = observe.get_logger("grader")


class Grader(ABC):
    """Base class. Subclasses decide how criteria are put in front of the judge.

    ``judge`` is a judge object or a spec string like ``"ollama:qwen3:4b"``.

    ``max_tokens`` and ``context_window`` default to what the model's profile
    suggests, when tessera knows the model. ``retries`` is how many times an
    unreadable reply gets a repair prompt.
    ``on_error`` decides what a criterion that still failed does to the score.
    """

    # decision models answer typed questions and write no text, only graders built
    # for them, or that hand the work to other graders, can take one
    takes_decision_models: ClassVar[bool] = False
    # false for graders that score the rubric as a whole and give no per criterion results
    per_criterion: ClassVar[bool] = True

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
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if retries < 0:
            raise ValueError("retries can't be negative")
        self.judge = resolve(judge)
        if isinstance(self.judge, SystemOne) and not self.takes_decision_models:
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
        self.context_window = (
            context_window
            or getattr(self.judge, "context_window", None)
            or (self.profile.grading_context if self.profile else DEFAULT_CONTEXT_WINDOW)
        )

    def budget(self, max_tokens: int | None = None) -> Budget:
        return Budget(self.context_window, reserve_output=max_tokens or self.max_tokens)

    def prompt_for_overhead(self, criteria: Sequence[Criterion]) -> list[Message]:
        """The emptiest prompt this grader would send, used to size the response."""
        longest = max(criteria, key=lambda c: len(c.requirement))
        return prompts.binary(longest, "", query=None)

    def fit_inputs(
        self, criteria: Sequence[Criterion], response: str, query: str | None
    ) -> tuple[str, str | None, bool]:
        """Shrink ``response`` and ``query`` until the prompt fits the context window."""
        overhead = estimate_messages(self.prompt_for_overhead(criteria))
        available = self.budget().prompt_tokens - overhead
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
        # checks see the full response, only the judge gets the truncated one
        checked = {c.id: run_check(c, response) for c in rubric.criteria if c.check is not None}
        judged = [c for c in rubric.criteria if c.check is None]
        truncated = False
        found: list[CriterionResult] = []
        if judged:
            response, query, truncated = self.fit_inputs(judged, response, query)
            found = await self.judge_criteria(judged, response, query=query)
            if truncated:
                found = [r.model_copy(update={"truncated": True}) for r in found]
        by_id = {**checked, **{r.id: r for r in found}}
        results = [by_id[c.id] for c in rubric.criteria]
        return assemble(
            results, on_error=self.on_error, truncated=truncated, sections=rubric.sections
        )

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
        messages = prompts.binary(criterion, response, query=query)
        repair = prompts.render(prompts.REPAIR_BINARY, choices=prompts.choices(criterion))

        def parse(text: str) -> ParsedVerdict | None:
            parsed = parse_verdict(text)
            # an NA the rubric did not allow is no answer, ask again
            if parsed is None or (parsed.label == "na" and not criterion.allow_na):
                return None
            return parsed

        parsed, completion, attempts, error = await self.ask(messages, parse, repair)
        if parsed is None:
            return CriterionResult.failure(
                criterion, error, raw=completion.text if completion else None, attempts=attempts
            )
        result = CriterionResult.from_verdict(criterion, VERDICTS[parsed.label], parsed.reason)
        return result.model_copy(update={"attempts": attempts})

    async def judge_scaled(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        scale = criterion.scale
        assert scale is not None
        messages = prompts.scaled(criterion, response, query=query)
        repair = prompts.render(prompts.REPAIR_SCALED, low=str(scale.low), high=str(scale.high))
        parsed, completion, attempts, error = await self.ask(
            messages, lambda text: parse_score(text, scale.low, scale.high), repair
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
        built with ``panels="full"`` answer as a whole panel.
        """
        scale = criterion.scale
        if scale is not None:
            repair = prompts.render(prompts.REPAIR_SCALED, low=str(scale.low), high=str(scale.high))
            score, completion, attempts, error = await self.ask(
                messages, lambda text: parse_score(text, scale.low, scale.high), repair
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
        verdict, completion, attempts, error = await self.ask(messages, parse, repair)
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
    ) -> tuple[T | None, Completion | None, int, str]:
        """Call the judge and parse, re asking up to ``retries`` times.

        Returns the parsed value or None, the last completion, the number of calls
        made and the last error message.
        """
        tokens = max_tokens or self.max_tokens
        completion: Completion | None = None
        error = ""
        for attempt in range(1, self.retries + 2):
            if attempt > 1:
                observe.note_repair()
                _log.info("%s, asking %s again (call %d)", error, self.judge.name, attempt)
            try:
                completion = await self.call_judge(
                    messages, temperature=self.temperature, max_tokens=tokens
                )
            except JudgeError as exc:
                if self.on_error == "raise":
                    raise
                _log.warning("judge %s failed, %s", self.judge.name, exc)
                return None, completion, attempt, f"judge failed, {exc}"
            answer, _ = split_reasoning(completion.text)
            parsed = parse(answer)
            if parsed is not None:
                return parsed, completion, attempt, ""
            if not answer and completion.finish_reason == "length":
                # spent the whole budget thinking, give it more room next time
                error = "ran out of tokens before answering"
                tokens = min(tokens * 2, 4 * (max_tokens or self.max_tokens) + 2048)
                continue
            error = "could not read an answer from the reply"
            messages = [
                *messages,
                {"role": "assistant", "content": completion.text},
                {"role": "user", "content": repair},
            ]
        _log.warning("no answer from %s in %d calls, %s", self.judge.name, self.retries + 1, error)
        return None, completion, self.retries + 1, error

    async def call_judge(self, messages: Sequence[Message], **options: Any) -> Completion:
        """``self.judge.complete``, with the call logged and counted in the usage."""
        name = self.judge.name
        observe.start_call()
        started = time.perf_counter()
        try:
            completion = await self.judge.complete(messages, **options)
        except Exception as exc:
            observe.note_error()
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


def run_check(criterion: Criterion, response: str) -> CriterionResult:
    assert criterion.check is not None
    try:
        outcome = criterion.check.run(response)
    except Exception as exc:
        if isinstance(criterion.check, FunctionCheck):
            return CriterionResult.failure(criterion, f"check raised {exc!r}", attempts=0)
        # the built in checks only raise on something in the response, so a response
        # that breaks one gets the worst outcome rather than dropping out of the score
        worst = 1.0 if criterion.weight < 0 else 0.0
        outcome = Outcome(worst, f"check raised {exc!r}, counted as failed")
    return CriterionResult.from_check(criterion, outcome)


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
    return assemble([run_check(c, response) for c in rubric.criteria], sections=rubric.sections)
