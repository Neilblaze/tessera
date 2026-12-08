"""Grading with decision models such as Jev, Clef and Laya."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

from tessera.criterion import Criterion, Scale
from tessera.errors import JudgeError
from tessera.graders.base import Calibrator, FitPolicy, Grader, calibrated
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge, Message
from tessera.judges.base import judge_kind
from tessera.judges.systemone import (
    MAX_SCORE_LEVELS,
    Answers,
    DecisionModel,
    decision_model,
    distribution,
    is_decision_spec,
    probability,
)
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.scoring import ErrorPolicy
from tessera.tokens import Budget

NA_OPTIONS = ("yes", "no", "na")


class Decision(Grader):
    """Grades a whole rubric in one request to a decision model.

    Yes or no criteria become ``noul`` questions, and the value is the model's
    probability that the criterion holds. Criteria that allow N/A become a three way
    ``choice``. Scaled criteria become a ``score`` over their levels and land on the
    expected level. ``model`` is a :class:`~tessera.judges.SystemOne` client, a
    spec like ``"jev:jev-latest"`` or ``"laya:auto"``, or any other
    :class:`~tessera.judges.DecisionModel`.

    A rubric with more criteria than the server takes at once is split over several
    requests, ``concurrency`` of them at a time.

    ``calibrator`` maps the model's probability that a criterion holds to a better one
    once it has answered, a fitted :class:`~tessera.metrics.PlattScaler` say. It
    applies to yes or no answers and to the yes or no part of a choice, and the
    verdict, value and confidence follow from the mapped probability. N/A answers and
    scaled criteria are left alone.
    """

    takes_decision_models = True

    def __init__(
        self,
        model: DecisionModel | str,
        *,
        concurrency: int = 4,
        context_window: int | None = None,
        fit: FitPolicy = "truncate",
        on_error: ErrorPolicy = "exclude",
        calibrator: Calibrator | None = None,
    ) -> None:
        client: DecisionModel = decision_model(model) if isinstance(model, str) else model
        if judge_kind(client) != "decision" or not callable(getattr(client, "decide", None)):
            raise TypeError("Decision needs a decision model or a decision model spec")
        if calibrator is not None and not callable(calibrator):
            raise TypeError("calibrator should be a function from a probability to another")
        super().__init__(
            cast(Judge, client),
            concurrency=concurrency,
            context_window=context_window,
            fit=fit,
            retries=0,
            on_error=on_error,
        )
        self.client = client
        self.calibrator = calibrator
        # chat model profiles say nothing useful about these
        self.profile = None

    def budget(self, max_tokens: int | None = None) -> Budget:
        # nothing is generated, so no room is kept for output
        return Budget(self.context_window, reserve_output=0)

    def _asks_in_layers(self, criteria: Sequence[Criterion]) -> bool:
        # a rubric that fits one request is asked in one, layers only save requests
        # when it is split over several
        return len(criteria) > self.client.max_questions

    def prompt_for_overhead(self, criteria: Sequence[Criterion]) -> list[Message]:
        size = self.client.max_questions
        chunks = [criteria[i : i + size] for i in range(0, len(criteria), size)]
        biggest = max(
            (json.dumps(self.questions(chunk, with_query=True)) for chunk in chunks), key=len
        )
        return [{"role": "user", "content": json.dumps(self.state("", "")) + biggest}]

    @staticmethod
    def state(response: str, query: str | None) -> dict[str, str]:
        """What the model reads, named fields so the questions can point at them."""
        return {"query": query, "response": response} if query else {"response": response}

    def questions(
        self, criteria: Sequence[Criterion], *, with_query: bool
    ) -> dict[str, dict[str, Any]]:
        return {f"c{i}": self.question(c, with_query=with_query) for i, c in enumerate(criteria)}

    @staticmethod
    def question(criterion: Criterion, *, with_query: bool) -> dict[str, Any]:
        """The typed question one criterion turns into."""
        text = criterion.requirement
        scale = criterion.scale
        if scale is not None:
            return {
                "type": "score",
                "instructions": f"How well does `response` meet this criterion? {text}",
                "criteria": [level_text(scale, k) for k in range(scale.low, scale.high + 1)],
            }
        if criterion.weight < 0:
            instructions = f"Does `response` make this mistake? {text}"
            yes = "`response` makes the mistake"
            no = "`response` avoids the mistake, or mentions it only to warn against it"
        else:
            instructions = f"Does this criterion hold for `response`? {text}"
            yes = "The criterion holds for `response`"
            no = "The criterion does not hold for `response`"
        if criterion.allow_na:
            about = "`query`" if with_query else "what `response` is about"
            return {
                "type": "choice",
                "instructions": instructions,
                "criteria": {
                    "yes": yes,
                    "no": no,
                    "na": f"The criterion has nothing to do with {about}",
                },
            }
        question: dict[str, Any] = {"type": "noul", "instructions": instructions}
        if criterion.weight < 0:
            # a literal reader needs telling that a warning is not the mistake
            question["criteria"] = {"true": yes, "false": no}
        return question

    async def grade(
        self, rubric: Rubric, response: str, *, query: str | None = None
    ) -> GradeResult:
        result = await super().grade(rubric, response, query=query)
        # some servers cut the state themselves and say so per answer
        if not result.truncated and any(r.truncated for r in result.criteria):
            result = result.model_copy(update={"truncated": True})
        return result

    async def _grade_judged(
        self, criteria: Sequence[Criterion], response: str, query: str | None
    ) -> tuple[list[CriterionResult], bool]:
        found, cut = await super()._grade_judged(criteria, response, query)
        # cuts the server made count too, so a panel of these sees them with requires
        return found, cut or any(r.truncated for r in found)

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        state = self.state(response, query)
        results: dict[int, CriterionResult] = {}
        asked: list[tuple[int, Criterion]] = []
        for i, criterion in enumerate(criteria):
            problem = unaskable(criterion)
            if problem:
                results[i] = CriterionResult.failure(criterion, problem, attempts=0)
            else:
                asked.append((i, criterion))
        size = self.client.max_questions
        chunks = [asked[k : k + size] for k in range(0, len(asked), size)]
        gate = asyncio.Semaphore(self.concurrency)

        async def one(chunk: list[tuple[int, Criterion]]) -> list[tuple[int, CriterionResult]]:
            questions = {f"c{i}": self.question(c, with_query=bool(query)) for i, c in chunk}
            async with gate:
                try:
                    reply = await self.client.decide(state, questions)
                except JudgeError as exc:
                    if self.on_error == "raise":
                        raise
                    return [
                        (i, CriterionResult.failure(c, f"decision model failed, {exc}"))
                        for i, c in chunk
                    ]
            return [(i, read(c, reply, f"c{i}", calibrator=self.calibrator)) for i, c in chunk]

        for pairs in await asyncio.gather(*(one(chunk) for chunk in chunks)):
            results.update(pairs)
        return [results[i] for i in range(len(criteria))]


def grader_for(judge: Grader | Judge | str, *, concurrency: int = 4) -> Grader:
    """``judge`` as a grader, Decision for decision models and PerCriterion otherwise."""
    if isinstance(judge, Grader):
        return judge
    if judge_kind(judge) == "decision" or (isinstance(judge, str) and is_decision_spec(judge)):
        return Decision(cast("DecisionModel | str", judge), concurrency=concurrency)
    return PerCriterion(judge, concurrency=concurrency)


def level_text(scale: Scale, level: int) -> str:
    return scale.levels.get(level) or f"{level} on a scale of {scale.low} to {scale.high}"


def unaskable(criterion: Criterion) -> str:
    """Why a criterion can't be put to a decision model, or an empty string."""
    scale = criterion.scale
    if scale is not None and scale.high - scale.low + 1 > MAX_SCORE_LEVELS:
        levels = scale.high - scale.low + 1
        return (
            f"a scale of {levels} levels is more than the {MAX_SCORE_LEVELS} a decision model takes"
        )
    return ""


def read(
    criterion: Criterion, reply: Answers, question: str, *, calibrator: Calibrator | None = None
) -> CriterionResult:
    """Turn one answer into a result, or a failure that says what was wrong.

    ``calibrator`` maps the probability of a yes or no answer, see :class:`Decision`.
    """
    answer = reply.answers.get(question)
    if answer is None:
        return CriterionResult.failure(criterion, "the model sent no answer for this criterion")
    raw = json.dumps(answer)
    try:
        result = from_answer(criterion, answer)
    except (ValueError, TypeError) as exc:
        return CriterionResult.failure(criterion, f"unreadable answer, {exc}", raw=raw)
    # outside the try, a calibrator that gives no probability is a bug to raise, not a
    # bad answer from the model
    result = calibrated(result, calibrator)
    return result.model_copy(update={"raw": raw, "truncated": reply.truncated(question)})


def from_answer(
    criterion: Criterion, answer: Mapping[str, Any], *, calibrator: Calibrator | None = None
) -> CriterionResult:
    scale = criterion.scale
    if scale is not None:
        _expect(answer, "score")
        return _scaled(criterion, scale, answer)
    if criterion.allow_na:
        _expect(answer, "choice")
        probs = distribution(answer, NA_OPTIONS)
        yes, no, na = probs["yes"], probs["no"], probs["na"]
        if na > yes + no:
            result = CriterionResult.from_verdict(criterion, Verdict.NA)
            return result.model_copy(update={"confidence": na})
        p = yes / (yes + no)
    else:
        _expect(answer, "noul")
        p = probability(answer.get("noul"), "noul")
    result = CriterionResult.from_verdict(criterion, Verdict.MET if p >= 0.5 else Verdict.UNMET)
    result = result.model_copy(update={"value": p, "confidence": max(p, 1 - p)})
    return calibrated(result, calibrator)


def _expect(answer: Mapping[str, Any], kind: str) -> None:
    # some servers leave the type out, a wrong one means the answers got mixed up
    found = answer.get("type")
    if found is not None and found != kind:
        raise ValueError(f"expected a {kind} answer, got {found!r}")


def _scaled(criterion: Criterion, scale: Scale, answer: Mapping[str, Any]) -> CriterionResult:
    top = scale.high - scale.low
    probs = (
        distribution(answer, [str(i) for i in range(top + 1)])
        if "probabilities" in answer
        else None
    )
    expected = answer.get("score")
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not math.isfinite(expected) or not -1e-6 <= expected <= top + 1e-6:
            raise ValueError(f"score {expected} is outside 0 to {top}")
        index = min(max(float(expected), 0.0), float(top))
    elif probs is not None:
        index = sum(int(k) * p for k, p in probs.items())
    else:
        raise ValueError("answer has neither a score nor probabilities")
    # every server works out its own confidence figure, so the most likely level's
    # probability is used where there are probabilities, the same on all of them
    confidence: float | None = None
    if probs is not None:
        confidence = max(probs.values())
    elif answer.get("confidence") is not None:
        confidence = probability(answer["confidence"], "confidence")
    result = CriterionResult.from_level(criterion, scale.low + index)
    return result.model_copy(update={"confidence": confidence})
