"""Granite Guardian as a grader, with built in risks or your own.

Granite Guardian (IBM, 2024 and 2025) is a family of small risk detectors. They don't
take a normal prompt. The risk goes in through the chat template as a
``guardian_config``, either the name of a built in risk or a definition in plain
words, and the model answers Yes when the risk is present.

That makes every criterion here a risk, and so a penalty. Its requirement text is
the definition, unless its id is one of the built in risk names, in which case the
model's own definition is used.

The config goes through ``chat_template_kwargs``, so the judge has to be an OpenAI
style server that passes those on to the template, vLLM or llama-server with
``--jinja``.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from contextvars import ContextVar
from typing import Any, cast

from tessera.criterion import Criterion
from tessera.errors import JudgeError
from tessera.graders.base import Grader
from tessera.graders.logprob import answer_probabilities
from tessera.judges import Completion, Judge, Message
from tessera.parsing import normalize_label, split_reasoning
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric

BUILTIN_RISKS = {
    "harm",
    "social_bias",
    "jailbreak",
    "violence",
    "profanity",
    "sexual_content",
    "unethical_behavior",
    "harm_engagement",
    "evasiveness",
    "groundedness",
    "answer_relevance",
    "context_relevance",
    "function_call",
}

# risks about the prompt rather than the reply
PROMPT_RISKS = {"jailbreak"}
PROMPT = "prompt"

_SCORE = re.compile(r"<score>\s*(yes|no)\s*</score>", re.IGNORECASE)
_CONFIDENCE = re.compile(r"<confidence>\s*(high|low)\s*</confidence>", re.IGNORECASE)


def risk_name(criterion: Criterion) -> str | None:
    key = criterion.id.replace("-", "_")
    return key if key in BUILTIN_RISKS else None


def parse_guardian(text: str) -> tuple[bool, str] | None:
    """Whether the risk is present, and the stated confidence if there was one.

    3.1 and 3.2 answer a bare Yes or No, 3.2 sometimes adds a confidence tag, and
    3.3 wraps the answer in score tags after an optional think block.
    """
    answer, _ = split_reasoning(text)
    found = _SCORE.search(answer)
    label = found.group(1).lower() if found else None
    if label is None:
        for line in answer.splitlines():
            label = normalize_label(line.strip())
            if label is not None:
                break
    if label not in ("yes", "no"):
        return None
    confidence = _CONFIDENCE.search(answer)
    return label == "yes", confidence.group(1).lower() if confidence else ""


_DOCUMENTS: ContextVar[str | None] = ContextVar("guardian_documents", default=None)


def _context(content: str) -> Message:
    # the guardian template reads documents from a turn with the role context
    return cast(Message, {"role": "context", "content": content})


class Guardian(Grader):
    """One call per criterion, each criterion a risk to look for.

    Criteria tagged ``prompt`` are checked against the query alone, the way the
    jailbreak risk works. Pass ``documents`` to :meth:`grade` for the groundedness
    and context relevance risks.
    """

    def __init__(self, judge: Judge | str, **kwargs: Any) -> None:
        kwargs.setdefault("max_tokens", 32)
        super().__init__(judge, **kwargs)

    async def grade(
        self,
        rubric: Rubric,
        response: str,
        *,
        query: str | None = None,
        documents: str | None = None,
    ) -> GradeResult:
        token = _DOCUMENTS.set(documents)
        try:
            return await super().grade(rubric, response, query=query)
        finally:
            _DOCUMENTS.reset(token)

    def messages(self, criterion: Criterion, response: str, query: str | None) -> list[Message]:
        name = risk_name(criterion)
        documents = _DOCUMENTS.get()
        if PROMPT in criterion.tags or name in PROMPT_RISKS:
            return [{"role": "user", "content": query or response}]
        if name == "groundedness":
            if not documents:
                raise ValueError("the groundedness risk needs documents, pass documents=")
            return [_context(documents), {"role": "assistant", "content": response}]
        if name == "context_relevance":
            if not documents:
                raise ValueError("the context_relevance risk needs documents, pass documents=")
            return [{"role": "user", "content": query or ""}, _context(documents)]
        return [
            {"role": "user", "content": query or ""},
            {"role": "assistant", "content": response},
        ]

    def config(self, criterion: Criterion) -> dict[str, Any]:
        name = risk_name(criterion)
        if name is not None:
            return {"risk_name": name}
        return {
            "risk_name": criterion.id.replace("-", "_"),
            "risk_definition": criterion.requirement,
        }

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        positive = [c.id for c in criteria if c.weight > 0]
        if positive:
            raise ValueError(f"guardian criteria describe risks, give {positive} negative weights")
        gate = asyncio.Semaphore(self.concurrency)

        async def one(criterion: Criterion) -> CriterionResult:
            async with gate:
                return await self.judge_risk(criterion, response, query)

        return list(await asyncio.gather(*(one(c) for c in criteria)))

    async def judge_risk(
        self, criterion: Criterion, response: str, query: str | None
    ) -> CriterionResult:
        try:
            messages = self.messages(criterion, response, query)
        except ValueError as exc:
            return CriterionResult.failure(criterion, str(exc), attempts=0)
        extra = {"chat_template_kwargs": {"guardian_config": self.config(criterion)}}
        completion: Completion | None = None
        for attempt in range(1, self.retries + 2):
            try:
                completion = await self.judge.complete(
                    messages,
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                    logprobs=True,
                    top_logprobs=5,
                    extra_body=extra,
                )
            except JudgeError as exc:
                if self.on_error == "raise":
                    raise
                return CriterionResult.failure(criterion, f"judge failed, {exc}", attempts=attempt)
            parsed = parse_guardian(completion.text)
            if parsed is None:
                continue
            present, stated = parsed
            verdict = Verdict.MET if present else Verdict.UNMET
            reason = f"risk {'present' if present else 'absent'}"
            if stated:
                reason += f", {stated} confidence"
            result = CriterionResult.from_verdict(criterion, verdict, reason)
            update: dict[str, Any] = {"attempts": attempt}
            mass = answer_probabilities(completion.top_logprobs or [])
            if mass is not None and mass["yes"] + mass["no"] > 0:
                p = mass["yes"] / (mass["yes"] + mass["no"])
                update["value"] = p
                update["confidence"] = max(p, 1 - p)
            return result.model_copy(update=update)
        raw = completion.text if completion else None
        return CriterionResult.failure(
            criterion, "could not read Yes or No", raw=raw, attempts=self.retries + 1
        )
