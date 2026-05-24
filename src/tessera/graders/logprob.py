"""Reading the judge's confidence from token probabilities.

Instead of sampling YES or NO, ask for a one word answer and look at the
probabilities the server reports for the first token. The value of a criterion is

    p(yes) / (p(yes) + p(no))

which is smoother than a hard verdict and comes with a confidence for free. Small
judges benefit the most, since their sampled verdicts flip on borderline cases.
The server has to return ``top_logprobs``, which vLLM, llama-server and most OpenAI
style servers do. Thinking has to be off, so the answer is the first token.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from typing import Any

from tessera import prompts
from tessera.criterion import Criterion
from tessera.errors import JudgeError
from tessera.graders.base import VERDICTS, Grader
from tessera.judges import Completion, Judge
from tessera.parsing import normalize_label, parse_verdict
from tessera.results import CriterionResult, Verdict


def label_probabilities(alternatives: list[tuple[str, float]]) -> dict[str, float]:
    """Probability mass on yes, no and na among one position's alternatives."""
    mass = {"yes": 0.0, "no": 0.0, "na": 0.0}
    for token, logprob in alternatives:
        label = normalize_label(token.strip())
        if label is not None and mass[label] == 0.0:
            # alternatives come sorted, the first hit is the likeliest spelling
            mass[label] = math.exp(logprob)
    return mass


class Logprob(Grader):
    """One call per criterion, scored by ``p(yes)``.

    ``top_logprobs`` is how many alternatives to ask for. Ten is the most many
    servers allow. Scaled criteria fall back to the usual sampled rating.
    """

    def __init__(self, judge: Judge | str, *, top_logprobs: int = 10, **kwargs: Any) -> None:
        super().__init__(judge, **kwargs)
        if not 1 <= top_logprobs <= 20:
            raise ValueError("top_logprobs should be between 1 and 20")
        if self.profile is not None and self.profile.thinking == "on":
            raise ValueError(
                f"{self.profile.key} always thinks first, so its first token is not the answer"
            )
        self.top_logprobs = top_logprobs

    async def judge_criteria(
        self, criteria: Sequence[Criterion], response: str, *, query: str | None = None
    ) -> list[CriterionResult]:
        gate = asyncio.Semaphore(self.concurrency)

        async def one(criterion: Criterion) -> CriterionResult:
            async with gate:
                if criterion.scale is not None:
                    return await self.judge_scaled(criterion, response, query)
                return await self.judge_probability(criterion, response, query)

        return list(await asyncio.gather(*(one(c) for c in criteria)))

    async def judge_probability(
        self, criterion: Criterion, response: str, query: str | None = None
    ) -> CriterionResult:
        messages = prompts.one_word(criterion, response, query=query)
        try:
            completion = await self.judge.complete(
                messages,
                temperature=0.0,
                max_tokens=4,
                logprobs=True,
                top_logprobs=self.top_logprobs,
            )
        except JudgeError as exc:
            if self.on_error == "raise":
                raise
            return CriterionResult.failure(criterion, f"judge failed, {exc}")
        result = self.from_completion(criterion, completion)
        if result is not None:
            return result
        # no usable probabilities, ask the normal way instead
        return await self.judge_one(criterion, response, query)

    def from_completion(
        self, criterion: Criterion, completion: Completion
    ) -> CriterionResult | None:
        if completion.top_logprobs:
            mass = label_probabilities(completion.top_logprobs[0])
            yes, no, na = mass["yes"], mass["no"], mass["na"]
            if criterion.allow_na and na > yes + no:
                result = CriterionResult.from_verdict(criterion, Verdict.NA)
                return result.model_copy(update={"confidence": na / (yes + no + na)})
            if yes + no > 0:
                p = yes / (yes + no)
                result = CriterionResult.from_verdict(
                    criterion, Verdict.MET if p >= 0.5 else Verdict.UNMET
                )
                return result.model_copy(update={"value": p, "confidence": max(p, 1 - p)})
        parsed = parse_verdict(completion.text)
        if parsed is None or (parsed.label == "na" and not criterion.allow_na):
            return None
        return CriterionResult.from_verdict(criterion, VERDICTS[parsed.label])
