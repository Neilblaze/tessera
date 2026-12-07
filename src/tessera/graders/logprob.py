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

from tessera import observe, prompts
from tessera.criterion import Criterion
from tessera.errors import JudgeError
from tessera.graders.base import VERDICTS, Calibrator, Grader, calibrated
from tessera.judges import Completion, Judge
from tessera.parsing import normalize_label, parse_verdict
from tessera.results import CriterionResult, Verdict

# byte level bpe marks a leading space with \u0120 and a newline with \u010a, sentencepiece
# uses \u2581 for the space
_MARKERS = str.maketrans({"\u0120": " ", "\u010a": "\n", "\u2581": " "})
_JUNK = set(" \t\n*`\"'.:-_#>")

_log = observe.get_logger("grader")


def clean_token(token: str) -> str:
    return token.translate(_MARKERS).strip()


def label_probabilities(alternatives: list[tuple[str, float]]) -> dict[str, float]:
    """Probability mass on yes, no and na among one position's alternatives.

    Spellings are added up, so " Yes", "YES" and "yes" all count towards yes. The
    order of the alternatives doesn't matter, some servers don't sort them.
    """
    mass = {"yes": 0.0, "no": 0.0, "na": 0.0}
    for token, logprob in alternatives:
        label = normalize_label(clean_token(token))
        if label is not None:
            mass[label] += math.exp(logprob)
    return mass


def answer_probabilities(positions: list[list[tuple[str, float]]]) -> dict[str, float] | None:
    """Label mass at the first position that holds the answer.

    Leading positions that are mostly whitespace or markdown, a newline or the
    ``**`` of a bold answer, are skipped.
    """
    for alternatives in positions:
        mass = label_probabilities(alternatives)
        if sum(mass.values()) > 0:
            return mass
        junk = sum(math.exp(lp) for t, lp in alternatives if set(t.translate(_MARKERS)) <= _JUNK)
        if junk < 0.5:
            return None
    return None


class Logprob(Grader):
    """One call per criterion, scored by ``p(yes)``.

    ``top_logprobs`` is how many alternatives to ask for. Ten is the most many
    servers allow. Scaled criteria fall back to the usual sampled rating.

    ``calibrator`` maps ``p(yes)`` to a better probability once the judge has replied,
    a fitted :class:`~tessera.metrics.PlattScaler` say. The verdict, value and
    confidence follow from the mapped probability. Prompts and cache keys stay the
    same, and N/A answers and verdicts read from the reply's text are left alone.
    """

    def __init__(
        self,
        judge: Judge | str,
        *,
        top_logprobs: int = 10,
        calibrator: Calibrator | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(judge, **kwargs)
        if not 1 <= top_logprobs <= 20:
            raise ValueError("top_logprobs should be between 1 and 20")
        if self.profile is not None and self.profile.thinking == "on":
            raise ValueError(
                f"{self.profile.key} always thinks first, so its first token is not the answer"
            )
        if calibrator is not None and not callable(calibrator):
            raise TypeError("calibrator should be a function from a probability to another")
        self.top_logprobs = top_logprobs
        self.calibrator = calibrator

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
        messages = prompts.one_word(criterion, response, query=query, fence=self.fence)
        try:
            completion = await self.call_judge(
                messages,
                temperature=0.0,
                max_tokens=4,
                logprobs=True,
                top_logprobs=self.top_logprobs,
            )
        except JudgeError as exc:
            if self.on_error == "raise":
                raise
            _log.warning("judge %s failed, %s", self.judge.name, exc)
            return CriterionResult.failure(criterion, f"judge failed, {exc}")
        result = self.from_completion(criterion, completion)
        if result is not None:
            return result
        # no usable probabilities, ask the normal way instead
        _log.info("no usable token probabilities from %s, asking for a verdict", self.judge.name)
        return await self.judge_one(criterion, response, query)

    def from_completion(
        self, criterion: Criterion, completion: Completion
    ) -> CriterionResult | None:
        mass = answer_probabilities(completion.top_logprobs or [])
        if mass is not None:
            yes, no, na = mass["yes"], mass["no"], mass["na"]
            if criterion.allow_na and na > yes + no:
                result = CriterionResult.from_verdict(criterion, Verdict.NA)
                return result.model_copy(update={"confidence": na / (yes + no + na)})
            if yes + no > 0:
                p = yes / (yes + no)
                result = CriterionResult.from_verdict(
                    criterion, Verdict.MET if p >= 0.5 else Verdict.UNMET
                )
                result = result.model_copy(update={"value": p, "confidence": max(p, 1 - p)})
                return calibrated(result, self.calibrator)
        parsed = parse_verdict(completion.text)
        if parsed is None or (parsed.label == "na" and not criterion.allow_na):
            return None
        return CriterionResult.from_verdict(criterion, VERDICTS[parsed.label])
