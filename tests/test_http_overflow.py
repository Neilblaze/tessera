import json

import httpx
import pytest

from tessera import OpenAICompatible, PerCriterion, Rubric
from tessera.errors import ContextLengthError
from tessera.results import Verdict
from tessera.tokens import estimate_v2, use_estimator

OK = {"choices": [{"message": {"content": "verdict: YES"}, "finish_reason": "stop"}]}
TOTAL = (
    "Input validation error: `inputs` tokens + `max_new_tokens` must be <= {limit}. "
    "Given: {real} `inputs` tokens and {wanted} `max_new_tokens`"
)
INPUTS = "Input validation error: `inputs` must have less than {limit} tokens. Given: {real}"


@pytest.fixture(autouse=True)
def default_estimator(monkeypatch):
    monkeypatch.delenv("TESSERA_TOKENS", raising=False)
    use_estimator(None)
    yield
    use_estimator(None)


def tgi(limit, form, calls):
    """A judge in front of a text generation inference server with a ``limit`` window."""

    def handler(request):
        payload = json.loads(request.content)
        real = sum(estimate_v2(m["content"]) + 6 for m in payload["messages"]) + 3
        wanted = payload.get("max_tokens", 0)
        calls.append(real)
        if form == "total" and real + wanted > limit:
            said = TOTAL.format(limit=limit, real=real, wanted=wanted)
        elif form == "inputs" and real >= limit:
            said = INPUTS.format(limit=limit, real=real)
        else:
            return httpx.Response(200, json=OK)
        return httpx.Response(422, json={"error": said, "error_type": "validation"})

    return OpenAICompatible("m", transport=httpx.MockTransport(handler), max_retries=0)


@pytest.mark.parametrize(
    ("said", "prompt"),
    [
        (TOTAL.format(limit=4096, real=4000, wanted=256), 4000),
        (INPUTS.format(limit=4096, real=5000), 5000),
    ],
)
async def test_tgi_overflow_is_reported(said, prompt):
    body = json.dumps({"error": said, "error_type": "validation"})
    transport = httpx.MockTransport(lambda r: httpx.Response(422, text=body))
    judge = OpenAICompatible("m", transport=transport, max_retries=0)
    with pytest.raises(ContextLengthError) as caught:
        await judge.complete([{"role": "user", "content": "x"}])
    assert caught.value.limit == 4096
    assert caught.value.prompt_tokens == prompt


@pytest.mark.parametrize("form", ["total", "inputs"])
async def test_refit_works_against_tgi(form):
    # v1 undercounts digits, so the first prompt overflows the server
    use_estimator("v1")
    calls = []
    grader = PerCriterion(tgi(4096, form, calls), context_window=4096, refit=True)
    result = await grader.grade(Rubric(["Mentions the end"]), "1 2 3 " * 1500 + "THE END")
    assert result.criteria[0].verdict is Verdict.MET
    assert result.truncated
    assert len(calls) == 2
    assert calls[0] > 4096 > calls[1]
