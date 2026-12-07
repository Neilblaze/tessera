import argparse
import asyncio

import httpx
import pytest

from tessera import Batched, FunctionJudge, Rubric, manifest
from tessera.cli import make_grader
from tessera.errors import ContextLengthError, JudgeError
from tessera.judges import Ollama, OpenAICompatible
from tessera.judges.limits import CircuitBreaker, Limiter
from tessera.results import Verdict

OK = {
    "model": "m",
    "choices": [{"message": {"content": "verdict: YES"}, "finish_reason": "stop"}],
}
ASK = [{"role": "user", "content": "hi"}]


def judge(handler, **kwargs):
    kwargs.setdefault("max_retries", 0)
    return OpenAICompatible(
        "m", base_url="http://server/v1", transport=httpx.MockTransport(handler), **kwargs
    )


async def test_limiter_caps_requests_across_judges():
    state = {"now": 0, "peak": 0}

    async def handler(request):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return httpx.Response(200, json=OK)

    judges = [judge(handler, max_in_flight=2) for _ in range(3)]
    await asyncio.gather(*(j.complete(ASK) for j in judges for _ in range(4)))
    assert state["peak"] == 2


async def test_no_limit_by_default():
    state = {"now": 0, "peak": 0}

    async def handler(request):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return httpx.Response(200, json=OK)

    found = judge(handler)
    assert found.limiter() is None
    await asyncio.gather(*(found.complete(ASK) for _ in range(6)))
    assert state["peak"] == 6


def test_shared_limiters():
    assert Limiter.shared("http://a/v1", 2) is Limiter.shared("http://a/v1/", 2)
    assert Limiter.shared("http://a/v1", 2) is not Limiter.shared("http://a/v1", 3)
    assert judge(lambda r: None, max_in_flight=2).limiter() is Limiter.shared("http://server/v1", 2)
    with pytest.raises(ValueError):
        Limiter(0)
    with pytest.raises(ValueError):
        judge(lambda r: None, max_in_flight=0)


def test_limiter_works_on_a_new_loop_each_time():
    found = judge(lambda r: httpx.Response(200, json=OK), max_in_flight=1)
    for _ in range(3):
        assert asyncio.run(found.complete(ASK)).text == "verdict: YES"


async def test_breaker_stops_calling_a_dead_server():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectError("refused")

    breaker = CircuitBreaker(failures=2, cooldown=60)
    found = judge(handler, breaker=breaker)
    for _ in range(2):
        with pytest.raises(JudgeError, match="could not reach"):
            await found.complete(ASK)
    assert breaker.open
    with pytest.raises(JudgeError, match="not calling .* failed 2 times in a row"):
        await found.complete(ASK)
    assert len(calls) == 2


async def test_breaker_lets_one_probe_through_after_the_cooldown():
    answers = [httpx.ConnectError("refused"), httpx.Response(200, json=OK)]

    def handler(request):
        found = answers.pop(0)
        if isinstance(found, Exception):
            raise found
        return found

    breaker = CircuitBreaker(failures=1, cooldown=0)
    found = judge(handler, breaker=breaker)
    with pytest.raises(JudgeError):
        await found.complete(ASK)
    assert breaker.open
    assert (await found.complete(ASK)).text == "verdict: YES"
    assert not breaker.open and breaker.streak == 0


async def test_breaker_ignores_requests_the_server_turned_down():
    breaker = CircuitBreaker(failures=1)
    found = judge(lambda r: httpx.Response(404, text="no such model"), breaker=breaker)
    for _ in range(3):
        with pytest.raises(JudgeError, match="404"):
            await found.complete(ASK)
    assert not breaker.open


async def test_breaker_counts_a_server_that_stays_busy():
    breaker = CircuitBreaker(failures=1, cooldown=60)
    found = Ollama(
        "m",
        max_retries=0,
        breaker=breaker,
        transport=httpx.MockTransport(lambda r: httpx.Response(503)),
    )
    with pytest.raises(JudgeError, match="503"):
        await found.complete(ASK)
    assert breaker.open


def test_breaker_settings_are_checked():
    with pytest.raises(ValueError):
        CircuitBreaker(failures=0)
    with pytest.raises(ValueError):
        CircuitBreaker(cooldown=-1)


RUBRIC = Rubric(["Names Paris", "Is polite", "Is short"])


async def test_batched_falls_back_one_by_one_by_default():
    calls = []

    def down(messages):
        calls.append(messages)
        raise JudgeError("server down")

    result = await Batched(FunctionJudge(down)).grade(RUBRIC, "Paris")
    assert len(calls) == 4
    assert all(r.verdict is Verdict.ERROR for r in result.criteria)


async def test_batched_can_skip_the_fallback_during_an_outage():
    calls = []

    def down(messages):
        calls.append(messages)
        raise JudgeError("server down")

    result = await Batched(FunctionJudge(down), fallback="unreadable").grade(RUBRIC, "Paris")
    assert len(calls) == 1
    assert [r.error for r in result.criteria] == ["judge failed, server down"] * 3


async def test_batched_still_splits_a_prompt_that_was_too_long():
    calls = []

    def long(messages):
        calls.append(messages)
        if len(calls) == 1:
            raise ContextLengthError("prompt too long")
        return "verdict: YES"

    result = await Batched(FunctionJudge(long), fallback="unreadable").grade(RUBRIC, "Paris")
    assert len(calls) == 4
    assert all(r.verdict is Verdict.MET for r in result.criteria)


async def test_batched_falls_back_for_lines_it_could_not_read():
    replies = iter(["C1: YES | fine", "verdict: NO", "verdict: YES"])
    grader = Batched(FunctionJudge(lambda m: next(replies)), fallback="unreadable")
    result = await grader.grade(RUBRIC, "Paris")
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET, Verdict.MET]


def test_batched_fallback_is_checked():
    with pytest.raises(ValueError, match="fallback"):
        Batched(FunctionJudge(lambda m: ""), fallback="never")


def cli_args(**kwargs):
    base = {
        "cache": None,
        "grader": "per-criterion",
        "judge": ["vllm:a", "vllm:b@http://other:8000/v1", "vllm:c"],
        "concurrency": 4,
        "context_window": None,
        "on_error": "exclude",
        "max_in_flight": None,
        "circuit_breaker": None,
    }
    return argparse.Namespace(**{**base, **kwargs})


def test_cli_limits_apply_to_every_judge():
    jury = make_grader(cli_args(max_in_flight=3, circuit_breaker=4))
    judges = [j.judge for j in jury.jurors]
    assert all(j.limiter().limit == 3 for j in judges)
    a, other, c = (j.breaker for j in judges)
    assert a is c and a is not other
    assert a.failures == 4
    found = manifest.describe_judge(judges[0])
    assert found["max_in_flight"] == 3
    assert found["circuit_breaker"] == {"failures": 4, "cooldown": 30.0}


def test_cli_leaves_judges_alone_without_the_flags():
    jury = make_grader(cli_args())
    assert all(j.judge.limiter() is None and j.judge.breaker is None for j in jury.jurors)
