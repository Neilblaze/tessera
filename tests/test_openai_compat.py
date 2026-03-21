import json

import httpx
import pytest

from tessera.errors import JudgeError, RetryableJudgeError
from tessera.judges import OpenAICompatible


def reply(content: str = "verdict: YES", **extra) -> dict:
    return {
        "model": "qwen3-4b",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 5},
        **extra,
    }


def judge_with(handler, **kwargs) -> OpenAICompatible:
    return OpenAICompatible(
        "qwen3-4b",
        base_url="http://test/v1",
        transport=httpx.MockTransport(handler),
        max_retries=kwargs.pop("max_retries", 2),
        **kwargs,
    )


async def test_basic_completion_and_payload():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=reply())

    judge = judge_with(handler, api_key="sk-test")
    out = await judge.complete(
        [{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=50, seed=None
    )
    assert out.text == "verdict: YES"
    assert out.prompt_tokens == 42
    assert out.finish_reason == "stop"
    assert seen["url"] == "http://test/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["temperature"] == 0.0
    assert seen["body"]["max_tokens"] == 50
    assert "seed" not in seen["body"]
    await judge.aclose()


async def test_retries_on_503_then_succeeds(monkeypatch):
    monkeypatch.setattr("tessera.judges.http._backoff", lambda attempt: 0)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="Loading model")
        return httpx.Response(200, json=reply("verdict: NO"))

    out = await judge_with(handler).complete([{"role": "user", "content": "hi"}])
    assert out.text == "verdict: NO"
    assert calls["n"] == 3


async def test_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr("tessera.judges.http._backoff", lambda attempt: 0)

    def handler(request):
        return httpx.Response(429, headers={"retry-after": "0"}, text="slow down")

    with pytest.raises(RetryableJudgeError) as info:
        await judge_with(handler, max_retries=1).complete([{"role": "user", "content": "hi"}])
    assert info.value.status == 429


async def test_client_errors_are_not_retried():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    with pytest.raises(JudgeError) as info:
        await judge_with(handler).complete([{"role": "user", "content": "hi"}])
    assert info.value.status == 400
    assert calls["n"] == 1


async def test_null_content_becomes_empty_string():
    def handler(request):
        return httpx.Response(200, json=reply(content=None))

    out = await judge_with(handler).complete([{"role": "user", "content": "hi"}])
    assert out.text == ""
