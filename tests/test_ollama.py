import json

import httpx
import pytest

from tessera.errors import JudgeError
from tessera.judges import Ollama


def ollama_reply(content: str = "verdict: YES", **extra) -> dict:
    return {
        "model": "qwen3:4b",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 120,
        "eval_count": 9,
        **extra,
    }


async def test_native_payload_and_parsing():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ollama_reply())

    judge = Ollama(
        "qwen3:4b",
        host="http://test:11434",
        num_ctx=8192,
        think=False,
        transport=httpx.MockTransport(handler),
    )
    out = await judge.complete(
        [{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=64, seed=7
    )
    body = seen["body"]
    assert seen["path"] == "/api/chat"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"] == {"temperature": 0.0, "num_predict": 64, "seed": 7, "num_ctx": 8192}
    assert out.text == "verdict: YES"
    assert out.prompt_tokens == 120
    assert out.completion_tokens == 9


async def test_missing_model_gets_a_helpful_error():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'qwen9:1b' not found"})

    judge = Ollama("qwen9:1b", host="http://test:11434", transport=httpx.MockTransport(handler))
    with pytest.raises(JudgeError, match="ollama pull"):
        await judge.complete([{"role": "user", "content": "hi"}])
