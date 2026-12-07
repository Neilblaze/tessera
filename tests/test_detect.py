import httpx
import pytest

from tessera import Rubric
from tessera.errors import ContextLengthError
from tessera.judges import Ollama, OpenAICompatible, autoconfigure, detect


def server(routes, headers=None):
    def handler(request):
        body = routes.get(request.url.path)
        if body is None:
            return httpx.Response(404, text="not found")
        return httpx.Response(200, json=body, headers=headers or {})

    return httpx.MockTransport(handler)


async def test_ollama():
    transport = server(
        {"/api/version": {"version": "0.12.3"}, "/api/tags": {"models": [{"name": "qwen3:4b"}]}}
    )
    info = await detect("http://localhost:11434", transport=transport)
    assert info.kind == "ollama"
    assert info.models == ["qwen3:4b"]
    info = await autoconfigure(Ollama("gemma3:4b", transport=transport))
    assert "gemma3:4b is not among" in info.notes[-1]


async def test_vllm_sets_the_context_window():
    transport = server(
        {
            "/v1/models": {
                "data": [{"id": "Qwen/Qwen3-4B", "owned_by": "vllm", "max_model_len": 16384}]
            }
        }
    )
    judge = OpenAICompatible("Qwen/Qwen3-4B", transport=transport)
    info = await autoconfigure(judge)
    assert info.kind == "vllm"
    assert judge.context_window == 16384
    assert info.notes == []

    judge = OpenAICompatible("Qwen/Qwen3-4B", context_window=4096, transport=transport)
    await autoconfigure(judge)
    assert judge.context_window == 4096


async def test_llamacpp_props_is_per_slot():
    transport = server(
        {
            "/props": {"default_generation_settings": {"n_ctx": 8192}, "total_slots": 4},
            "/v1/models": {"data": [{"id": "qwen3-4b-q4_k_m.gguf", "owned_by": "llamacpp"}]},
        }
    )
    info = await detect("http://localhost:8080/v1", transport=transport)
    assert (info.kind, info.context) == ("llamacpp", 8192)
    assert info.models == ["qwen3-4b-q4_k_m.gguf"]


async def test_lmstudio_uses_the_loaded_context():
    models = [
        {"id": "qwen3-4b", "state": "not-loaded", "max_context_length": 40960},
        {"id": "gemma-3-4b-it", "state": "loaded", "loaded_context_length": 8192},
    ]
    info = await detect(
        "http://localhost:1234/v1", transport=server({"/api/v0/models": {"data": models}})
    )
    assert (info.kind, info.context) == ("lmstudio", 8192)


async def test_mlx_and_unknown():
    listing = {"/v1/models": {"data": [{"id": "mlx-community/Qwen3-4B-4bit"}]}}
    info = await detect(
        "http://localhost:8080", transport=server(listing, {"server": "BaseHTTP/0.6"})
    )
    assert info.kind == "mlx"
    info = await detect("http://localhost:9999", transport=server({}))
    assert (info.kind, info.models) == ("openai", [])


async def test_unreachable_server_is_not_an_error():
    def refuse(request):
        raise httpx.ConnectError("refused")

    info = await detect("http://localhost:1", transport=httpx.MockTransport(refuse))
    assert info.kind == "openai"


@pytest.mark.parametrize(
    ("body", "limit", "prompt"),
    [
        (
            '{"error":{"type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":8192}}',
            8192,
            9000,
        ),
        (
            "This model's maximum context length is 4096 tokens. However, you requested 5000",
            4096,
            None,
        ),
        (
            "This model's maximum context length is 4096 tokens. However, you requested 5000 "
            "tokens (4800 in the messages, 200 in the completion).",
            4096,
            4800,
        ),
        (
            "This model's maximum context length is 8192 tokens. However, your messages "
            "resulted in 9100 tokens.",
            8192,
            9100,
        ),
        ('{"error":"the input exceeds the context window"}', None, None),
    ],
)
async def test_context_overflow_is_reported(body, limit, prompt):
    transport = httpx.MockTransport(lambda r: httpx.Response(400, text=body))
    judge = OpenAICompatible("m", transport=transport, max_retries=0)
    with pytest.raises(ContextLengthError) as caught:
        await judge.complete([{"role": "user", "content": "x"}])
    assert caught.value.limit == limit
    assert caught.value.prompt_tokens == prompt
    result = await Rubric(["x"]).grade("y", judge=judge)
    assert "too long" in result.criteria[0].error
