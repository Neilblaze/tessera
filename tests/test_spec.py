import pytest

from tessera import Ollama, OpenAICompatible, PerCriterion
from tessera.judges import from_spec, parse_spec


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("ollama:qwen3:4b", ("ollama", "qwen3:4b", None)),
        ("vllm:Qwen/Qwen3-4B@http://box:8000/v1", ("vllm", "Qwen/Qwen3-4B", "http://box:8000/v1")),
        ("llama.cpp:any", ("llamacpp", "any", None)),
        ("LMStudio:google/gemma-3-4b", ("lmstudio", "google/gemma-3-4b", None)),
        # an @ that isn't followed by a url is part of the model name
        ("vllm:org/model@v2", ("vllm", "org/model@v2", None)),
    ],
)
def test_parse_spec(spec, expected):
    assert parse_spec(spec) == expected


@pytest.mark.parametrize("spec", ["qwen3", "ollama:", ""])
def test_bad_spec(spec):
    with pytest.raises(ValueError):
        parse_spec(spec)


def test_ollama_spec():
    judge = from_spec("ollama:gemma3:4b@http://10.0.0.5:11434", num_ctx=8192)
    assert isinstance(judge, Ollama)
    assert judge.model == "gemma3:4b"
    assert judge.base_url == "http://10.0.0.5:11434"
    assert judge.context_window == 8192


def test_local_server_specs_need_no_key():
    judge = from_spec("llamacpp:local")
    assert isinstance(judge, OpenAICompatible)
    assert judge.base_url == "http://localhost:8080/v1"
    assert judge.api_key is None


def test_hosted_spec_reads_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    judge = from_spec("openrouter:qwen/qwen3-8b")
    assert judge.api_key == "sk-test"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        from_spec("openrouter:qwen/qwen3-8b")


def test_unknown_provider():
    with pytest.raises(ValueError, match="unknown judge provider"):
        from_spec("nope:model")


def test_graders_take_specs():
    grader = PerCriterion("ollama:qwen3:1.7b", context_window=2048)
    assert isinstance(grader.judge, Ollama)
    assert grader.context_window == 2048
