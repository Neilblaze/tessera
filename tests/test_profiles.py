import re

import pytest

from tessera import Batched, FunctionJudge, Ollama, OpenAICompatible, PerCriterion
from tessera.profiles import PROFILES, find, tune


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("qwen3:4b", "qwen3-4b"),
        ("qwen3:4b-q8_0", "qwen3-4b"),
        ("Qwen/Qwen3-4B", "qwen3-4b"),
        ("Qwen3-4B-GGUF", "qwen3-4b"),
        ("hf.co/Qwen/Qwen3-4B-Instruct-2507", "qwen3-4b-instruct-2507"),
        ("mlx-community/Qwen3-4B-Instruct-2507-4bit", "qwen3-4b-instruct-2507"),
        ("gemma3:1b", "gemma-3-1b-it"),
        ("google/gemma-3-4b-it-qat-q4_0-gguf", "gemma-3-4b-it"),
        ("llama3.2:3b-instruct-q4_K_M", "llama-3.2-3b-instruct"),
        ("phi4-mini", "phi-4-mini-instruct"),
        ("some-private-finetune", None),
    ],
)
def test_find(name, key):
    found = find(name)
    assert (found.key if found else None) == key


def test_table_is_consistent():
    keys = [p.key for p in PROFILES]
    assert len(keys) == len(set(keys))
    for p in PROFILES:
        assert p.context >= 2048, p.key
        assert re.fullmatch(r"20\d\d-\d\d", p.released), p.key
        assert (p.thinking == "toggle") == (p.no_think is not None), p.key
        assert p.thinking in ("off", "on", "toggle"), p.key


def test_tune_ollama_turns_thinking_off_and_sets_context():
    judge = tune(Ollama("qwen3:4b"))
    assert judge.think is False
    assert judge.num_ctx == 8192
    small = tune(Ollama("tinyllama"))
    assert small.num_ctx == 2048
    assert small.think is None
    mine = tune(Ollama("qwen3:4b", think=True, num_ctx=4096))
    assert mine.think is True and mine.num_ctx == 4096


def test_tune_openai_compatible():
    judge = tune(OpenAICompatible("Qwen/Qwen3-8B"))
    assert judge.extra_body["chat_template_kwargs"] == {"enable_thinking": False}
    assert judge.context_window == 8192
    payload = judge.build_payload([{"role": "user", "content": "hi"}])
    assert payload["chat_template_kwargs"]["enable_thinking"] is False


def test_tune_flag_and_system_folding():
    nemo = tune(OpenAICompatible("nvidia/NVIDIA-Nemotron-Nano-9B-v2"))
    msgs = nemo.build_payload([{"role": "system", "content": "grade"}])["messages"]
    assert msgs[0]["content"].endswith("/no_think")
    gemma = tune(OpenAICompatible("google/gemma-2-2b-it"))
    msgs = gemma.build_payload(
        [{"role": "system", "content": "grade"}, {"role": "user", "content": "x"}]
    )["messages"]
    assert [m["role"] for m in msgs] == ["user"]
    assert msgs[0]["content"] == "grade\n\nx"


def test_tune_leaves_unknown_models_alone():
    judge = OpenAICompatible("my-finetune")
    assert tune(judge).context_window is None
    fn = FunctionJudge(lambda m: "x")
    assert tune(fn) is fn


def test_grader_defaults_follow_the_profile():
    assert PerCriterion(OpenAICompatible("phi3:mini")).context_window == 4096
    thinker = PerCriterion(OpenAICompatible("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"))
    assert thinker.max_tokens == 1024
    plain = PerCriterion(OpenAICompatible("Qwen/Qwen3-4B-Instruct-2507"))
    assert plain.max_tokens == 200
    assert PerCriterion(FunctionJudge(str)).max_tokens == 200
    assert PerCriterion(OpenAICompatible("x"), max_tokens=50).max_tokens == 50
    batched = Batched(OpenAICompatible("Qwen/Qwen3-4B-Thinking-2507"), max_criteria=2)
    assert batched._answer_tokens(2) == 64 + 80 + 1024
