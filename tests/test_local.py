from types import SimpleNamespace

import pytest

from tessera import PerCriterion, Rubric, Verdict
from tessera.errors import JudgeError
from tessera.judges import Transformers, from_spec
from tessera.profiles import tune


class Ids(list):
    @property
    def shape(self):
        return (1, len(self))


class Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    pad_token_id = None
    eos_token_id = 0

    def __init__(self, reply="verdict: YES"):
        self.reply = reply
        self.seen = []

    def apply_chat_template(self, messages, **kwargs):
        self.seen.append((messages, kwargs))
        words = " ".join(m["content"] for m in messages).split()
        return Batch(input_ids=Ids(range(len(words))))

    def decode(self, ids, skip_special_tokens=False):
        return self.reply


class FakeModel:
    device = "cpu"
    config = SimpleNamespace(max_position_embeddings=4096, _name_or_path="Qwen/Qwen3-1.7B")

    def __init__(self, new_tokens=3):
        self.new_tokens = new_tokens
        self.settings = []

    def generate(self, **kwargs):
        self.settings.append(kwargs)
        ids = list(kwargs["input_ids"])
        return SimpleNamespace(sequences=[ids + [7] * self.new_tokens], logits=None)


def local(**kwargs):
    tokenizer = FakeTokenizer(kwargs.pop("reply", "verdict: YES"))
    model = FakeModel(kwargs.pop("new_tokens", 3))
    return Transformers(model, tokenizer=tokenizer, **kwargs), tokenizer, model


async def test_grades_through_the_chat_template():
    judge, tokenizer, model = local()
    result = await Rubric(["Is short"]).grade("x", judge=judge)
    assert result.criteria[0].verdict is Verdict.MET
    settings = model.settings[0]
    assert settings["do_sample"] is False
    assert settings["pad_token_id"] == 0
    assert tokenizer.seen[0][1]["add_generation_prompt"] is True


async def test_template_kwargs_from_tune_and_from_options():
    judge, tokenizer, _ = local()
    assert judge.model == "Qwen/Qwen3-1.7B"
    tune(judge)
    assert judge.template_kwargs == {"enable_thinking": False}
    await judge.complete(
        [{"role": "user", "content": "hi"}],
        extra_body={"chat_template_kwargs": {"guardian_config": {"risk_name": "harm"}}},
    )
    kwargs = tokenizer.seen[0][1]
    assert kwargs["enable_thinking"] is False
    assert kwargs["guardian_config"] == {"risk_name": "harm"}


async def test_sampling_stop_and_length():
    judge, _, model = local(new_tokens=5)
    found = await judge.complete(
        [{"role": "user", "content": "hi"}], temperature=0.7, max_tokens=5, stop="\n"
    )
    settings = model.settings[0]
    assert settings["do_sample"] is True and settings["temperature"] == 0.7
    assert settings["stop_strings"] == ["\n"]
    assert found.finish_reason == "length"
    assert found.completion_tokens == 5


async def test_context_window_is_enforced():
    judge, _, _ = local(context_window=4)
    assert judge.context_window == 4
    with pytest.raises(JudgeError, match="takes 4"):
        await judge.complete([{"role": "user", "content": "one two three four five"}])
    result = await PerCriterion(judge, context_window=4096).grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.ERROR


def test_spec_and_lazy_loading():
    judge = from_spec("transformers:Qwen/Qwen3-1.7B")
    assert isinstance(judge, Transformers)
    assert judge._model is None
    assert judge.context_window is None


async def test_missing_transformers_is_a_clear_error(monkeypatch):
    import builtins

    real = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "transformers":
            raise ImportError("no transformers")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(JudgeError, match="tessera-evals\\[local\\]"):
        await Transformers("some/model").complete([{"role": "user", "content": "x"}])
