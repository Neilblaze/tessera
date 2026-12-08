import hashlib
import json
import os
import sqlite3
import stat

import pytest

from tessera import (
    Completion,
    FunctionJudge,
    Logprob,
    Ollama,
    OpenAICompatible,
    PerCriterion,
    Rubric,
)
from tessera.cache import Cache, CachedJudge, cache_key


def counting_judge():
    calls = []

    def fn(messages, **options):
        calls.append(messages)
        return Completion(text="verdict: YES", model="fake", prompt_tokens=12)

    return FunctionJudge(fn, name="fake"), calls


async def test_second_run_is_served_from_cache(tmp_path):
    inner, calls = counting_judge()
    judge = CachedJudge(inner, tmp_path / "c.sqlite")
    rubric = Rubric(["Says hi", "Says bye"])
    first = await PerCriterion(judge).grade(rubric, "hi bye")
    second = await PerCriterion(judge).grade(rubric, "hi bye")
    assert len(calls) == 2
    assert judge.hits == 2 and judge.misses == 2
    assert first.score == second.score == 1.0


async def test_cache_persists_on_disk(tmp_path):
    path = tmp_path / "c.sqlite"
    inner, calls = counting_judge()
    await Rubric(["x"]).grade("y", judge=CachedJudge(inner, path))
    inner2, calls2 = counting_judge()
    await Rubric(["x"]).grade("y", judge=CachedJudge(inner2, path))
    assert len(calls2) == 0
    assert len(Cache(path)) == 1


async def test_different_options_miss():
    inner, calls = counting_judge()
    judge = CachedJudge(inner, Cache(None))
    msgs = [{"role": "user", "content": "q"}]
    await judge.complete(msgs, temperature=0.0, max_tokens=10)
    await judge.complete(msgs, temperature=0.0, max_tokens=20)
    assert len(calls) == 2


async def test_sampled_calls_skip_the_cache():
    inner, calls = counting_judge()
    judge = CachedJudge(inner, Cache(None))
    msgs = [{"role": "user", "content": "q"}]
    await judge.complete(msgs, temperature=0.7)
    await judge.complete(msgs, temperature=0.7)
    assert len(calls) == 2
    both = CachedJudge(inner, Cache(None), cache_sampled=True)
    await both.complete(msgs, temperature=0.7)
    await both.complete(msgs, temperature=0.7)
    assert len(calls) == 3


async def test_cached_completion_keeps_fields():
    inner, _ = counting_judge()
    judge = CachedJudge(inner, Cache(None))
    msgs = [{"role": "user", "content": "q"}]
    await judge.complete(msgs)
    again = await judge.complete(msgs)
    assert again.text == "verdict: YES"
    assert again.prompt_tokens == 12


# token probabilities, old files and judge settings


TOP = [[("YES", -0.36), ("NO", -1.2)]]


def logprob_judge():
    calls = []

    def fn(messages, **options):
        calls.append(options)
        return Completion(
            text="YES", model="fake", top_logprobs=TOP if options.get("logprobs") else None
        )

    return FunctionJudge(fn, name="fake"), calls


async def test_token_probabilities_survive_the_cache(tmp_path):
    inner, calls = logprob_judge()
    rubric = Rubric(["Says hi"])
    first = await Logprob(CachedJudge(inner, tmp_path / "c.sqlite")).grade(rubric, "hi")
    second = await Logprob(CachedJudge(inner, tmp_path / "c.sqlite")).grade(rubric, "hi")
    assert len(calls) == 1
    assert first.criteria[0].value == second.criteria[0].value != 1.0
    assert second.criteria[0].confidence is not None


async def test_missing_probabilities_are_remembered_too(tmp_path):
    calls = []

    def fn(messages, **options):
        calls.append(options)
        return Completion(text="YES", model="fake")

    judge = CachedJudge(FunctionJudge(fn, name="fake"), tmp_path / "c.sqlite")
    messages = [{"role": "user", "content": "hi"}]
    await judge.complete(messages, logprobs=True, top_logprobs=5)
    found = await judge.complete(messages, logprobs=True, top_logprobs=5)
    assert len(calls) == 1 and found.top_logprobs is None


def old_file(path, key, text="YES"):
    """A cache file the way tessera wrote it before 0.4."""
    db = sqlite3.connect(path)
    db.execute(
        "create table replies (key text primary key, model text, text text not null, "
        "reasoning text, finish_reason text, prompt_tokens integer, completion_tokens integer)"
    )
    db.execute("insert into replies values (?, 'fake', ?, null, 'stop', 3, 1)", (key, text))
    db.commit()
    db.close()


async def test_old_files_still_hit_for_plain_calls(tmp_path):
    path = tmp_path / "old.sqlite"
    messages = [{"role": "user", "content": "hi"}]
    old_file(path, cache_key("fake", messages, {"temperature": 0.0}))
    inner, calls = counting_judge()
    found = await CachedJudge(inner, path).complete(messages, temperature=0.0)
    assert found.text == "YES" and calls == []


async def test_old_entries_are_refetched_for_probabilities(tmp_path):
    path = tmp_path / "old.sqlite"
    messages = [{"role": "user", "content": "hi"}]
    options = {"logprobs": True, "top_logprobs": 5}
    old_file(path, cache_key("fake", messages, options))
    inner, calls = logprob_judge()
    judge = CachedJudge(inner, path)
    assert (await judge.complete(messages, **options)).top_logprobs == TOP
    assert (await judge.complete(messages, **options)).top_logprobs == TOP
    assert len(calls) == 1


async def test_a_reply_rewritten_by_an_old_version_drops_its_probabilities(tmp_path):
    path = tmp_path / "c.sqlite"
    messages = [{"role": "user", "content": "hi"}]
    options = {"logprobs": True}
    inner, calls = logprob_judge()
    judge = CachedJudge(inner, path)
    await judge.complete(messages, **options)
    key = judge.key(messages, options)
    db = sqlite3.connect(path)
    db.execute("insert or replace into replies values (?, 'fake', 'NO', null, null, 1, 1)", (key,))
    db.commit()
    db.close()
    assert judge.cache.get(key) is not None and judge.cache.get(key).top_logprobs is None
    assert judge.cache.get(key, logprobs=True) is None


def test_schema_version_and_private_file(tmp_path):
    path = tmp_path / "c.sqlite"
    Cache(path).close()
    db = sqlite3.connect(path)
    assert db.execute("pragma user_version").fetchone()[0] == 1
    assert db.execute("pragma journal_mode").fetchone()[0] == "wal"
    db.close()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


async def test_a_broken_cache_is_a_miss_not_a_crash(tmp_path):
    inner, calls = counting_judge()
    judge = CachedJudge(inner, tmp_path / "c.sqlite")
    judge.cache.close()
    messages = [{"role": "user", "content": "hi"}]
    with pytest.warns(UserWarning, match="judge cache"):
        found = await judge.complete(messages)
    assert found.text == "verdict: YES" and len(calls) == 1


# which settings go into the key


def test_default_judges_keep_their_old_keys():
    assert Ollama("qwen3:4b").cache_identity() == {}
    assert OpenAICompatible("m", base_url="http://localhost:8080/v1/").cache_identity() == {}
    assert OpenAICompatible("m", base_url="https://api.openai.com/v1").cache_identity() == {}


def test_settings_that_change_answers_go_into_the_key():
    remote = OpenAICompatible("any", base_url="http://gpu-1:8080/v1")
    assert remote.cache_identity() == {"base_url": "http://gpu-1:8080/v1"}
    tuned = Ollama("qwen3:4b", think=False, num_ctx=8192)
    tuned.system_suffix = "/no_think"
    assert tuned.cache_identity() == {"system_suffix": "/no_think", "think": False, "num_ctx": 8192}
    body = OpenAICompatible("m", extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    assert "extra_body" in body.cache_identity()
    assert "api_key" not in str(OpenAICompatible("m", api_key="sk-x").cache_identity())


async def test_two_servers_with_the_same_model_name_do_not_share(tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    one = CachedJudge(OpenAICompatible("any", base_url="http://gpu-1:8080/v1"), cache)
    two = CachedJudge(OpenAICompatible("any", base_url="http://gpu-2:8080/v1"), cache)
    messages = [{"role": "user", "content": "hi"}]
    assert one.key(messages, {}) != two.key(messages, {})
    old = CachedJudge(
        OpenAICompatible("any", base_url="http://gpu-1:8080/v1"), cache, key_version=1
    )
    assert old.key(messages, {}) == cache_key("any", messages, {})
    with pytest.raises(ValueError, match="key_version"):
        CachedJudge(one.judge, cache, key_version=3)


def test_key_without_identity_is_unchanged():
    messages = [{"role": "user", "content": "hi"}]
    payload = {"model": "m", "messages": messages, "options": {"temperature": 0}}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    assert cache_key("m", messages, {"temperature": 0}) == hashlib.sha256(blob.encode()).hexdigest()


# files that can't be used the usual way


def replies_only(path, text="verdict: YES"):
    """A cache file as 0.3 wrote it, replies only."""
    db = sqlite3.connect(path)
    db.execute(
        "create table replies (key text primary key, model text, text text not null, "
        "reasoning text, finish_reason text, prompt_tokens integer, completion_tokens integer)"
    )
    db.execute("insert into replies values ('k', 'm', ?, null, null, null, null)", (text,))
    db.commit()
    db.close()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file modes")
def test_a_read_only_old_file_still_answers(tmp_path):
    path = tmp_path / "old.sqlite"
    replies_only(path)
    path.chmod(0o444)
    try:
        cache = Cache(path)
        assert cache.get("k").text == "verdict: YES"
        assert cache.get("k", logprobs=True) is None
        with pytest.warns(UserWarning, match="judge cache write failed"):
            cache.put("k2", Completion(text="x"), logprobs=True)
        assert len(cache) == 1
    finally:
        path.chmod(0o644)


def test_a_file_that_is_not_a_database_is_left_alone(tmp_path):
    path = tmp_path / "junk.sqlite"
    path.write_bytes(b"not a database " * 100)
    with pytest.warns(UserWarning, match="judge cache open failed"):
        cache = Cache(path)
    cache.put("k", Completion(text="x"))
    assert cache.get("k").text == "x"
    assert path.read_bytes() == b"not a database " * 100


def test_a_missing_folder_warns(tmp_path):
    with pytest.warns(UserWarning, match="judge cache open failed"):
        cache = Cache(tmp_path / "nope" / "c.sqlite")
    assert cache.get("k") is None
    assert not (tmp_path / "nope").exists()


def test_memory_name_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache = Cache(":memory:")
    cache.put("k", Completion(text="x"))
    assert cache.get("k").text == "x"
    assert list(tmp_path.iterdir()) == []


# a spec's @url counts against its own provider's address


def test_spec_urls_count_against_their_own_provider():
    from tessera.judges import from_spec

    assert from_spec("llamacpp:any").cache_identity() == {}
    assert from_spec("llamacpp:any@http://localhost:8080/v1").cache_identity() == {}
    moved = from_spec("llamacpp:any@http://localhost:8000/v1").cache_identity()
    assert moved == {"base_url": "http://localhost:8000/v1"}
    assert from_spec("vllm:m").cache_identity() == {}
    assert from_spec("ollama:q").cache_identity() == {}
    assert from_spec("ollama:q@http://localhost:8080").cache_identity() == {
        "base_url": "http://localhost:8080"
    }


def test_transformers_settings_go_into_the_key():
    from tessera.judges.local import Transformers

    assert Transformers("org/model", special_tokens="keep").cache_identity() == {}
    # it escapes control tokens by default, and says so
    assert Transformers("org/model").cache_identity() == {"special_tokens": "escape"}
    tuned = Transformers("org/model", template_kwargs={"enable_thinking": False})
    tuned.system_suffix = "/no_think"
    assert tuned.cache_identity() == {
        "template_kwargs": {"enable_thinking": False},
        "system_suffix": "/no_think",
        "special_tokens": "escape",
    }


# keys 0.4.1 wrote, so a change to how keys are made can't slip by

GOLDEN_MESSAGES = [{"role": "system", "content": "be strict"}, {"role": "user", "content": "hi"}]
GOLDEN_OPTIONS = {"temperature": 0.0, "max_tokens": 200}


def golden_key(judge, **options):
    return CachedJudge(judge, Cache(None), **options).key(GOLDEN_MESSAGES, GOLDEN_OPTIONS)


def test_keys_are_the_ones_0_4_1_wrote():
    from tessera.judges import from_spec

    remote = OpenAICompatible("any", base_url="http://gpu-1:8080/v1")
    remote.fold_system = True
    tuned = Ollama("qwen3:4b", think=False, num_ctx=8192)
    tuned.system_suffix = "/no_think"
    assert golden_key(remote) == "7b2eb90ce8ad7ea288072dac78f37207127a9b1b5fb35e039ffea6aac4455a7c"
    assert (
        golden_key(remote, key_version=1)
        == "c1f54174feb9f76deab807fbc11ff352ba9ad984ea93caf8a92a7ea3cbe49ca6"
    )
    assert golden_key(tuned) == "97e31e7231015fccca028cdbd9514cc65e83ed485279b4e8659f1e296cc2292e"
    assert (
        golden_key(from_spec("vllm:m"))
        == "59ab31c22d9330e1576ef988c232987a6b80f8ebff71958ff9d7030f5bb2a634"
    )
    assert (
        golden_key(from_spec("vllm:m@http://gpu:8000/v1"))
        == "bf7b4c84c732fc88485b701325782e496976a39b4aa1aada8fc9b71e615f5063"
    )
    assert (
        golden_key(FunctionJudge(lambda m: "x", "f"))
        == "7278bd58fbf1255425d334cc85501852d81995455f1cd4bf98b03aa76a0dc871"
    )


def test_transformers_keys_are_the_ones_0_4_2_wrote():
    from tessera.judges.local import Transformers

    # keep has the keys 0.4.2 gave a judge built without special_tokens, which kept
    # control tokens then, and the default those of special_tokens="escape"
    keep = Transformers("org/model", special_tokens="keep")
    assert golden_key(keep) == "27247d15606f2ccadad39466a244c1c2ca87fb7a956fccaed503362a379f3a3a"
    escape = "c92423f7fa4f028bff4d444e81f23c902449192489c83c416b9b32706e5c1fcb"
    assert golden_key(Transformers("org/model")) == escape
    assert golden_key(Transformers("org/model", special_tokens="escape")) == escape


def test_decision_model_keys_are_the_ones_0_4_1_wrote():
    from tessera.judges import SystemOne

    model = SystemOne("jev-latest", api_key="k")
    payload = model.payload({"response": "r"}, {"c0": {"type": "noul", "instructions": "x"}})
    assert model._cache_key(payload) == (
        "systemone:f84d985ca097ce99f70431396ec3875de966f3a127a3d14bff3b3626bf91fe89"
    )
