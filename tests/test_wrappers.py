import json
import threading

import httpx
import pytest

import tessera.cache
from tessera import (
    Batched,
    Cascade,
    Decision,
    Holistic,
    Jury,
    Logprob,
    PerCriterion,
    Rubric,
    Verdict,
    manifest,
)
from tessera.agents.grading import TrajectoryGrader
from tessera.cache import Cache, CachedJudge
from tessera.graders import Guardian
from tessera.grounding import GroundingChecker
from tessera.judges import (
    Answers,
    DecisionModel,
    FunctionJudge,
    JudgeWrapper,
    Ollama,
    OpenAICompatible,
    SystemOne,
    decision_model,
    innermost,
    judge_kind,
)
from tessera.judges.base import judge_identity
from tessera.judges.limits import CircuitBreaker
from tessera.observe import track_usage
from tessera.pairwise import Pairwise

MESSAGES = [{"role": "user", "content": "hi"}]


def remote_judge():
    judge = OpenAICompatible("any", base_url="http://gpu-1:8080/v1")
    judge.fold_system = True
    return judge


def server(noul=0.8):
    """A fake System One server that says ``noul`` to every question."""
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        answers = {qid: {"type": "noul", "noul": noul} for qid in body["questions"]}
        return httpx.Response(200, json={"model": "jev-1", "answers": answers})

    return httpx.MockTransport(handler), calls


def client(transport, **options):
    return SystemOne("jev-latest", api_key="k", transport=transport, **options)


def chat_judge():
    return FunctionJudge(lambda messages: "reason: fine\nverdict: YES", "chat")


class Logged(JudgeWrapper):
    """A wrapper that notes every call, the kind a user writes."""

    def __init__(self, judge):
        super().__init__(judge)
        self.calls = 0

    async def complete(self, messages, **options):
        self.calls += 1
        return await super().complete(messages, **options)


class Bare:
    """A wrapper that forwards complete and nothing else."""

    def __init__(self, judge):
        self.judge = judge
        self.name = judge.name

    async def complete(self, messages, **options):
        return await self.judge.complete(messages, **options)


class Minimal:
    """A decision model that isn't a System One client."""

    kind = "decision"
    name = "minimal"
    max_questions = 2

    def __init__(self):
        self.asked = []

    async def decide(self, state, questions):
        self.asked.append(dict(questions))
        return Answers("minimal", {q: {"type": "noul", "noul": 0.7} for q in questions})


def same(found, expected):
    # manifests are written in key order, so the order counts too
    assert list(found.items()) == list(expected.items())


# what 0.4.1 wrote into run manifests for each judge


def test_describe_judge_is_what_0_4_1_wrote():
    tuned = Ollama("qwen3:4b", think=False, num_ctx=8192)
    tuned.system_suffix = "/no_think"
    limited = OpenAICompatible(
        "m", base_url="http://gpu:8000/v1", max_in_flight=3, breaker=CircuitBreaker(failures=4)
    )
    same(
        manifest.describe_judge(Ollama("qwen3:4b")),
        {
            "type": "Ollama",
            "name": "qwen3:4b",
            "endpoint": "http://localhost:11434",
            "context_window": 4096,
        },
    )
    same(
        manifest.describe_judge(remote_judge()),
        {
            "type": "OpenAICompatible",
            "name": "any",
            "endpoint": "http://gpu-1:8080",
            "settings": {"fold_system": True},
        },
    )
    same(
        manifest.describe_judge(tuned),
        {
            "type": "Ollama",
            "name": "qwen3:4b",
            "endpoint": "http://localhost:11434",
            "settings": {"system_suffix": "/no_think", "think": False, "num_ctx": 8192},
            "context_window": 8192,
        },
    )
    same(
        manifest.describe_judge(CachedJudge(remote_judge(), Cache(None))),
        {
            "type": "OpenAICompatible",
            "name": "any",
            "endpoint": "http://gpu-1:8080",
            "settings": {"fold_system": True},
            "cache": {"hits": 0, "misses": 0, "key_version": 2},
        },
    )
    same(
        manifest.describe_judge(decision_model("laya:auto")),
        {
            "type": "SystemOne",
            "name": "auto",
            "endpoint": "http://localhost:8000",
        },
    )
    same(
        manifest.describe_judge(FunctionJudge(lambda m: "x", "f")),
        {
            "type": "FunctionJudge",
            "name": "f",
        },
    )
    same(
        manifest.describe_judge(limited),
        {
            "type": "OpenAICompatible",
            "name": "m",
            "endpoint": "http://gpu:8000",
            "max_in_flight": 3,
            "circuit_breaker": {"failures": 4, "cooldown": 30.0},
        },
    )


def test_describe_judge_looks_through_wrappers():
    cached = CachedJudge(remote_judge(), Cache(None))
    found = manifest.describe_judge(Logged(cached))
    same(found, {**manifest.describe_judge(cached), "wrappers": ["Logged"]})
    assert manifest.describe_judge(Logged(Logged(remote_judge())))["wrappers"] == [
        "Logged",
        "Logged",
    ]
    inside = manifest.describe_judge(CachedJudge(Logged(remote_judge()), Cache(None)))
    assert inside["wrappers"] == ["Logged"] and inside["endpoint"] == "http://gpu-1:8080"
    # a wrapper that isn't a JudgeWrapper is described as itself, as before
    assert manifest.describe_judge(Bare(remote_judge())) == {"type": "Bare", "name": "any"}


def test_a_wrapper_around_itself_ends():
    loop = Logged(remote_judge())
    loop.judge = loop
    found = manifest.describe_judge(loop)
    assert found["type"] == "Logged" and len(found["wrappers"]) == 32
    assert innermost(loop) is loop


# what kind of judge it is


def test_judge_kind():
    class Mine(SystemOne):
        pass

    class Odd:
        kind = "judge"

    model = SystemOne("jev-latest", api_key="k")
    assert judge_kind(model) == "decision"
    assert judge_kind(Mine("x", api_key="k")) == "decision"
    assert judge_kind(CachedJudge(model, Cache(None))) == "decision"
    assert judge_kind(Logged(model)) == "decision"
    assert judge_kind(Minimal()) == "decision"
    assert judge_kind(FunctionJudge(lambda m: "x")) == "chat"
    assert judge_kind(OpenAICompatible("m")) == "chat"
    assert judge_kind(CachedJudge(OpenAICompatible("m"), Cache(None))) == "chat"
    assert judge_kind(Odd()) == "chat"
    assert isinstance(Minimal(), DecisionModel) and isinstance(model, DecisionModel)


def test_wrappers_pass_on_what_the_judge_is():
    model = SystemOne("jev-latest", api_key="k", context_window=4096, max_questions=8)
    wrapped = Logged(CachedJudge(model, Cache(None)))
    assert wrapped.name == "jev-latest" and wrapped.kind == "decision"
    assert wrapped.context_window == 4096 and wrapped.max_questions == 8
    assert innermost(wrapped) is model and innermost(model) is model
    chat = Logged(Ollama("qwen3:4b"))
    assert not hasattr(chat, "max_questions")
    assert chat.context_window == 4096
    # the name can still be set, as on CachedJudge
    chat.name = "other"
    assert chat.name == "other"


def test_judge_identity_still_comes_from_the_cache_module():
    assert tessera.cache.judge_identity is judge_identity


# chat graders refuse a decision model inside a wrapper, as they do a bare one


@pytest.mark.parametrize(
    "make",
    [
        PerCriterion,
        Batched,
        Holistic,
        Logprob,
        Guardian,
        Pairwise,
        GroundingChecker,
        TrajectoryGrader,
    ],
)
def test_chat_graders_refuse_wrapped_decision_models(make):
    model = SystemOne("jev-latest", api_key="k")
    with pytest.raises(TypeError) as bare:
        make(model)
    for wrapped in (CachedJudge(model, Cache(None)), Logged(model)):
        with pytest.raises(TypeError) as found:
            make(wrapped)
        assert str(found.value) == str(bare.value)
        assert "is a decision model and writes no text" in str(found.value)


# a cached decision model grades with Decision and shares SystemOne's entries


async def test_rubric_grade_takes_a_cached_decision_model():
    transport, calls = server(0.8)
    judge = CachedJudge(client(transport), Cache(None))
    rubric = Rubric(["Is polite"])
    first = await rubric.grade("Thanks!", judge=judge)
    assert first.criteria[0].value == pytest.approx(0.8)
    assert first.criteria[0].verdict is Verdict.MET
    with track_usage() as usage:
        second = await rubric.grade("Thanks!", judge=judge)
    assert len(calls) == 1
    assert second.criteria[0].value == pytest.approx(0.8)
    assert judge.hits == 1 and judge.misses == 1
    assert usage.cache_hits == 1 and usage.calls == 0
    described = manifest.describe_grader(Decision(judge))["judge"]
    assert described["type"] == "SystemOne"
    assert described["cache"] == {"hits": 1, "misses": 1, "key_version": 2}


def test_rubric_grade_sync_takes_a_cached_decision_model():
    transport, calls = server(0.8)
    judge = CachedJudge(client(transport), Cache(None))
    result = Rubric(["Is polite"]).grade_sync("Thanks!", judge=judge)
    assert result.criteria[0].value == pytest.approx(0.8) and result.coverage == 1.0
    Rubric(["Is polite"]).grade_sync("Thanks!", judge=judge)
    assert len(calls) == 1 and judge.hits == 1


async def test_cached_judge_and_systemone_share_entries():
    cache = Cache(None)
    questions = {"c0": {"type": "noul", "instructions": "Is `response` polite?"}}
    transport, calls = server()
    await client(transport, cache=cache).decide({"response": "hi"}, questions)
    wrapped = CachedJudge(client(transport), cache)
    await wrapped.decide({"response": "hi"}, questions)
    assert len(calls) == 1 and wrapped.hits == 1

    other = Cache(None)
    first = CachedJudge(client(transport), other)
    await first.decide({"response": "bye"}, questions)
    await client(transport, cache=other).decide({"response": "bye"}, questions)
    assert len(calls) == 2 and first.misses == 1


async def test_cached_judge_uses_its_own_cache_only():
    a, b = Cache(None), Cache(None)
    transport, calls = server()
    judge = CachedJudge(client(transport, cache=a), b)
    questions = {"c0": {"type": "noul", "instructions": "x"}}
    await judge.decide("state", questions)
    await judge.decide("state", questions)
    assert len(calls) == 1 and judge.hits == 1
    assert len(a) == 0 and len(b) == 1


async def test_decision_cache_is_read_and_written_off_the_loop(monkeypatch):
    seen = []
    get, put = Cache.get, Cache.put

    def spy_get(self, *args, **kwargs):
        seen.append(("get", threading.current_thread()))
        return get(self, *args, **kwargs)

    def spy_put(self, *args, **kwargs):
        seen.append(("put", threading.current_thread()))
        return put(self, *args, **kwargs)

    monkeypatch.setattr(Cache, "get", spy_get)
    monkeypatch.setattr(Cache, "put", spy_put)
    transport, _ = server()
    await client(transport, cache=Cache(None)).decide("s", {"c0": {"type": "noul"}})
    assert [what for what, _ in seen] == ["get", "put"]
    assert all(thread is not threading.current_thread() for _, thread in seen)


def test_jury_and_cascade_route_a_cached_decision_model():
    model = CachedJudge(SystemOne("jev-latest", api_key="k"), Cache(None))
    jury = Jury([model, chat_judge(), chat_judge()])
    assert isinstance(jury.jurors[0], Decision) and jury.jurors[0].client is model
    assert isinstance(jury.jurors[1], PerCriterion)
    cascade = Cascade([model, chat_judge()])
    assert isinstance(cascade.stages[0], Decision)


# decision models that aren't System One clients


async def test_decision_takes_any_decision_model():
    model = Minimal()
    result = await Decision(model).grade(Rubric(["Is polite", "Is short", "Cites"]), "Hi.")
    assert [r.value for r in result.criteria] == pytest.approx([0.7, 0.7, 0.7])
    # three criteria and room for two a request
    assert sorted(len(q) for q in model.asked) == [1, 2]
    assert isinstance(Jury([model, chat_judge()]).jurors[0], Decision)
    with pytest.raises(TypeError, match="needs a decision model"):
        Decision(chat_judge())
    with pytest.raises(TypeError, match="its own cache"):
        CachedJudge(model, Cache(None))
    with pytest.raises(TypeError, match="Decision instead of PerCriterion"):
        PerCriterion(model)


async def test_cached_chat_judge_has_no_decide():
    with pytest.raises(TypeError, match="not a decision model"):
        await CachedJudge(chat_judge(), Cache(None)).decide("s", {"c0": {"type": "noul"}})


# identity through wrappers


def test_wrappers_keep_the_cache_key_apart():
    a = OpenAICompatible("any", base_url="http://box-a:8080/v1")
    b = OpenAICompatible("any", base_url="http://box-b:8080/v1")
    cache = Cache(None)
    one = CachedJudge(Logged(a), cache).key(MESSAGES, {})
    two = CachedJudge(Logged(b), cache).key(MESSAGES, {})
    assert one != two
    assert one == CachedJudge(a, cache).key(MESSAGES, {})
    # a wrapper that doesn't pass identity on loses it, which is why to subclass
    assert CachedJudge(Bare(a), cache).key(MESSAGES, {}) == (
        CachedJudge(Bare(b), cache).key(MESSAGES, {})
    )


async def test_a_wrapper_sees_every_call():
    judge = Logged(chat_judge())
    result = await PerCriterion(judge).grade(Rubric(["Is polite", "Is short"]), "Hi.")
    assert judge.calls == 2 and result.score == 1.0
