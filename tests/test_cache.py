from tessera import Completion, FunctionJudge, PerCriterion, Rubric
from tessera.cache import Cache, CachedJudge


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
