"""Shards, tessera merge, and judge pools."""

import asyncio
import contextlib
import hashlib
import io
import json

import httpx
import pytest

from tessera import Completion, FunctionJudge, PerCriterion, Rubric, manifest
from tessera.cache import Cache, CachedJudge, cache_key
from tessera.cli import build_parser, main, make_grader
from tessera.errors import CircuitOpenError, ContextLengthError, JudgeError, RetryableJudgeError
from tessera.judges import JudgePool, OpenAICompatible, from_spec
from tessera.judges.base import JudgeWrapper
from tessera.runner import SampleResult
from tessera.shards import (
    absent_shards,
    in_shard,
    merge,
    merge_manifests,
    parse_shard,
    shard_of,
)

RUBRIC = """
criteria:
  - requirement: Names Paris as the capital
  - check: {type: length, max: 20}
"""


@pytest.fixture
def rubric_file(tmp_path):
    path = tmp_path / "rubric.yaml"
    path.write_text(RUBRIC)
    return path


@pytest.fixture
def judge(monkeypatch):
    asked = []

    def fn(messages):
        text = messages[-1]["content"]
        asked.append(text)
        return "verdict: YES" if "Paris" in text else "verdict: NO"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fn, name=spec))
    return asked


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv], out=out)
    return code, out.getvalue(), err.getvalue()


def rows(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    return path


def ids(path):
    return [json.loads(line)["id"] for line in path.read_text().splitlines()]


# shards


def test_shard_hash_is_fixed():
    # these must never change, shards graded by different versions have to line up
    assert [shard_of("a", n) for n in (1, 2, 3, 4, 7, 16)] == [1, 2, 2, 4, 2, 12]
    assert [shard_of("b", n) for n in (1, 2, 3, 4, 7, 16)] == [1, 2, 3, 2, 7, 14]
    assert [shard_of("émile", n) for n in (2, 4, 7)] == [1, 3, 3]
    trace = "0af7651916cd43dd8448eb211c80319c"
    assert [shard_of(trace, n) for n in (3, 7, 16)] == [1, 2, 1]


def test_shard_is_sha256_of_the_id():
    for sample_id in ("x", "row-17", "42", "日本"):
        digest = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest(), 16)
        assert shard_of(sample_id, 5) == digest % 5 + 1


@pytest.mark.parametrize("count", [1, 2, 3, 8])
def test_every_id_lands_on_exactly_one_shard(count):
    found = [f"s{n}" for n in range(500)]
    owners = [[k for k in range(1, count + 1) if in_shard(i, (k, count))] for i in found]
    assert all(len(o) == 1 for o in owners)
    # and the shards are not lopsided
    sizes = [sum(1 for o in owners if o == [k]) for k in range(1, count + 1)]
    assert min(sizes) > 500 / count * 0.7


@pytest.mark.parametrize("text", ["0/4", "5/4", "1/0", "a/b", "2", "1/2/3", ""])
def test_parse_shard_refuses(text):
    with pytest.raises(ValueError, match="K/N"):
        parse_shard(text)


def test_parse_shard():
    assert parse_shard(" 2/4 ") == (2, 4)
    assert parse_shard("1/1") == (1, 1)


def test_grade_shards_split_the_input(rubric_file, judge, tmp_path):
    items = [{"id": f"s{n}", "response": "Paris" if n % 2 else "Lyon"} for n in range(12)]
    items.append({"id": "s3", "response": "Paris again"})
    data = rows(tmp_path / "in.jsonl", items)
    outs = []
    for k in (1, 2, 3):
        out_file = tmp_path / f"part{k}.jsonl"
        code, out, _ = run(
            "grade", rubric_file, "-i", data, "-j", "f:m", "-o", out_file, "--shard", f"{k}/3"
        )
        assert code == 0
        assert json.loads(out)["n"] == len(ids(out_file))
        outs.append(out_file)
    found = [i for path in outs for i in ids(path)]
    assert sorted(found) == sorted(item["id"] for item in items)
    # both tries of s3 are on one shard
    assert sum("s3" in ids(path) for path in outs) == 1
    for k, path in enumerate(outs, 1):
        assert all(shard_of(i, 3) == k for i in ids(path))


def test_shard_with_stream_resume_and_manifest(rubric_file, judge, tmp_path):
    items = [{"id": f"s{n}", "response": "Paris"} for n in range(10)]
    data = rows(tmp_path / "in.jsonl", items)
    out_file = tmp_path / "part.jsonl"
    args = ("grade", rubric_file, "-i", data, "-j", "f:m", "-o", out_file, "--shard", "2/3")
    assert run(*args, "--stream", "--manifest")[0] == 0
    mine = sorted(i for i in (item["id"] for item in items) if shard_of(i, 3) == 2)
    assert sorted(ids(out_file)) == mine
    record = manifest.read(manifest.sidecar(out_file))
    assert record["shard"] == "2/3"
    assert record["options"]["shard"] == "2/3"
    assert record["results"]["samples"] == len(mine)
    judge.clear()
    code, _, err = run(*args, "--stream", "--resume", "--manifest")
    assert code == 0 and not judge
    assert f"{len(mine)} samples in" in err
    judge.clear()
    code, _, err = run(*args, "--resume")
    assert code == 0 and not judge


def test_a_manifest_without_shard_says_nothing_of_it(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}])
    out_file = tmp_path / "out.jsonl"
    assert run("grade", rubric_file, "-i", data, "-j", "f:m", "-o", out_file, "--manifest")[0] == 0
    record = manifest.read(manifest.sidecar(out_file))
    assert "shard" not in record
    assert set(record["options"]) == {
        "grader",
        "judges",
        "parallel",
        "concurrency",
        "on_error",
        "output",
    }


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--shard", "4/3"), "--shard is written K/N"),
        (("--shard", "two"), "--shard is written K/N"),
    ],
)
def test_bad_shards_are_refused(rubric_file, judge, tmp_path, extra, message):
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}])
    code, _, err = run("grade", rubric_file, "-i", data, "-j", "f:m", *extra)
    assert code == 2 and message in err


def test_shard_refuses_a_single_response(rubric_file, judge):
    code, _, err = run("grade", rubric_file, "-r", "Paris", "-j", "f:m", "--shard", "1/2")
    assert code == 2 and "not -r" in err


# merge


def results(path, *items):
    lines = [SampleResult(id=i, score=s).model_dump_json(exclude_none=True) for i, s in items]
    path.write_text("".join(line + "\n" for line in lines))
    return path


def test_merge_keeps_file_order_without_an_input(tmp_path):
    a = results(tmp_path / "a.jsonl", ("x", 1.0), ("y", 0.0))
    b = results(tmp_path / "b.jsonl", ("w", 0.5))
    found = merge([b, a])
    assert [s.id for s in found.report.samples] == ["w", "x", "y"]
    assert found.missing == []


def test_merge_writes_input_order_and_lists_missing_ids(tmp_path):
    a = results(tmp_path / "a.jsonl", ("x", 1.0), ("x", 0.5))
    b = results(tmp_path / "b.jsonl", ("w", 0.5))
    found = merge([a, b], order=["w", "x", "z", "x", "q"])
    assert [(s.id, s.score) for s in found.report.samples] == [
        ("w", 0.5),
        ("x", 1.0),
        ("x", 0.5),
    ]
    assert found.missing == ["z", "q"]


def test_merge_refuses_an_id_in_two_shards(tmp_path):
    a = results(tmp_path / "a.jsonl", ("x", 1.0))
    b = results(tmp_path / "b.jsonl", ("y", 1.0), ("x", 0.0))
    with pytest.raises(ValueError, match=r"'x' is in both .*a\.jsonl and .*b\.jsonl"):
        merge([a, b])


def test_merge_refuses_ids_the_input_lacks(tmp_path):
    a = results(tmp_path / "a.jsonl", ("x", 1.0), ("stray", 1.0))
    with pytest.raises(ValueError, match="'stray', which the input doesn't have"):
        merge([a], order=["x"])
    twice = results(tmp_path / "b.jsonl", ("x", 1.0), ("x", 1.0))
    with pytest.raises(ValueError, match="more often than the input has rows for it, 2 times"):
        merge([twice], order=["x"])


def test_merge_refuses_a_file_given_twice(tmp_path):
    a = results(tmp_path / "a.jsonl", ("x", 1.0))
    with pytest.raises(ValueError, match="given twice"):
        merge([a, tmp_path / "." / "a.jsonl"])
    with pytest.raises(ValueError, match="no shards"):
        merge([])


def test_cli_merge(rubric_file, judge, tmp_path):
    items = [{"id": f"s{n}", "response": "Paris" if n % 3 else "Lyon"} for n in range(9)]
    data = rows(tmp_path / "in.jsonl", items)
    whole = tmp_path / "whole.jsonl"
    assert run("grade", rubric_file, "-i", data, "-j", "f:m", "-o", whole, "--manifest")[0] == 0
    parts = []
    for k in (1, 2):
        part = tmp_path / f"part{k}.jsonl"
        args = ("-o", part, "--shard", f"{k}/2", "--manifest")
        assert run("grade", rubric_file, "-i", data, "-j", "f:m", *args)[0] == 0
        parts.append(part)
    merged = tmp_path / "merged.jsonl"
    code, out, err = run("merge", *parts, "-o", merged, "-i", data, "--manifest")
    assert code == 0, err
    # the same lines as grading the input in one go, in its order
    assert merged.read_text() == whole.read_text()
    single = json.loads(run("grade", rubric_file, "-i", data, "-j", "f:m")[1])
    assert json.loads(out) == single
    record = manifest.read(manifest.sidecar(merged))
    alone = manifest.read(manifest.sidecar(whole))
    assert record["results"] == alone["results"]
    assert record["rubric"] == alone["rubric"]
    assert record["prompts"] == alone["prompts"]
    assert [s["shard"] for s in record["shards"]] == ["1/2", "2/2"]
    assert [s["results"] for s in record["shards"]] == [str(p) for p in parts]
    assert "shard" not in record and "options" not in record


def test_cli_merge_says_which_ids_are_missing(tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": i, "response": "x"} for i in ("a", "b", "c")])
    part = results(tmp_path / "part.jsonl", ("b", 1.0))
    merged = tmp_path / "merged.jsonl"
    code, _, err = run("merge", part, "-o", merged, "-i", data)
    assert code == 1
    assert "2 ids in" in err and "'a', 'c'" in err
    assert ids(merged) == ["b"]


def test_cli_merge_refuses_overlapping_shards(tmp_path):
    a = results(tmp_path / "a.jsonl", ("x", 1.0))
    b = results(tmp_path / "b.jsonl", ("x", 1.0))
    merged = tmp_path / "merged.jsonl"
    code, _, err = run("merge", a, b, "-o", merged)
    assert code == 2 and "each id belongs to one shard" in err
    assert not merged.exists()


def graded(rubric_file, data, tmp_path, name, *extra):
    part = tmp_path / f"{name}.jsonl"
    args = ("grade", rubric_file, "-i", data, "-o", part, "--manifest", *extra)
    assert run(*args)[0] == 0
    return part


def test_merged_manifest_refuses_shards_graded_differently(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(6)])
    one = graded(rubric_file, data, tmp_path, "one", "-j", "f:m", "--shard", "1/2")
    other = graded(rubric_file, data, tmp_path, "other", "-j", "f:other", "--shard", "2/2")
    merged = tmp_path / "merged.jsonl"
    code, _, err = run("merge", one, other, "-o", merged, "--manifest")
    assert code == 2 and "graded with other graders or judges" in err
    assert not merged.exists()
    # without --manifest the results still join
    assert run("merge", one, other, "-o", merged)[0] == 0
    second = ("--shard", "2/2")
    fenced = graded(rubric_file, data, tmp_path, "fenced", "-j", "f:m", "--fence", "nonce", *second)
    assert "other graders or judges" in run("merge", one, fenced, "-o", merged, "--manifest")[2]
    estimator = graded(rubric_file, data, tmp_path, "v1", "-j", "f:m", "--tokens", "v1", *second)
    code, _, err = run("merge", one, estimator, "-o", merged, "--manifest")
    assert code == 2 and "token estimators" in err


def test_merged_manifest_lets_operational_settings_differ(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(6)])
    one = graded(rubric_file, data, tmp_path, "one", "-j", "f:m", "--shard", "1/2")
    two = graded(
        rubric_file, data, tmp_path, "two", "-j", "f:m", "--shard", "2/2", "--concurrency", "1"
    )
    merged = tmp_path / "merged.jsonl"
    assert run("merge", one, two, "-o", merged, "--manifest", tmp_path / "m.json")[0] == 0
    record = manifest.read(tmp_path / "m.json")
    assert "concurrency" not in record["grader"]


def test_merged_manifest_needs_every_shard_manifest(tmp_path):
    a = results(tmp_path / "a.jsonl", ("x", 1.0))
    code, _, err = run("merge", a, "-o", tmp_path / "m.jsonl", "--manifest")
    assert code == 2 and "has none next to it" in err


def test_merge_manifests_checks_rubric_prompts_and_splits(tmp_path):
    base = {
        "rubric": {"fingerprint": "r1"},
        "grader": {"type": "PerCriterion", "concurrency": 4, "judge": {"name": "m"}},
        "prompts": manifest.prompts_fingerprint(),
        "tokens": "v2",
        "started": "2026-12-08T10:00:00+00:00",
        "finished": "2026-12-08T10:05:00+00:00",
    }
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    report = merge([results(a, ("x", 1.0)), results(b, ("y", 0.0))]).report

    def check(first, second):
        return merge_manifests([a, b], report, found=[first, second])

    late = {
        **base,
        "shard": "2/2",
        "started": "2026-12-08T09:00:00+00:00",
        "finished": "2026-12-08T11:00:00+00:00",
    }
    out = check({**base, "shard": "1/2"}, late)
    assert (out["started"], out["finished"]) == (late["started"], late["finished"])
    assert out["results"] == {"samples": 2, "graded": 2, "failed": 0, "incomplete": 0}
    assert out["grader"] == {"type": "PerCriterion", "judge": {"name": "m"}}
    with pytest.raises(ValueError, match="other rubrics"):
        check(base, {**base, "rubric": {"fingerprint": "r2"}})
    with pytest.raises(ValueError, match="other prompts"):
        check(base, {**base, "prompts": "other"})
    with pytest.raises(ValueError, match="other fences"):
        check(base, {**base, "fence": "nonce"})
    with pytest.raises(ValueError, match="splits into 2, 3"):
        check({**base, "shard": "1/2"}, {**base, "shard": "1/3"})
    with pytest.raises(ValueError, match="both shard 1/2"):
        check({**base, "shard": "1/2"}, {**base, "shard": "1/2"})
    # an endpoint and cache counts are how a shard ran, not how it graded
    moved = {**base, "grader": {**base["grader"], "judge": {"name": "m", "endpoint": "http://b"}}}
    check(base, moved)
    assert absent_shards([{"shard": "1/4"}, {"shard": "3/4"}]) == ["2/4", "4/4"]
    assert absent_shards([{}, {}]) == []


# judge pools


class Replica:
    """A judge that waits until released, so calls can be held in flight."""

    def __init__(self, name="m", *, fail=None, identity=None):
        self.name = name
        self.fail = fail
        self.calls = 0
        self.gate = asyncio.Event()
        self.gate.set()
        self.identity = identity or {}

    def cache_identity(self):
        return dict(self.identity)

    async def complete(self, messages, **options):
        self.calls += 1
        await self.gate.wait()
        if self.fail is not None:
            raise self.fail
        return Completion(text=f"from {id(self)}", model=self.name)


def ask():
    return [{"role": "user", "content": "hi"}]


async def test_pool_takes_turns_when_idle():
    replicas = [Replica(), Replica(), Replica()]
    pool = JudgePool(replicas)
    for _ in range(7):
        await pool.complete(ask())
    assert [r.calls for r in replicas] == [3, 2, 2]
    assert pool.calls == [3, 2, 2]
    assert pool.in_flight == [0, 0, 0]


async def test_pool_sends_each_call_to_the_least_busy_replica():
    replicas = [Replica(), Replica(), Replica()]
    pool = JudgePool(replicas)
    replicas[0].gate.clear()
    replicas[1].gate.clear()
    held = [asyncio.create_task(pool.complete(ask())) for _ in range(2)]
    await asyncio.sleep(0)
    assert pool.in_flight == [1, 1, 0]
    # the idle third replica takes the next calls as they come, it is never busier
    await pool.complete(ask())
    await pool.complete(ask())
    assert [r.calls for r in replicas] == [1, 1, 2]
    replicas[0].gate.set()
    replicas[1].gate.set()
    await asyncio.gather(*held)
    assert pool.in_flight == [0, 0, 0]


async def test_pool_breaks_ties_round_robin_among_the_least_busy():
    replicas = [Replica(), Replica(), Replica()]
    pool = JudgePool(replicas)
    replicas[1].gate.clear()
    await pool.complete(ask())  # 0
    held = asyncio.create_task(pool.complete(ask()))  # 1, held
    await asyncio.sleep(0)
    await pool.complete(ask())  # 2
    await pool.complete(ask())  # 0, after 2 and skipping the busy 1
    assert [r.calls for r in replicas] == [2, 1, 1]
    replicas[1].gate.set()
    await held


@pytest.mark.parametrize(
    "error",
    [
        RetryableJudgeError("503 from server"),
        CircuitOpenError("not calling"),
        ConnectionError("refused"),
        httpx.ConnectError("refused"),
    ],
)
async def test_pool_tries_another_replica_once(error, caplog):
    down, up = Replica(fail=error), Replica()
    pool = JudgePool([down, up])
    caplog.set_level("INFO", logger="tessera")
    found = await pool.complete(ask())
    assert found.text == f"from {id(up)}"
    assert (down.calls, up.calls) == (1, 1)
    assert "replica 1 of m failed" in caplog.text
    assert pool.in_flight == [0, 0]


async def test_pool_gives_up_after_one_more_replica():
    first = Replica(fail=RetryableJudgeError("busy"))
    second = Replica(fail=RetryableJudgeError("busy too"))
    third = Replica()
    pool = JudgePool([first, second, third])
    with pytest.raises(RetryableJudgeError, match="busy too"):
        await pool.complete(ask())
    assert (first.calls, second.calls, third.calls) == (1, 1, 0)


@pytest.mark.parametrize(
    "error", [JudgeError("400 bad request"), ContextLengthError("too long"), ValueError("x")]
)
async def test_pool_passes_other_errors_back(error):
    broken, other = Replica(fail=error), Replica()
    pool = JudgePool([broken, other])
    with pytest.raises(type(error)):
        await pool.complete(ask())
    assert other.calls == 0


async def test_a_pool_of_one_raises_the_outage():
    pool = JudgePool([Replica(fail=RetryableJudgeError("down"))])
    with pytest.raises(RetryableJudgeError):
        await pool.complete(ask())


def test_pool_refuses_mixed_models_and_settings():
    with pytest.raises(ValueError, match="replicas of one model, got a, b"):
        JudgePool([Replica("a"), Replica("b")])
    with pytest.raises(ValueError, match="set up differently"):
        JudgePool([Replica(identity={"fold_system": True}), Replica()])
    with pytest.raises(ValueError, match="at least one"):
        JudgePool([])
    with pytest.raises(TypeError, match="not one spec"):
        JudgePool("vllm:m")  # type: ignore[arg-type]
    decided = Replica("jev")
    decided.kind = "decision"
    with pytest.raises(TypeError, match="jev is a decision model"):
        JudgePool([decided])
    # the address may differ, that is the point
    JudgePool([Replica(identity={"base_url": "http://a"}), Replica()])


def test_pool_takes_the_first_replica_name_window_and_identity():
    one = OpenAICompatible("qwen3-4b", base_url="http://gpu1:8000/v1", context_window=4096)
    two = OpenAICompatible("qwen3-4b", base_url="http://gpu2:8000/v1", context_window=8192)
    pool = JudgePool([one, two])
    assert (pool.name, pool.model, pool.context_window, pool.kind) == (
        "qwen3-4b",
        "qwen3-4b",
        4096,
        "chat",
    )
    assert one.cache_identity() == {"base_url": "http://gpu1:8000/v1"}
    assert pool.cache_identity() == {}


def test_pool_cache_keys_equal_the_model_at_its_home_address():
    home = from_spec("vllm:Qwen/Qwen3-4B")
    replicas = [
        from_spec("vllm:Qwen/Qwen3-4B@http://gpu1:8000/v1"),
        from_spec("vllm:Qwen/Qwen3-4B@http://gpu2:8000/v1"),
    ]
    cache = Cache(None)
    pooled, alone = CachedJudge(JudgePool(replicas), cache), CachedJudge(home, cache)
    options = {"temperature": 0.0, "max_tokens": 200}
    assert pooled.key(ask(), options) == alone.key(ask(), options)
    assert pooled.key(ask(), options) == cache_key("Qwen/Qwen3-4B", ask(), options)
    # one replica alone, away from home, keys its own
    assert CachedJudge(replicas[0], cache).key(ask(), options) != alone.key(ask(), options)


async def test_pool_over_http_replicas_fails_over(monkeypatch):
    calls = []

    def handler(name, status):
        def respond(request):
            calls.append(name)
            if status != 200:
                return httpx.Response(status, text="overloaded")
            body = {"choices": [{"message": {"content": "verdict: YES"}}], "model": "m"}
            return httpx.Response(200, json=body)

        return httpx.MockTransport(respond)

    down = OpenAICompatible("m", base_url="http://a/v1", transport=handler("a", 503), max_retries=0)
    up = OpenAICompatible("m", base_url="http://b/v1", transport=handler("b", 200), max_retries=0)
    pool = JudgePool([down, up])
    rubric = Rubric(["Says yes"])
    result = await rubric.grade("yes", grader=PerCriterion(pool))
    assert result.score == 1.0
    assert calls == ["a", "b"]
    await pool.aclose()


def test_spread_makes_one_pool(monkeypatch, tmp_path):
    made = []

    def fake(spec, **_):
        judge = OpenAICompatible("qwen3-4b", base_url=spec.partition("@")[2] or "http://x/v1")
        made.append(judge)
        return judge

    monkeypatch.setattr("tessera.cli.from_spec", fake)
    specs = ["-j", "vllm:qwen3-4b@http://a/v1", "-j", "vllm:qwen3-4b@http://b/v1"]
    cache = tmp_path / "c.sqlite"
    args = build_parser().parse_args(
        ["grade", "r.yaml", "-r", "x", *specs, "--spread", "--max-in-flight", "2"]
    )
    grader = make_grader(args)
    assert isinstance(grader, PerCriterion)
    assert isinstance(grader.judge, JudgePool)
    assert grader.judge.replicas == made
    assert all(j.max_in_flight == 2 for j in made)
    args = build_parser().parse_args(
        ["grade", "r.yaml", "-r", "x", *specs, "--spread", "--cache", str(cache), "-g", "holistic"]
    )
    cached = make_grader(args)
    assert isinstance(cached.judge, CachedJudge)
    assert isinstance(cached.judge.judge, JudgePool)
    described = manifest.describe_judge(cached.judge)
    assert described["type"] == "JudgePool"
    assert [r["endpoint"] for r in described["replicas"]] == ["http://a", "http://b"]
    assert [r["calls"] for r in described["replicas"]] == [0, 0]


def test_spread_refuses_decision_models_and_mixed_models(monkeypatch):
    monkeypatch.setattr("tessera.cli.from_spec", lambda spec, **_: FunctionJudge(str, name=spec))
    parse = build_parser().parse_args
    with pytest.raises(ValueError, match="laya:auto is a decision model"):
        make_grader(parse(["grade", "r", "-r", "x", "-j", "f:m", "-j", "laya:auto", "--spread"]))
    with pytest.raises(ValueError, match="replicas of one model"):
        make_grader(parse(["grade", "r", "-r", "x", "-j", "f:a", "-j", "f:b", "--spread"]))


def test_cli_spread_grades_and_records_it(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(4)])
    out_file = tmp_path / "out.jsonl"
    args = ("grade", rubric_file, "-i", data, "-j", "f:m", "-j", "f:m", "--spread")
    code, out, _ = run(*args, "-o", out_file, "--manifest")
    assert code == 0 and json.loads(out)["mean"] == 1.0
    assert len(judge) == 4
    record = manifest.read(manifest.sidecar(out_file))
    assert record["options"]["spread"] is True
    assert "panel" not in record["options"]
    judged = record["grader"]["judge"]
    assert judged["type"] == "JudgePool"
    assert sum(r["calls"] for r in judged["replicas"]) == 4


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ((), "among the -j judges, pass them"),
        (("-j", "f:m", "-j", "f:m", "--panel", "cascade"), "not a panel, drop --panel"),
    ],
)
def test_cli_spread_needs_judges_and_no_panel(rubric_file, judge, tmp_path, extra, message):
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}])
    code, out, err = run("grade", rubric_file, "-i", data, "--spread", *extra)
    assert code == 2 and message in err and out == ""
    assert judge == []


# a pool compared as the model it pools


class Noted(JudgeWrapper):
    """A wrapper that changes nothing, to see wrappers kept."""


def test_as_replica_takes_a_pool_for_its_first_replica():
    one = OpenAICompatible("qwen3-4b", base_url="http://gpu1:8000/v1", context_window=4096)
    two = OpenAICompatible("qwen3-4b", base_url="http://gpu2:8000/v1", context_window=8192)
    others = [OpenAICompatible("qwen3-4b", base_url=f"http://gpu{n}:8000/v1") for n in (3, 4, 5)]
    small, big = JudgePool([one, two]), JudgePool([*others])
    small.calls = [5, 7]
    model = {"type": "OpenAICompatible", "name": "qwen3-4b", "context_window": 4096}
    assert manifest.as_replica(manifest.describe_judge(small)) == model
    alone = manifest.describe_judge(one)
    assert alone["endpoint"] == "http://gpu1:8000"
    # the model alone differs only by its address, and keeps it
    assert manifest.as_replica(alone) == alone
    assert {k: v for k, v in alone.items() if k != "endpoint"} == model
    assert manifest.as_replica(manifest.describe_judge(big)) == {
        "type": "OpenAICompatible",
        "name": "qwen3-4b",
    }
    # a cache and wrappers around the pool stay around the model
    cached = manifest.describe_judge(CachedJudge(Noted(small), Cache(None)))
    assert manifest.as_replica(cached) == {
        **model,
        "cache": cached["cache"],
        "wrappers": ["Noted"],
    }
    # graders and lists of judges are looked through
    grader = manifest.describe_grader(PerCriterion(small))
    assert manifest.as_replica(grader)["judge"] == model
    assert manifest.as_replica([grader, "x"]) == [manifest.as_replica(grader), "x"]


@pytest.fixture
def servers(monkeypatch):
    """Judges at the address their spec names, each saying yes over http."""

    def respond(request):
        body = {"choices": [{"message": {"content": "verdict: YES"}}], "model": "m"}
        return httpx.Response(200, json=body)

    def fake(spec, **_):
        model, _, url = spec.partition(":")[2].partition("@")
        return OpenAICompatible(model, base_url=url, transport=httpx.MockTransport(respond))

    monkeypatch.setattr("tessera.cli.from_spec", fake)


def on(model, *hosts):
    return [a for host in hosts for a in ("-j", f"vllm:{model}@http://{host}:8000/v1")]


def test_merged_manifest_takes_a_pool_for_its_model(rubric_file, servers, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(9)])
    small = (*on("qwen3-4b", "gpu1", "gpu2"), "--spread")
    big = (*on("qwen3-4b", "gpu3", "gpu4", "gpu5"), "--spread")
    two = graded(rubric_file, data, tmp_path, "two", *small, "--shard", "1/3")
    three = graded(rubric_file, data, tmp_path, "three", *big, "--shard", "2/3")
    alone = graded(rubric_file, data, tmp_path, "alone", *on("qwen3-4b", "gpu6"), "--shard", "3/3")
    pooled = manifest.read(manifest.sidecar(three))["grader"]["judge"]
    assert pooled["type"] == "JudgePool" and len(pooled["replicas"]) == 3
    merged = tmp_path / "merged.jsonl"
    code, _, err = run("merge", two, three, alone, "-i", data, "-o", merged, "--manifest")
    assert code == 0, err
    assert ids(merged) == [f"s{n}" for n in range(9)]
    record = manifest.read(manifest.sidecar(merged))
    assert [s["shard"] for s in record["shards"]] == ["1/3", "2/3", "3/3"]
    # another model is still another judge, pooled or not
    pooled_other = (*on("qwen3-8b", "gpu1", "gpu2"), "--spread")
    other = graded(rubric_file, data, tmp_path, "other", *pooled_other, "--shard", "3/3")
    code, _, err = run("merge", two, three, other, "-o", merged, "--manifest")
    assert code == 2 and "other graders or judges" in err


# --resume and --shard


@pytest.mark.parametrize("stream", [(), ("--stream",)])
def test_resume_refuses_another_shards_results(rubric_file, judge, tmp_path, stream):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(10)])
    out_file = tmp_path / "part.jsonl"

    def grade(out, *extra):
        return run("grade", rubric_file, "-i", data, "-j", "f:m", "-o", out, *stream, *extra)

    assert grade(out_file, "--shard", "1/2", "--manifest")[0] == 0
    before = out_file.read_text()
    side = manifest.sidecar(out_file)
    kept = side.read_text()
    judge.clear()
    for other in (("--shard", "2/2"), ("--shard", "1/3"), ()):
        code, _, err = grade(out_file, *other, "--resume", "--manifest")
        assert code == 2
        this = f"this run is shard {other[1]}" if other else "this run has no --shard"
        assert f"were graded as shard 1/2, says {side}, and {this}. Grade each shard" in err
        assert out_file.read_text() == before and side.read_text() == kept
    assert judge == []
    # a manifest without a shard against a run with one
    whole = tmp_path / "whole.jsonl"
    assert grade(whole, "--manifest")[0] == 0
    judge.clear()
    code, _, err = grade(whole, "--shard", "2/2", "--resume")
    assert code == 2
    assert "were graded without --shard, says" in err and "this run is shard 2/2" in err
    assert judge == []


@pytest.mark.parametrize("stream", [(), ("--stream",)])
def test_resume_without_a_manifest_refuses_ids_outside_the_shard(
    rubric_file, judge, tmp_path, stream
):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(10)])
    out_file = tmp_path / "part.jsonl"
    base = ("grade", rubric_file, "-i", data, "-j", "f:m", "-o", out_file, *stream)
    assert run(*base, "--shard", "1/2")[0] == 0
    before = out_file.read_text()
    first = ids(out_file)[0]
    judge.clear()
    code, _, err = run(*base, "--shard", "2/2", "--resume")
    assert code == 2
    assert f"holds a result for {first!r}, which is not in shard 2/2" in err
    assert out_file.read_text() == before and judge == []


@pytest.mark.parametrize("stream", [(), ("--stream",)])
def test_resume_counts_what_its_shard_already_graded(rubric_file, judge, tmp_path, stream):
    items = [{"id": f"s{n}", "response": "Paris"} for n in range(10)]
    data = rows(tmp_path / "in.jsonl", items)
    out_file = tmp_path / "part.jsonl"
    base = ("grade", rubric_file, "-i", data, "-j", "f:m", "-o", out_file, *stream)
    for manifested in ((), ("--manifest",)):
        assert run(*base, "--shard", "2/2", *manifested)[0] == 0
        mine = ids(out_file)
        # as if the run stopped after two results
        out_file.write_text("".join(out_file.read_text().splitlines(keepends=True)[:2]))
        judge.clear()
        # written with spaces, the shard is the same one
        code, _, err = run(*base, "--shard", " 2/2", "--resume", *manifested)
        assert code == 0, err
        assert "2 samples in" in err and "are already graded" in err
        assert len(judge) == len(mine) - 2
        assert sorted(ids(out_file)) == sorted(mine)


# merge --otel


def otel_traces(path, count):
    """An OTLP file with one agent trace a line, trace ids 1 to ``count``."""

    def span(trace, sid, parent, name, attrs):
        return {
            "traceId": trace,
            "spanId": sid,
            "parentSpanId": parent,
            "name": name,
            "startTimeUnixNano": "1",
            "endTimeUnixNano": "2",
            "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()],
        }

    def said(role, text):
        return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])

    lines = []
    for n in range(1, count + 1):
        trace, root = f"{n:032x}", f"{n:016x}"
        call = {
            "gen_ai.operation.name": "chat",
            "gen_ai.input.messages": said("user", "Capital of France?"),
            "gen_ai.output.messages": said("assistant", "Paris" if n % 2 else "Lyon"),
        }
        agent = {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "a"}
        spans = [
            span(trace, root, "", "invoke_agent a", agent),
            span(trace, f"{root[:-2]}ff", root, "chat m", call),
        ]
        lines.append(json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_cli_merge_otel_puts_traces_in_file_order(rubric_file, judge, tmp_path, capsys):
    traces = otel_traces(tmp_path / "traces.jsonl", 8)
    whole = tmp_path / "whole.jsonl"
    assert run("grade", rubric_file, "--otel", traces, "-j", "f:m", "-o", whole)[0] == 0
    parts = []
    for k in (1, 2):
        part = tmp_path / f"part{k}.jsonl"
        args = ("--otel", traces, "-j", "f:m", "-o", part, "--shard", f"{k}/2", "--manifest")
        assert run("grade", rubric_file, *args)[0] == 0
        parts.append(part)
    # the shards hold other ids than line numbers, so -i can't order them
    merged = tmp_path / "merged.jsonl"
    code, _, err = run("merge", *parts, "-i", traces, "-o", merged)
    assert code == 2 and "which the input doesn't have" in err
    code, out, err = run("merge", *reversed(parts), "--otel", traces, "-o", merged, "--manifest")
    assert code == 0, err
    assert merged.read_text() == whole.read_text()
    assert ids(merged) == [f"{n:032x}" for n in range(1, 9)]
    assert json.loads(out)["n"] == 8
    record = manifest.read(manifest.sidecar(merged))
    assert record["input"]["path"] == str(traces)
    # a missing shard leaves trace ids without a result
    code, _, err = run("merge", parts[0], "--otel", traces, "-o", merged)
    missing = [i for i in (f"{n:032x}" for n in range(1, 9)) if i not in ids(parts[0])]
    assert code == 1
    assert f"{len(missing)} ids in {traces} have no result" in err and repr(missing[0]) in err
    with pytest.raises(SystemExit):
        build_parser().parse_args(["merge", "a", "-i", "b", "--otel", "c", "-o", "m"])
    assert "not allowed with" in capsys.readouterr().err


def test_cli_merge_otel_spans_without_trace_ids(rubric_file, judge, tmp_path):
    traces = otel_traces(tmp_path / "traces.jsonl", 1)
    traces.write_text(traces.read_text().replace(f'"{1:032x}"', '""'))
    part = tmp_path / "part.jsonl"
    args = ("--otel", traces, "-j", "f:m", "-o", part, "--shard", "1/1")
    assert run("grade", rubric_file, *args)[0] == 0
    assert ids(part) == ["1"]
    merged = tmp_path / "merged.jsonl"
    assert run("merge", part, "--otel", traces, "-o", merged)[0] == 0
    assert ids(merged) == ["1"]
