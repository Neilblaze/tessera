import io
import json
import logging
import math

import httpx
import pytest

from tessera import Cascade, FunctionJudge, Jury, Logprob, PerCriterion, Rubric, manifest, observe
from tessera.cache import Cache, CachedJudge
from tessera.cli import main
from tessera.errors import JudgeError
from tessera.judges import OpenAICompatible
from tessera.metrics import PlattScaler
from tessera.runner import Report, evaluate

RUBRIC = Rubric(["Names Paris", "Is polite"])


def yes(messages):
    return "reason: fine\nverdict: YES"


def http_judge(handler, **kwargs):
    return OpenAICompatible(
        "qwen3-4b",
        base_url="http://test/v1",
        transport=httpx.MockTransport(handler),
        api_key="sk-supersecret-key",
        **kwargs,
    )


def reply(content="verdict: YES"):
    return {
        "model": "qwen3-4b",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 4},
    }


def test_tessera_logs_nothing_unless_asked():
    found = logging.getLogger("tessera")
    assert any(isinstance(h, logging.NullHandler) for h in found.handlers)


async def test_usage_counts_calls_tokens_and_models():
    grader = PerCriterion(http_judge(lambda r: httpx.Response(200, json=reply())))
    with observe.track_usage() as usage:
        await grader.grade(RUBRIC, "Paris")
    assert usage.calls == 2
    assert usage.prompt_tokens == 80 and usage.completion_tokens == 8
    assert usage.models["qwen3-4b"].calls == 2
    assert usage.errors == usage.retries == usage.repairs == usage.cache_hits == 0


async def test_no_usage_is_counted_outside_a_block():
    grader = PerCriterion(FunctionJudge(yes))
    await grader.grade(RUBRIC, "Paris")
    assert observe.current() is None


async def test_retries_are_counted_and_logged(caplog):
    answers = [httpx.Response(429, headers={"retry-after": "0"}), httpx.Response(200, json=reply())]
    grader = PerCriterion(http_judge(lambda r: answers.pop(0)))
    caplog.set_level(logging.INFO, logger="tessera")
    with observe.track_usage() as usage:
        await grader.grade(Rubric(["Names Paris"]), "Paris")
    assert usage.retries == 1 and usage.calls == 1
    assert any("retry 1 of" in r.getMessage() for r in caplog.records)
    assert all("supersecret" not in r.getMessage() for r in caplog.records)


async def test_repairs_and_errors_are_counted(caplog):
    replies = iter(["no idea", "verdict: YES"])
    grader = PerCriterion(FunctionJudge(lambda m: next(replies)))
    caplog.set_level(logging.INFO, logger="tessera")
    with observe.track_usage() as usage:
        await grader.grade(Rubric(["Names Paris"]), "Paris")
    assert usage.calls == 2 and usage.repairs == 1
    assert any("asking function again" in r.getMessage() for r in caplog.records)

    def broken(messages):
        raise JudgeError("server down")

    with observe.track_usage() as usage:
        result = await PerCriterion(FunctionJudge(broken)).grade(Rubric(["Names Paris"]), "x")
    assert result.criteria[0].error.startswith("judge failed")
    assert usage.errors == 1 and usage.calls == 0
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_cache_hits_cost_nothing():
    judge = CachedJudge(FunctionJudge(yes, name="fn"), Cache(None))
    grader = PerCriterion(judge)
    await grader.grade(RUBRIC, "Paris")
    with observe.track_usage() as usage:
        await grader.grade(RUBRIC, "Paris")
    assert usage.cache_hits == 2 and usage.calls == 0
    assert usage.cache_hit_rate == 1.0


async def test_usage_follows_tasks_a_panel_starts():
    jury = Jury([FunctionJudge(yes, name="a"), FunctionJudge(yes, name="b")])
    with observe.track_usage() as usage:
        await jury.grade(RUBRIC, "Paris")
    assert usage.calls == 4
    assert set(usage.models) == {"a", "b"}


async def test_evaluate_keeps_usage_per_sample_only_when_asked(tmp_path):
    samples = [{"id": "1", "response": "Paris"}, {"id": "2", "response": "Rome"}]
    grader = PerCriterion(FunctionJudge(yes))
    plain = await evaluate(samples, grader, rubric=RUBRIC)
    assert plain.usage() is None
    plain.to_jsonl(tmp_path / "plain.jsonl")
    assert '"usage"' not in (tmp_path / "plain.jsonl").read_text()

    counted = await evaluate(samples, grader, rubric=RUBRIC, usage=True)
    assert [s.usage.calls for s in counted.samples] == [2, 2]
    total = counted.usage()
    assert total["calls"] == 4 and total["samples"] == 2
    assert total["models"]["function"]["calls"] == 4
    counted.to_jsonl(tmp_path / "counted.jsonl")
    back = [json.loads(line) for line in (tmp_path / "counted.jsonl").open()]
    assert back[0]["usage"]["calls"] == 2


async def test_a_failed_sample_keeps_the_calls_it_made():
    def broken(messages):
        raise KeyError("boom")

    report = await evaluate(
        [{"id": "1", "response": "x"}],
        PerCriterion(FunctionJudge(broken)),
        rubric=RUBRIC,
        usage=True,
    )
    assert report.samples[0].error.startswith("unexpected error")
    assert report.samples[0].usage.errors == 2


def test_rubric_fingerprint_follows_what_changes_a_grade():
    a = Rubric(["Names Paris", "Is polite"], name="one")
    b = Rubric(["Names Paris", "Is polite"], name="two", description="same criteria")
    c = Rubric([{"requirement": "Names Paris", "weight": 2}, "Is polite"])
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


def test_fingerprint_tells_function_checks_apart():
    from tessera.criterion import Criterion

    def is_short(text):
        return len(text) < 10

    def is_long(text):
        return len(text) > 100

    short = Rubric([Criterion(requirement="Length is right", id="len", check=is_short)])
    long = Rubric([Criterion(requirement="Length is right", id="len", check=is_long)])
    again = Rubric([Criterion(requirement="Length is right", id="len", check=is_short)])
    assert short.fingerprint() != long.fingerprint()
    assert short.fingerprint() == again.fingerprint()


def test_prompts_fingerprint_is_stable():
    assert manifest.prompts_fingerprint() == manifest.prompts_fingerprint()


def test_prompts_fingerprint_is_pinned():
    # resume and report compare this across runs. change it only along with a
    # CHANGELOG line saying which prompts changed
    plain = "479a4a03f0959b5f7ab65983c20168c36a3f1c94fd5e7b6ecb78db9f4e195c8c"
    assert manifest.prompts_fingerprint() == plain
    assert manifest.prompts_fingerprint(fence="plain") == plain
    assert manifest.prompts_fingerprint(fence="nonce") != plain


def test_prompts_from_041_count_as_the_same():
    # 0.4.1 sent the same prompts, only blame gained WINDOW_USER after it
    old = "1b55f17125400cb7596fa588e7ba81959cf3ed82683976268a2d002b398e1d71"
    now = manifest.prompts_fingerprint()
    assert old != now
    assert manifest.same_prompts(old, now) and manifest.same_prompts(now, old)
    assert manifest.same_prompts(old, old) and manifest.same_prompts(now, now)
    assert not manifest.same_prompts(old, manifest.prompts_fingerprint(fence="nonce"))
    assert not manifest.same_prompts(old, "0" * 64)
    assert not manifest.same_prompts("0" * 64, now)
    assert not manifest.same_prompts(old, ["x"])


def test_manifest_says_the_fence_only_when_on(monkeypatch):
    monkeypatch.delenv("TESSERA_FENCE", raising=False)
    plain = manifest.build(grader=PerCriterion(FunctionJudge(yes, name="a")), rubric=RUBRIC)
    assert "fence" not in plain and "fence" not in plain["grader"]
    assert plain["prompts"] == manifest.prompts_fingerprint()
    jury = Jury([FunctionJudge(yes, name="a"), FunctionJudge(yes, name="b")], fence="nonce")
    fenced = manifest.build(grader=jury, rubric=RUBRIC)
    assert fenced["fence"] == "nonce"
    assert fenced["prompts"] == manifest.prompts_fingerprint(fence="nonce")
    assert fenced["grader"]["fence"] == "nonce"
    assert [m["fence"] for m in fenced["grader"]["members"]] == ["nonce", "nonce"]


def test_manifest_holds_no_secrets():
    judge = OpenAICompatible(
        "m", base_url="http://user:pw@gpu-box:8000/v1?token=abc", api_key="sk-supersecret-key"
    )
    found = manifest.build(grader=PerCriterion(judge), rubric=RUBRIC)
    text = json.dumps(found)
    assert "supersecret" not in text and ":pw@" not in text and "token=abc" not in text
    assert found["grader"]["judge"]["endpoint"] == "http://gpu-box:8000"
    assert found["rubric"]["fingerprint"] == RUBRIC.fingerprint()


def test_manifest_describes_panels():
    jury = Jury([FunctionJudge(yes, name="a"), FunctionJudge(yes, name="b")], method="mean")
    found = manifest.describe_grader(jury)
    assert found["type"] == "Jury" and found["method"] == "mean"
    assert [m["judge"]["name"] for m in found["members"]] == ["a", "b"]


def test_manifest_records_calibration_settings_only_when_set():
    a, b = FunctionJudge(yes, name="a"), FunctionJudge(yes, name="b")
    plain = manifest.describe_grader(Cascade([Logprob(a), b]))
    assert plain["thresholds"] == [0.75]
    assert not {"abstain", "escalate_unscored", "calibrator"} & set(plain)
    assert "calibrator" not in plain["members"][0]

    def my_calibrator(p):
        return p

    cascade = Cascade(
        [Logprob(a, calibrator=PlattScaler(a=0.5, b=1.0)), Logprob(b, calibrator=my_calibrator), b],
        threshold=[math.inf, 0.9],
        abstain=0.8,
        escalate_unscored=True,
    )
    found = manifest.describe_grader(cascade)
    assert found["thresholds"] == [None, 0.9]
    assert found["abstain"] == 0.8 and found["escalate_unscored"] is True
    first, second, _ = found["members"]
    assert first["calibrator"] == {"type": "PlattScaler", "a": 0.5, "b": 1.0}
    assert second["calibrator"]["type"].endswith("my_calibrator")

    def strict(name):
        raise ValueError(f"{name} is not json")

    built = manifest.build(grader=Cascade([a, b], threshold=math.inf, abstain=math.inf))
    text = json.dumps(built, default=str)
    again = json.loads(text, parse_constant=strict)
    assert again["grader"]["thresholds"] == [None] and again["grader"]["abstain"] is None


def test_git_state_reads_files(tmp_path):
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "packed-refs").write_text("# pack-refs\nabc123 refs/heads/main\n")
    assert manifest.git_state(tmp_path / "sub") == {"branch": "main", "commit": "abc123"}
    (git / "refs" / "heads" / "main").write_text("def456\n")
    assert manifest.git_state(tmp_path)["commit"] == "def456"


def test_git_state_outside_a_repository(tmp_path):
    assert manifest.git_state(tmp_path) is None


@pytest.fixture
def judged(monkeypatch, tmp_path):
    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(yes, name=spec))
    rubric = tmp_path / "r.yaml"
    rubric.write_text("criteria:\n  - Names Paris\n")
    data = tmp_path / "in.jsonl"
    data.write_text('{"id": "a", "response": "Paris"}\n{"id": "b", "response": "Rome"}\n')
    return rubric, data


def test_cli_usage_and_manifest(judged, tmp_path):
    rubric, data = judged
    out = io.StringIO()
    target = tmp_path / "out.jsonl"
    args = ["grade", str(rubric), "-i", str(data), "-j", "x:y", "-o", str(target)]
    assert main([*args, "--usage", "--manifest"], out=out) == 0
    summary = json.loads(out.getvalue())
    assert summary["usage"]["calls"] == 2
    record = json.loads(manifest.sidecar(target).read_text())
    assert record["results"]["graded"] == 2
    assert record["input"]["sha256"] == manifest.file_fingerprint(data)
    assert record["options"]["judges"] == ["x:y"]


def test_cli_leaves_output_alone_without_the_flags(judged, tmp_path):
    rubric, data = judged
    out = io.StringIO()
    target = tmp_path / "out.jsonl"
    assert (
        main(["grade", str(rubric), "-i", str(data), "-j", "x:y", "-o", str(target)], out=out) == 0
    )
    assert "usage" not in json.loads(out.getvalue())
    assert '"usage"' not in target.read_text()
    assert not manifest.sidecar(target).exists()


def test_cli_manifest_needs_somewhere_to_go(judged, capsys):
    rubric, _ = judged
    assert main(["grade", str(rubric), "-r", "Paris", "-j", "x:y", "--manifest"]) == 2
    assert "--manifest needs a path" in capsys.readouterr().err


def test_cli_verbose_logs_to_stderr(judged, capsys):
    rubric, _ = judged
    assert main(["grade", str(rubric), "-r", "Paris", "-j", "x:y", "--debug", "--usage"]) == 0
    captured = capsys.readouterr()
    assert "tessera.judge DEBUG: x:y answered" in captured.err
    assert "usage 1 calls" in captured.out
    # the handler goes away again
    assert not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.NullHandler)
        for h in logging.getLogger("tessera").handlers
    )


def test_summarise_percentiles():
    found = [observe.Usage(seconds=s) for s in (1.0, 2.0, 3.0, 4.0)]
    total = observe.summarise([*found, None])
    assert total["samples"] == 4
    assert total["sample_seconds_p50"] == 2.5 and total["sample_seconds_p95"] == 4.0
    assert observe.summarise([None]) is None
    assert Report(samples=[]).usage() is None
