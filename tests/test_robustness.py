import io
import json
import os
import stat

import httpx
import pytest

from tessera import FunctionJudge, Ollama, OpenAICompatible, PerCriterion, Rubric
from tessera.cli import main
from tessera.errors import JudgeError
from tessera.runner import Report, Sample, SampleResult, evaluate

RUBRIC = Rubric(["Says hi"])


# one bad sample costs that sample, not the run


async def test_a_judge_that_throws_fails_only_its_sample():
    def fn(messages):
        if "boom" in messages[-1]["content"]:
            raise IndexError("list index out of range")
        return "verdict: YES"

    samples = [Sample(id="a", response="hi"), Sample(id="b", response="boom")]
    report = await evaluate(samples, PerCriterion(FunctionJudge(fn)), rubric=RUBRIC)
    assert [s.score for s in report.samples] == [1.0, None]
    assert report.samples[1].error == "IndexError: list index out of range"
    with pytest.raises(IndexError):
        await evaluate(samples, PerCriterion(FunctionJudge(fn)), rubric=RUBRIC, fail_fast=True)


# replies that aren't the shape the api promises


def openai_with(body) -> OpenAICompatible:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(200, text=body, headers={"content-type": "application/json"})
        return httpx.Response(200, json=body)

    return OpenAICompatible(
        "m", base_url="http://test/v1", transport=httpx.MockTransport(handler), max_retries=0
    )


MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "body",
    [
        [1, 2, 3],
        "just a string",
        {"choices": ["text"]},
        {"choices": [{"message": "text"}]},
        {"choices": [{"message": {"content": "x"}}], "usage": [1]},
        "[" * 100_000 + "]" * 100_000,
    ],
)
async def test_odd_shapes_are_judge_errors(body):
    if isinstance(body, str) and not body.startswith("["):
        body = json.dumps(body)
    with pytest.raises(JudgeError):
        await openai_with(body).complete(MESSAGES)


async def test_content_parts_are_joined():
    parts = [{"type": "text", "text": "verdict: "}, {"type": "text", "text": "YES"}]
    found = await openai_with({"choices": [{"message": {"content": parts}}]}).complete(MESSAGES)
    assert found.text == "verdict: YES"


async def test_unreadable_probabilities_count_as_none():
    logprobs = {"content": [{"token": "YES", "logprob": "high"}]}
    body = {"choices": [{"message": {"content": "YES"}, "logprobs": logprobs}]}
    found = await openai_with(body).complete(MESSAGES)
    assert found.text == "YES" and found.top_logprobs is None
    body = {"choices": [{"message": {"content": "YES"}, "logprobs": {"content": ["YES"]}}]}
    assert (await openai_with(body).complete(MESSAGES)).top_logprobs is None


async def test_ollama_odd_message_is_a_judge_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": "hi", "done": True})

    judge = Ollama("m", transport=httpx.MockTransport(handler), max_retries=0)
    with pytest.raises(JudgeError, match="shape"):
        await judge.complete(MESSAGES)


# the command line


def test_unexpected_errors_exit_2(tmp_path, monkeypatch, capsys):
    rubric = tmp_path / "r.yaml"
    rubric.write_text("criteria: [Says hi]\n")

    def explode(spec, **_):
        raise RuntimeError("something odd")

    monkeypatch.setattr("tessera.cli.from_spec", explode)
    out = io.StringIO()
    assert main(["grade", str(rubric), "-r", "hi", "-j", "x:y"], out=out) == 2
    err = capsys.readouterr().err
    assert "unexpected error, RuntimeError: something odd" in err and "--traceback" in err
    assert main(["grade", str(rubric), "-r", "hi", "-j", "x:y", "--traceback"], out=out) == 2
    assert "Traceback (most recent call last)" in capsys.readouterr().err
    assert main(["--traceback", "grade", str(rubric), "-r", "hi", "-j", "x:y"], out=out) == 2
    assert "Traceback (most recent call last)" in capsys.readouterr().err


# writing results


def test_jsonl_is_replaced_whole(tmp_path, monkeypatch):
    path = tmp_path / "run.jsonl"
    path.write_text("old\n")
    if os.name == "posix":
        path.chmod(0o640)
    report = Report(samples=[SampleResult(id="a", score=1.0), SampleResult(id="b", score=0.5)])
    report.to_jsonl(path)
    assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == ["a", "b"]
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640

    def broken(self, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(SampleResult, "model_dump_json", broken)
    with pytest.raises(RuntimeError):
        report.to_jsonl(path)
    assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == ["a", "b"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.jsonl"]
