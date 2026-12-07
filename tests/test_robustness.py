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
    assert report.samples[1].error == "unexpected error, IndexError: list index out of range"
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


def test_jsonl_writes_through_links_and_shared_files(tmp_path):
    report = Report(samples=[SampleResult(id="a", score=1.0)])
    (tmp_path / "run1.jsonl").write_text("old\n")
    link = tmp_path / "latest.jsonl"
    link.symlink_to("run1.jsonl")
    report.to_jsonl(link)
    assert link.is_symlink()
    assert json.loads((tmp_path / "run1.jsonl").read_text())["id"] == "a"
    (tmp_path / "h1.jsonl").write_text("old\n")
    os.link(tmp_path / "h1.jsonl", tmp_path / "h2.jsonl")
    report.to_jsonl(tmp_path / "h1.jsonl")
    assert json.loads((tmp_path / "h2.jsonl").read_text())["id"] == "a"


@pytest.mark.skipif(os.name != "posix", reason="needs a fifo")
def test_jsonl_writes_into_a_pipe(tmp_path):
    import threading

    fifo = tmp_path / "out"
    os.mkfifo(fifo)
    got = []
    reader = threading.Thread(target=lambda: got.append(fifo.read_text()))
    reader.start()
    Report(samples=[SampleResult(id="a", score=1.0)]).to_jsonl(fifo)
    reader.join(5)
    assert json.loads(got[0])["id"] == "a"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file modes")
def test_jsonl_in_a_folder_it_cannot_add_to(tmp_path):
    folder = tmp_path / "ro"
    folder.mkdir()
    (folder / "run.jsonl").write_text("old\n")
    folder.chmod(0o555)
    try:
        Report(samples=[SampleResult(id="a", score=1.0)]).to_jsonl(folder / "run.jsonl")
        assert json.loads((folder / "run.jsonl").read_text())["id"] == "a"
    finally:
        folder.chmod(0o755)


def test_an_unexpected_error_still_fails_the_command(tmp_path, monkeypatch, capsys):
    rubric = tmp_path / "r.yaml"
    rubric.write_text("criteria: [Says hi]\n")
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"id": "a", "response": "hi"}\n{"id": "b", "response": "boom"}\n')

    def fn(messages):
        if "boom" in messages[-1]["content"]:
            raise IndexError("list index out of range")
        return "verdict: YES"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec, **_: FunctionJudge(fn))
    out = tmp_path / "out.jsonl"
    code = main(["grade", str(rubric), "-i", str(rows), "-j", "x:y", "-o", str(out)])
    assert code == 2
    err = capsys.readouterr().err
    assert "1 of 2 samples stopped on an error tessera didn't expect" in err
    assert "'b' with IndexError: list index out of range" in err
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["a", "b"]
