import contextlib
import io
import json

import pytest

from tessera import FunctionJudge, PerCriterion, Rubric, manifest
from tessera.cli import main
from tessera.errors import JudgeError
from tessera.runner import (
    Report,
    Sample,
    SampleResult,
    Tally,
    evaluate,
    iter_samples,
    load_results,
    load_samples,
    stream,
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
    """A judge that fails for responses holding DOWN and counts what it was asked."""
    asked = []

    def fn(messages):
        text = messages[-1]["content"]
        asked.append(text)
        if "DOWN" in text:
            raise JudgeError("server down")
        return "verdict: YES" if "Paris" in text else "verdict: NO"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fn, name=spec))
    return asked


def run(*argv):
    out = io.StringIO()
    code = main(list(argv), out=out)
    return code, out.getvalue()


def rows(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    return path


def test_iter_samples_reads_as_it_goes(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text('{"id": "a", "response": "x"}\n{"id": "b", "response": "y"}\nnot json\n')
    found = iter_samples(path)
    assert next(found).id == "a"
    assert next(found).id == "b"
    with pytest.raises(ValueError, match="line 3"):
        next(found)


async def test_stream_reads_an_iterator_lazily():
    pulled = []

    def samples():
        for n in range(3):
            pulled.append(n)
            yield Sample(id=str(n), response="Paris")
        raise ValueError("bad row")

    grader = PerCriterion(FunctionJudge(lambda m: "verdict: YES"))
    got = []
    with pytest.raises(ValueError, match="bad row"):
        found = stream(samples(), grader, rubric=Rubric(["x"]), parallel=1, lazy=True)
        async for result in found:
            got.append(result.id)
    assert got == ["0", "1", "2"]


async def test_stream_reads_a_generator_whole_first_by_default():
    calls = []

    def fn(messages):
        calls.append(1)
        return "verdict: YES"

    def samples():
        yield Sample(id="a", response="Paris")
        yield {"id": "b"}

    got = []
    with pytest.raises(ValueError, match="no 'response'"):
        async for result in stream(
            samples(), PerCriterion(FunctionJudge(fn)), rubric=Rubric(["x"])
        ):
            got.append(result)
    # as in 0.4, a bad row stops the run before any judge call
    assert got == [] and calls == []


async def test_stream_checks_a_list_before_grading():
    grader = PerCriterion(FunctionJudge(lambda m: "verdict: YES"))
    items = [Sample(id="a", response="x"), Sample(id="b", response="y")]
    got = []
    with pytest.raises(ValueError, match="no rubric"):
        async for result in stream(items, grader):
            got.append(result)
    assert got == []


def test_trajectory_rows(tmp_path):
    run_ = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    path = rows(
        tmp_path / "in.jsonl", [{"id": "a", "trajectory": run_}, {"id": "b", "response": "r"}]
    )
    a, b = load_samples(path, trajectory_key="trajectory")
    assert a.trajectory is not None and a.trajectory.answer == "yo"
    assert a.response == "" and "trajectory" not in a.metadata
    assert b.trajectory is None and b.response == "r"
    # without the key a row needs its response, as before
    with pytest.raises(ValueError, match="no 'response' field"):
        load_samples(path)
    rows(path, [{"id": "c"}])
    with pytest.raises(ValueError, match="'response' or 'trajectory'"):
        load_samples(path, trajectory_key="trajectory")


async def test_evaluate_grades_agent_runs():
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "verdict: YES"

    run_ = {"messages": [{"role": "user", "content": "refund 4417"}]}
    sample = Sample(id="a", trajectory=load_run(run_))
    report = await evaluate([sample], PerCriterion(FunctionJudge(fn)), rubric=Rubric(["helps"]))
    assert report.samples[0].score == 1.0
    assert "[1] user: refund 4417" in seen[0]


def load_run(data):
    from tessera.agents import from_any

    return from_any(data)


def test_sample_takes_only_a_trajectory_it_was_given():
    run_ = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    # a reference run kept next to the answer is ignored, as 0.4 did
    with pytest.warns(FutureWarning, match="ignores a 'trajectory'"):
        sample = Sample(id="a", response="Paris", trajectory=run_)
    assert sample.trajectory is None and sample.response == "Paris"
    with pytest.raises(ValueError, match="needs a response"):
        Sample(id="a", trajectory=[{"role": "user", "content": "hi"}])
    # a sample with nothing to grade is refused, as it was
    with pytest.raises(ValueError, match="needs a response"):
        Sample(id="a", text="typo for response")
    assert Sample(id="a", trajectory=load_run(run_)).trajectory.answer == "yo"


def test_load_results_skips_a_cut_line(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text(
        '{"id": "a", "score": null, "error": "down"}\n'
        '{"id": "a", "score": 0.5}\n'
        '{"id": "b", "score": 1.0}\n'
        '{"id": "c", "sco'
    )
    found = load_results(path)
    assert sorted(found) == ["a", "b"]
    assert found["a"].score == 0.5
    path.write_text('{"id": "a", "score": 1.0}\nnot json\n{"id": "b", "score": 1.0}\n')
    with pytest.raises(ValueError, match="line 2"):
        load_results(path)


async def test_tally_matches_the_report():
    def fn(messages):
        text = messages[-1]["content"]
        if "DOWN" in text:
            raise JudgeError("server down")
        return "verdict: YES" if "Paris" in text else "verdict: NO"

    rubric = Rubric(
        ["Names Paris", {"requirement": "Short", "check": {"type": "length", "max": 3}}]
    )
    samples = [
        Sample(id=str(n), response=text)
        for n, text in enumerate(["Paris", "Rome is lovely", "DOWN", "Paris again", "Oslo"])
    ]
    report = await evaluate(samples, PerCriterion(FunctionJudge(fn)), rubric=rubric, usage=True)
    tally = Tally(min_coverage=1.0)
    for result in report.samples:
        tally.add(result)
    want, got = report.summary(), tally.summary()
    for key in ("n", "graded", "failed", "incomplete", "critical_unknown"):
        assert got[key] == want[key]
    for key in ("mean", "stdev", "mean_coverage"):
        assert got[key] == pytest.approx(want[key])
    assert got["ci95"][0] <= got["mean"] <= got["ci95"][1]
    assert tally.outcomes() == manifest.outcomes(report)
    assert tally.usage() == report.usage()
    assert tally.short == 1


def test_resume_grades_only_what_is_missing(rubric_file, judge, tmp_path):
    data = rows(
        tmp_path / "in.jsonl",
        [{"id": f"s{n}", "response": "DOWN" if n == 2 else "Paris"} for n in range(4)],
    )
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    code, _ = run(*args, "--manifest")
    assert code == 0
    # the check still scored it, but its judged criterion went ungraded
    assert load_results(out_file)["s2"].result.coverage < 1
    # the server is back, and s2 is the only one left to grade
    rows(data, [{"id": f"s{n}", "response": "Paris"} for n in range(4)])
    judge.clear()
    code, out = run(*args, "--resume")
    assert code == 0
    assert len(judge) == 1
    lines = [json.loads(line) for line in out_file.read_text().splitlines()]
    assert [line["id"] for line in lines] == ["s0", "s1", "s2", "s3"]
    assert all(line["score"] == 1.0 for line in lines)
    assert json.loads(out)["graded"] == 4


def test_resume_refuses_another_rubric(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}])
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, "--manifest")[0] == 0
    rubric_file.write_text(RUBRIC.replace("max: 20", "max: 30"))
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert run(*args, "--resume")[0] == 2
    assert "another rubric" in err.getvalue()


@pytest.mark.parametrize(
    ("before", "now"), [(["--fence", "nonce"], []), ([], ["--fence", "nonce"])]
)
def test_resume_refuses_another_fence(rubric_file, judge, tmp_path, monkeypatch, before, now):
    monkeypatch.delenv("TESSERA_FENCE", raising=False)
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}])
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, *before, "--manifest")[0] == 0
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert run(*args, *now, "--resume")[0] == 2
    assert "graded with fence" in err.getvalue() and "--fence" in err.getvalue()
    # the same fence picks up where it left off
    assert run(*args, *before, "--resume")[0] == 0


def test_resume_notes_changed_prompts(rubric_file, judge, tmp_path, monkeypatch):
    monkeypatch.delenv("TESSERA_FENCE", raising=False)
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}])
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, "--manifest")[0] == 0
    kept = manifest.sidecar(out_file)
    found = json.loads(kept.read_text())
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert run(*args, "--resume")[0] == 0
    assert "prompt templates changed" not in err.getvalue()
    # 0.4.1 wrote another value for the same prompts
    v041 = "1b55f17125400cb7596fa588e7ba81959cf3ed82683976268a2d002b398e1d71"
    kept.write_text(json.dumps({**found, "prompts": v041}))
    with contextlib.redirect_stderr(err):
        assert run(*args, "--resume")[0] == 0
    assert "prompt templates changed" not in err.getvalue()
    # as if a tessera with other templates wrote it
    kept.write_text(json.dumps({**found, "prompts": "0" * 64}))
    with contextlib.redirect_stderr(err):
        assert run(*args, "--resume")[0] == 0
    assert "prompt templates changed" in err.getvalue()


def test_resume_needs_an_output(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}])
    assert run("grade", str(rubric_file), "-i", str(data), "-j", "f:m", "--resume")[0] == 2


def test_resume_refuses_repeated_ids(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "Paris"}] * 2)
    out_file = tmp_path / "out.jsonl"
    rows(out_file, [{"id": "a", "score": 1.0}])
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, "--resume")[0] == 2


def test_stream_mode(rubric_file, judge, tmp_path):
    data = rows(
        tmp_path / "in.jsonl",
        [{"id": f"s{n}", "response": "DOWN" if n == 3 else "Paris"} for n in range(6)],
    )
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    code, out = run(*args, "--stream", "--manifest", "--usage")
    summary = json.loads(out)
    assert code == 0
    assert summary["n"] == 6
    assert summary["incomplete"] == 1
    assert (summary["usage"]["calls"], summary["usage"]["errors"]) == (5, 1)
    assert sorted(json.loads(x)["id"] for x in out_file.read_text().splitlines()) == [
        f"s{n}" for n in range(6)
    ]
    found = manifest.read(manifest.sidecar(out_file))
    assert found["results"]["samples"] == 6
    assert found["options"]["stream"] is True
    # and it picks up where it stopped like any run, trying the ungraded one again
    judge.clear()
    code, out = run(*args, "--stream", "--resume")
    assert len(judge) == 1 and "DOWN" in judge[0]
    assert json.loads(out)["n"] == 6
    assert load_results(out_file)["s3"].result.coverage < 1
    # the old line for s3 went, so a report doesn't take it for a second try
    ids = [json.loads(x)["id"] for x in out_file.read_text().splitlines()]
    assert sorted(ids) == [f"s{n}" for n in range(6)]


def test_stream_mode_coverage_and_judges(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "response": "DOWN"}])
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "--stream"]
    assert run(*args, "--min-coverage", "1")[0] == 1
    own = {"criteria": [{"requirement": "judged"}]}
    rows(data, [{"id": "a", "response": "x", "rubric": own}])
    assert run("grade", str(rubric_file), "-i", str(data), "--stream")[0] == 2


def test_cli_trajectories(rubric_file, judge, tmp_path):
    chat = [{"role": "user", "content": "capital?"}, {"role": "assistant", "content": "Paris"}]
    data = rows(tmp_path / "in.jsonl", [{"id": "a", "trajectory": {"messages": chat}}])
    code, out = run("grade", str(rubric_file), "-i", str(data), "-j", "f:m", "--trajectories")
    assert code == 0
    assert json.loads(out)["mean"] == 1.0
    assert "[2] assistant: Paris" in judge[0]


def test_resume_writes_in_input_order(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(3)])
    out_file = tmp_path / "out.jsonl"
    rows(out_file, [{"id": "s1", "score": 1.0}])
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, "--resume")[0] == 0
    report = Report(samples=[SampleResult.model_validate_json(x) for x in out_file.open()])
    assert [s.id for s in report.samples] == ["s0", "s1", "s2"]


@pytest.fixture
def crashing_judge(monkeypatch):
    """A judge that raises something tessera doesn't expect for responses holding BOOM."""
    asked = []

    def fn(messages):
        text = messages[-1]["content"]
        asked.append(text)
        if "BOOM" in text:
            raise RuntimeError("reply nobody expected")
        return "verdict: YES"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fn, name=spec))
    return asked


@pytest.mark.parametrize("mode", [[], ["--stream"]])
def test_resume_reads_a_file_with_a_sample_that_failed(rubric_file, crashing_judge, tmp_path, mode):
    data = rows(
        tmp_path / "in.jsonl", [{"id": "s0", "response": "Paris"}, {"id": "s1", "response": "BOOM"}]
    )
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file), *mode]
    with contextlib.redirect_stderr(io.StringIO()):
        assert run(*args)[0] == 2
    # the line for the failed sample has no score at all
    failed = [json.loads(x) for x in out_file.read_text().splitlines() if "s1" in x]
    assert "score" not in failed[0]
    assert load_results(out_file)["s1"].score is None
    rows(data, [{"id": "s0", "response": "Paris"}, {"id": "s1", "response": "Paris"}])
    crashing_judge.clear()
    code, out = run(*args, "--resume")
    assert code == 0
    assert len(crashing_judge) == 1
    assert json.loads(out)["graded"] == 2


def test_resume_never_appends_onto_a_line_cut_short(rubric_file, judge, tmp_path):
    data = rows(tmp_path / "in.jsonl", [{"id": f"s{n}", "response": "Paris"} for n in range(3)])
    out_file = tmp_path / "out.jsonl"
    out_file.write_text('{"id": "s0", "score": 1.0}\n{"id": "s1", "sco')
    from tessera.cli import _end_cleanly

    _end_cleanly(out_file)
    assert out_file.read_text() == '{"id": "s0", "score": 1.0}\n'
    # a whole last line with no newline is kept and gets one
    out_file.write_text('{"id": "s0", "score": 1.0}\n{"id": "s1", "score": 1.0}')
    _end_cleanly(out_file)
    assert out_file.read_text().endswith('"score": 1.0}\n')
    assert sorted(load_results(out_file)) == ["s0", "s1"]
    out_file.write_text('{"id": "s0", "score": 1.0}\n{"id": "s1", "sco')
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, "--resume")[0] == 0
    assert [json.loads(x)["id"] for x in out_file.read_text().splitlines()] == ["s0", "s1", "s2"]


def test_stream_resume_refuses_repeated_ids_before_touching_the_output(
    rubric_file, judge, tmp_path
):
    data = rows(
        tmp_path / "in.jsonl",
        [{"id": "q1", "response": "Paris"}] * 2 + [{"id": "q2", "response": "Paris"}] * 2,
    )
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, "--stream")[0] == 0
    before = out_file.read_text()
    assert len(before.splitlines()) == 4
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert run(*args, "--stream", "--resume")[0] == 2
    assert "ids repeat" in err.getvalue()
    assert out_file.read_text() == before
