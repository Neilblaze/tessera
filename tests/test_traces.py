"""Grading straight from traces, grade --otel, and writing exports after grading."""

import contextlib
import io
import json
import os

import pytest

from tessera import FunctionJudge, manifest
from tessera.agents.otel import load_otel, load_traces, trace_samples
from tessera.cli import main
from tessera.runner import SampleResult

FIRST = "0af7651916cd43dd8448eb211c80319c"
SECOND = "4bf92f3577b34da6a3ce929d0e0e4736"
ROOT_1, ROOT_2 = "b7ad6b7169203331", "00f067aa0ba902b7"

RUBRIC = """
criteria:
  - requirement: Gives the weather in Oslo
  - check: {type: length, max: 40}
"""


def attr(key, value):
    return {"key": key, "value": {"stringValue": value}}


def span(trace, sid, parent, name, start, attrs):
    return {
        "traceId": trace,
        "spanId": sid,
        "parentSpanId": parent or "",
        "name": name,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(start + 1),
        "attributes": [attr(k, v) for k, v in attrs.items()],
    }


def parts(role, text):
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])


def agent_trace(trace, root, reply, start=1):
    """An agent span with one chat call under it, the question and its reply."""
    agent = {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "forecaster"}
    call = {
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": parts("user", "Weather in Oslo?"),
        "gen_ai.output.messages": parts("assistant", reply),
    }
    return [
        span(trace, root, None, "invoke_agent forecaster", start, agent),
        span(trace, f"{root[:-2]}ff", root, "chat qwen3", start + 1, call),
    ]


def otlp(spans):
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


@pytest.fixture
def traces(tmp_path):
    path = tmp_path / "traces.json"
    spans = agent_trace(FIRST, ROOT_1, "4C and rain in Oslo.") + agent_trace(
        SECOND, ROOT_2, "No idea.", start=10
    )
    path.write_text(json.dumps(otlp(spans)))
    return path


@pytest.fixture
def rubric_file(tmp_path):
    path = tmp_path / "rubric.yaml"
    path.write_text(RUBRIC)
    return path


@pytest.fixture
def judge(monkeypatch):
    """A judge that says yes when the run it sees mentions rain, and counts its calls."""
    asked = []

    def fn(messages):
        text = messages[-1]["content"]
        asked.append(text)
        return "verdict: YES" if "rain" in text else "verdict: NO"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fn, name=spec))
    return asked


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv], out=out)
    return code, out.getvalue(), err.getvalue()


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_load_traces_gives_the_runs_load_otel_gives(traces):
    found = load_traces(str(traces))
    assert [t.trace_id for t in found] == [FIRST, SECOND]
    assert [t.span_id for t in found] == [ROOT_1, ROOT_2]
    runs = load_otel(str(traces))
    assert [t.run for t in found] == runs


def test_load_traces_reads_one_trace_as_load_otel_does(tmp_path):
    path = tmp_path / "one.json"
    path.write_text(json.dumps(otlp(agent_trace(FIRST, ROOT_1, "4C and rain."))))
    (found,) = load_traces(str(path), turns="count")
    assert found.run == load_otel(str(path), turns="count")
    assert (found.trace_id, found.span_id) == (FIRST, ROOT_1)


def test_root_span_only_when_there_is_one(tmp_path):
    # two spans at the top of one trace, so the run has no one root to link to
    spans = agent_trace(FIRST, ROOT_1, "a") + agent_trace(FIRST, ROOT_2, "b", start=10)
    path = tmp_path / "two_roots.json"
    path.write_text(json.dumps(otlp(spans)))
    (found,) = load_traces(str(path))
    assert found.trace_id == FIRST and found.span_id is None
    # a parent that isn't in the file still leaves its child at the top
    orphan = agent_trace(FIRST, ROOT_1, "a")
    orphan[0]["parentSpanId"] = "1111111111111111"
    path.write_text(json.dumps(otlp(orphan)))
    assert load_traces(str(path))[0].span_id == ROOT_1


def test_trace_samples_carry_the_ids(traces):
    samples = trace_samples(str(traces), task="Oslo weather")
    assert [s.id for s in samples] == [FIRST, SECOND]
    assert samples[0].metadata == {"trace_id": FIRST, "span_id": ROOT_1}
    assert samples[0].trajectory is not None
    assert samples[0].trajectory.task == "Oslo weather"
    assert samples[0].trajectory.answer == "4C and rain in Oslo."


def test_spans_without_a_trace_id_are_numbered(tmp_path):
    path = tmp_path / "plain.json"
    data = otlp(agent_trace("", ROOT_1, "4C and rain."))
    path.write_text(json.dumps(data))
    (sample,) = trace_samples(str(path))
    assert sample.id == "1"
    assert sample.metadata == {"span_id": ROOT_1}


def test_a_file_without_spans_is_refused(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"resourceSpans": []}))
    with pytest.raises(ValueError, match="holds no spans"):
        load_traces(str(path))


def test_grade_otel(rubric_file, traces, judge, tmp_path):
    out_file = tmp_path / "graded.jsonl"
    code, out, _ = run("grade", rubric_file, "--otel", traces, "-j", "f:m", "-o", out_file)
    assert code == 0
    summary = json.loads(out)
    assert (summary["n"], summary["graded"], summary["mean"]) == (2, 2, 0.75)
    found = [SampleResult.model_validate(row) for row in lines(out_file)]
    assert [r.id for r in found] == [FIRST, SECOND]
    assert found[0].metadata == {"trace_id": FIRST, "span_id": ROOT_1}
    assert found[1].metadata == {"trace_id": SECOND, "span_id": ROOT_2}
    assert [r.score for r in found] == [1.0, 0.5]
    # graded as agent runs, step by step
    assert any("[2] assistant (forecaster): 4C and rain" in asked for asked in judge)


def test_grade_otel_takes_the_question_and_turns(rubric_file, traces, judge):
    code, *_ = run("grade", rubric_file, "--otel", traces, "-j", "f:m", "-q", "Is it wet?")
    assert code == 0
    assert all("Is it wet?" in asked for asked in judge)
    assert run("grade", rubric_file, "--otel", traces, "-j", "f:m", "--turns", "count")[0] == 0


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("-i", "x.jsonl"), "not allowed with argument"),
        (("-r", "hi"), "not allowed with argument"),
        (("--trajectories",), "drop --trajectories"),
        (("--stream", "-o", "o.jsonl"), "drop --stream"),
    ],
)
def test_grade_otel_refuses(rubric_file, traces, judge, extra, message):
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.suppress(SystemExit):
        code = main(["grade", str(rubric_file), "--otel", str(traces), "-j", "f:m", *extra])
        assert code == 2
    assert message in err.getvalue()


def test_turns_needs_otel(rubric_file, judge, tmp_path):
    data = tmp_path / "in.jsonl"
    data.write_text('{"id": "a", "response": "rain"}\n')
    code, _, err = run("grade", rubric_file, "-i", data, "-j", "f:m", "--turns", "count")
    assert code == 2 and "--turns says how to read --otel traces" in err


def test_grade_otel_resume(rubric_file, traces, judge, tmp_path):
    out_file = tmp_path / "graded.jsonl"
    args = ("grade", rubric_file, "--otel", traces, "-j", "f:m", "-o", out_file, "--manifest")
    assert run(*args)[0] == 0
    first = out_file.read_text()
    record = manifest.read(manifest.sidecar(out_file))
    assert record["input"] == {"path": str(traces), "sha256": manifest.file_fingerprint(traces)}
    assert record["options"]["otel"] == str(traces)
    judge.clear()
    code, _, err = run(*args, "--resume")
    assert code == 0
    assert "2 samples in" in err and not judge
    assert out_file.read_text() == first


def test_empty_traces_are_noted(rubric_file, judge, tmp_path):
    path = tmp_path / "nothing.json"
    plain = span(FIRST, ROOT_1, None, "invoke_agent x", 1, {"gen_ai.operation.name": "x"})
    path.write_text(json.dumps(otlp([plain])))
    code, _, err = run("grade", rubric_file, "--otel", path, "-j", "f:m")
    assert code == 0
    assert "1 of 1 traces in" in err and "graded as empty runs" in err


@pytest.mark.parametrize("to", ["otel", "phoenix", "langfuse"])
def test_export_after_grading_is_what_export_writes(rubric_file, traces, judge, tmp_path, to):
    out_file = tmp_path / "graded.jsonl"
    after = tmp_path / f"after.{to}.jsonl"
    code, _, err = run(
        "grade",
        rubric_file,
        "--otel",
        traces,
        "-j",
        "f:m",
        "-o",
        out_file,
        "--export",
        to,
        "--export-output",
        after,
    )
    assert code == 0
    assert f"to {after}" in err
    alone = tmp_path / f"alone.{to}.jsonl"
    assert run("export", out_file, "--to", to, "-o", alone)[0] == 0
    assert after.read_bytes() == alone.read_bytes()


def test_export_links_each_record_to_its_trace_and_root_span(rubric_file, traces, judge, tmp_path):
    events, notes, scores = (tmp_path / f"{n}.jsonl" for n in ("otel", "phoenix", "langfuse"))
    base = ("grade", rubric_file, "--otel", traces, "-j", "f:m")
    for to, target in (("otel", events), ("phoenix", notes), ("langfuse", scores)):
        assert run(*base, "--export", to, "--export-output", target)[0] == 0
    linked = [
        {(r["traceId"], r["spanId"]) for r in doc["resourceLogs"][0]["scopeLogs"][0]["logRecords"]}
        for doc in lines(events)
    ]
    assert linked == [{(FIRST, ROOT_1)}, {(SECOND, ROOT_2)}]
    phoenix = lines(notes)
    assert {(a["span_id"], a["identifier"]) for a in phoenix if a["name"] == "tessera"} == {
        (ROOT_1, FIRST),
        (ROOT_2, SECOND),
    }
    langfuse = lines(scores)
    whole = [s for s in langfuse if s["name"] == "tessera"]
    assert {(s["traceId"], s["observationId"], s["value"]) for s in whole} == {
        (FIRST, ROOT_1, 1.0),
        (SECOND, ROOT_2, 0.5),
    }


def test_export_after_grading_an_input_file(rubric_file, judge, tmp_path):
    data = tmp_path / "in.jsonl"
    rows = [
        {"id": "a", "response": "rain", "trace_id": FIRST, "span_id": ROOT_1},
        {"id": "b", "response": "sun"},
    ]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    target = tmp_path / "scores.jsonl"
    args = ("grade", rubric_file, "-i", data, "-j", "f:m", "--export", "langfuse")
    code, out, err = run(*args, "--export-output", target)
    # graded fine, the summary is the same as without --export
    assert code == 0
    assert json.loads(out) == json.loads(run("grade", rubric_file, "-i", data, "-j", "f:m")[1])
    assert "1 samples had no usable trace id and were left out" in err
    assert {s["traceId"] for s in lines(target)} == {FIRST}


def test_export_after_streaming_reads_back_the_results(rubric_file, judge, tmp_path):
    data = tmp_path / "in.jsonl"
    data.write_text(json.dumps({"id": "a", "response": "rain", "trace_id": FIRST}) + "\n")
    out_file, target = tmp_path / "graded.jsonl", tmp_path / "events.jsonl"
    args = ("grade", rubric_file, "-i", data, "-j", "f:m", "--stream", "--export", "otel")
    assert run(*args, "-o", out_file, "--export-output", target)[0] == 0
    alone = tmp_path / "alone.jsonl"
    run("export", out_file, "--to", "otel", "-o", alone)
    assert target.read_bytes() == alone.read_bytes()
    code, _, err = run(*args, "--export-output", target)
    assert code == 2 and "--export with --stream reads the results back from -o" in err


def test_export_that_writes_nothing_exits_1(rubric_file, judge, tmp_path):
    data = tmp_path / "in.jsonl"
    data.write_text('{"id": "a", "response": "rain"}\n')
    target = tmp_path / "notes.jsonl"
    args = ("grade", rubric_file, "-i", data, "-j", "f:m", "--export", "phoenix")
    code, _, err = run(*args, "--export-output", target)
    assert code == 1
    assert "wrote 0 annotations for 1 samples" in err
    assert target.read_text() == ""


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--export", "otel"), "--export needs --export-output"),
        (("--export-output", "x.jsonl"), "pass --export too"),
    ],
)
def test_export_needs_both_flags(rubric_file, judge, tmp_path, extra, message):
    data = tmp_path / "in.jsonl"
    data.write_text('{"id": "a", "response": "rain"}\n')
    code, _, err = run("grade", rubric_file, "-i", data, "-j", "f:m", *extra)
    assert code == 2 and message in err


def test_export_refuses_a_single_response(rubric_file, judge, tmp_path):
    target = tmp_path / "x.jsonl"
    args = ("grade", rubric_file, "-r", "rain", "-j", "f:m", "--export", "otel")
    code, _, err = run(*args, "--export-output", target)
    assert code == 2 and "not -r" in err
    assert not os.path.exists(target)
