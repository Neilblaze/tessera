import base64
import copy
import io
import json
import re
import socket
import subprocess
import sys

import pytest
from test_snapshots import check_snapshot

from tessera import (
    Criterion,
    CriterionResult,
    FunctionJudge,
    GradeResult,
    PerCriterion,
    Rubric,
    Verdict,
    __version__,
)
from tessera.agents import Step, Trajectory, from_otel, load_otel
from tessera.agents.blame import Blame
from tessera.agents.steps import StepReport, StepVerdict
from tessera.checks import Length
from tessera.cli import main
from tessera.export import (
    EVENT_NAME,
    Evaluation,
    Link,
    blame_evaluation,
    evaluations,
    link_of,
    span_id,
    step_evaluations,
    to_langfuse,
    to_otel,
    to_phoenix,
    trace_id,
    try_numbers,
    write_jsonl,
)
from tessera.graders.base import assemble, run_check
from tessera.graders.jury import Jury
from tessera.runner import Report, SampleResult

TRACE = "5b8efff798038103d269b633813fc60c"
SPAN = "eee19b7ec3c1b174"
OTHER = "a1b2c3d4e5f60718"
TIME = 1_765_000_000_123_456_789


def b64(hex_id: str) -> str:
    return base64.b64encode(bytes.fromhex(hex_id)).decode()


@pytest.mark.parametrize(
    ("value", "trace", "span"),
    [
        (TRACE, TRACE, None),
        (SPAN, None, SPAN),
        ("0x" + TRACE.upper(), TRACE, None),
        ("0X" + SPAN.upper(), None, SPAN),
        (b64(TRACE), TRACE, None),
        (b64(SPAN), None, SPAN),
        (b64("00112233445566778899aabb"), None, None),
        ("12345678901234567890", None, None),
        ("0" * 32, None, None),
        ("0x" + "0" * 16, None, None),
        ("", None, None),
        ("not an id", None, None),
        (int(SPAN, 16), None, None),
        (None, None, None),
    ],
)
def test_ids(value, trace, span):
    assert trace_id(value) == trace
    assert span_id(value) == span


def test_link_normalises_what_it_is_given():
    assert Link("0x" + TRACE.upper(), b64(SPAN)) == Link(TRACE, SPAN)
    assert Link("t1", "0x01") == Link()
    found = link_of({"context": {"trace_id": TRACE, "span_id": SPAN}})
    assert found == Link(TRACE, SPAN)
    assert link_of({"context.trace_id": TRACE, "spanId": SPAN}) == Link(TRACE, SPAN)
    assert link_of({"tid": TRACE}, trace_keys=("tid",)) == Link(TRACE)


# ---------------------------------------------------------------------------
# a fixed report covering every kind of criterion result


def full_result() -> GradeResult:
    results = [
        CriterionResult.from_verdict(
            Criterion("Names Paris", weight=3, critical=True), Verdict.MET, "says Paris"
        ),
        CriterionResult.from_verdict(Criterion("Cites a source"), Verdict.UNMET, "no source"),
        CriterionResult.from_verdict(
            Criterion("Converts units", allow_na=True), Verdict.NA, "no units"
        ),
        CriterionResult.failure(Criterion("Stays polite"), "judge failed, server down", attempts=3),
        CriterionResult.from_verdict(
            Criterion("Invents a number", weight=-2), Verdict.MET, "says 42%"
        ).model_copy(update={"span": (3, 9)}),
        CriterionResult.from_level(
            Criterion("Explains well", scale={"low": 1, "high": 5}), 4, "clear"
        ),
        run_check(Criterion(check=Length(max=20)), "Paris."),
        CriterionResult.failure(
            Criterion("Custom check", id="custom"), "check raised ValueError('x')", attempts=0
        ),
    ]
    return assemble(results)


def report() -> Report:
    found = full_result()
    small = assemble([CriterionResult.from_verdict(Criterion("Names Paris"), Verdict.MET, "ok")])
    return Report(
        samples=[
            SampleResult(
                id="both",
                score=found.score,
                result=found,
                metadata={"trace_id": "0x" + TRACE.upper(), "span_id": b64(SPAN)},
            ),
            SampleResult(
                id="trace-only", score=small.score, result=small, metadata={"traceId": TRACE}
            ),
            SampleResult(
                id="not-graded",
                error="judge failed, server down",
                metadata={"trace_id": TRACE, "span_id": OTHER},
            ),
            SampleResult(id="no-ids", score=small.score, result=small),
        ]
    )


def pinned(request: dict) -> dict:
    # the scope carries tessera's version, which the snapshot shouldn't
    out = copy.deepcopy(request)
    for logs in out["resourceLogs"]:
        for scope in logs["scopeLogs"]:
            assert scope["scope"].pop("version") == __version__
    return out


def test_export_snapshot():
    found = evaluations(report(), threshold=0.5)
    quiet = evaluations(report(), reasons=False, criteria=False)
    check_snapshot(
        "export",
        {
            "evaluations": found,
            "evaluations/no_reasons": quiet,
            "otel": pinned(to_otel(found, time_unix_nano=TIME)),
            "phoenix": to_phoenix(found),
            "langfuse": to_langfuse(found, timestamp="2026-12-08T10:00:00Z", environment="ci"),
        },
    )


def test_values_and_labels():
    by_name = {e.name: e for e in evaluations(report().samples[0])}
    assert (by_name["tessera"].value, by_name["tessera"].label) == (full_result().score, None)
    assert (by_name["tessera.names-paris"].value, by_name["tessera.names-paris"].label) == (
        1.0,
        "pass",
    )
    # a penalty that was found counts against the response
    penalty = by_name["tessera.invents-a-number"]
    assert (penalty.value, penalty.label) == (1.0, "fail")
    assert penalty.attributes["tessera.steps"] == "3-9"
    assert by_name["tessera.converts-units"].label == "na"
    assert by_name["tessera.converts-units"].value is None
    failed = by_name["tessera.stays-polite"]
    assert (failed.value, failed.label, failed.error) == (None, None, "judge_error")
    assert failed.explanation == "judge failed, server down"
    assert by_name["tessera.custom"].error == "check_error"
    assert by_name["tessera.custom"].annotator == "CODE"
    assert by_name["tessera.at-most-20-words"].annotator == "CODE"
    assert by_name["tessera.names-paris"].annotator == "LLM"
    assert by_name["tessera.explains-well"].value == 0.75
    ungraded = evaluations(report().samples[2])
    assert len(ungraded) == 1
    assert (ungraded[0].error, ungraded[0].value) == ("not_graded", None)
    assert all(e.explanation is None for e in evaluations(report(), reasons=False))


def test_a_grade_result_links_where_told():
    found = evaluations(full_result(), link=Link(TRACE, SPAN), criteria=False, threshold=0.9)
    assert found == [
        Evaluation(
            "tessera",
            value=full_result().score,
            label="fail",
            link=Link(TRACE, SPAN),
            attributes={
                "tessera.coverage": full_result().coverage,
                "tessera.gated": False,
                "tessera.critical_unknown": False,
                "tessera.truncated": False,
            },
        )
    ]
    assert evaluations(full_result(), criteria=False)[0].link == Link()


_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")


def test_otel_shape():
    request = to_otel(evaluations(report()), time_unix_nano=TIME)
    logs = request["resourceLogs"][0]
    assert logs["resource"]["attributes"] == [
        {"key": "service.name", "value": {"stringValue": "tessera"}}
    ]
    scope = logs["scopeLogs"][0]
    assert scope["scope"] == {"name": "tessera", "version": __version__}
    for record in scope["logRecords"]:
        assert record["eventName"] == EVENT_NAME
        assert record["timeUnixNano"] == str(TIME)
        attrs = {a["key"]: a["value"] for a in record["attributes"]}
        assert "stringValue" in attrs["gen_ai.evaluation.name"]
        if "gen_ai.evaluation.score.value" in attrs:
            assert list(attrs["gen_ai.evaluation.score.value"]) == ["doubleValue"]
        else:
            assert "error.type" in attrs or attrs.get("gen_ai.evaluation.score.label") == {
                "stringValue": "na"
            }
        if "traceId" in record:
            assert _HEX32.match(record["traceId"])
        if "spanId" in record:
            assert _HEX16.match(record["spanId"])
            assert "traceId" in record
    json.dumps(request, allow_nan=False)


def test_phoenix_shape():
    found = evaluations(report())
    items = to_phoenix(found)
    # the sample without ids has two records, both left out
    assert len(items) == len(found) - 2
    for item in items:
        assert item["name"] and item["annotator_kind"] in ("LLM", "CODE")
        assert ("span_id" in item) != ("trace_id" in item)
        assert set(item["result"]) == {"label", "score", "explanation"}
        if item["result"]["label"] == "error":
            assert item["result"]["score"] is None
            assert item["metadata"]["error.type"] in ("judge_error", "check_error", "not_graded")
    spans = {i["span_id"] for i in items if "span_id" in i}
    assert spans == {SPAN, OTHER}
    assert {i["trace_id"] for i in items if "trace_id" in i} == {TRACE}
    # each sample's annotations are its own, after any identifier given
    assert [i["identifier"] for i in items if i["name"] == "tessera"] == [
        "both",
        "trace-only",
        "not-graded",
    ]
    assert {i["identifier"] for i in to_phoenix(found, identifier="run-7")} == {
        "run-7:both",
        "run-7:trace-only",
        "run-7:not-graded",
    }


def test_langfuse_shape():
    found = evaluations(report())
    items = to_langfuse(found)
    assert items == to_langfuse(evaluations(report()))
    for item in items:
        assert item["name"]
        assert isinstance(item["value"], float)
        assert item["traceId"] == TRACE
        assert item["dataType"] == "NUMERIC"
        assert re.match(r"^tessera-[0-9a-f]{32}$", item["id"])
        assert "timestamp" not in item and "environment" not in item
    # no value or no trace means no score, and every score gets its own id
    scored = [e for e in found if e.value is not None and e.link.trace_id is not None]
    assert [i["name"] for i in items] == [e.name for e in scored]
    assert len({i["id"] for i in items}) == len(items)
    assert (
        next(i for i in items if i["name"] == "tessera.invents-a-number")["metadata"]["label"]
        == "fail"
    )


async def test_annotator_follows_the_error_kind():
    def down(messages):
        raise ConnectionError("server down")

    jurors = [PerCriterion(FunctionJudge(down, name=n)) for n in ("j1", "j2")]
    result = await Jury(jurors, quorum=1).grade(Rubric(["Names Paris"]), "Paris.")
    # every juror failed before a call got through, so no attempt was counted
    assert (result.criteria[0].verdict, result.criteria[0].attempts) == (Verdict.ERROR, 0)
    found = evaluations(result, link=Link(TRACE))[1]
    assert (found.error, found.annotator) == ("judge_error", "LLM")
    assert to_phoenix([found])[0]["annotator_kind"] == "LLM"
    by_name = {e.name: e for e in evaluations(report().samples[0])}
    assert (by_name["tessera.custom"].error, by_name["tessera.custom"].annotator) == (
        "check_error",
        "CODE",
    )
    assert by_name["tessera.stays-polite"].annotator == "LLM"


def tries_report() -> Report:
    """Three tries of ``a`` and one ``b``, all on the same span."""
    scores = [("a", 1.0), ("a", 0.0), ("b", 0.5), ("a", 0.5)]
    return Report(
        samples=[
            SampleResult(id=i, score=v, metadata={"trace_id": TRACE, "span_id": SPAN})
            for i, v in scores
        ]
    )


def test_every_row_keeps_its_own_records():
    samples = tries_report().samples
    assert try_numbers(samples) == [1, 2, None, 3]
    found = evaluations(tries_report())
    assert [e.attributes.get("tessera.try") for e in found] == [1, 2, None, 3]
    # one sample at a time, as the command line reads a file, gives the same records
    tries = try_numbers(samples)
    one_by_one = [
        e for s, n in zip(samples, tries, strict=True) for e in evaluations(s, try_number=n)
    ]
    assert one_by_one == found
    scores = to_langfuse(found)
    assert len({x["id"] for x in scores}) == 4
    assert to_langfuse(evaluations(tries_report())) == scores
    annotations = to_phoenix(found)
    assert [x["identifier"] for x in annotations] == ["a", "a#2", "b", "a#3"]
    # the first try reads as a single one would, so adding tries keeps its records
    single = evaluations(samples[0])
    assert to_langfuse(single)[0]["id"] == scores[0]["id"]
    assert to_phoenix(single)[0]["identifier"] == "a"
    # records that are no sample's keep the identifier given
    plain = evaluations(full_result(), link=Link(TRACE, SPAN), criteria=False)
    assert to_phoenix(plain, identifier="run-7")[0]["identifier"] == "run-7"
    assert to_phoenix(plain)[0]["identifier"] == ""


def test_write_jsonl(tmp_path):
    target = tmp_path / "out.jsonl"
    count = write_jsonl(target, to_phoenix(evaluations(report())))
    lines = target.read_text().splitlines()
    assert count == len(lines) > 0
    assert json.loads(lines[0])["name"] == "tessera"


# ---------------------------------------------------------------------------
# agent runs, steps and blame


def otlp_span(sid, name, start, attrs, *, trace=TRACE):
    return {
        "traceId": trace,
        "spanId": sid,
        "name": name,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(start + 5),
        "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()],
    }


def chat_span(sid, start, inputs, outputs):
    return otlp_span(
        sid,
        "chat m",
        start,
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.input.messages": json.dumps(inputs),
            "gen_ai.output.messages": json.dumps(outputs),
        },
    )


def text(role, content):
    return {"role": role, "parts": [{"type": "text", "content": content}]}


def two_reply_run() -> Trajectory:
    """One model call whose reply came as two assistant messages, then a second call."""
    ask = text("user", "Book Lisbon")
    first = [text("assistant", "Looking."), text("assistant", "Booking TP1234.")]
    spans = [
        chat_span(SPAN, 10, [ask], first),
        chat_span(OTHER, 20, [ask, *first, text("user", "ok?")], [text("assistant", "Done.")]),
    ]
    return from_otel({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})


SDK = """{
    "name": "chat qwen3",
    "context": {"trace_id": "0xTRACE", "span_id": "0xSPAN", "trace_state": "[]"},
    "start_time": "2026-12-07T18:23:11.403810Z",
    "end_time": "2026-12-07T18:23:11.453810123Z",
    "attributes": {"gen_ai.operation.name": "chat"},
    "events": [
        {"name": "gen_ai.content.prompt", "timestamp": "2026-12-07T18:23:11.403825Z",
         "attributes": {"gen_ai.prompt": "[{\\"role\\": \\"user\\", \\"content\\": \\"hi\\"}]"}},
        {"name": "gen_ai.content.completion", "timestamp": "2026-12-07T18:23:11.403833Z",
         "attributes": {"gen_ai.completion":
            "[{\\"role\\": \\"assistant\\", \\"content\\": \\"hello\\"}]"}}
    ]
}
""".replace("TRACE", TRACE.upper()).replace("SPAN", SPAN)


def test_links_from_traces_read_the_same(tmp_path):
    run = two_reply_run()
    assert link_of(run) == Link(TRACE)
    assert link_of(run.steps[1]) == Link(TRACE, SPAN)
    path = tmp_path / "spans.txt"
    path.write_text(SDK)
    sdk = load_otel(str(path))
    assert sdk.metadata["trace_id"] == "0x" + TRACE.upper()
    assert link_of(sdk) == Link(TRACE)
    assert link_of(sdk.steps[-1]) == Link(TRACE, SPAN)
    # a run without trace_id in its metadata takes the one its steps share
    bare = Trajectory(steps=run.steps)
    assert link_of(bare) == Link(TRACE)
    mixed = Trajectory(steps=[*run.steps, Step(role="user", metadata={"trace_id": "f" * 32})])
    assert link_of(mixed) == Link()


def test_step_records_are_one_per_span():
    run = two_reply_run()
    shared = [i for i, s in enumerate(run.steps, 1) if s.metadata.get("span_id") == SPAN]
    later = [i for i, s in enumerate(run.steps, 1) if s.metadata.get("span_id") == OTHER]
    assert [run.steps[i - 1].role for i in shared] == ["user", "assistant", "assistant"]
    first, second = shared[1:]
    report = StepReport(
        verdicts=[
            StepVerdict(first, True, "fine"),
            StepVerdict(second, False, "pricier flight"),
            StepVerdict(later[-1], None, error="judge failed, server down"),
        ]
    )
    found = step_evaluations(report, run)
    assert [(e.link, e.label, e.value, e.error) for e in found] == [
        (Link(TRACE, SPAN), "bad", 0.5, None),
        (Link(TRACE, OTHER), None, None, "judge_error"),
    ]
    assert found[0].explanation == "pricier flight"
    assert found[0].attributes["tessera.steps"] == f"{first},{second}"
    assert found[1].explanation == "judge failed, server down"
    assert step_evaluations(report, run, reasons=False)[0].explanation is None


def test_blame_records_go_on_the_blamed_span():
    run = two_reply_run()
    step = max(i for i, s in enumerate(run.steps, 1) if s.metadata.get("span_id") == SPAN)
    found = blame_evaluation(
        Blame(step, "booker", "booked the pricier flight", "hybrid", 3, 3, 3, (step, 2)), run
    )
    assert found.link == Link(TRACE, SPAN)
    assert (found.value, found.label) == (1.0, "decisive_mistake")
    assert found.explanation == "booked the pricier flight"
    assert found.attributes == {
        "tessera.blame.method": "hybrid",
        "tessera.step": step,
        "tessera.blame.guessed": False,
        "tessera.agent": "booker",
        "tessera.blame.candidates": f"{step},2",
    }
    assert blame_evaluation(Blame(None, None, "no step", "step_by_step", 4, 4, 0), run) is None


# ---------------------------------------------------------------------------
# the command line


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("export opened a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def run(*argv):
    out = io.StringIO()
    code = main(list(argv), out=out)
    return code, out.getvalue()


@pytest.fixture
def results(tmp_path):
    path = tmp_path / "graded.jsonl"
    report().to_jsonl(path)
    return path


@pytest.mark.parametrize("fmt", ["otel", "phoenix", "langfuse"])
def test_cli_export(fmt, results, tmp_path, capsys, no_network):
    target = tmp_path / f"{fmt}.jsonl"
    code, _ = run("export", str(results), "--to", fmt, "-o", str(target), "--name", "capitals")
    assert code == 0
    first = target.read_bytes()
    assert run("export", str(results), "--to", fmt, "-o", str(target), "--name", "capitals")[0] == 0
    assert target.read_bytes() == first
    lines = [json.loads(x) for x in first.decode().splitlines()]
    err = capsys.readouterr().err
    if fmt == "otel":
        # one request per sample, linked or not
        assert len(lines) == 4
        assert "wrote 14 events for 4 samples, 1 of them with no usable trace id" in err
    elif fmt == "phoenix":
        assert len(lines) == 12
        assert {x["name"] for x in lines} >= {"capitals", "capitals.names-paris"}
        assert "1 samples had no usable trace or span id" in err
    else:
        assert all(x["timestamp"].endswith("Z") for x in lines)
        assert "1 samples had no usable trace id" in err
        assert "records with no value" in err
    _, out = run("export", str(results), "--to", fmt, "--name", "capitals")
    assert out.encode() == first


def test_cli_export_flags(results, tmp_path):
    _, out = run("export", str(results), "--to", "phoenix", "--no-criteria", "--no-reasons")
    lines = [json.loads(x) for x in out.splitlines()]
    assert {x["name"] for x in lines} == {"tessera"}
    assert all(x["result"]["explanation"] in (None, "not_graded") for x in lines)
    _, out = run("export", str(results), "--to", "phoenix", "--threshold", "0.6", "--no-criteria")
    labels = {json.loads(x)["result"]["label"] for x in out.splitlines()}
    assert labels == {"pass", "fail", "error"}
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"id": "a", "score": 1.0, "metadata": {"tid": TRACE}}) + "\n")
    assert run("export", str(rows), "--to", "langfuse")[0] == 1
    code, out = run("export", str(rows), "--to", "langfuse", "--trace-key", "tid")
    assert code == 0
    assert json.loads(out)["traceId"] == TRACE
    assert run("export", str(results), "--to", "otel", "--threshold", "2")[0] == 2


@pytest.mark.parametrize("fmt", ["phoenix", "langfuse"])
def test_cli_export_with_nothing_linked(fmt, tmp_path, capsys, no_network):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"id": "a", "score": 1.0, "metadata": {"trace_id": "t1"}}) + "\n")
    code, out = run("export", str(rows), "--to", fmt)
    assert code == 1
    assert out == ""
    assert "wrote 0" in capsys.readouterr().err


def distinct(fmt: str, lines: list[dict]) -> int:
    """How many records the store would keep, going by what it updates on."""
    if fmt == "langfuse":
        return len({x["id"] for x in lines})
    if fmt == "phoenix":
        return len(
            {(x["name"], x.get("span_id"), x.get("trace_id"), x["identifier"]) for x in lines}
        )
    return len(lines)


@pytest.mark.parametrize("fmt", ["langfuse", "phoenix"])
def test_cli_export_keeps_samples_on_one_trace_apart(fmt, tmp_path):
    rows = tmp_path / "rows.jsonl"
    row = {"id": "turn-1", "score": 1.0, "metadata": {"trace_id": TRACE}}
    rows.write_text(json.dumps(row) + "\n" + json.dumps({**row, "id": "turn-2"}) + "\n")
    code, out = run("export", str(rows), "--to", fmt, "--no-criteria")
    assert code == 0
    lines = [json.loads(x) for x in out.splitlines()]
    assert len(lines) == distinct(fmt, lines) == 2
    assert run("export", str(rows), "--to", fmt, "--no-criteria")[1] == out


# the tries of a repeated id need run_export to pass try_number to evaluations
needs_tries = pytest.mark.xfail(strict=True, reason="run_export does not number the tries yet")


@pytest.mark.parametrize(
    "fmt",
    [
        "otel",
        pytest.param("langfuse", marks=needs_tries),
        pytest.param("phoenix", marks=needs_tries),
    ],
)
def test_cli_export_keeps_repeated_ids(fmt, tmp_path, capsys):
    rows = tmp_path / "rows.jsonl"
    row = {"id": "a", "score": 1.0, "metadata": {"trace_id": TRACE}}
    found = [row, {**row, "score": 0.0}, {**row, "id": "b"}]
    rows.write_text("".join(json.dumps(r) + "\n" for r in found))
    code, out = run("export", str(rows), "--to", fmt, "--no-criteria")
    assert code == 0
    assert "for 3 samples" in capsys.readouterr().err
    lines = [json.loads(x) for x in out.splitlines()]
    assert len(lines) == distinct(fmt, lines) == 3
    assert run("export", str(rows), "--to", fmt, "--no-criteria")[1] == out


def test_import_tessera_leaves_export_alone():
    code = "import sys, tessera; print('tessera.export' in sys.modules)"
    found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "False"
