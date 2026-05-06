import json

from tessera.agents.otel import from_otel, load_otel, spans_of


def attr(key, value):
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    return {"key": key, "value": {"stringValue": value}}


def span(sid, parent, name, start, attrs, status=None, trace="t1"):
    out = {
        "traceId": trace,
        "spanId": sid,
        "parentSpanId": parent or "",
        "name": name,
        "startTimeUnixNano": str(start),
        "attributes": [attr(k, v) for k, v in attrs.items()],
    }
    if status:
        out["status"] = status
    return out


def otlp(spans):
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


USER = json.dumps([{"role": "user", "parts": [{"type": "text", "content": "Weather in Oslo?"}]}])
CALL = json.dumps(
    [
        {
            "role": "assistant",
            "parts": [
                {"type": "reasoning", "content": "use the tool"},
                {"type": "tool_call", "id": "c1", "name": "weather", "arguments": {"city": "Oslo"}},
            ],
        }
    ]
)
ANSWER = json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": "4C and rain."}]}])

TRACE = otlp(
    [
        span(
            "a",
            None,
            "invoke_agent forecaster",
            1,
            {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "forecaster"},
        ),
        span(
            "b",
            "a",
            "chat qwen3",
            2,
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": USER,
                "gen_ai.output.messages": CALL,
            },
        ),
        span(
            "c",
            "a",
            "execute_tool weather",
            3,
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "weather",
                "gen_ai.tool.call.id": "c1",
                "gen_ai.tool.call.result": "4C, rain",
            },
        ),
        span(
            "d",
            "a",
            "chat qwen3",
            4,
            {
                "gen_ai.operation.name": "chat",
                "gen_ai.input.messages": USER,
                "gen_ai.output.messages": ANSWER,
            },
        ),
    ]
)


def test_semconv_messages():
    t = from_otel(TRACE)
    assert [s.role for s in t.steps] == ["user", "assistant", "tool", "assistant"]
    assert t.steps[1].tool_calls[0].arguments == {"city": "Oslo"}
    assert t.steps[1].reasoning == "use the tool"
    assert t.steps[1].agent == "forecaster"
    assert t.steps[2].name == "weather"
    assert t.answer == "4C and rain."


def test_tool_errors_and_span_order():
    spans = list(reversed(TRACE["resourceSpans"][0]["scopeSpans"][0]["spans"]))
    spans[1] = dict(spans[1], status={"code": 2, "message": "timeout"})
    t = from_otel(spans)
    assert [s.role for s in t.steps] == ["user", "assistant", "tool", "assistant"]
    assert t.tool_errors()[0].error == "timeout"


def test_indexed_attributes():
    t = from_otel(
        [
            {
                "spanId": "x",
                "name": "chat llama",
                "start_time": 1,
                "attributes": {
                    "gen_ai.prompt.0.role": "system",
                    "gen_ai.prompt.0.content": "be brief",
                    "gen_ai.prompt.1.role": "user",
                    "gen_ai.prompt.1.content": "hi",
                    "gen_ai.completion.0.role": "assistant",
                    "gen_ai.completion.0.content": "",
                    "gen_ai.completion.0.tool_calls.0.name": "lookup",
                    "gen_ai.completion.0.tool_calls.0.arguments": '{"q": "hi"}',
                },
            }
        ]
    )
    assert t.question == "hi"
    assert t.tool_calls()[0].arguments == {"q": "hi"}


def test_spans_of_plain_dicts():
    spans = spans_of({"spans": [{"name": "chat x", "span_id": "1", "attributes": {}}]})
    assert spans[0]["name"] == "chat x"


def test_load_splits_traces(tmp_path):
    other = span(
        "z",
        None,
        "chat x",
        9,
        {"gen_ai.operation.name": "chat", "gen_ai.output.messages": ANSWER},
        trace="t2",
    )
    data = otlp(TRACE["resourceSpans"][0]["scopeSpans"][0]["spans"] + [other])
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(data))
    runs = load_otel(str(path))
    assert isinstance(runs, list) and len(runs) == 2
    single = tmp_path / "one.json"
    single.write_text(json.dumps(TRACE))
    assert load_otel(str(single)).answer == "4C and rain."
