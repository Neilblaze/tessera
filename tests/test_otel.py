import json
import logging
import warnings

import pytest

from tessera.agents import otel
from tessera.agents.otel import from_otel, load_otel, spans_of
from tessera.agents.swarm import swarm_stats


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


def message(role, text=None, calls=(), answers=()):
    parts = [{"type": "text", "content": text}] if text is not None else []
    parts += [{"type": "tool_call", "id": i, "name": n, "arguments": {}} for i, n in calls]
    parts += [{"type": "tool_call_response", "id": i, "response": r} for i, r in answers]
    return {"role": role, "parts": parts}


def chat(sid, start, inputs, outputs, *, parent=None, agent=None, trace="t1"):
    attrs = {
        "gen_ai.operation.name": "chat",
        "gen_ai.input.messages": json.dumps(inputs),
        "gen_ai.output.messages": json.dumps(outputs),
    }
    if agent:
        attrs["gen_ai.agent.name"] = agent
    return span(sid, parent, "chat m", start, attrs, trace=trace)


def tool(sid, start, call_id, name, result, *, parent=None, end=None):
    out = span(
        sid,
        parent,
        f"execute_tool {name}",
        start,
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.id": call_id,
            "gen_ai.tool.call.result": result,
        },
    )
    if end:
        out["endTimeUnixNano"] = str(end)
    return out


def roles(t):
    return [f"{s.role}:{s.content}" if s.content else s.role for s in t.steps]


U1 = message("user", "find flights")
U2 = message("user", "book the cheapest")
A1 = message("assistant", calls=[("c1", "search")])
T1 = message("tool", answers=[("c1", "3 flights")])
A2 = message("assistant", "found 3")
A3 = message("assistant", calls=[("c2", "book")])
T2 = message("tool", answers=[("c2", "booked")])

# the framework keeps only the last three messages of the history
SLIDING = [
    chat("1", 10, [U1], [A1]),
    tool("2", 20, "c1", "search", "3 flights"),
    chat("3", 30, [U1, A1, T1], [A2]),
    chat("4", 40, [T1, A2, U2], [A3]),
    tool("5", 50, "c2", "book", "booked"),
    chat("6", 60, [U2, A3, T2], [message("assistant", "done")]),
]


def test_suffix_keeps_a_user_turn_a_trimmed_history_hides():
    t = from_otel(SLIDING, turns="suffix")
    assert roles(t) == [
        "user:find flights",
        "assistant",
        "tool:3 flights",
        "assistant:found 3",
        "user:book the cheapest",
        "assistant",
        "tool:booked",
        "assistant:done",
    ]
    assert from_otel(SLIDING, turns="count").question == "find flights"
    assert "user:book the cheapest" not in roles(from_otel(SLIDING, turns="count"))


def test_suffix_is_the_default_and_count_keeps_the_old_reading():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default, count = from_otel(SLIDING), from_otel(SLIDING, turns="count")
        assert from_otel(SLIDING, turns=None) == default == from_otel(SLIDING, turns="suffix")
    assert "user:book the cheapest" in roles(default)
    # the run 0.4.2 gave by default, without a warning
    assert roles(count) == [
        "user:find flights",
        "assistant",
        "tool:3 flights",
        "assistant:found 3",
        "assistant",
        "tool:booked",
        "assistant:done",
    ]


def test_suffix_reads_tool_results_from_the_next_call():
    failed = message("tool", answers=[("c1", "Error: timeout")])
    spans = [chat("1", 10, [U1], [A1]), chat("2", 20, [U1, A1, failed], [A2])]
    t = from_otel(spans, turns="suffix")
    assert roles(t) == [
        "user:find flights",
        "assistant",
        "tool:Error: timeout",
        "assistant:found 3",
    ]
    assert t.steps[2].tool_call_id == "c1"
    assert t.steps[2].name == "search"


def test_suffix_follows_each_agent():
    ask = message("assistant", calls=[("c9", "researcher")])
    spans = [
        span("r", None, "invoke_agent planner", 1, {"gen_ai.agent.name": "planner"}),
        chat("1", 10, [U1], [ask], parent="r"),
        tool("2", 20, "c9", "researcher", "3 flights found", parent="r", end=90),
        span("s", "2", "invoke_agent researcher", 21, {"gen_ai.agent.name": "researcher"}),
        chat("3", 30, [message("user", "search OSL")], [A1], parent="s"),
        tool("4", 40, "c1", "search", "3 flights", parent="s"),
        chat("5", 50, [message("user", "search OSL"), A1, T1], [A2], parent="s"),
        chat("6", 95, [U1, ask, message("tool", answers=[("c9", "found")])], [A2], parent="r"),
    ]
    t = from_otel(spans, turns="suffix")
    assert [(s.role, s.agent) for s in t.steps] == [
        ("user", None),
        ("assistant", "planner"),
        ("user", None),
        ("assistant", "researcher"),
        ("tool", "researcher"),
        ("assistant", "researcher"),
        # the sub-agent's answer comes back once it's done
        ("tool", "planner"),
        ("assistant", "planner"),
    ]
    assert t.steps[2].content == "search OSL"


def test_suffix_does_not_repeat_a_handed_over_history():
    handoff = message("assistant", calls=[("h1", "transfer_to_booker")])
    spans = [
        chat("1", 10, [U1], [handoff], agent="triage"),
        tool("2", 20, "h1", "transfer_to_booker", "ok"),
        chat("3", 30, [U1, handoff, message("tool", answers=[("h1", "ok")])], [A2], agent="booker"),
    ]
    t = from_otel(spans, turns="suffix")
    assert [s.role for s in t.steps] == ["user", "assistant", "tool", "assistant"]
    assert t.agents() == ["triage", "booker"]


def test_suffix_keeps_a_repeated_message():
    more = message("user", "continue")
    said = message("assistant", "more")
    spans = [
        chat("1", 10, [U1], [A2]),
        chat("2", 20, [U1, A2, more], [said]),
        chat("3", 30, [U1, A2, more, said, more], [message("assistant", "the rest")]),
    ]
    t = from_otel(spans, turns="suffix")
    assert [s.content for s in t.steps if s.role == "user"] == ["find flights", "continue"] + [
        "continue"
    ]


def test_suffix_refuses_several_traces(caplog):
    spans = [chat("1", 10, [U1], [A2]), chat("2", 20, [U2], [A2], trace="t2")]
    with pytest.raises(ValueError, match="2 traces"):
        from_otel(spans, turns="suffix")
    # count reads them as one run, as the default did before
    assert roles(from_otel(spans, turns="count")) == [
        "user:find flights",
        "assistant:found 3",
        "assistant:found 3",
    ]
    # and so does the default, as 0.4 did without a word, with a line in the log
    with caplog.at_level(logging.WARNING, logger="tessera.agents"):
        assert from_otel(spans) == from_otel(spans, turns="count")
    assert "2 traces and were read as one run" in caplog.text
    with pytest.raises(ValueError, match="count or suffix"):
        from_otel(spans, turns="tail")  # type: ignore[arg-type]


def test_steps_keep_ids_usage_and_time():
    timed = span(
        "b",
        None,
        "chat qwen3",
        1_000_000,
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "qwen3:4b",
            "gen_ai.usage.input_tokens": 120,
            "gen_ai.usage.output_tokens": 30,
            "gen_ai.input.messages": USER,
            "gen_ai.output.messages": ANSWER,
        },
    )
    timed["endTimeUnixNano"] = str(251_000_000)
    t = from_otel([timed])
    meta = t.steps[1].metadata
    assert meta == {
        "span_id": "b",
        "trace_id": "t1",
        "latency_ms": 250.0,
        "model": "qwen3:4b",
        "input_tokens": 120,
        "output_tokens": 30,
    }
    assert t.steps[0].metadata == {"span_id": "b", "trace_id": "t1"}
    assert t.metadata["trace_id"] == "t1"
    assert swarm_stats(t).tokens == 150


SDK = """{
    "name": "chat qwen3",
    "context": {"trace_id": "0xabc", "span_id": "0x01", "trace_state": "[]"},
    "kind": "SpanKind.INTERNAL",
    "parent_id": "0x00",
    "start_time": "2026-12-07T18:23:11.403810Z",
    "end_time": "2026-12-07T18:23:11.453810Z",
    "status": {"status_code": "UNSET"},
    "attributes": {"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": 12},
    "events": [
        {"name": "gen_ai.content.prompt", "timestamp": "2026-12-07T18:23:11.403825Z",
         "attributes": {"gen_ai.prompt": "[{\\"role\\": \\"user\\", \\"content\\": \\"hi\\"}]"}},
        {"name": "gen_ai.content.completion", "timestamp": "2026-12-07T18:23:11.403833Z",
         "attributes": {"gen_ai.completion":
            "[{\\"role\\": \\"assistant\\", \\"content\\": \\"hello\\"}]"}}
    ],
    "links": [],
    "resource": {"attributes": {"service.name": "x"}, "schema_url": ""}
}
{
    "name": "execute_tool lookup",
    "context": {"trace_id": "0xabc", "span_id": "0x02", "trace_state": "[]"},
    "parent_id": "0x00",
    "start_time": "2026-12-07T18:23:11.503810123Z",
    "end_time": "2026-12-07T18:23:11.513810123Z",
    "status": {"status_code": "ERROR", "description": "boom"},
    "attributes": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "lookup"},
    "events": []
}
{
    "name": "invoke_agent helper",
    "context": {"trace_id": "0xabc", "span_id": "0x00", "trace_state": "[]"},
    "parent_id": null,
    "start_time": "2026-12-07T18:23:11.400000Z",
    "end_time": "2026-12-07T18:23:11.600000Z",
    "status": {"status_code": "UNSET"},
    "attributes": {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "helper"},
    "events": []
}
"""


def test_sdk_console_output(tmp_path):
    path = tmp_path / "spans.txt"
    path.write_text(SDK)
    t = load_otel(str(path))
    assert roles(t) == ["user:hi", "assistant:hello", "tool"]
    assert t.agents() == ["helper"]
    assert t.steps[2].error == "boom"
    assert t.steps[1].metadata["latency_ms"] == 50.0
    assert t.steps[1].metadata["input_tokens"] == 12
    assert t.steps[2].metadata["latency_ms"] == 10.0
    assert t.metadata["trace_id"] == "0xabc"


def test_collector_jsonl(tmp_path):
    spans = TRACE["resourceSpans"][0]["scopeSpans"][0]["spans"]
    lines = [json.dumps(otlp(spans[:2])), json.dumps(otlp(spans[2:]))]
    path = tmp_path / "traces.jsonl"
    path.write_text("\n".join(lines) + "\n")
    assert roles(load_otel(str(path))) == roles(from_otel(TRACE))
    other = span("z", None, "chat x", 9, {"gen_ai.operation.name": "chat"}, trace="t2")
    path.write_text("\n".join([*lines, json.dumps(otlp([other]))]))
    assert len(load_otel(str(path))) == 2


def test_span_events():
    choice = json.dumps({"index": 0, "message": {"content": "4C and rain."}})
    spans = [
        {
            "spanId": "x",
            "name": "chat qwen3",
            "start_time": 1,
            "attributes": {"gen_ai.operation.name": "chat"},
            "events": [
                {"name": "gen_ai.system.message", "attributes": {"content": "be brief"}},
                {"name": "gen_ai.user.message", "attributes": {"content": "Weather in Oslo?"}},
                {
                    "name": "gen_ai.choice",
                    "attributes": {"gen_ai.event.content": choice},
                },
            ],
        }
    ]
    t = from_otel(spans)
    assert roles(t) == ["user:Weather in Oslo?", "assistant:4C and rain."]
    details = {
        "spanId": "y",
        "name": "chat qwen3",
        "start_time": 1,
        "attributes": {"gen_ai.operation.name": "chat"},
        "events": [
            {
                "name": "gen_ai.client.inference.operation.details",
                "attributes": {"gen_ai.input.messages": USER, "gen_ai.output.messages": ANSWER},
            }
        ],
    }
    assert roles(from_otel([details])) == ["user:Weather in Oslo?", "assistant:4C and rain."]


def test_openinference_spans():
    spans = [
        {
            "spanId": "a",
            "name": "Agent",
            "start_time": 1,
            "attributes": {"openinference.span.kind": "AGENT", "agent.name": "forecaster"},
        },
        {
            "spanId": "b",
            "parentSpanId": "a",
            "name": "ChatCompletion",
            "start_time": 2,
            "attributes": {
                "openinference.span.kind": "LLM",
                "llm.model_name": "qwen3",
                "llm.token_count.prompt": 40,
                "llm.token_count.completion": 8,
                "llm.input_messages.0.message.role": "system",
                "llm.input_messages.0.message.content": "be brief",
                "llm.input_messages.1.message.role": "user",
                "llm.input_messages.1.message.contents.0.message_content.type": "text",
                "llm.input_messages.1.message.contents.0.message_content.text": "Weather in Oslo?",
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.tool_calls.0.tool_call.id": "c1",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "weather",
                "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": (
                    '{"city": "Oslo"}'
                ),
            },
        },
        {
            "spanId": "c",
            "parentSpanId": "a",
            "name": "weather",
            "start_time": 3,
            "attributes": {
                "openinference.span.kind": "TOOL",
                "tool.name": "weather",
                "tool.id": "c1",
                "output.value": "4C, rain",
            },
        },
    ]
    t = from_otel(spans)
    assert roles(t) == ["user:Weather in Oslo?", "assistant", "tool:4C, rain"]
    assert t.tool_calls()[0].arguments == {"city": "Oslo"}
    assert t.agents() == ["forecaster"]
    assert t.steps[2].tool_call_id == "c1"
    assert t.steps[1].metadata["input_tokens"] == 40
    assert t.steps[1].metadata["model"] == "qwen3"


def test_an_empty_run_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="tessera.agents"):
        t = from_otel([{"spanId": "x", "name": "http get", "start_time": 1, "attributes": {}}])
    assert not t.steps
    assert "run is empty" in caplog.text


def test_numeric_ids_and_odd_arguments_still_load(monkeypatch):
    # 0.4 loaded these, the history holds a call whose id is a number
    history = [
        message("user", "weather?"),
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "name": "w", "id": 7, "arguments": [1, 2]}],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": 7, "response": "sunny"}]},
    ]
    spans = [chat("1", 10, history, [message("assistant", "sunny")])]
    assert roles(from_otel(spans, turns="count")) == ["user:weather?", "assistant:sunny"]
    calls = from_otel(spans).tool_calls()
    assert (calls[0].id, calls[0].arguments) == ("7", {"_value": [1, 2]})
    events = [
        {
            "spanId": "1",
            "name": "chat m",
            "start_time": 1,
            "attributes": {"gen_ai.operation.name": "chat"},
            "events": [
                {"name": "gen_ai.user.message", "attributes": {"content": "weather?"}},
                {
                    "name": "gen_ai.assistant.message",
                    "attributes": {
                        "tool_calls": json.dumps(
                            [{"id": 7, "type": "function", "function": {"name": "w"}}]
                        )
                    },
                },
                {
                    "name": "gen_ai.choice",
                    "attributes": {"message": json.dumps({"content": "sunny"})},
                },
            ],
        }
    ]
    assert roles(from_otel(events, turns="count")) == ["user:weather?", "assistant:sunny"]

    # count never runs the suffix reading, so a trace only it can't read still loads
    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(otel, "_by_suffix", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert from_otel(TRACE, turns="count").answer == "4C and rain."


def plain(sid, parent, name, start, attrs, **extra):
    return {
        "traceId": "t1",
        "spanId": sid,
        "parentSpanId": parent or "",
        "name": name,
        "startTimeUnixNano": str(start),
        "attributes": attrs,
        **extra,
    }


ASKED = {"gen_ai.operation.name": "chat", "gen_ai.input.messages": USER}
ANSWERED = {**ASKED, "gen_ai.output.messages": ANSWER}


def test_count_gives_the_run_0_4_gave():
    def shape(t):
        return [(s.role, s.content, s.agent, s.error, s.name, s.tool_call_id) for s in t.steps]

    # an OpenInference agent and LLM span above the GenAI span of the same call
    both = [
        plain("a", None, "Assistant", 1, {"openinference.span.kind": "AGENT"}),
        plain(
            "b",
            "a",
            "response",
            2,
            {
                "openinference.span.kind": "LLM",
                "llm.input_messages.0.message.role": "user",
                "llm.input_messages.0.message.content": "Weather in Oslo?",
                "llm.output_messages.0.message.role": "assistant",
                "llm.output_messages.0.message.content": "4C and rain.",
            },
        ),
        plain("c", "b", "chat gpt-4o", 3, ANSWERED),
    ]
    assert shape(from_otel(both, turns="count")) == [
        ("user", "Weather in Oslo?", None, None, None, None),
        ("assistant", "4C and rain.", None, None, None, None),
    ]
    # suffix reads the agent span, and still takes the call once
    assert [(s.role, s.agent) for s in from_otel(both, turns="suffix").steps] == [
        ("user", None),
        ("assistant", "Assistant"),
    ]
    named = [
        plain("0", None, "run", 0, {"agent.name": "planner"}),
        plain("1", "0", "chat m", 1, ANSWERED),
    ]
    assert from_otel(named, turns="count").agents() == []
    assert from_otel(named, turns="suffix").agents() == ["planner"]
    failed = [plain("1", None, "chat m", 1, ASKED, status={"code": 2, "description": "limited"})]
    assert from_otel(failed, turns="count").steps[-1].error == "error"
    assert from_otel(failed, turns="suffix").steps[-1].error == "limited"
    sdk_parent = [
        {"spanId": "0", "name": "x", "start_time": 0, "attributes": {"gen_ai.agent.name": "a"}},
        {
            "spanId": "1",
            "parent_id": "0",
            "name": "chat m",
            "start_time": 1,
            "attributes": ANSWERED,
        },
    ]
    assert from_otel(sdk_parent, turns="count").agents() == []
    assert from_otel(sdk_parent, turns="suffix").agents() == ["a"]
    openllmetry = [
        plain(
            "1",
            None,
            "openai.chat",
            1,
            {
                "llm.request.type": "chat",
                "gen_ai.prompt.0.role": "user",
                "gen_ai.prompt.0.content": "q",
                "gen_ai.completion.0.role": "assistant",
                "gen_ai.completion.0.content": "a",
            },
        ),
        plain(
            "2",
            None,
            "execute_tool x",
            2,
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "x",
                "gen_ai.tool.call.result": "r",
            },
        ),
        plain(
            "3",
            None,
            "weather",
            3,
            {"openinference.span.kind": "TOOL", "tool.name": "y", "tool.id": "c1"},
        ),
    ]
    assert roles(from_otel(openllmetry, turns="count")) == ["tool:r"]
    one = json.dumps({"role": "user", "parts": [{"type": "text", "content": "hi"}]})
    single = [plain("1", None, "chat m", 1, {**ANSWERED, "gen_ai.input.messages": one})]
    assert roles(from_otel(single, turns="count")) == ["assistant:4C and rain."]
    assert roles(from_otel(single, turns="suffix")) == ["user:hi", "assistant:4C and rain."]
    # a trace 0.4 found nothing in still gets the newer readings
    alone = [openllmetry[0]]
    assert roles(from_otel(alone, turns="count")) == ["user:q", "assistant:a"]


def test_suffix_credits_a_reply_to_the_agent_that_gave_it():
    draft, prices = message("assistant", "Draft 1"), message("assistant", "Add prices.")
    again = message("assistant", "Draft 2")
    group = [
        chat("1", 10, [U1], [draft], agent="writer"),
        chat("2", 20, [U1, draft], [prices], agent="critic"),
        chat("3", 30, [U1, draft, prices], [again], agent="writer"),
        chat("4", 40, [U1, draft, prices, again], [message("assistant", "OK")], agent="critic"),
    ]
    t = from_otel(group, turns="suffix")
    assert [(s.agent, s.content) for s in t.steps if s.role == "assistant"] == [
        ("writer", "Draft 1"),
        ("critic", "Add prices."),
        ("writer", "Draft 2"),
        ("critic", "OK"),
    ]
    handoff = message("assistant", calls=[("h1", "transfer_to_booker")])
    done = message("assistant", "Booked flight 1.")
    back = [
        chat("1", 10, [U1], [handoff], agent="triage"),
        tool("2", 20, "h1", "transfer_to_booker", "ok"),
        chat(
            "3", 30, [U1, handoff, message("tool", answers=[("h1", "ok")])], [done], agent="booker"
        ),
        chat(
            "4",
            40,
            [U1, handoff, message("tool", answers=[("h1", "ok")]), done, U2],
            [message("assistant", "Which city?")],
            agent="triage",
        ),
    ]
    t = from_otel(back, turns="suffix")
    assert [s.content for s in t.steps].count("Booked flight 1.") == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert from_otel(back) == t
        from_otel(group, turns="count")
        from_otel(back, turns="count")


def test_suffix_takes_a_tool_result_once_without_call_ids():
    no_id = tool("2", 20, None, "search", "3 flights")
    spans = [chat("1", 10, [U1], [A1]), no_id, chat("3", 30, [U1, A1, T1], [A2])]
    expected = ["user:find flights", "assistant", "tool:3 flights", "assistant:found 3"]
    assert roles(from_otel(spans, turns="suffix")) == expected
    asked = message("assistant", calls=[(None, "search")])
    result = {"role": "tool", "parts": [{"type": "tool_call_response", "response": "3 flights"}]}
    spans = [chat("1", 10, [U1], [asked]), no_id, chat("3", 30, [U1, asked, result], [A2])]
    assert roles(from_otel(spans, turns="suffix")) == expected
    # one span stands in for one result, the other call's result is still taken
    both = message("assistant", calls=[("c1", "search"), ("c2", "search")])
    answers = [message("tool", answers=[("c1", "A")]), message("tool", answers=[("c2", "B")])]
    spans = [
        chat("1", 10, [U1], [both]),
        tool("2", 20, None, "search", "B"),
        chat("3", 30, [U1, both, *answers], [A2]),
    ]
    assert roles(from_otel(spans, turns="suffix"))[2:4] == ["tool:B", "tool:A"]


@pytest.mark.parametrize(
    ("text", "nanos"),
    [
        ("2026-12-07T18:23:11.4038Z", 1796667791403800000),
        ("2026-12-07T18:23:11.4Z", 1796667791400000000),
        ("2026-12-07T18:23:11.40381Z", 1796667791403810000),
        ("2026-12-07T18:23:11.403810123Z", 1796667791403810000),
        ("2026-12-07T18:23:11Z", 1796667791000000000),
    ],
)
def test_iso_times_with_any_number_of_digits(text, nanos):
    # Go trims trailing zeros, and fromisoformat before 3.11 takes three or six digits
    assert otel._nanos(text) == nanos


def test_an_old_export_of_several_traces_gives_one_run_each(tmp_path):
    def legacy(sid, trace, text):
        out = json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": text}]}])
        return span(
            sid,
            None,
            "chat m",
            int(sid),
            {"gen_ai.operation.name": "chat", "gen_ai.output.messages": out},
            trace=trace,
        )

    data = {
        "resourceSpans": [
            {"instrumentationLibrarySpans": [{"spans": [legacy("1", "A", "one")]}]},
            {"instrumentationLibrarySpans": [{"spans": [legacy("2", "B", "two")]}]},
        ]
    }
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for turns in (None, "suffix", "count"):
            runs = load_otel(str(path), turns=turns)
            assert isinstance(runs, list) and [roles(r) for r in runs] == [
                ["assistant:one"],
                ["assistant:two"],
            ]
            assert [r.metadata["trace_id"] for r in runs] == ["A", "B"]
        # the one run 0.4.2's load_otel gave, read from the parsed file
        run = from_otel(data, turns="count")
    assert roles(run) == ["assistant:one", "assistant:two"]
    assert run.metadata == {}


@pytest.mark.parametrize("description", [429, 1.5, True, ["rate", "limited"]])
def test_a_status_that_isnt_text_still_loads(description):
    span = chat("1", 10, [U1], [A2])
    span["status"] = {"code": 2, "description": description}
    for turns in (None, "suffix"):
        [*_, answer] = from_otel([span], turns=turns).steps
        assert answer.error == str(description)
    # count reads the status as 0.4 did, which knew only its message
    [*_, answer] = from_otel([span], turns="count").steps
    assert answer.error == "error"
