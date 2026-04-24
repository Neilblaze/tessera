import json

import pytest

from tessera.agents.adapters import from_any, from_chat, from_responses, load_trajectory, text_of

CHAT = [
    {"role": "developer", "content": "Be brief."},
    {"role": "user", "content": [{"type": "text", "text": "Weather in Oslo?"}]},
    {
        "role": "assistant",
        "content": None,
        "reasoning_content": "need the weather tool",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "4C, rain"},
    {"role": "assistant", "content": "4 degrees and raining."},
]

RESPONSES = [
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Oslo?"}]},
    {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "look up"}]},
    {
        "type": "function_call",
        "call_id": "c1",
        "name": "get_weather",
        "arguments": '{"city":"Oslo"}',
    },
    {"type": "function_call", "call_id": "c2", "name": "get_time", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c1", "output": "4C"},
    {"type": "function_call_output", "call_id": "c2", "output": "14:02"},
    {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"query": "oslo"}},
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "It is 4C at 14:02."}],
    },
]


def test_chat_messages():
    t = from_chat(CHAT, agent="helper")
    assert [s.role for s in t.steps] == ["system", "user", "assistant", "tool", "assistant"]
    assert t.question == "Weather in Oslo?"
    assert t.steps[2].tool_calls[0].arguments == {"city": "Oslo"}
    assert t.steps[2].reasoning == "need the weather tool"
    assert t.steps[2].agent == "helper"
    assert t.steps[3].name == "get_weather"
    assert t.answer == "4 degrees and raining."


def test_legacy_function_call():
    t = from_chat(
        [
            {"role": "assistant", "function_call": {"name": "f", "arguments": '{"a": 1}'}},
            {"role": "function", "name": "f", "content": "ok"},
        ]
    )
    assert t.tool_calls()[0].arguments == {"a": 1}
    assert t.steps[1].role == "tool"


def test_unknown_role():
    with pytest.raises(ValueError, match="unknown role"):
        from_chat([{"role": "narrator", "content": "x"}])


def test_responses_items():
    t = from_responses(RESPONSES)
    roles = [s.role for s in t.steps]
    assert roles == ["user", "assistant", "tool", "tool", "assistant"]
    first = t.steps[1]
    assert [c.name for c in first.tool_calls] == ["get_weather", "get_time"]
    assert first.reasoning == "look up"
    assert t.steps[2].name == "get_weather"
    assert t.steps[3].name == "get_time"
    last = t.steps[4]
    assert last.tool_calls[0].name == "web_search"
    assert last.content == "It is 4C at 14:02."


def test_response_object_and_mcp_errors():
    t = from_responses(
        {
            "id": "resp_1",
            "output": [
                {
                    "type": "mcp_call",
                    "id": "m1",
                    "name": "read_file",
                    "arguments": '{"path": "a.txt"}',
                    "server_label": "fs",
                    "error": "no such file",
                }
            ],
        }
    )
    assert t.steps[0].tool_calls[0].name == "read_file"
    assert t.steps[1].error == "no such file"
    assert t.tool_errors()


def test_text_of_parts():
    assert text_of([{"type": "text", "text": "a"}, {"type": "image_url"}, "b"]) == "a\n[image]\nb"
    assert text_of(None) == ""


def test_from_any_and_file(tmp_path):
    assert from_any(CHAT).answer == "4 degrees and raining."
    assert from_any(RESPONSES).answer == "It is 4C at 14:02."
    assert from_any({"messages": CHAT, "task": "weather"}).question == "weather"
    dumped = from_chat(CHAT).model_dump()
    assert from_any(dumped).stats()["tool_calls"] == 1
    path = tmp_path / "run.json"
    path.write_text(json.dumps(RESPONSES))
    assert load_trajectory(str(path)).stats()["tool_calls"] == 3
    with pytest.raises(ValueError):
        from_any("nope")
