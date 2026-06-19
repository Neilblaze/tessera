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


BLOCKS = [
    {"role": "user", "content": "Is it raining in Oslo?"},
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "check the weather"},
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Oslo"}},
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "tu_1",
                "content": [{"type": "text", "text": "rain"}],
            }
        ],
    },
    {"role": "assistant", "content": [{"type": "text", "text": "Yes, it is raining."}]},
]


def test_content_blocks():
    from tessera.agents.adapters import from_blocks

    t = from_blocks(BLOCKS, system="be brief")
    assert [s.role for s in t.steps] == ["system", "user", "assistant", "tool", "assistant"]
    assert t.steps[2].reasoning == "check the weather"
    assert t.steps[2].tool_calls[0].arguments == {"city": "Oslo"}
    assert t.steps[3].name == "weather"
    assert t.steps[3].content == "rain"
    assert from_any(BLOCKS).answer == "Yes, it is raining."


def test_block_tool_errors():
    from tessera.agents.adapters import from_blocks

    t = from_blocks(
        [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "x", "name": "f", "input": {}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "x",
                        "content": "boom",
                        "is_error": True,
                    },
                    {"type": "text", "text": "what happened?"},
                ],
            },
        ]
    )
    assert t.steps[1].error == "boom"
    assert t.steps[2].role == "user"


SMOL = [
    {"system_prompt": "You are a helpful agent."},
    {"task": "What is 2 to the 10th?"},
    {
        "step_number": 1,
        "model_output": "Thought: compute it\nCode: print(2**10)",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "python_interpreter", "arguments": "print(2**10)"},
            }
        ],
        "observations": "Execution logs:\n1024",
        "error": None,
    },
    {
        "step_number": 2,
        "model_output": "final_answer(1024)",
        "tool_calls": [],
        "error": {"type": "AgentExecutionError", "message": "oops, retrying"},
    },
    {
        "step_number": 3,
        "model_output": "final_answer(1024)",
        "is_final_answer": True,
        "action_output": 1024,
    },
    {"output": 1024},
]


def test_smolagents_steps():
    from tessera.agents.adapters import from_smolagents

    t = from_smolagents(SMOL, agent="calc")
    assert t.task == "What is 2 to the 10th?"
    assert t.answer == "1024"
    assert t.tool_calls()[0].arguments == {"_raw": "print(2**10)"}
    assert t.tool_errors()[0].error == "oops, retrying"
    assert t.agents() == ["calc"]
    assert from_any(SMOL).answer == "1024"


def test_smolagents_agent_object():
    from tessera.agents.adapters import from_smolagents

    class Memory:
        def get_full_steps(self):
            return SMOL

    class Agent:
        memory = Memory()

    assert from_smolagents(Agent()).stats()["tool_calls"] == 1


def test_tool_output_as_list_of_parts():
    t = from_responses(
        [
            {"type": "function_call", "call_id": "c1", "name": "screenshot", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "page title is Checkout"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ],
            },
            {"type": "function_call_output", "call_id": "c2", "output": {"ok": True}},
        ]
    )
    assert t.steps[1].content == "page title is Checkout\n[image]"
    assert t.steps[2].content == '{"ok": true}'


def test_group_chat_names_become_agents():
    run = from_chat(
        [
            {"role": "user", "content": "plan a trip"},
            {"role": "assistant", "name": "planner", "content": "three days"},
            {"role": "assistant", "name": "critic", "content": "too short"},
            {"role": "tool", "name": "search", "tool_call_id": "1", "content": "x"},
        ]
    )
    assert [s.agent for s in run.steps] == [None, "planner", "critic", None]
