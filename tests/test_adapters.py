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


def test_refusals_are_kept():
    chat = from_chat([{"role": "assistant", "content": None, "refusal": "I can't help with that."}])
    assert chat.steps[0].content == "I can't help with that."
    assert chat.steps[0].metadata == {"refusal": True}
    said = from_responses(
        [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "refusal", "refusal": "No."}],
            }
        ]
    )
    assert said.answer == "No."


def test_hosted_tools_keep_what_they_were_asked():
    t = from_responses(
        [
            {
                "type": "code_interpreter_call",
                "id": "ci_1",
                "status": "completed",
                "code": "print(2 ** 10)",
                "container_id": "cntr_1",
                "outputs": [{"type": "logs", "logs": "1024"}],
            },
            {
                "type": "file_search_call",
                "id": "fs_1",
                "status": "completed",
                "queries": ["refund policy"],
                "results": [{"file_id": "f1", "filename": "policy.pdf", "text": "30 days"}],
            },
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "oslo weather"},
            },
        ]
    )
    calls = t.tool_calls()
    assert calls[0].arguments == {"code": "print(2 ** 10)"}
    assert calls[1].arguments == {"queries": ["refund policy"]}
    assert calls[2].arguments == {"type": "search", "query": "oslo weather"}
    results = [s for s in t.steps if s.role == "tool"]
    assert [(r.name, r.content) for r in results] == [
        ("code_interpreter", "1024"),
        ("file_search", "policy.pdf: 30 days"),
    ]


def test_call_outputs_answer_their_calls():
    t = from_responses(
        [
            {
                "type": "computer_call",
                "id": "cu_1",
                "call_id": "call_1",
                "action": {"type": "click", "x": 10, "y": 20},
                "pending_safety_checks": [],
                "status": "completed",
            },
            {
                "type": "computer_call_output",
                "call_id": "call_1",
                "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,AA"},
            },
            {
                "type": "shell_call",
                "call_id": "call_2",
                "action": {"commands": ["ls"]},
                "status": "completed",
            },
            {
                "type": "shell_call_output",
                "call_id": "call_2",
                "status": "failed",
                "output": "permission denied",
            },
        ]
    )
    assert [(s.role, s.name, s.tool_call_id) for s in t.steps] == [
        ("assistant", None, None),
        ("tool", "computer", "call_1"),
        ("assistant", None, None),
        ("tool", "shell", "call_2"),
    ]
    assert t.tool_calls()[0].arguments == {"type": "click", "x": 10, "y": 20}
    assert t.tool_calls()[1].name == "shell"
    assert t.steps[1].content == "[image]"
    assert t.steps[3].error == "failed"


def test_smolagents_parallel_calls_and_usage():
    from tessera.agents.adapters import from_smolagents

    step = {
        "step_number": 1,
        "model_output": "",
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "search", "arguments": {}}},
            {"id": "b", "type": "function", "function": {"name": "visit", "arguments": {}}},
        ],
        "observations": "3 results\npage text",
        "timing": {"start_time": 1.0, "end_time": 1.5, "duration": 0.5},
        "token_usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    }
    t = from_smolagents([{"task": "look it up"}, step])
    assert t.steps[1].metadata == {
        "step_number": 1,
        "latency_ms": 500.0,
        "input_tokens": 100,
        "output_tokens": 20,
    }
    result = t.steps[2]
    assert result.name == "search, visit"
    assert result.metadata == {"tool_call_ids": ["a", "b"]}


def test_a_tool_result_object_stays_json():
    # only a computer call's screenshot reads as a placeholder, as 0.4 kept the rest
    from tessera.agents.adapters import _output_text
    from tessera.agents.otel import from_otel

    part = {"type": "text", "content": "Paris"}
    assert _output_text(part) == '{"type": "text", "content": "Paris"}'
    found = {"type": "image_search", "results": [{"url": "a.png"}]}
    assert _output_text(found) == json.dumps(found)
    t = from_responses(
        [
            {"type": "function_call", "name": "lookup", "call_id": "c1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": part},
            {
                "type": "computer_call_output",
                "call_id": "c2",
                "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,AA"},
            },
        ]
    )
    assert [s.content for s in t.steps[1:]] == [json.dumps(part), "[image]"]
    span = {
        "spanId": "1",
        "name": "execute_tool lookup",
        "start_time": 1,
        "attributes": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.call.result": part},
    }
    assert from_otel([span]).steps[0].content == json.dumps(part)
