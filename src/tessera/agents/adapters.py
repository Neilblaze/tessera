"""Turning agent logs from common formats into trajectories.

Each adapter is forgiving about missing fields, since logs get trimmed, redacted and
hand edited before anyone grades them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any, cast

from tessera.agents.trajectory import Role, Step, ToolCall, Trajectory

_ROLES: dict[str, Role] = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
    "function": "tool",
}


def text_of(content: Any) -> str:
    """Flatten message content, a string or a list of parts, into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        content = [content]
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping):
                kind = str(part.get("type", ""))
                if "text" in part and isinstance(part["text"], str):
                    parts.append(part["text"])
                elif "image" in kind:
                    parts.append("[image]")
                elif "audio" in kind:
                    parts.append("[audio]")
                elif "file" in kind:
                    parts.append("[file]")
        return "\n".join(p for p in parts if p)
    return str(content)


def from_chat(
    messages: Iterable[Mapping[str, Any]], *, agent: str | None = None, task: str | None = None
) -> Trajectory:
    """Chat completions style messages, the format most agent loops keep around."""
    steps: list[Step] = []
    for n, message in enumerate(messages):
        role = _ROLES.get(str(message.get("role", "")).lower())
        if role is None:
            raise ValueError(f"message {n} has an unknown role {message.get('role')!r}")
        calls = [_chat_call(c) for c in message.get("tool_calls") or []]
        legacy = message.get("function_call")
        if isinstance(legacy, Mapping):
            calls.append(
                ToolCall(name=str(legacy.get("name", "")), arguments=legacy.get("arguments"))
            )
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        steps.append(
            Step(
                role=role,
                content=text_of(message.get("content")),
                agent=message.get("agent") or (agent if role == "assistant" else None),
                tool_calls=calls,
                tool_call_id=message.get("tool_call_id"),
                name=message.get("name") if role == "tool" else None,
                reasoning=reasoning if isinstance(reasoning, str) else None,
            )
        )
    return Trajectory(steps=steps, task=task)


def _chat_call(raw: Mapping[str, Any]) -> ToolCall:
    fn = raw.get("function") or {}
    return ToolCall(
        name=str(fn.get("name") or raw.get("name") or ""),
        arguments=fn.get("arguments", raw.get("arguments")),
        id=raw.get("id"),
    )


# hosted tools the responses api runs itself, recorded as calls with no output item
_BUILTIN_CALLS = {
    "web_search_call": "web_search",
    "file_search_call": "file_search",
    "code_interpreter_call": "code_interpreter",
    "image_generation_call": "image_generation",
    "computer_call": "computer",
    "local_shell_call": "local_shell",
}


def from_responses(
    items: Iterable[Mapping[str, Any]] | Mapping[str, Any],
    *,
    agent: str | None = None,
    task: str | None = None,
) -> Trajectory:
    """Items from the Responses API, either an input list or a response's ``output``."""
    if isinstance(items, Mapping):
        items = cast("Iterable[Mapping[str, Any]]", items.get("output") or [])
    steps: list[Step] = []
    pending_reasoning: list[str] = []
    current: Step | None = None

    def assistant_step() -> Step:
        # text and calls from the model belong to one turn until something else speaks
        nonlocal current
        if current is None:
            current = Step(role="assistant", agent=agent)
            if pending_reasoning:
                current.reasoning = "\n".join(pending_reasoning)
                pending_reasoning.clear()
            steps.append(current)
        return current

    def other(step: Step) -> None:
        nonlocal current
        steps.append(step)
        current = None

    for item in items:
        kind = str(item.get("type") or ("message" if "role" in item else ""))
        if kind == "message":
            role = _ROLES.get(str(item.get("role", "")).lower(), "user")
            text = text_of(item.get("content"))
            if role == "assistant":
                step = assistant_step()
                step.content = f"{step.content}\n{text}".strip()
            else:
                other(Step(role=role, content=text))
        elif kind == "reasoning":
            summary = text_of(item.get("summary")) or text_of(item.get("content"))
            if summary:
                pending_reasoning.append(summary)
        elif kind in ("function_call", "custom_tool_call"):
            arguments = item.get("arguments", item.get("input"))
            if kind == "custom_tool_call" and isinstance(arguments, str):
                arguments = {"input": arguments}
            call = ToolCall(
                name=str(item.get("name", "")), arguments=arguments, id=item.get("call_id")
            )
            assistant_step().tool_calls.append(call)
        elif kind in ("function_call_output", "custom_tool_call_output"):
            output = item.get("output")
            other(
                Step(
                    role="tool",
                    content=output if isinstance(output, str) else json.dumps(output),
                    tool_call_id=item.get("call_id"),
                    name=_name_for(steps, item.get("call_id")),
                )
            )
        elif kind == "mcp_call":
            call = ToolCall(
                name=str(item.get("name", "")), arguments=item.get("arguments"), id=item.get("id")
            )
            assistant_step().tool_calls.append(call)
            other(
                Step(
                    role="tool",
                    name=call.name,
                    tool_call_id=call.id,
                    content=text_of(item.get("output")),
                    error=str(item["error"]) if item.get("error") else None,
                    metadata={"server": item.get("server_label")},
                )
            )
        elif kind in _BUILTIN_CALLS:
            action = item.get("action")
            arguments = dict(action) if isinstance(action, Mapping) else {}
            call = ToolCall(name=_BUILTIN_CALLS[kind], arguments=arguments, id=item.get("id"))
            assistant_step().tool_calls.append(call)
            if item.get("status") == "failed":
                other(Step(role="tool", name=call.name, tool_call_id=call.id, error="failed"))
        # anything else is bookkeeping the grader does not need
    return Trajectory(steps=steps, task=task)


def _name_for(steps: list[Step], call_id: Any) -> str | None:
    for step in reversed(steps):
        for call in step.tool_calls:
            if call.id is not None and call.id == call_id:
                return call.name
    return None


def from_any(data: Any, *, agent: str | None = None) -> Trajectory:
    """Guess the format and convert. Accepts a trajectory dict too."""
    if isinstance(data, Trajectory):
        return data
    if isinstance(data, Mapping):
        if "steps" in data:
            return Trajectory.model_validate(data)
        if "output" in data:
            return from_responses(data, agent=agent)
        if "messages" in data:
            return from_chat(data["messages"], agent=agent, task=data.get("task"))
    if isinstance(data, list):
        if any(isinstance(i, Mapping) and i.get("type") not in (None, "message") for i in data):
            return from_responses(data, agent=agent)
        return from_chat(data, agent=agent)
    raise ValueError("could not tell what kind of agent log this is")


def load_trajectory(path: str, *, agent: str | None = None) -> Trajectory:
    """Read a JSON file holding a chat transcript, response items or a trajectory."""
    with open(path, encoding="utf-8") as f:
        return from_any(json.load(f), agent=agent)
