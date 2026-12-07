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
                elif kind == "refusal" and isinstance(part.get("refusal"), str):
                    parts.append(part["refusal"])
                elif "image" in kind or "screenshot" in kind:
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
        content = text_of(message.get("content"))
        refusal = message.get("refusal")
        refused = not content and isinstance(refusal, str) and bool(refusal)
        steps.append(
            Step(
                role=role,
                content=str(refusal) if refused else content,
                agent=_speaker(message, role, agent),
                tool_calls=calls,
                tool_call_id=message.get("tool_call_id"),
                name=message.get("name") if role == "tool" else None,
                reasoning=reasoning if isinstance(reasoning, str) else None,
                metadata={"refusal": True} if refused else {},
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
# fields of a call item that say nothing about what was asked
_BOOKKEEPING = {
    "id",
    "call_id",
    "type",
    "status",
    "output",
    "outputs",
    "results",
    "result",
    "container_id",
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
                    content=_output_text(output),
                    tool_call_id=item.get("call_id"),
                    name=_name_for(steps, item.get("call_id")),
                )
            )
        elif kind.endswith("_call_output"):
            # computer, shell and patch results, which answer a call by its call_id
            call_id = item.get("call_id", item.get("id"))
            failed = item.get("status") in ("failed", "incomplete")
            other(
                Step(
                    role="tool",
                    content=_call_output_text(item.get("output")),
                    tool_call_id=call_id,
                    name=_name_for(steps, call_id) or kind[: -len("_call_output")],
                    error=str(item.get("status")) if failed else None,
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
        elif kind in _BUILTIN_CALLS or (kind.endswith("_call") and kind != "mcp_call"):
            name = _BUILTIN_CALLS.get(kind, kind[: -len("_call")])
            call = ToolCall(
                name=name,
                arguments=_builtin_arguments(item),
                id=item.get("call_id", item.get("id")),
            )
            assistant_step().tool_calls.append(call)
            result = _builtin_result(item)
            if item.get("status") == "failed":
                other(
                    Step(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.id,
                        content=result,
                        error="failed",
                    )
                )
            elif result:
                other(Step(role="tool", name=call.name, tool_call_id=call.id, content=result))
        # anything else is bookkeeping the grader does not need
    return Trajectory(steps=steps, task=task)


def _builtin_arguments(item: Mapping[str, Any]) -> dict[str, Any]:
    """What a hosted tool was asked to do, the search, the code or the action."""
    action = item.get("action")
    found = dict(action) if isinstance(action, Mapping) else {}
    for key, value in item.items():
        if key not in _BOOKKEEPING and key != "action" and value not in (None, "", [], {}):
            found.setdefault(key, value)
    return found


def _builtin_result(item: Mapping[str, Any]) -> str:
    """The logs of a code run or the passages a file search found, when the item has them."""
    outputs = item.get("outputs")
    if isinstance(outputs, list):
        texts = []
        for out in outputs:
            if isinstance(out, Mapping) and out.get("type") == "logs":
                texts.append(str(out.get("logs") or ""))
            elif isinstance(out, Mapping) and "image" in str(out.get("type", "")):
                texts.append("[image]")
        return "\n".join(t for t in texts if t)
    results = item.get("results")
    if isinstance(results, list):
        found = []
        for hit in results:
            if isinstance(hit, Mapping):
                source = hit.get("filename") or hit.get("file_id") or ""
                text = str(hit.get("text") or "")
                found.append(f"{source}: {text}" if source else text)
        return "\n\n".join(f for f in found if f)
    return ""


def _name_for(steps: list[Step], call_id: Any) -> str | None:
    for step in reversed(steps):
        for call in step.tool_calls:
            if call.id is not None and call.id == call_id:
                return call.name
    return None


def from_blocks(
    messages: Iterable[Mapping[str, Any]],
    *,
    system: str | None = None,
    agent: str | None = None,
    task: str | None = None,
) -> Trajectory:
    """Messages whose content is a list of typed blocks.

    Tool calls are ``tool_use`` blocks on assistant turns, and their results come
    back as ``tool_result`` blocks inside the next user turn.
    """
    steps: list[Step] = [Step(role="system", content=system)] if system else []
    names: dict[str, str] = {}
    for message in messages:
        role = _ROLES.get(str(message.get("role", "")).lower(), "user")
        content = message.get("content")
        if isinstance(content, str) or content is None:
            steps.append(Step(role=role, content=content or "", agent=_who(role, agent)))
            continue
        texts: list[str] = []
        calls: list[ToolCall] = []
        thoughts: list[str] = []
        results: list[Step] = []
        for block in content:
            kind = block.get("type")
            if kind == "text":
                texts.append(str(block.get("text", "")))
            elif kind in ("tool_use", "server_tool_use"):
                call = ToolCall(
                    name=str(block.get("name", "")),
                    arguments=block.get("input"),
                    id=block.get("id"),
                )
                if call.id:
                    names[call.id] = call.name
                calls.append(call)
            elif kind == "thinking":
                thoughts.append(str(block.get("thinking", "")))
            elif kind == "tool_result" or str(kind).endswith("_tool_result"):
                call_id = block.get("tool_use_id")
                body = text_of(block.get("content"))
                results.append(
                    Step(
                        role="tool",
                        content=body,
                        tool_call_id=call_id,
                        name=names.get(str(call_id)),
                        error=(body or "tool error") if block.get("is_error") else None,
                    )
                )
        # results go first, they answer the calls from the turn before
        steps.extend(results)
        if texts or calls or thoughts or not results:
            steps.append(
                Step(
                    role=role,
                    content="\n".join(t for t in texts if t),
                    tool_calls=calls,
                    reasoning="\n".join(thoughts) or None,
                    agent=_who(role, agent),
                )
            )
    return Trajectory(steps=steps, task=task)


def _speaker(message: Mapping[str, Any], role: str, agent: str | None) -> str | None:
    """Who took an assistant turn. Group chats put the speaker in ``name``."""
    named = message.get("agent")
    if not named and role == "assistant":
        named = message.get("name")
    if isinstance(named, str) and named:
        return named
    return agent if role == "assistant" else None


def _who(role: Role, agent: str | None) -> str | None:
    return agent if role == "assistant" else None


def from_smolagents(
    steps: Iterable[Mapping[str, Any]] | Any, *, agent: str | None = None
) -> Trajectory:
    """Memory steps from a smolagents agent.

    Pass ``agent.memory.get_full_steps()``, or the agent itself.
    """
    memory = getattr(steps, "memory", None)
    if memory is not None:
        steps = memory.get_full_steps()
    name = agent or None
    out: list[Step] = []
    task: str | None = None
    final: str | None = None
    for raw in steps:
        item = dict(raw)
        if "system_prompt" in item:
            out.append(Step(role="system", content=str(item["system_prompt"])))
        elif "task" in item and "step_number" not in item:
            task = str(item["task"])
            out.append(Step(role="user", content=task))
        elif "plan" in item:
            out.append(
                Step(
                    role="assistant", agent=name, content=str(item["plan"]), metadata={"plan": True}
                )
            )
        elif "step_number" in item or "model_output" in item:
            calls = [_chat_call(c) for c in item.get("tool_calls") or []]
            error = item.get("error")
            if isinstance(error, Mapping):
                error = error.get("message") or str(error)
            out.append(
                Step(
                    role="assistant",
                    agent=name,
                    content=text_of(item.get("model_output")),
                    tool_calls=calls,
                    metadata={"step_number": item.get("step_number"), **_smol_usage(item)},
                )
            )
            observations = item.get("observations")
            if observations or error:
                # parallel calls share one observation, joined in the order of their ids
                several = len(calls) > 1
                out.append(
                    Step(
                        role="tool",
                        name=", ".join(c.name for c in calls) or None,
                        tool_call_id=calls[0].id if calls else None,
                        content=text_of(observations),
                        error=str(error) if error else None,
                        metadata={"tool_call_ids": [c.id for c in calls]} if several else {},
                    )
                )
            if item.get("is_final_answer"):
                final = text_of(item.get("action_output"))
        elif "output" in item:
            final = text_of(item["output"])
    return Trajectory(steps=out, task=task, final_answer=final)


def _smol_usage(item: Mapping[str, Any]) -> dict[str, Any]:
    """Time and tokens a smolagents step recorded, under the keys swarm stats read."""
    out: dict[str, Any] = {}
    timing = item.get("timing")
    duration = timing.get("duration") if isinstance(timing, Mapping) else None
    if isinstance(duration, (int, float)):
        out["latency_ms"] = round(duration * 1000, 3)
    usage = item.get("token_usage")
    if isinstance(usage, Mapping):
        for key in ("input_tokens", "output_tokens"):
            if isinstance(usage.get(key), int):
                out[key] = usage[key]
    return out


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
        items = [i for i in data if isinstance(i, Mapping)]
        if any("step_number" in i or "system_prompt" in i for i in items):
            return from_smolagents(items, agent=agent)
        if any(i.get("type") not in (None, "message") for i in items):
            return from_responses(items, agent=agent)
        if any(_has_blocks(i) for i in items):
            return from_blocks(items, agent=agent)
        return from_chat(items, agent=agent)
    raise ValueError("could not tell what kind of agent log this is")


def load_trajectory(path: str, *, agent: str | None = None) -> Trajectory:
    """Read a JSON file holding a chat transcript, response items or a trajectory."""
    with open(path, encoding="utf-8") as f:
        return from_any(json.load(f), agent=agent)


def _has_blocks(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(b, Mapping) and b.get("type") in ("tool_use", "tool_result", "thinking")
        for b in content
    )


def _output_text(output: Any) -> str:
    """Tool output as text. Newer APIs send a list of content parts instead of a string."""
    if output is None or isinstance(output, str):
        return output or ""
    if isinstance(output, list) and all(isinstance(p, Mapping) and "type" in p for p in output):
        return text_of(output)
    return json.dumps(output, ensure_ascii=False)


def _call_output_text(output: Any) -> str:
    """What a computer, shell or patch call gave back. A computer call answers with a
    screenshot, which reads as a placeholder rather than its data url."""
    if isinstance(output, Mapping):
        kind = str(output.get("type", ""))
        if "image" in kind or "screenshot" in kind or kind in ("text", "input_text", "output_text"):
            text = text_of([output])
            if text:
                return text
    return _output_text(output)
