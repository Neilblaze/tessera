"""Rebuilding agent runs from OpenTelemetry GenAI spans.

Many agent frameworks can export traces that follow the GenAI semantic conventions.
That is often the only record of a run in production, so it is worth being able to
grade straight from it.

Accepts an OTLP JSON export (``resourceSpans``), or a plain list of span dicts with
``name``, ``attributes`` and the usual ids and timestamps. Message content comes from
``gen_ai.input.messages`` and ``gen_ai.output.messages`` when present, and from the
older indexed ``gen_ai.prompt.N`` and ``gen_ai.completion.N`` attributes otherwise.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from tessera.agents.adapters import text_of
from tessera.agents.trajectory import Step, ToolCall, Trajectory

Span = dict[str, Any]


def _value(raw: Any) -> Any:
    """Unwrap an OTLP AnyValue."""
    if not isinstance(raw, Mapping):
        return raw
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in raw:
            return raw[key]
    if "intValue" in raw:
        return int(raw["intValue"])
    if "arrayValue" in raw:
        return [_value(v) for v in raw["arrayValue"].get("values", [])]
    if "kvlistValue" in raw:
        return {kv["key"]: _value(kv.get("value")) for kv in raw["kvlistValue"].get("values", [])}
    return raw


def _attributes(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, list):
        return {item["key"]: _value(item.get("value")) for item in raw if "key" in item}
    return {}


def spans_of(data: Any) -> list[Span]:
    """Flatten an OTLP export or a span list into plain dicts sorted by start time."""
    raw: list[Mapping[str, Any]] = []
    if isinstance(data, Mapping) and "resourceSpans" in data:
        for resource in data["resourceSpans"]:
            for scope in resource.get(
                "scopeSpans", resource.get("instrumentationLibrarySpans", [])
            ):
                raw.extend(scope.get("spans", []))
    elif isinstance(data, Mapping) and "spans" in data:
        raw = list(data["spans"])
    elif isinstance(data, list):
        raw = list(data)
    else:
        raise ValueError("expected an OTLP export or a list of spans")
    spans: list[Span] = []
    for s in raw:
        status = s.get("status") or {}
        code = status.get("code", status.get("status_code"))
        failed = code in (2, "2", "ERROR", "STATUS_CODE_ERROR")
        spans.append(
            {
                "id": s.get("spanId", s.get("span_id")),
                "parent": s.get("parentSpanId", s.get("parent_span_id")) or None,
                "name": s.get("name", ""),
                "start": int(s.get("startTimeUnixNano", s.get("start_time", 0)) or 0),
                "attributes": _attributes(s.get("attributes")),
                "error": (status.get("message") or "error") if failed else None,
            }
        )
    spans.sort(key=lambda s: s["start"])
    return spans


def _messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [{"role": "user", "parts": [{"type": "text", "content": value}]}]
    return [dict(m) for m in value if isinstance(m, Mapping)] if isinstance(value, list) else []


def _indexed(attrs: Mapping[str, Any], prefix: str) -> list[dict[str, Any]]:
    """The older ``gen_ai.prompt.0.role`` style, turned into message dicts."""
    found: dict[int, dict[str, Any]] = {}
    for key, value in attrs.items():
        if not key.startswith(prefix + "."):
            continue
        index, _, field = key[len(prefix) + 1 :].partition(".")
        if index.isdigit() and field:
            found.setdefault(int(index), {})[field] = value
    out = []
    for _, item in sorted(found.items()):
        calls = []
        n = 0
        while f"tool_calls.{n}.name" in item:
            calls.append(
                {
                    "type": "tool_call",
                    "name": item[f"tool_calls.{n}.name"],
                    "arguments": item.get(f"tool_calls.{n}.arguments"),
                    "id": item.get(f"tool_calls.{n}.id"),
                }
            )
            n += 1
        parts: list[dict[str, Any]] = [{"type": "text", "content": item.get("content", "")}]
        out.append({"role": item.get("role", "assistant"), "parts": parts + calls})
    return out


def _parts(message: Mapping[str, Any]) -> tuple[str, list[ToolCall], str]:
    """Text, tool calls and reasoning out of a semconv message."""
    if "parts" not in message:
        return text_of(message.get("content")), [], ""
    texts: list[str] = []
    calls: list[ToolCall] = []
    thoughts: list[str] = []
    for part in message.get("parts") or []:
        kind = part.get("type")
        if kind == "text":
            texts.append(str(part.get("content") or ""))
        elif kind == "tool_call":
            calls.append(
                ToolCall(
                    name=str(part.get("name", "")),
                    arguments=part.get("arguments"),
                    id=part.get("id"),
                )
            )
        elif kind == "reasoning":
            thoughts.append(str(part.get("content") or ""))
    return "\n".join(t for t in texts if t), calls, "\n".join(thoughts)


def from_otel(data: Any, *, task: str | None = None) -> Trajectory:
    """Build a trajectory from GenAI spans of one trace."""
    spans = spans_of(data)
    by_id = {s["id"]: s for s in spans if s["id"]}

    def agent_of(span: Span) -> str | None:
        seen = 0
        current: Span | None = span
        while current is not None and seen < 100:
            name = current["attributes"].get("gen_ai.agent.name")
            if name:
                return str(name)
            current = by_id.get(current["parent"]) if current["parent"] else None
            seen += 1
        return None

    steps: list[Step] = []
    users_seen = 0
    tool_names: dict[str, str] = {}
    for span in spans:
        attrs = span["attributes"]
        op = attrs.get("gen_ai.operation.name") or _guess_operation(span["name"])
        if op in ("chat", "text_completion", "generate_content"):
            inputs = _messages(attrs.get("gen_ai.input.messages")) or _indexed(
                attrs, "gen_ai.prompt"
            )
            users = [m for m in inputs if m.get("role") == "user"]
            # each call repeats the history, only users we haven't seen are new
            for message in users[users_seen:]:
                text, _, _ = _parts(message)
                steps.append(Step(role="user", content=text))
            users_seen = max(users_seen, len(users))
            outputs = _messages(attrs.get("gen_ai.output.messages")) or _indexed(
                attrs, "gen_ai.completion"
            )
            for message in outputs:
                text, calls, thoughts = _parts(message)
                for call in calls:
                    if call.id:
                        tool_names[call.id] = call.name
                steps.append(
                    Step(
                        role="assistant",
                        content=text,
                        agent=agent_of(span),
                        tool_calls=calls,
                        reasoning=thoughts or None,
                        error=span["error"],
                    )
                )
            if not outputs and span["error"]:
                steps.append(Step(role="assistant", agent=agent_of(span), error=span["error"]))
        elif op == "execute_tool":
            call_id = attrs.get("gen_ai.tool.call.id")
            name = attrs.get("gen_ai.tool.name") or tool_names.get(str(call_id), None)
            result = attrs.get("gen_ai.tool.call.result", attrs.get("output.value", ""))
            steps.append(
                Step(
                    role="tool",
                    name=str(name) if name else None,
                    tool_call_id=str(call_id) if call_id else None,
                    content=result if isinstance(result, str) else json.dumps(result),
                    error=span["error"],
                    agent=agent_of(span),
                )
            )
    return Trajectory(steps=steps, task=task)


def _guess_operation(name: str) -> str | None:
    """Span names follow ``{operation} {target}``, use that when the attribute is missing."""
    head = name.split(" ", 1)[0]
    return head if head in ("chat", "execute_tool", "invoke_agent", "text_completion") else None


def load_otel(path: str, *, task: str | None = None) -> list[Trajectory] | Trajectory:
    """Read an OTLP JSON file. Several traces in one file come back as a list."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    traces: dict[str, list[Mapping[str, Any]]] = {}
    for raw in _raw_spans(data):
        traces.setdefault(str(raw.get("traceId", raw.get("trace_id", ""))), []).append(raw)
    if len(traces) <= 1:
        return from_otel(data, task=task)
    return [from_otel(group, task=task) for group in traces.values()]


def _raw_spans(data: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(data, Mapping) and "resourceSpans" in data:
        for resource in data["resourceSpans"]:
            for scope in resource.get("scopeSpans", []):
                yield from scope.get("spans", [])
    elif isinstance(data, Mapping) and "spans" in data:
        yield from data["spans"]
    elif isinstance(data, list):
        yield from data
