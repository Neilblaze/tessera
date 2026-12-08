"""Rebuilding agent runs from OpenTelemetry GenAI spans.

Many agent frameworks can export traces that follow the GenAI semantic conventions.
That is often the only record of a run in production, so it is worth being able to
grade straight from it.

Accepts an OTLP JSON export (``resourceSpans``), the collector's file exporter output
with one export per line, the Python SDK's ``span.to_json()`` and console exporter
output, or a plain list of span dicts with ``name``, ``attributes`` and the usual ids
and timestamps. Message content comes from ``gen_ai.input.messages`` and
``gen_ai.output.messages`` when present, then from the older indexed
``gen_ai.prompt.N`` and ``gen_ai.completion.N`` attributes, then from span events,
and then from OpenInference's ``llm.input_messages`` and ``llm.output_messages``.
OpenInference and OpenLLMetry spans are read only in a trace with no GenAI spans of
their kind, since two instrumentations can record the same call.

Each step keeps the span and trace ids it came from in its metadata, the first
reply of a model call its token counts and model, and steps the time their span took
as ``latency_ms``.

``turns`` decides how the conversation is put back together. Every model call
repeats the history before it, so only part of its input is new. ``"suffix"``, the
default, follows each agent's history as it grows and takes what was added since
that agent's last call. ``"count"`` counts user messages across the whole trace and
takes the ones past the most seen so far, which misses a new user turn once a
framework trims the history, a sub-agent's task, and tool results that only show up
in the next call's input.

``"count"`` is the reading tessera used by default before 0.5. A trace 0.4 could
read gives the run it gave then, and the newer readings, span events, OpenInference
and OpenLLMetry spans, ``agent.name``, a status description and the SDK's
``parent_id``, fill in a trace 0.4 found nothing in or could not load. ``"suffix"``
always uses them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from tessera import observe
from tessera.agents.adapters import _output_text, text_of
from tessera.agents.trajectory import Role, Step, ToolCall, Trajectory

if TYPE_CHECKING:
    from tessera.runner import Sample

Span = dict[str, Any]
Turns = Literal["count", "suffix"]

_log = observe.get_logger("agents")

_CHAT = ("chat", "text_completion", "generate_content")
_ROLES: dict[str, Role] = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "model": "assistant",
    "ai": "assistant",
    "tool": "tool",
    "function": "tool",
    "ipython": "tool",
}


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


def _nanos(value: Any) -> int:
    """A timestamp as nanoseconds, from OTLP's integers or the SDK's ISO strings."""
    if value is None or value == "":
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    text = text.replace("Z", "+00:00")
    # fromisoformat before 3.11 takes three or six digits of a second, nothing else
    head, dot, rest = text.partition(".")
    if dot:
        digits = len(rest) - len(rest.lstrip("0123456789"))
        if digits:
            rest = rest[: min(digits, 6)].ljust(6, "0") + rest[digits:]
        text = f"{head}.{rest}"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return 0
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp() * 1_000_000) * 1000


def _context(raw: Mapping[str, Any], key: str) -> Any:
    context = raw.get("context")
    return context.get(key) if isinstance(context, Mapping) else None


def _span_id(raw: Mapping[str, Any]) -> Any:
    return raw.get("spanId", raw.get("span_id")) or _context(raw, "span_id")


def _trace_id(raw: Mapping[str, Any]) -> str:
    found = raw.get("traceId", raw.get("trace_id")) or _context(raw, "trace_id")
    return str(found) if found else ""


def spans_of(data: Any) -> list[Span]:
    """Flatten an OTLP export or a span list into plain dicts sorted by start time."""
    return _spans(_raw_list(data))


def _raw_list(data: Any) -> list[Mapping[str, Any]]:
    if isinstance(data, Mapping) and "resourceSpans" in data:
        return list(_raw_spans(data))
    if isinstance(data, Mapping) and "spans" in data:
        return list(data["spans"])
    if isinstance(data, Mapping) and "name" in data and "context" in data:
        return [data]
    if isinstance(data, list):
        return list(data)
    raise ValueError("expected an OTLP export or a list of spans")


def _loads_in_040(data: Any, raw: list[Mapping[str, Any]]) -> bool:
    """Whether 0.4 could read these spans. It took no single SDK span and raised on a
    start time that int() can't read, such as the SDK's ISO strings."""
    if isinstance(data, Mapping) and "resourceSpans" not in data and "spans" not in data:
        return False
    for s in raw:
        try:
            _start_040(s)
        except (TypeError, ValueError, OverflowError):
            return False
    return True


def _start_040(raw: Mapping[str, Any]) -> int:
    return int(raw.get("startTimeUnixNano", raw.get("start_time", 0)) or 0)


def _spans(raw: list[Mapping[str, Any]], *, legacy: bool = False) -> list[Span]:
    """Spans as plain dicts. ``legacy`` reads ids, parents, errors and start times the
    way 0.4 read them, for spans :func:`_loads_in_040` passed."""
    spans: list[Span] = []
    for s in raw:
        status = s.get("status") or {}
        code = status.get("code", status.get("status_code"))
        if legacy:
            failed = code in (2, "2", "ERROR", "STATUS_CODE_ERROR")
            message = status.get("message")
            parent = s.get("parentSpanId", s.get("parent_span_id"))
            span_id = s.get("spanId", s.get("span_id"))
            start = _start_040(s)
        else:
            failed = code in (2, "2", "ERROR", "STATUS_CODE_ERROR", "StatusCode.ERROR")
            message = status.get("message") or status.get("description")
            if message and not isinstance(message, str):
                # some exporters write a bare status code, like 429
                message = str(message)
            parent = s.get("parentSpanId", s.get("parent_span_id", s.get("parent_id")))
            span_id = _span_id(s)
            start = _nanos(s.get("startTimeUnixNano", s.get("start_time", 0)))
        spans.append(
            {
                "id": span_id,
                "parent": parent or None,
                "trace": _trace_id(s),
                "name": s.get("name", ""),
                "start": start,
                "end": _nanos(s.get("endTimeUnixNano", s.get("end_time", 0))),
                "attributes": _attributes(s.get("attributes")),
                "events": [
                    {
                        "name": str(e.get("name", "")),
                        "attributes": _attributes(e.get("attributes")),
                    }
                    for e in s.get("events") or []
                    if isinstance(e, Mapping)
                ],
                "error": (message or "error") if failed else None,
            }
        )
    spans.sort(key=lambda s: s["start"])
    return spans


def _messages(value: Any, *, legacy: bool = False) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return [{"role": "user", "parts": [{"type": "text", "content": value}]}]
    if isinstance(value, Mapping) and not legacy:
        value = [value]
    return [dict(m) for m in value if isinstance(m, Mapping)] if isinstance(value, list) else []


def _indexed(attrs: Mapping[str, Any], prefix: str) -> list[dict[str, Any]]:
    """The older ``gen_ai.prompt.0.role`` style, turned into message dicts."""
    found: dict[int, dict[str, Any]] = {}
    for key, value in attrs.items():
        if not key.startswith(prefix + "."):
            continue
        index, _, field_name = key[len(prefix) + 1 :].partition(".")
        if index.isdigit() and field_name:
            found.setdefault(int(index), {})[field_name] = value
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
        message = {"role": item.get("role", "assistant"), "parts": parts + calls}
        if item.get("tool_call_id"):
            message["tool_call_id"] = item["tool_call_id"]
        out.append(message)
    return out


def _as_parts(message: Mapping[str, Any]) -> dict[str, Any]:
    """A chat completions style message in the semconv shape with typed parts."""
    if "parts" in message:
        return dict(message)
    parts: list[dict[str, Any]] = []
    text = text_of(message.get("content"))
    refusal = message.get("refusal")
    if not text and isinstance(refusal, str):
        text = refusal
    if text:
        parts.append({"type": "text", "content": text})
    for raw in message.get("tool_calls") or []:
        if isinstance(raw, Mapping):
            fn = raw.get("function")
            fn = fn if isinstance(fn, Mapping) else {}
            parts.append(
                {
                    "type": "tool_call",
                    "name": fn.get("name") or raw.get("name") or "",
                    "arguments": fn.get("arguments", raw.get("arguments")),
                    "id": raw.get("id"),
                }
            )
    out: dict[str, Any] = {"role": message.get("role", "user"), "parts": parts}
    if message.get("tool_call_id"):
        out["tool_call_id"] = message["tool_call_id"]
    return out


def _openinference(attrs: Mapping[str, Any], prefix: str) -> list[dict[str, Any]]:
    """OpenInference's ``llm.input_messages.0.message.role`` style."""
    listed = attrs.get(prefix)
    if isinstance(listed, list):
        # some exports keep the messages as a list of nested or flat dicts
        flat: dict[str, Any] = {}
        for i, item in enumerate(listed):
            if isinstance(item, Mapping):
                for key, value in _flatten(item).items():
                    flat[f"{prefix}.{i}.{key}"] = value
        attrs = flat
    found: dict[int, dict[str, Any]] = {}
    for key, value in attrs.items():
        if not key.startswith(prefix + "."):
            continue
        index, _, field_name = key[len(prefix) + 1 :].partition(".")
        if index.isdigit() and field_name:
            found.setdefault(int(index), {})[field_name] = value
    out = []
    for _, item in sorted(found.items()):
        parts: list[dict[str, Any]] = []
        if item.get("message.content"):
            parts.append({"type": "text", "content": str(item["message.content"])})
        j = 0
        while any(k.startswith(f"message.contents.{j}.") for k in item):
            text = item.get(f"message.contents.{j}.message_content.text")
            if text:
                parts.append({"type": "text", "content": str(text)})
            j += 1
        n = 0
        while f"message.tool_calls.{n}.tool_call.function.name" in item:
            head = f"message.tool_calls.{n}.tool_call"
            parts.append(
                {
                    "type": "tool_call",
                    "name": item[f"{head}.function.name"],
                    "arguments": item.get(f"{head}.function.arguments"),
                    "id": item.get(f"{head}.id"),
                }
            )
            n += 1
        message: dict[str, Any] = {"role": item.get("message.role", "user"), "parts": parts}
        if item.get("message.tool_call_id"):
            message["tool_call_id"] = item["message.tool_call_id"]
        out.append(message)
    return out


def _flatten(item: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in item.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(_flatten(value, name + "."))
        elif isinstance(value, list) and value and all(isinstance(v, Mapping) for v in value):
            for i, sub in enumerate(value):
                out.update(_flatten(sub, f"{name}.{i}."))
        else:
            out[name] = value
    return out


# span events from older versions of the conventions, and what role each carries
_EVENT_ROLES = {
    "gen_ai.system.message": "system",
    "gen_ai.user.message": "user",
    "gen_ai.assistant.message": "assistant",
    "gen_ai.tool.message": "tool",
}


def _event_body(attrs: Mapping[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = dict(attrs)
    for key in ("gen_ai.event.content", "event.body", "body"):
        value = attrs.get(key)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                value = {"content": value}
        if isinstance(value, Mapping):
            body.update(value)
    for key in ("content", "tool_calls", "message"):
        value = body.get(key)
        if isinstance(value, str) and value[:1] in "[{":
            try:
                body[key] = json.loads(value)
            except ValueError:
                pass
    return body


def _event_messages(span: Span, side: Literal["input", "output"]) -> list[dict[str, Any]]:
    """Messages carried by span events rather than attributes."""
    out: list[dict[str, Any]] = []
    for event in span["events"]:
        name = event["name"]
        attrs = event["attributes"]
        if name == "gen_ai.client.inference.operation.details":
            out.extend(_messages(attrs.get(f"gen_ai.{side}.messages")))
        elif side == "input" and name == "gen_ai.content.prompt":
            out.extend(_as_parts(m) for m in _messages(attrs.get("gen_ai.prompt")))
        elif side == "output" and name == "gen_ai.content.completion":
            out.extend(_as_parts(m) for m in _messages(attrs.get("gen_ai.completion")))
        elif side == "input" and name in _EVENT_ROLES:
            body = _event_body(attrs)
            body.setdefault("role", _EVENT_ROLES[name])
            if name == "gen_ai.tool.message" and body.get("id"):
                body.setdefault("tool_call_id", body["id"])
            out.append(_as_parts(body))
        elif side == "output" and name == "gen_ai.choice":
            body = _event_body(attrs)
            message = body.get("message")
            message = dict(message) if isinstance(message, Mapping) else body
            message.setdefault("role", "assistant")
            out.append(_as_parts(message))
    return out


def _inputs(span: Span, *, legacy: bool = False) -> list[dict[str, Any]]:
    attrs = span["attributes"]
    found = _messages(attrs.get("gen_ai.input.messages"), legacy=legacy) or _indexed(
        attrs, "gen_ai.prompt"
    )
    if found or legacy:
        return found
    return _event_messages(span, "input") or _openinference(attrs, "llm.input_messages")


def _outputs(span: Span, *, legacy: bool = False) -> list[dict[str, Any]]:
    attrs = span["attributes"]
    found = _messages(attrs.get("gen_ai.output.messages"), legacy=legacy) or _indexed(
        attrs, "gen_ai.completion"
    )
    if found or legacy:
        return found
    return _event_messages(span, "output") or _openinference(attrs, "llm.output_messages")


def _call(part: Mapping[str, Any]) -> ToolCall:
    """A tool call part. An id that is a number is kept as text, and arguments that are
    not an object are kept under ``_value``, as ToolCall does for a json string."""
    arguments = part.get("arguments")
    if arguments is not None and not isinstance(arguments, (str, Mapping)):
        arguments = {"_value": arguments}
    call_id = part.get("id")
    return ToolCall(
        name=str(part.get("name", "")),
        arguments=arguments,
        id=call_id if call_id is None or isinstance(call_id, str) else str(call_id),
    )


def _parts(message: Mapping[str, Any]) -> tuple[str, list[ToolCall], str]:
    """Text, tool calls and reasoning out of a semconv message."""
    if "parts" not in message:
        return text_of(message.get("content")), [], ""
    texts: list[str] = []
    calls: list[ToolCall] = []
    thoughts: list[str] = []
    for part in message.get("parts") or []:
        if not isinstance(part, Mapping):
            continue
        kind = part.get("type")
        if kind == "text":
            texts.append(str(part.get("content") or ""))
        elif kind == "tool_call":
            calls.append(_call(part))
        elif kind == "reasoning":
            thoughts.append(str(part.get("content") or ""))
    return "\n".join(t for t in texts if t), calls, "\n".join(thoughts)


@dataclass
class _Message:
    """One message of a model call, read fully for suffix mode."""

    role: Role
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    thoughts: str = ""
    # tool results it carries, as call id and text
    answers: list[tuple[str | None, str]] = field(default_factory=list)

    def key(self) -> tuple[Any, ...]:
        return (
            self.role,
            self.text.strip(),
            tuple(c.id or c.name for c in self.calls),
            tuple(self.answers),
        )


def _read(message: Mapping[str, Any]) -> _Message:
    raw = _as_parts(message)
    role = _ROLES.get(str(raw.get("role", "user")).lower(), "user")
    found = _Message(role=role)
    texts: list[str] = []
    thoughts: list[str] = []
    for part in raw.get("parts") or []:
        if not isinstance(part, Mapping):
            continue
        kind = str(part.get("type", ""))
        if kind == "text":
            texts.append(str(part.get("content") or ""))
        elif kind == "tool_call":
            found.calls.append(_call(part))
        elif kind == "reasoning":
            thoughts.append(str(part.get("content") or ""))
        elif kind == "tool_call_response":
            response = part.get("response", part.get("result"))
            answer = _output_text(response)
            found.answers.append((str(part["id"]) if part.get("id") else None, answer))
        elif part.get("modality") in ("image", "audio", "video"):
            texts.append(f"[{part['modality']}]")
        else:
            # other content parts that carry text, or a placeholder for an image
            texts.append(text_of(dict(part)))
    found.text = "\n".join(t for t in texts if t)
    found.thoughts = "\n".join(t for t in thoughts if t)
    if role == "tool" and not found.answers:
        call_id = raw.get("tool_call_id")
        found.answers.append((str(call_id) if call_id else None, found.text))
        found.text = ""
    return found


def _operations(spans: list[Span], *, legacy: bool = False) -> dict[int, str | None]:
    """What each span did, keyed by ``id(span)``. OpenInference and OpenLLMetry spans
    count only in a trace with no GenAI spans of their kind, and not in the 0.4 reading."""
    found: dict[int, str | None] = {}
    for span in spans:
        op = span["attributes"].get("gen_ai.operation.name") or _guess_operation(span["name"])
        found[id(span)] = str(op) if op else None
    if legacy:
        return found
    kinds = {_kind(op) for op in found.values() if op}
    for span in spans:
        op = None if found[id(span)] else _other_operation(span)
        if op and _kind(op) not in kinds:
            found[id(span)] = op
    return found


def _kind(op: str) -> str:
    return "chat" if op in _CHAT else op


def _other_operation(span: Span) -> str | None:
    """What an OpenInference or OpenLLMetry span did, for spans without GenAI names."""
    attrs = span["attributes"]
    kind = str(attrs.get("openinference.span.kind", "")).upper()
    if kind:
        return {"LLM": "chat", "TOOL": "execute_tool", "AGENT": "invoke_agent"}.get(kind)
    request = attrs.get("llm.request.type")
    if request in ("chat", "completion"):
        return "chat" if request == "chat" else "text_completion"
    return None


def _first(attrs: Mapping[str, Any], *keys: str) -> Any:
    return next((attrs[k] for k in keys if attrs.get(k) not in (None, "")), None)


def _number(value: Any) -> int | None:
    try:
        return int(value) if value is not None and not isinstance(value, bool) else None
    except (TypeError, ValueError):
        return None


def _meta(span: Span, *, timing: bool = False, usage: bool = False) -> dict[str, Any]:
    """Ids, and when asked the time and tokens, of the span a step came from."""
    out: dict[str, Any] = {}
    if span["id"]:
        out["span_id"] = str(span["id"])
    if span["trace"]:
        out["trace_id"] = span["trace"]
    if timing and span["start"] and span["end"] >= span["start"]:
        out["latency_ms"] = round((span["end"] - span["start"]) / 1e6, 3)
    if usage:
        attrs = span["attributes"]
        model = _first(attrs, "gen_ai.response.model", "gen_ai.request.model", "llm.model_name")
        if model:
            out["model"] = str(model)
        used = {
            "input_tokens": _first(
                attrs,
                "gen_ai.usage.input_tokens",
                "gen_ai.usage.prompt_tokens",
                "llm.token_count.prompt",
            ),
            "output_tokens": _first(
                attrs,
                "gen_ai.usage.output_tokens",
                "gen_ai.usage.completion_tokens",
                "llm.token_count.completion",
            ),
        }
        for key, value in used.items():
            number = _number(value)
            if number is not None:
                out[key] = number
    return out


def _tool_step(
    span: Span, names: Mapping[str, str], agent: str | None, *, legacy: bool = False
) -> Step:
    attrs = span["attributes"]
    if legacy:
        call_id = attrs.get("gen_ai.tool.call.id")
        name = attrs.get("gen_ai.tool.name")
    else:
        call_id = _first(attrs, "gen_ai.tool.call.id", "tool.id", "tool_call.id")
        name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
    name = name or names.get(str(call_id), None)
    result = attrs.get("gen_ai.tool.call.result", attrs.get("output.value", ""))
    return Step(
        role="tool",
        name=str(name) if name else None,
        tool_call_id=str(call_id) if call_id else None,
        content=_output_text(result),
        error=span["error"],
        agent=agent,
        metadata=_meta(span, timing=True),
    )


def from_otel(data: Any, *, task: str | None = None, turns: Turns | None = None) -> Trajectory:
    """Build a trajectory from GenAI spans of one trace.

    ``turns`` is ``"suffix"``, the default, or ``"count"``, see the module notes.
    ``"count"`` gives the run 0.4 gave for a trace 0.4 read, and reads the rest with
    everything ``"suffix"`` knows. Spans of several traces are read as one run by
    counting, as before 0.5, when ``turns`` is left out, and ``"suffix"`` refuses
    them. :func:`load_otel` splits them into one run per trace.
    """
    if turns not in (None, "count", "suffix"):
        raise ValueError(f"turns should be count or suffix, got {turns!r}")
    raw = _raw_list(data)
    spans = _spans(raw)
    traces = {s["trace"] for s in spans if s["trace"]}
    if turns is None and len(traces) > 1:
        # 0.4 read these as one run without a word, so that stays
        _log.warning(
            "these spans come from %d traces and were read as one run by counting turns, "
            "load_otel splits them into one run per trace",
            len(traces),
        )
        turns = "count"
    if turns != "count":
        if len(traces) > 1:
            raise ValueError(
                f"these spans come from {len(traces)} traces, load_otel splits them into "
                "runs, or turns='count' reads them as one"
            )
        built = _by_suffix(spans, task)
    else:
        built = Trajectory(task=task)
        if _loads_in_040(data, raw):
            built = _by_count(_spans(raw, legacy=True), task, legacy=True)
        if not built.steps:
            built = _by_count(spans, task)
    if not built.steps:
        _log.warning("no model calls or tool runs in these %d spans, the run is empty", len(spans))
    if len(traces) == 1:
        built.metadata.setdefault("trace_id", next(iter(traces)))
    return built


def _agents(spans: list[Span], *, legacy: bool = False) -> dict[Any, str | None]:
    """The agent each span belongs to, from the nearest agent span above it. The 0.4
    reading knows only ``gen_ai.agent.name``."""
    by_id = {s["id"]: s for s in spans if s["id"]}
    found: dict[Any, str | None] = {}

    def own(span: Span) -> str | None:
        attrs = span["attributes"]
        name = attrs.get("gen_ai.agent.name")
        if not name and not legacy:
            name = attrs.get("agent.name")
            if not name and str(attrs.get("openinference.span.kind", "")).upper() == "AGENT":
                name = span["name"]
        return str(name) if name else None

    for span in spans:
        seen = 0
        current: Span | None = span
        name = None
        while current is not None and seen < 100:
            name = own(current)
            if name:
                break
            current = by_id.get(current["parent"]) if current["parent"] else None
            seen += 1
        found[id(span)] = name
    return found


def _by_count(spans: list[Span], task: str | None, *, legacy: bool = False) -> Trajectory:
    """The reconstruction behind ``turns="count"``, the default before 0.5. ``legacy``
    reads the spans only the ways 0.4 knew."""
    agents = _agents(spans, legacy=legacy)
    ops = _operations(spans, legacy=legacy)
    steps: list[Step] = []
    users_seen = 0
    tool_names: dict[str, str] = {}
    for span in spans:
        agent = agents[id(span)]
        op = ops[id(span)]
        if op in _CHAT:
            users = [m for m in _inputs(span, legacy=legacy) if m.get("role") == "user"]
            # each call repeats the history, only users we haven't seen are new
            for message in users[users_seen:]:
                text, _, _ = _parts(message)
                steps.append(Step(role="user", content=text, metadata=_meta(span)))
            users_seen = max(users_seen, len(users))
            outputs = _outputs(span, legacy=legacy)
            for n, message in enumerate(outputs):
                text, calls, thoughts = _parts(message)
                for call in calls:
                    if call.id:
                        tool_names[call.id] = call.name
                steps.append(
                    Step(
                        role="assistant",
                        content=text,
                        agent=agent,
                        tool_calls=calls,
                        reasoning=thoughts or None,
                        error=span["error"],
                        metadata=_meta(span, timing=n == 0, usage=n == 0),
                    )
                )
            if not outputs and span["error"]:
                steps.append(
                    Step(
                        role="assistant",
                        agent=agent,
                        error=span["error"],
                        metadata=_meta(span, timing=True, usage=True),
                    )
                )
        elif op == "execute_tool":
            steps.append(_tool_step(span, tool_names, agent, legacy=legacy))
    return Trajectory(steps=steps, task=task)


def _by_suffix(spans: list[Span], task: str | None) -> Trajectory:
    """Follow each agent's history and take what each call added to it."""
    agents = _agents(spans)
    ops = _operations(spans)
    parents = {s["parent"] for s in spans if s["parent"]}

    def when(span: Span) -> int:
        # a tool that ran a sub-agent finished after that agent's calls
        if ops[id(span)] == "execute_tool" and span["id"] in parents and span["end"]:
            return int(span["end"])
        return int(span["start"])

    steps: list[Step] = []
    histories: dict[str | None, list[tuple[Any, ...]]] = {}
    seen: set[tuple[Any, ...]] = set()
    answered: set[str] = set()
    tool_names: dict[str, str] = {}
    # the agents each reply is already in the run under
    credited: dict[tuple[Any, ...], set[str | None]] = {}
    # tool steps from spans with no call id, which the next call's input may repeat
    loose: set[int] = set()

    def say(message: _Message, agent: str | None, span: Span, *, first: bool) -> None:
        steps.append(_said(message, agent, span, first=first))
        credited.setdefault(message.key(), set()).add(agent)
        _name_calls(message, tool_names)

    def repeated(call_id: str | None, text: str, agent: str | None) -> bool:
        """Whether a tool span with no call id gave this result since the call that
        asked for it. Each such span stands in for one result."""
        name = tool_names.get(call_id) if call_id else None
        for step in reversed(steps):
            if step.role == "assistant" and step.tool_calls:
                # back as far as the call that asked, or this agent's last calls
                asked = any(c.id == call_id for c in step.tool_calls) if call_id else False
                if asked or step.agent == agent:
                    return False
            if id(step) not in loose or step.content != text:
                continue
            if not name or not step.name or step.name == name:
                loose.discard(id(step))
                return True
        return False

    def add_answer(call_id: str | None, text: str, span: Span, agent: str | None) -> None:
        if call_id and call_id in answered:
            return
        if call_id:
            answered.add(call_id)
        if repeated(call_id, text, agent):
            return
        name = tool_names.get(call_id) if call_id else None
        steps.append(
            Step(role="tool", name=name, tool_call_id=call_id, content=text, metadata=_meta(span))
        )

    for span in sorted(spans, key=when):
        agent = agents[id(span)]
        op = ops[id(span)]
        if op == "execute_tool":
            step = _tool_step(span, tool_names, agent)
            if step.tool_call_id and step.tool_call_id in answered:
                continue
            if step.tool_call_id:
                answered.add(step.tool_call_id)
            else:
                loose.add(id(step))
            seen.add(_Message(role="tool", answers=[(step.tool_call_id, step.content)]).key())
            steps.append(step)
            continue
        if op not in _CHAT:
            continue
        inputs = [m for m in (_read(m) for m in _inputs(span)) if m.role != "system"]
        keys = [m.key() for m in inputs]
        history = histories.get(agent, [])
        start = _anchor(keys, history)
        fresh = inputs[start:] if start is not None else [m for m in inputs if m.key() not in seen]
        for message in fresh:
            for call_id, text in message.answers:
                add_answer(call_id, text, span, agent)
            if message.role == "user" and (message.text or not message.answers):
                steps.append(Step(role="user", content=message.text, metadata=_meta(span)))
            elif message.role == "assistant" and not credited.get(message.key(), set()) - {agent}:
                # a reply another agent gave is in the run under its name already
                say(message, agent, span, first=False)
        outputs = [_read(m) for m in _outputs(span)]
        for n, message in enumerate(outputs):
            say(message, agent, span, first=n == 0)
        if not outputs and span["error"]:
            steps.append(
                Step(
                    role="assistant",
                    agent=agent,
                    error=span["error"],
                    metadata=_meta(span, timing=True, usage=True),
                )
            )
        grown = keys + [m.key() for m in outputs]
        histories[agent] = grown
        seen.update(grown)
    return Trajectory(steps=steps, task=task)


def _anchor(keys: list[tuple[Any, ...]], history: list[tuple[Any, ...]]) -> int | None:
    """Where the new part of a call's input starts, after the last message this agent
    saw. None when nothing lines up, a first call or a history rewritten."""
    if not history:
        return None
    last = history[-1]
    for end in range(len(keys), 0, -1):
        if keys[end - 1] != last:
            continue
        # check a couple of messages before it too, the same reply can come twice
        back = min(3, end, len(history))
        if keys[end - back : end] == history[len(history) - back :]:
            return end
    return None


def _said(message: _Message, agent: str | None, span: Span, *, first: bool) -> Step:
    return Step(
        role="assistant",
        content=message.text,
        agent=agent,
        tool_calls=message.calls,
        reasoning=message.thoughts or None,
        error=span["error"] if first else None,
        metadata=_meta(span, timing=first, usage=first),
    )


def _name_calls(message: _Message, names: dict[str, str]) -> None:
    for call in message.calls:
        if call.id:
            names[call.id] = call.name


def _guess_operation(name: str) -> str | None:
    """Span names follow ``{operation} {target}``, use that when the attribute is missing."""
    head = name.split(" ", 1)[0]
    return head if head in ("chat", "execute_tool", "invoke_agent", "text_completion") else None


def load_otel(
    path: str, *, task: str | None = None, turns: Turns | None = None
) -> list[Trajectory] | Trajectory:
    """Read an OTLP JSON file, the collector's JSONL or the SDK's console output.
    Several traces in one file come back as a list, one run per trace, with any
    ``turns``. That holds for an export in the older ``instrumentationLibrarySpans``
    shape too, which 0.4 read as one run. Pass the parsed file to
    ``from_otel(..., turns="count")`` to read such an export as one run.
    """
    documents, raw, traces = _grouped(path)
    if len(traces) <= 1:
        data: Any = documents[0] if len(documents) == 1 else raw
        return from_otel(data, task=task, turns=turns)
    return [from_otel(group, task=task, turns=turns) for group in traces.values()]


def _grouped(
    path: str,
) -> tuple[list[Any], list[Mapping[str, Any]], dict[str, list[Mapping[str, Any]]]]:
    """The documents in a file, every span in them, and the spans of each trace."""
    with open(path, encoding="utf-8") as f:
        documents = _documents(f.read())
    raw: list[Mapping[str, Any]] = []
    for document in documents:
        if isinstance(document, Mapping) and "name" in document and "context" in document:
            raw.append(document)
        else:
            raw.extend(_raw_spans(document))
    traces: dict[str, list[Mapping[str, Any]]] = {}
    for span in raw:
        traces.setdefault(_trace_id(span), []).append(span)
    return documents, raw, traces


@dataclass(frozen=True)
class TraceRun:
    """The run read from one trace, with the ids that link a grade back to it.

    ``trace_id`` is as the file wrote it, empty for spans that carry none, and
    ``span_id`` is the id of the trace's root span, None when the trace has no
    single span at its top.
    """

    trace_id: str
    span_id: str | None
    run: Trajectory


def load_traces(
    path: str, *, task: str | None = None, turns: Turns | None = None
) -> list[TraceRun]:
    """Every trace in a file as a :class:`TraceRun`, in the order the file has them.

    The runs are the ones :func:`load_otel` reads from the same file. This is what
    ``tessera grade --otel`` grades.
    """
    documents, raw, traces = _grouped(path)
    if not raw:
        raise ValueError(f"{path} holds no spans")
    if len(traces) == 1:
        data: Any = documents[0] if len(documents) == 1 else raw
        runs = [from_otel(data, task=task, turns=turns)]
    else:
        runs = [from_otel(group, task=task, turns=turns) for group in traces.values()]
    return [
        TraceRun(trace_id, _root(group), run)
        for (trace_id, group), run in zip(traces.items(), runs, strict=True)
    ]


def trace_samples(
    path: str, *, task: str | None = None, turns: Turns | None = None
) -> list[Sample]:
    """Every trace in a file as a sample to grade, the samples ``tessera grade --otel``
    grades.

    Each sample holds the trace's run, and its id is the trace id, or the trace's
    place in the file from 1 for spans with no trace id. Its metadata holds the
    ``trace_id`` and the root span's ``span_id`` when they are known, so
    :mod:`tessera.export` puts each grade on the trace it came from.
    """
    from tessera.runner import Sample

    samples = []
    for n, found in enumerate(load_traces(path, task=task, turns=turns), 1):
        metadata = {"trace_id": found.trace_id} if found.trace_id else {}
        if found.span_id:
            metadata["span_id"] = found.span_id
        samples.append(Sample(id=found.trace_id or str(n), trajectory=found.run, metadata=metadata))
    return samples


def _root(spans: list[Mapping[str, Any]]) -> str | None:
    """The id of the one span in a trace with no parent in it, None when not just one."""
    found = _spans(spans)
    ids = {s["id"] for s in found if s["id"]}
    roots = {s["id"] for s in found if s["id"] and s["parent"] not in ids}
    return str(next(iter(roots))) if len(roots) == 1 else None


def _documents(text: str) -> list[Any]:
    """Every JSON value in ``text``, one document, one per line or written back to back."""
    decoder = json.JSONDecoder()
    found: list[Any] = []
    at = 0
    while True:
        while at < len(text) and text[at].isspace():
            at += 1
        if at >= len(text):
            break
        value, at = decoder.raw_decode(text, at)
        found.append(value)
    if not found:
        raise ValueError("the file holds no spans")
    return found


def _raw_spans(data: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(data, Mapping) and "resourceSpans" in data:
        for resource in data["resourceSpans"]:
            for scope in resource.get(
                "scopeSpans", resource.get("instrumentationLibrarySpans", [])
            ):
                yield from scope.get("spans", [])
    elif isinstance(data, Mapping) and "spans" in data:
        yield from data["spans"]
    elif isinstance(data, list):
        yield from data
