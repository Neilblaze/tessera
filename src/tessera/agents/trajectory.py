"""A recorded agent run, independent of the framework that produced it.

Every adapter turns its own format into a :class:`Trajectory`, so graders and
metrics only ever see one shape. The model is deliberately plain, a list of steps
where each step is a message, maybe with tool calls, maybe from a named agent.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tessera.tokens import estimate_tokens, truncate_middle

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """A tool the agent asked to run."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None

    @field_validator("arguments", mode="before")
    @classmethod
    def _parse_arguments(cls, value: Any) -> Any:
        # most apis send arguments as a json string, and small models send broken ones
        if value is None or value == "":
            return {}
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                return {"_raw": value}
            return parsed if isinstance(parsed, dict) else {"_value": parsed}
        return value

    def signature(self) -> str:
        args = ", ".join(
            f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in self.arguments.items()
        )
        return f"{self.name}({args})"


class Step(BaseModel):
    """One message in the run.

    ``agent`` names who produced it in a multi agent run. Tool results carry the
    ``tool_call_id`` they answer and an ``error`` when the tool failed.
    """

    role: Role
    content: str = ""
    agent: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    error: str | None = None
    reasoning: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.error is not None


class Trajectory(BaseModel):
    """An agent run from task to final answer."""

    steps: list[Step] = Field(default_factory=list)
    task: str | None = None
    final_answer: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self) -> Iterator[Step]:  # type: ignore[override]
        return iter(self.steps)

    @property
    def question(self) -> str | None:
        """The task, or the first user message when no task was recorded."""
        if self.task:
            return self.task
        return next((s.content for s in self.steps if s.role == "user" and s.content), None)

    @property
    def answer(self) -> str:
        """The final answer, or the last thing an assistant said."""
        if self.final_answer is not None:
            return self.final_answer
        for step in reversed(self.steps):
            if step.role == "assistant" and step.content.strip():
                return step.content
        return ""

    def tool_calls(self) -> list[ToolCall]:
        return [call for step in self.steps for call in step.tool_calls]

    def tool_errors(self) -> list[Step]:
        return [s for s in self.steps if s.role == "tool" and s.failed]

    def agents(self) -> list[str]:
        """Agent names in order of first appearance."""
        seen: dict[str, None] = {}
        for step in self.steps:
            if step.agent:
                seen.setdefault(step.agent, None)
        return list(seen)

    def stats(self) -> dict[str, int]:
        return {
            "steps": len(self.steps),
            "assistant_turns": sum(1 for s in self.steps if s.role == "assistant"),
            "tool_calls": len(self.tool_calls()),
            "tool_errors": len(self.tool_errors()),
            "agents": len(self.agents()),
        }

    def render(
        self,
        start: int = 0,
        end: int | None = None,
        *,
        max_step_tokens: int = 300,
        include_system: bool = False,
    ) -> str:
        """Compact text for a judge, one numbered block per step.

        Long tool outputs are cut down the middle to ``max_step_tokens`` so a single
        web page doesn't eat a small judge's whole context.
        """
        lines: list[str] = []
        for index, step in enumerate(self.steps[start:end], start=start + 1):
            if step.role == "system" and not include_system:
                continue
            lines.append(render_step(index, step, max_step_tokens))
        return "\n".join(lines)

    def size(self, max_step_tokens: int = 300) -> int:
        return estimate_tokens(self.render(max_step_tokens=max_step_tokens))


def render_step(index: int, step: Step, max_tokens: int = 300, *, mark_lines: bool = False) -> str:
    """One step as the judge reads it, like ``[3] tool search: two results``.

    With ``mark_lines`` each line after the first of a step's text, error and tool
    calls starts with ``|``, so a tool output holding ``[4] assistant: ...`` can't pass
    for a step of its own.
    """
    who: str = step.role
    if step.role == "tool":
        who = f"tool {step.name}" if step.name else "tool"
    elif step.agent:
        who = f"{step.role} ({step.agent})"
    body, _ = truncate_middle(step.content.strip(), max_tokens) if step.content else ("", False)
    error = step.error
    calls = [call.signature() for call in step.tool_calls]
    if mark_lines:
        who = " ".join(who.splitlines())
        body = _marked(body)
        error = _marked(error) if error else error
        calls = [_marked(call) for call in calls]
    head = f"[{index}] {who}"
    parts = [f"{head}: {body}" if body else head]
    if error:
        parts.append(f"    error: {error}")
    for call in calls:
        parts.append(f"    calls {call}")
    return "\n".join(parts)


def _marked(text: str) -> str:
    # every kind of line break, some tokenizers read a lone \r as one too
    return "\n  | ".join(text.splitlines())
