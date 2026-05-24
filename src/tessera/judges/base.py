"""The judge protocol and the simplest judge, a plain function."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict, cast, runtime_checkable

Role = Literal["system", "user", "assistant"]


class Message(TypedDict):
    role: Role
    content: str


@dataclass(frozen=True)
class Completion:
    """Text the judge produced plus whatever usage the backend reported."""

    text: str
    reasoning: str | None = None
    model: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # one list per generated token, each holding (token, logprob) alternatives
    top_logprobs: list[list[tuple[str, float]]] | None = None
    raw: Any = field(default=None, repr=False, compare=False)


@runtime_checkable
class Judge(Protocol):
    name: str

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion: ...


GenerateFn = Callable[..., str | Completion | Awaitable[str | Completion]]


class FunctionJudge:
    """Wraps a function that takes a list of messages and returns text.

    The function may be sync or async, and may return a string or a ``Completion``.
    Options like ``temperature`` are forwarded only if the function takes ``**kwargs``.
    """

    def __init__(self, fn: GenerateFn, name: str = "function") -> None:
        self.fn = fn
        self.name = name
        self._forward = _takes_kwargs(fn)

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        out = self.fn(list(messages), **options) if self._forward else self.fn(list(messages))
        if inspect.isawaitable(out):
            out = await out
        if isinstance(out, Completion):
            return out
        if out is None:
            raise TypeError(f"judge function {self.name!r} returned None")
        return Completion(text=str(out), model=self.name)


def _takes_kwargs(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def shape_messages(
    messages: Sequence[Message], *, fold_system: bool = False, system_suffix: str = ""
) -> list[Message]:
    """Adjust messages for chat templates with quirks.

    ``fold_system`` moves system text into the first user turn, for templates that
    reject a system role. ``system_suffix`` appends a switch like ``/no_think``.
    """
    out: list[dict[str, str]] = [{"role": m["role"], "content": m["content"]} for m in messages]
    if system_suffix:
        if out and out[0]["role"] == "system":
            out[0]["content"] = f"{out[0]['content']}\n{system_suffix}".strip()
        else:
            out.insert(0, {"role": "system", "content": system_suffix})
    if fold_system and out and out[0]["role"] == "system":
        system = out.pop(0)["content"]
        if out and out[0]["role"] == "user":
            out[0]["content"] = f"{system}\n\n{out[0]['content']}"
        else:
            out.insert(0, {"role": "user", "content": system})
    return cast("list[Message]", out)
