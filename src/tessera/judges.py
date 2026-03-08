"""Judges are the models that do the grading.

Anything with an async ``complete`` method works. Wrap a plain function with
``FunctionJudge`` when you already have client code you like, or point
``OpenAICompatible`` at a local server.
"""

from __future__ import annotations

import asyncio
import email.utils
import inspect
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict, runtime_checkable

import httpx

from tessera.errors import JudgeError, RetryableJudgeError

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


_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class HTTPJudge:
    """Shared plumbing for judges that talk to a server over HTTP."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
        headers: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.headers = dict(headers or {})
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _http(self) -> httpx.AsyncClient:
        # an AsyncClient is tied to the loop it was made on, and grade_sync style
        # callers spin up a fresh loop every time
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            headers = {"Content-Type": "application/json", **self.headers}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                timeout=self.timeout, headers=headers, transport=self._transport
            )
            self._loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.base_url + path
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._http().post(url, json=payload)
            except httpx.TransportError as exc:
                error = RetryableJudgeError(f"could not reach {url}: {exc}")
            else:
                if response.status_code < 400:
                    try:
                        result: dict[str, Any] = response.json()
                    except ValueError as exc:
                        raise JudgeError(f"non json response from {url}") from exc
                    return result
                if response.status_code not in _RETRY_STATUS:
                    raise JudgeError(
                        f"{response.status_code} from {url}: {response.text[:200]}",
                        status=response.status_code,
                        body=response.text[:2000],
                    )
                error = RetryableJudgeError(
                    f"{response.status_code} from {url}",
                    status=response.status_code,
                    body=response.text[:500],
                    retry_after=_retry_after(response),
                )
            if attempt == self.max_retries:
                raise error
            await asyncio.sleep(error.retry_after or _backoff(attempt))
        raise AssertionError("unreachable")


class OpenAICompatible(HTTPJudge):
    """Client for servers that speak the OpenAI chat completions API.

    That covers vLLM, llama.cpp's llama-server, LM Studio, SGLang, Ollama's ``/v1``
    route and most hosted APIs.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
        headers: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        context_window: int | None = None,
    ) -> None:
        self.context_window = context_window
        super().__init__(
            model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
            headers=headers,
            transport=transport,
        )

    def build_payload(self, messages: Sequence[Message], **options: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": list(messages)}
        for key in ("temperature", "max_tokens", "seed", "stop", "top_p"):
            if options.get(key) is not None:
                payload[key] = options[key]
        payload.update(options.get("extra_body") or {})
        return payload

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        payload = self.build_payload(messages, **options)
        data = await self._post("/chat/completions", payload)
        try:
            choice = data["choices"][0]
            message = choice.get("message") or {}
        except (KeyError, IndexError, TypeError) as exc:
            raise JudgeError(f"unexpected response shape from {self.base_url}") from exc
        usage = data.get("usage") or {}
        return Completion(
            text=message.get("content") or "",
            # vLLM, llama-server and friends report thinking separately when asked to
            reasoning=message.get("reasoning_content") or message.get("reasoning"),
            model=data.get("model", self.model),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            raw=data,
        )


class Ollama(HTTPJudge):
    """Native client for a local Ollama server.

    Talks to ``/api/chat`` instead of the OpenAI route, since only the native API
    takes per request options like ``num_ctx`` and ``think``.
    """

    def __init__(
        self,
        model: str,
        *,
        host: str = "http://localhost:11434",
        num_ctx: int | None = None,
        think: bool | None = None,
        keep_alive: str | int | None = "10m",
        timeout: float = 300.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            model, base_url=host, timeout=timeout, max_retries=max_retries, transport=transport
        )
        self.num_ctx = num_ctx
        self.think = think
        self.keep_alive = keep_alive

    @property
    def context_window(self) -> int:
        # ollama falls back to a small window when num_ctx is not set
        return self.num_ctx or 4096

    def build_payload(self, messages: Sequence[Message], **options: Any) -> dict[str, Any]:
        opts: dict[str, Any] = {}
        renames = {"max_tokens": "num_predict"}
        for key in ("temperature", "max_tokens", "seed", "stop", "top_p"):
            if options.get(key) is not None:
                opts[renames.get(key, key)] = options[key]
        if self.num_ctx:
            opts["num_ctx"] = self.num_ctx
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "options": opts,
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        if self.think is not None:
            payload["think"] = self.think
        if options.get("format") is not None:
            payload["format"] = options["format"]
        return payload

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        try:
            data = await self._post("/api/chat", self.build_payload(messages, **options))
        except JudgeError as exc:
            if exc.status == 404 and "not found" in exc.body:
                raise JudgeError(
                    f"ollama has no model {self.model!r}, run `ollama pull {self.model}` first",
                    status=404,
                    body=exc.body,
                ) from exc
            raise
        message = data.get("message") or {}
        return Completion(
            text=message.get("content") or "",
            reasoning=message.get("thinking"),
            model=data.get("model", self.model),
            finish_reason=data.get("done_reason"),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            raw=data,
        )


def _backoff(attempt: int, base: float = 0.5, cap: float = 20.0) -> float:
    return min(cap, base * 2**attempt) * (0.5 + random.random() / 2)


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return min(60.0, max(0.0, float(value)))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError):
        return None
    return min(60.0, max(0.0, when - time.time()))
