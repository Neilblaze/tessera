"""Shared plumbing for judges that talk to a server over HTTP."""

from __future__ import annotations

import asyncio
import email.utils
import random
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from tessera import observe
from tessera.errors import (
    CircuitOpenError,
    ContextLengthError,
    JudgeError,
    RetryableJudgeError,
)
from tessera.judges.base import Message, shape_messages
from tessera.judges.limits import CircuitBreaker, Limiter

# 529 is how TypeSafe says it is overloaded
_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
# headers whose values are secrets, kept out of error messages
_SECRET_HEADERS = frozenset({"authorization", "proxy-authorization", "api-key", "x-api-key"})
_BEARER = re.compile(r"(?i)\b(bearer\s+)[\w.~+/=-]{8,}")

_log = observe.get_logger("judge")


class HTTPJudge:
    """Shared plumbing for judges that talk to a server over HTTP.

    ``max_in_flight`` caps the requests in flight to this judge's server, shared
    with every judge that has the same address and cap, or pass a
    :class:`~tessera.judges.limits.Limiter` to share one on purpose. ``breaker`` stops
    calling the server for a while after it failed several times in a row. Both are
    off by default, see :mod:`tessera.judges.limits`.
    """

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
        max_in_flight: int | Limiter | None = None,
        breaker: CircuitBreaker | None = None,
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
        # where the provider lives when no @url is given, set by from_spec
        self.home_url: str | None = None
        # chat template workarounds, usually set by profiles.tune
        self.fold_system = False
        self.system_suffix = ""
        if isinstance(max_in_flight, int) and max_in_flight < 1:
            raise ValueError("max_in_flight should be at least 1")
        self.max_in_flight = max_in_flight
        self.breaker = breaker

    def cache_identity(self) -> dict[str, Any]:
        """Settings besides the model name that change the answer, where not at default.

        Caches fold these into their keys, so two servers that both call their model
        ``any`` don't share replies. Keys and headers never go in.
        """
        from tessera.judges.spec import default_urls

        found: dict[str, Any] = {}
        if self.home_url is not None:
            moved = self.base_url != self.home_url.rstrip("/")
        else:
            # made by hand, any provider's usual address keeps the key it had
            moved = self.base_url not in default_urls()
        if moved:
            found["base_url"] = self.base_url
        if self.fold_system:
            found["fold_system"] = True
        if self.system_suffix:
            found["system_suffix"] = self.system_suffix
        return found

    def redact(self, text: str) -> str:
        """``text`` with this judge's key and any bearer token blanked out.

        Servers sometimes echo the key back in an error, and error text ends up in
        results, logs and tool output.
        """
        secrets = [self.api_key or ""]
        secrets += [v for k, v in self.headers.items() if k.lower() in _SECRET_HEADERS]
        for secret in secrets:
            if len(secret) >= 8:
                text = text.replace(secret, "[redacted]")
        return _BEARER.sub(r"\1[redacted]", text)

    def shape(self, messages: Sequence[Message]) -> list[Message]:
        return shape_messages(
            messages, fold_system=self.fold_system, system_suffix=self.system_suffix
        )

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

    def limiter(self) -> Limiter | None:
        """The limiter requests to this judge's server wait on, if there is one."""
        if self.max_in_flight is None or isinstance(self.max_in_flight, Limiter):
            return self.max_in_flight
        return Limiter.shared(self.base_url, self.max_in_flight)

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.base_url + path
        breaker = self.breaker
        if breaker is None:
            return await self._send(url, payload)
        ticket = _Ticket(breaker, url)
        try:
            result = await self._send(url, payload, ticket)
        except CircuitOpenError:
            # turned away before it was sent, says nothing about the server
            raise
        except RetryableJudgeError:
            # still unreachable, or still busy, after every retry
            breaker.failed(url, probe=ticket.probe)
            raise
        except JudgeError:
            # the server answered, it just didn't like the request
            breaker.succeeded(probe=ticket.probe)
            raise
        except BaseException:
            if ticket.probe:
                breaker.released()
            raise
        breaker.succeeded(probe=ticket.probe)
        return result

    async def _request(
        self, url: str, payload: dict[str, Any], ticket: _Ticket | None = None
    ) -> httpx.Response:
        limiter = self.limiter()
        if limiter is None:
            if ticket is not None:
                ticket.again()
            return await self._http().post(url, json=payload)
        async with limiter.slot():
            # the breaker may have opened while this call waited for the slot
            if ticket is not None:
                ticket.again()
            return await self._http().post(url, json=payload)

    async def _send(
        self, url: str, payload: dict[str, Any], ticket: _Ticket | None = None
    ) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._request(url, payload, ticket)
            except httpx.TransportError as exc:
                error = RetryableJudgeError(self.redact(f"could not reach {url}: {exc}"))
            else:
                if response.status_code < 400:
                    try:
                        result = response.json()
                    except (ValueError, RecursionError) as exc:
                        raise JudgeError(f"non json response from {url}") from exc
                    if not isinstance(result, dict):
                        kind = type(result).__name__
                        raise JudgeError(f"expected a JSON object from {url}, got {kind}")
                    return result
                text = self.redact(response.text[:2000])
                overflow = _context_overflow(response.status_code, text)
                if overflow is not None:
                    raise overflow
                if response.status_code not in _RETRY_STATUS:
                    raise JudgeError(
                        f"{response.status_code} from {url}: {text[:200]}",
                        status=response.status_code,
                        body=text,
                    )
                error = RetryableJudgeError(
                    f"{response.status_code} from {url}",
                    status=response.status_code,
                    body=text[:500],
                    retry_after=_retry_after(response),
                )
            if attempt == self.max_retries:
                raise error
            wait = error.retry_after or _backoff(attempt)
            observe.note_retry()
            _log.info("%s, retry %d of %d in %.1fs", error, attempt + 1, self.max_retries, wait)
            await asyncio.sleep(wait)
        raise AssertionError("unreachable")


class _Ticket:
    """One call's way past a circuit breaker, checked again before every request."""

    def __init__(self, breaker: CircuitBreaker, url: str) -> None:
        self.breaker = breaker
        self.url = url
        self.probe = breaker.check(url)

    def again(self) -> None:
        # calls that waited for a slot or a retry while the breaker opened stop here,
        # the probe goes on
        if not self.probe:
            self.probe = self.breaker.check(self.url)


def _backoff(attempt: int, base: float = 0.5, cap: float = 20.0) -> float:
    return min(cap, base * 2.0**attempt) * (0.5 + random.random() / 2)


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


# how servers say the prompt was too long, llama-server, vllm and sglang, ollama and lm studio,
# TypeSafe and tgi
_OVERFLOW = re.compile(
    r"exceed_context_size_error|max_tokens_exceeded|"
    r"maximum context length is (\d+)|context length of (\d+)|"
    r"exceeds the context|context window|n_ctx\D{0,20}(\d+)|too many tokens|prompt is too long|"
    r"`inputs` tokens \+ `max_new_tokens` must be <= (\d+)|"
    r"`inputs` must have less than (\d+) tokens",
    re.IGNORECASE,
)


# how long the server counted the prompt, llama-server, vllm, openai and both tgi forms
_PROMPT_TOKENS = re.compile(
    r'"n_prompt_tokens"\s*:\s*(\d+)|\((\d+) in the messages|resulted in (\d+) tokens|'
    r"Given: (\d+) `inputs` tokens|less than \d+ tokens\. Given: (\d+)",
    re.IGNORECASE,
)


def _context_overflow(status: int, text: str) -> ContextLengthError | None:
    if status not in (400, 413, 422, 500):
        return None
    match = _OVERFLOW.search(text)
    if match is None:
        return None
    limit = next((int(g) for g in match.groups() if g), None)
    if limit is None:
        found = re.search(r'"n_ctx"\s*:\s*(\d+)', text)
        limit = int(found.group(1)) if found else None
    hint = f", the server allows {limit} tokens" if limit else ""
    counted = _PROMPT_TOKENS.search(text)
    return ContextLengthError(
        f"prompt too long for the judge{hint}, set context_window lower",
        status=status,
        body=text,
        limit=limit,
        prompt_tokens=next((int(g) for g in counted.groups() if g), None) if counted else None,
    )
