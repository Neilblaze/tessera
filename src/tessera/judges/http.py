"""Shared plumbing for judges that talk to a server over HTTP."""

from __future__ import annotations

import asyncio
import email.utils
import random
import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from tessera.errors import JudgeError, RetryableJudgeError
from tessera.judges.base import Message, shape_messages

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
        # chat template workarounds, usually set by profiles.tune
        self.fold_system = False
        self.system_suffix = ""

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
