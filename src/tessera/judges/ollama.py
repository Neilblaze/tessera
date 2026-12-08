"""Native client for Ollama."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from tessera.errors import JudgeError
from tessera.judges.base import Completion, Message
from tessera.judges.http import HTTPJudge
from tessera.judges.limits import CircuitBreaker, Limiter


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
        max_in_flight: int | Limiter | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        super().__init__(
            model,
            base_url=host,
            timeout=timeout,
            max_retries=max_retries,
            transport=transport,
            max_in_flight=max_in_flight,
            breaker=breaker,
        )
        self.num_ctx = num_ctx
        self.think = think
        self.keep_alive = keep_alive

    def cache_identity(self) -> dict[str, Any]:
        found = super().cache_identity()
        if self.think is not None:
            found["think"] = self.think
        if self.num_ctx:
            found["num_ctx"] = self.num_ctx
        return found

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
            "messages": self.shape(messages),
            "stream": False,
            "options": opts,
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        if self.think is not None:
            payload["think"] = self.think
        if options.get("format") is not None:
            payload["format"] = options["format"]
        elif options.get("schema") is not None:
            # a grader's constrained repair, ollama takes a json schema as the format
            payload["format"] = options["schema"]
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
        if not isinstance(message, dict):
            raise JudgeError(f"unexpected response shape from {self.base_url}")
        return Completion(
            text=str(message.get("content") or ""),
            reasoning=message.get("thinking"),
            model=data.get("model", self.model),
            finish_reason=data.get("done_reason"),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            raw=data,
        )
