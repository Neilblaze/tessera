"""Client for the OpenAI style chat completions API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from tessera.errors import JudgeError
from tessera.judges.base import Completion, Message
from tessera.judges.http import HTTPJudge
from tessera.judges.limits import CircuitBreaker, Limiter


class OpenAICompatible(HTTPJudge):
    """Client for servers that speak the OpenAI chat completions API.

    That covers vLLM, llama.cpp's llama-server, LM Studio, SGLang, Ollama's ``/v1``
    route and most hosted APIs. A ``schema`` call option goes out as a strict
    ``json_schema`` ``response_format``.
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
        extra_body: Mapping[str, Any] | None = None,
        max_in_flight: int | Limiter | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.context_window = context_window
        # sent with every request, vllm style chat_template_kwargs go here
        self.extra_body: dict[str, Any] = dict(extra_body or {})
        super().__init__(
            model,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
            headers=headers,
            transport=transport,
            max_in_flight=max_in_flight,
            breaker=breaker,
        )

    def cache_identity(self) -> dict[str, Any]:
        found = super().cache_identity()
        if self.extra_body:
            found["extra_body"] = self.extra_body
        return found

    def build_payload(self, messages: Sequence[Message], **options: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": self.shape(messages)}
        for key in (
            "temperature",
            "max_tokens",
            "seed",
            "stop",
            "top_p",
            "logprobs",
            "top_logprobs",
        ):
            if options.get(key) is not None:
                payload[key] = options[key]
        if options.get("schema") is not None:
            # a grader's constrained repair, see tessera.constrain
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": options["schema"], "strict": True},
            }
        for extra in (self.extra_body, options.get("extra_body") or {}):
            for key, value in extra.items():
                if isinstance(value, dict) and isinstance(payload.get(key), dict):
                    # merge, so a per call guardian_config keeps enable_thinking from tune()
                    payload[key] = {**payload[key], **value}
                else:
                    payload[key] = value
        return payload

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        payload = self.build_payload(messages, **options)
        data = await self._post("/chat/completions", payload)
        try:
            choice = data["choices"][0]
            message = choice.get("message") or {}
            usage = data.get("usage") or {}
            return Completion(
                text=_text(message.get("content")),
                # vLLM, llama-server and friends report thinking separately when asked to
                reasoning=message.get("reasoning_content") or message.get("reasoning"),
                model=data.get("model", self.model),
                finish_reason=choice.get("finish_reason"),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                top_logprobs=_top_logprobs(choice.get("logprobs")),
                raw=data,
            )
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise JudgeError(f"unexpected response shape from {self.base_url}") from exc


def _text(content: Any) -> str:
    """Message content as text, some servers send a list of parts."""
    if content is None:
        return ""
    if isinstance(content, list):
        return "".join(
            str(part.get("text") or "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def _top_logprobs(raw: Any) -> list[list[tuple[str, float]]] | None:
    """Alternatives per generated token from a chat completions ``logprobs`` field."""
    if not isinstance(raw, dict) or not isinstance(raw.get("content"), list):
        return None
    out: list[list[tuple[str, float]]] = []
    try:
        for position in raw["content"]:
            if not isinstance(position, dict):
                return None
            alternatives = position.get("top_logprobs") or [position]
            out.append(
                [
                    (str(a.get("token", "")), float(a["logprob"]))
                    for a in alternatives
                    if isinstance(a, dict) and a.get("logprob") is not None
                ]
            )
    except (TypeError, ValueError):
        # probabilities that don't read as numbers are as good as none
        return None
    return out
