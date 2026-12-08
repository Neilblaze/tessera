"""Client for decision models that answer the System One API.

Decision models don't write text. They read a ``state`` and a set of named, typed
questions, and answer each one with probabilities, all in one request. TypeSafe's
Jev introduced the API. Cloudflare's Clef and the open Laya models serve it too,
and so does any server that copies it.

    jev:jev-latest                          TypeSafe, needs TYPESAFE_API_KEY
    cloudflare:clef                         Workers AI, needs CLOUDFLARE_ACCOUNT_ID
                                            and CLOUDFLARE_API_TOKEN
    laya:auto                               laya-serve on localhost:8000
    systemone:Cloudflare/clef               any other server, localhost:30000
    systemone:openjev-latest@http://gpu:8080
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import httpx

from tessera import observe
from tessera.errors import JudgeError
from tessera.judges.base import Completion, Message
from tessera.judges.http import HTTPJudge
from tessera.judges.keys import env_key, same_host
from tessera.judges.limits import CircuitBreaker, Limiter

if TYPE_CHECKING:
    from tessera.cache import Cache

# the published schema allows 1 to 10 levels on a score question
MAX_SCORE_LEVELS = 10
# Workers AI and laya-serve refuse more than 64 questions in one request
MAX_QUESTIONS = 64

TYPESAFE_URL = "https://api.typesafe.ai"
WORKERS_AI_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run"
CLOUDFLARE_HOME = "https://api.cloudflare.com"
# default address and key variable for the servers people run themselves
LOCAL_SERVERS = {
    "laya": ("http://localhost:8000", "LAYA_API_KEY"),
    "systemone": ("http://localhost:30000", "SYSTEMONE_API_KEY"),
}

# token windows from each model's own docs, Jev's is the per question limit
JEV_CONTEXT = 32_768
JEV_LONG_CONTEXT = 262_144
WORKERS_AI_CONTEXT = {"clef": 65_536, "clef-flash": 24_576}
_WORKERS_AI_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# encode_record's default max_length on the open Clef weights
CLEF_CONTEXT = 16_384

DECISION_PROVIDERS = ("jev", "cloudflare", "laya", "systemone")
# model names that mean "let the server pick"
_AUTO = {"", "auto", "any", "default"}


@dataclass(frozen=True)
class Answers:
    """One reply, the answers keyed by question id."""

    model: str
    answers: dict[str, dict[str, Any]]
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0

    def truncated(self, question: str) -> bool:
        """True when the server says it cut the state to fit before this question.

        laya-serve reports it, hosted Jev refuses long input instead, and Workers AI
        trims without saying.
        """
        usage = self.usage
        flag = usage.get("truncated")
        # a flag on a normal reply, a count of windows on a long one
        cut = flag is True or _count(flag) > 0 or _count(usage.get("state_tokens_dropped")) > 0
        if not cut:
            return False
        ids = usage.get("truncated_questions")
        if isinstance(ids, list) and ids:
            return question in ids
        return True


def _count(value: Any) -> int:
    # True is an int to python but not a count
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


@runtime_checkable
class DecisionModel(Protocol):
    """What :class:`~tessera.Decision` needs from a decision model.

    ``decide`` asks every question in one request and returns :class:`Answers`,
    and ``max_questions`` is how many one request may hold. A decision model also
    sets ``kind = "decision"``, which is how graders tell it from a chat judge.
    :class:`SystemOne` is one. Write your own for a decision API that doesn't
    speak System One.
    """

    name: str
    max_questions: int

    async def decide(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> Answers: ...


class SystemOne(HTTPJudge):
    """Client for a decision model behind ``POST /v1/systemone``.

    ``model`` may be None for servers that pick a checkpoint themselves, laya-serve
    does. Workers AI puts each model on its own ``path`` and wraps the reply, which
    is handled. ``long_context`` sends TypeSafe's header that lifts Jev's limits to
    262k tokens. Pass a :class:`~tessera.cache.Cache` to keep replies on disk.
    """

    kind: ClassVar[str] = "decision"

    def __init__(
        self,
        model: str | None = "jev-latest",
        *,
        base_url: str = TYPESAFE_URL,
        path: str = "/v1/systemone",
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        headers: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        context_window: int | None = None,
        long_context: bool = False,
        max_questions: int = MAX_QUESTIONS,
        cache: Cache | None = None,
        max_in_flight: int | Limiter | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if max_questions < 1:
            raise ValueError("max_questions must be at least 1")
        merged = dict(headers or {})
        if long_context:
            merged.setdefault("TypeSafe-Danger-Zone-Long-Context", "true")
        super().__init__(
            model or "",
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
            headers=merged,
            transport=transport,
            max_in_flight=max_in_flight,
            breaker=breaker,
        )
        self.name = model or "auto"
        self.path = path if path.startswith("/") else "/" + path
        self.context_window = context_window
        self.max_questions = max_questions
        self.cache = cache

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        raise JudgeError(
            f"{self.name} is a decision model, it answers typed questions and writes no "
            "text, grade with tessera.Decision instead"
        )

    def payload(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        asked = {k: dict(v) for k, v in questions.items()}
        body: dict[str, Any] = {"state": state, "questions": asked}
        if self.model:
            body["model"] = self.model
        return body

    async def decide(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> Answers:
        """Ask every question in ``questions`` about ``state`` in one request."""
        return (await self._decide(state, questions, self.cache))[0]

    async def _decide(
        self, state: Any, questions: Mapping[str, Mapping[str, Any]], cache: Cache | None
    ) -> tuple[Answers, bool]:
        """``decide`` with the replies kept in ``cache``, and whether it was a hit.

        ``CachedJudge`` calls this with its own cache, so both share entries.
        """
        if not questions:
            raise ValueError("ask at least one question")
        if len(questions) > self.max_questions:
            raise ValueError(
                f"{len(questions)} questions in one request, {self.name} takes {self.max_questions}"
            )
        payload = self.payload(state, questions)
        key = self._cache_key(payload) if cache is not None else ""
        if cache is not None:
            hit = await asyncio.to_thread(cache.get, key)
            if hit is not None:
                observe.note_call(self.name, 0.0, cached=True)
                return read_reply(json.loads(hit.text), questions, latency_ms=0.0), True
        started = time.perf_counter()
        try:
            data = await self._post(self.path, payload)
            elapsed = (time.perf_counter() - started) * 1000
            data = unwrap(data)
            answers = read_reply(data, questions, latency_ms=elapsed)
        except Exception:
            observe.note_error()
            raise
        observe.note_call(self.name, elapsed / 1000)
        if cache is not None:
            reply = Completion(text=json.dumps(data), model=answers.model)
            await asyncio.to_thread(cache.put, key, reply)
        return answers, False

    def _cache_key(self, payload: Mapping[str, Any]) -> str:
        blob = json.dumps(
            {"url": self.base_url + self.path, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
        )
        return "systemone:" + hashlib.sha256(blob.encode()).hexdigest()


def unwrap(data: Mapping[str, Any]) -> dict[str, Any]:
    """Take the reply out of Workers AI's ``{"result": ..., "success": ...}`` envelope."""
    if "answers" not in data and "success" in data and "result" in data:
        if not data.get("success"):
            errors = data.get("errors") or []
            raise JudgeError(f"the server refused the request, {json.dumps(errors)[:300]}")
        inner = data.get("result")
        if not isinstance(inner, dict):
            raise JudgeError("the server sent an empty result")
        return inner
    return dict(data)


def read_reply(
    data: Mapping[str, Any], questions: Mapping[str, Any], *, latency_ms: float = 0.0
) -> Answers:
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise JudgeError(f"no answers in the reply, got keys {sorted(data)[:10]}")
    usage = data.get("usage")
    return Answers(
        model=str(data.get("model") or ""),
        answers={k: v for k, v in answers.items() if k in questions and isinstance(v, dict)},
        usage=dict(usage) if isinstance(usage, dict) else {},
        latency_ms=latency_ms,
    )


def probability(value: Any, what: str) -> float:
    """A probability from the reply, checked, with float noise at the ends clipped."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} is {value!r}, not a probability")
    if not -1e-6 <= value <= 1 + 1e-6:
        raise ValueError(f"{what} is {value}, outside 0 to 1")
    return min(1.0, max(0.0, float(value)))


def distribution(answer: Mapping[str, Any], keys: Sequence[str]) -> dict[str, float]:
    """The ``probabilities`` of a choice or score answer over ``keys``, summing to 1."""
    found = answer.get("probabilities")
    if not isinstance(found, dict):
        raise ValueError("answer has no probabilities")
    missing = [k for k in keys if k not in found]
    if missing:
        raise ValueError(f"answer has no probability for {missing}")
    probs = {k: probability(found[k], f"probability of {k}") for k in keys}
    total = sum(probs.values())
    if total <= 0:
        raise ValueError("probabilities add up to zero")
    return {k: p / total for k, p in probs.items()}


def decision_model(spec: str, *, forward_keys: bool | None = None, **options: Any) -> SystemOne:
    """Make a decision model client from a spec like ``jev:jev-latest``.

    ``forward_keys`` says whether the provider's env key goes along when ``@url``
    points somewhere else, see :mod:`tessera.judges.keys`.
    """
    from tessera.judges.spec import parse_spec

    provider, model, url = parse_spec(spec)
    if provider == "jev":
        options.setdefault("base_url", url or TYPESAFE_URL)
        if "api_key" not in options:
            target = str(options["base_url"])
            key = env_key("jev", "TYPESAFE_API_KEY", target, TYPESAFE_URL, forward_keys)
            if key is None and same_host(target, TYPESAFE_URL):
                raise ValueError("jev needs an api key, set TYPESAFE_API_KEY")
            options["api_key"] = key
        long = bool(options.get("long_context"))
        options.setdefault("context_window", JEV_LONG_CONTEXT if long else JEV_CONTEXT)
        return SystemOne(model, **options)
    if provider == "cloudflare":
        model = model.removeprefix("@cf/cloudflare/")
        if "path" not in options and not _WORKERS_AI_NAME.fullmatch(model):
            # the name goes into the request path, so it can't be allowed to steer it
            raise ValueError(f"{model!r} is not a Workers AI model name, like clef-flash")
        if "base_url" not in options and url is None:
            account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
            if not account:
                raise ValueError("cloudflare needs CLOUDFLARE_ACCOUNT_ID")
            options["base_url"] = WORKERS_AI_URL.format(account=account)
        elif url is not None:
            options.setdefault("base_url", url)
        if "api_key" not in options:
            target = str(options["base_url"])
            token = env_key(
                "cloudflare", "CLOUDFLARE_API_TOKEN", target, CLOUDFLARE_HOME, forward_keys
            )
            if token is None and same_host(target, CLOUDFLARE_HOME):
                raise ValueError("cloudflare needs an api token, set CLOUDFLARE_API_TOKEN")
            options["api_key"] = token
        options.setdefault("path", f"/@cf/cloudflare/{model}")
        options.setdefault("context_window", WORKERS_AI_CONTEXT.get(model))
        return SystemOne(model, **options)
    if provider in ("laya", "systemone"):
        home, key_env = LOCAL_SERVERS[provider]
        options.setdefault("base_url", url or home)
        if "api_key" not in options:
            # these run on your own boxes, so @url is the usual setup and the key follows it
            target = str(options["base_url"])
            options["api_key"] = env_key(provider, key_env, target, home, forward_keys, warn=False)
    if provider == "laya":
        return SystemOne(None if model.lower() in _AUTO else model, **options)
    if provider == "systemone":
        if "clef" in model.lower():
            options.setdefault("context_window", CLEF_CONTEXT)
        return SystemOne(None if model.lower() in _AUTO else model, **options)
    names = ", ".join(DECISION_PROVIDERS)
    raise ValueError(f"{provider!r} is not a decision model provider, try one of {names}")


def is_decision_spec(spec: str) -> bool:
    """True when ``spec`` names a decision model rather than a chat judge."""
    provider = spec.strip().partition(":")[0].lower()
    return provider in DECISION_PROVIDERS
