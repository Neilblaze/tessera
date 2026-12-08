"""Several servers running the same model, used as one judge.

A big run on one server waits on that server. Start the model on a few more, or a
few more ports, and put them in a :class:`JudgePool`. Each call goes to the
replica with the fewest calls in flight, and a call a replica failed on with an
outage goes once to another.

The replicas answer the same, so the pool has one name and one cache identity,
those of the model at its usual address. Cached replies are shared with runs that
used one of the replicas alone at that address, or the pool with replicas
elsewhere.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import httpx

from tessera import observe
from tessera.errors import CircuitOpenError, RetryableJudgeError
from tessera.judges.base import (
    Completion,
    Judge,
    JudgeKind,
    Message,
    judge_identity,
    judge_kind,
)

# what sends a call to another replica, an outage rather than an answer
FAILOVER: tuple[type[BaseException], ...] = (
    RetryableJudgeError,
    CircuitOpenError,
    ConnectionError,
    httpx.TransportError,
)

_log = observe.get_logger("judge")


class JudgePool:
    """Replicas of one model, each call going to the least busy one.

    ``judges`` are judge objects or spec strings for the same model, on different
    servers say, ``vllm:Qwen/Qwen3-4B@http://gpu1:8000/v1`` and the same at
    ``gpu2``. They must share a model name and every setting that changes an
    answer, everything in ``cache_identity`` but the address.

    A call goes to the replica with the fewest calls in flight, and replicas tied on
    that take turns. A call that fails with a
    :class:`~tessera.errors.RetryableJudgeError`, a
    :class:`~tessera.errors.CircuitOpenError` or a connection error, after the
    replica's own retries, is tried once on another replica. Any other error, like
    a prompt too long for the window, is the answer and goes back as it is.

    The pool takes the first replica's name, model and context window. Its
    ``cache_identity`` is the first replica's without ``base_url``, so a cache
    keys the pool's calls as it keys the model's at its usual address, wherever
    the replicas are. ``calls`` counts the calls each replica was given.
    """

    def __init__(self, judges: Sequence[Judge | str]) -> None:
        from tessera.judges.spec import resolve

        if isinstance(judges, str):
            raise TypeError("JudgePool takes a list of judges or specs, not one spec")
        replicas = [resolve(j) for j in judges]
        if not replicas:
            raise ValueError("a judge pool needs at least one judge")
        for judge in replicas:
            if judge_kind(judge) == "decision":
                raise TypeError(f"{judge.name} is a decision model, a judge pool holds chat judges")
        names = sorted({judge.name for judge in replicas})
        if len(names) > 1:
            raise ValueError(
                f"the judges in a pool must be replicas of one model, got {', '.join(names)}"
            )
        first = _answers(replicas[0])
        for judge in replicas[1:]:
            if _answers(judge) != first:
                raise ValueError(
                    f"the replicas of {names[0]} in a pool are set up differently, "
                    f"{first} and {_answers(judge)}, so they may answer differently"
                )
        self.replicas = replicas
        self.name = replicas[0].name
        self.model = getattr(replicas[0], "model", None) or self.name
        self.calls = [0] * len(replicas)
        self._busy = [0] * len(replicas)
        self._next = 0
        self._lock = threading.Lock()

    @property
    def kind(self) -> JudgeKind:
        return "chat"

    @property
    def context_window(self) -> int | None:
        found = getattr(self.replicas[0], "context_window", None)
        return found if isinstance(found, int) else None

    @property
    def in_flight(self) -> list[int]:
        """How many calls each replica has in flight now."""
        with self._lock:
            return list(self._busy)

    def cache_identity(self) -> dict[str, Any]:
        found = judge_identity(self.replicas[0])
        found.pop("base_url", None)
        return found

    def _pick(self, skip: int | None = None) -> int:
        """The least busy replica, starting the search where the last pick left off."""
        with self._lock:
            count = len(self.replicas)
            order = [(self._next + n) % count for n in range(count)]
            index = min((i for i in order if i != skip), key=lambda i: self._busy[i])
            self._busy[index] += 1
            self.calls[index] += 1
            self._next = (index + 1) % count
            return index

    async def _call(self, index: int, messages: Sequence[Message], options: Any) -> Completion:
        try:
            return await self.replicas[index].complete(messages, **options)
        finally:
            with self._lock:
                self._busy[index] -= 1

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        first = self._pick()
        try:
            return await self._call(first, messages, options)
        except FAILOVER as exc:
            if len(self.replicas) < 2:
                raise
            second = self._pick(skip=first)
            observe.note_retry()
            _log.info(
                "replica %d of %s failed, %s, trying replica %d",
                first + 1,
                self.name,
                exc,
                second + 1,
            )
            return await self._call(second, messages, options)

    async def aclose(self) -> None:
        for judge in self.replicas:
            close = getattr(judge, "aclose", None)
            if callable(close):
                await close()

    async def __aenter__(self) -> JudgePool:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


def _answers(judge: Judge) -> dict[str, Any]:
    """What a replica's answers depend on besides its name, its address left out."""
    found = judge_identity(judge)
    found.pop("base_url", None)
    return found
