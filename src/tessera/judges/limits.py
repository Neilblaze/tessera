"""Keeping a judge server from being swamped, and from being hammered once it's down.

A run can have far more calls in flight than ``parallel`` suggests. Every sample in
flight makes up to ``concurrency`` calls, every juror of a panel makes its own, and
a busy server gets retried. :class:`Limiter` caps how many requests go to one
server at a time, whoever sends them. :class:`CircuitBreaker` stops calling a
server that failed several times in a row, so an outage costs seconds instead of a
timeout per criterion, and tries it again after a cooldown.

Both are off unless a judge is given one, ``max_in_flight=4`` or
``breaker=CircuitBreaker()`` on any HTTP judge, or ``--max-in-flight`` and
``--circuit-breaker`` on the command line.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from tessera import observe
from tessera.errors import CircuitOpenError

_log = observe.get_logger("judge")


class Limiter:
    """At most ``limit`` requests in flight, across every judge that holds this limiter.

    Works across event loops, each loop gets its own count.
    """

    _shared: dict[tuple[str, int], Limiter] = {}
    _shared_lock = threading.Lock()

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("a limiter needs a limit of at least 1")
        self.limit = limit
        # a gate per loop and how many calls hold or wait on it, kept only while that
        # loop uses it, since a semaphore that was waited on holds on to its loop
        self._gates: dict[asyncio.AbstractEventLoop, tuple[asyncio.Semaphore, int]] = {}
        self._lock = threading.Lock()

    @classmethod
    def shared(cls, endpoint: str, limit: int) -> Limiter:
        """The limiter for ``endpoint`` with this ``limit``, the same one every time."""
        key = (endpoint.rstrip("/"), limit)
        with cls._shared_lock:
            found = cls._shared.get(key)
            if found is None:
                found = cls._shared[key] = cls(limit)
            return found

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        gate = self._enter(loop)
        try:
            async with gate:
                yield
        finally:
            self._leave(loop)

    def _enter(self, loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
        with self._lock:
            found = self._gates.get(loop)
            if found is None:
                # a loop closed with calls still in a slot never left them
                for old in [old for old in self._gates if old.is_closed()]:
                    del self._gates[old]
                found = (asyncio.Semaphore(self.limit), 0)
            gate, users = found
            self._gates[loop] = (gate, users + 1)
            return gate

    def _leave(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            found = self._gates.get(loop)
            if found is None:
                return
            gate, users = found
            if users > 1:
                self._gates[loop] = (gate, users - 1)
            else:
                del self._gates[loop]


class CircuitBreaker:
    """Stops calling a server after ``failures`` failed requests in a row.

    A failed request is one that still failed after its retries, because the server
    couldn't be reached or kept answering with a rate limit or a server error. A
    request the server turned down, like one for a model it doesn't have, doesn't
    count. Once open, calls fail at once with a :class:`~tessera.errors.CircuitOpenError`
    for ``cooldown`` seconds, calls waiting for a slot or a retry included. Then one
    call at a time goes through until one succeeds, and the count starts over.

    Share one breaker between the judges that talk to the same server.
    """

    def __init__(self, failures: int = 5, cooldown: float = 30.0) -> None:
        if failures < 1:
            raise ValueError("failures should be at least 1")
        if cooldown < 0:
            raise ValueError("cooldown can't be negative")
        self.failures = failures
        self.cooldown = cooldown
        self.streak = 0
        self.opened_at: float | None = None
        self._probing = False
        self._lock = threading.Lock()

    @property
    def open(self) -> bool:
        return self.opened_at is not None

    def check(self, url: str) -> bool:
        """Raise when calls to ``url`` should not be made now.

        Returns True when this call is the one let through to probe the server.
        """
        with self._lock:
            if self.opened_at is None:
                return False
            waited = time.monotonic() - self.opened_at
            if waited < self.cooldown or self._probing:
                left = max(0.0, self.cooldown - waited)
                raise CircuitOpenError(
                    f"not calling {url}, it failed {self.streak} times in a row, "
                    f"trying again in {left:.0f}s"
                )
            self._probing = True
            return True

    def succeeded(self, *, probe: bool = True) -> None:
        """The server answered.

        ``probe`` says whether this was the call :meth:`check` let through, only that
        call ends the probe. Leave it at True when you don't keep track.
        """
        with self._lock:
            if self.opened_at is not None:
                _log.info("circuit closed, the server answered again")
            self.streak = 0
            self.opened_at = None
            if probe:
                self._probing = False

    def failed(self, url: str, *, probe: bool = True) -> None:
        """A request still failed after its retries, ``probe`` as for :meth:`succeeded`."""
        with self._lock:
            self.streak += 1
            if probe:
                self._probing = False
            if self.streak >= self.failures:
                if self.opened_at is None:
                    _log.warning(
                        "circuit open, %s failed %d times in a row, pausing calls for %gs",
                        url,
                        self.streak,
                        self.cooldown,
                    )
                self.opened_at = time.monotonic()

    def released(self) -> None:
        """A probe that ended without saying anything about the server, cancelled say."""
        with self._lock:
            self._probing = False
