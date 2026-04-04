"""Remember judge replies so reruns cost nothing.

Handy while iterating on a rubric. Change one criterion and only that one goes back
to the model, everything else comes from the cache.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tessera.judges.base import Completion, Judge, Message

_SCHEMA = """
create table if not exists replies (
    key text primary key,
    model text,
    text text not null,
    reasoning text,
    finish_reason text,
    prompt_tokens integer,
    completion_tokens integer
)
"""


def cache_key(model: str, messages: Sequence[Message], options: dict[str, Any]) -> str:
    payload = {"model": model, "messages": list(messages), "options": options}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    """A small sqlite store. ``path=None`` keeps everything in memory."""

    def __init__(self, path: str | Path | None = ".tessera-cache.sqlite") -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._db = sqlite3.connect(
            str(self.path) if self.path else ":memory:", check_same_thread=False
        )
        with self._lock:
            self._db.execute(_SCHEMA)
            self._db.commit()

    def get(self, key: str) -> Completion | None:
        with self._lock:
            row = self._db.execute(
                "select model, text, reasoning, finish_reason, prompt_tokens, completion_tokens "
                "from replies where key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        model, text, reasoning, finish, prompt, completion = row
        return Completion(
            text=text,
            reasoning=reasoning,
            model=model,
            finish_reason=finish,
            prompt_tokens=prompt,
            completion_tokens=completion,
        )

    def put(self, key: str, completion: Completion) -> None:
        with self._lock:
            self._db.execute(
                "insert or replace into replies values (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    completion.model,
                    completion.text,
                    completion.reasoning,
                    completion.finish_reason,
                    completion.prompt_tokens,
                    completion.completion_tokens,
                ),
            )
            self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            return int(self._db.execute("select count(*) from replies").fetchone()[0])

    def clear(self) -> None:
        with self._lock:
            self._db.execute("delete from replies")
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


class CachedJudge:
    """Wraps a judge and answers repeated prompts from a ``Cache``.

    Sampled calls, with a temperature above zero, skip the cache unless
    ``cache_sampled`` is set, since getting a different answer is the point there.
    """

    def __init__(
        self, judge: Judge, cache: Cache | str | Path | None = None, *, cache_sampled: bool = False
    ) -> None:
        self.judge = judge
        self.name = judge.name
        self.cache = cache if isinstance(cache, Cache) else Cache(cache or ".tessera-cache.sqlite")
        self.cache_sampled = cache_sampled
        self.hits = 0
        self.misses = 0

    @property
    def context_window(self) -> int | None:
        return getattr(self.judge, "context_window", None)

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        sampled = (options.get("temperature") or 0) > 0
        if sampled and not self.cache_sampled:
            return await self.judge.complete(messages, **options)
        key = cache_key(self.name, messages, options)
        found = self.cache.get(key)
        if found is not None:
            self.hits += 1
            return found
        self.misses += 1
        completion = await self.judge.complete(messages, **options)
        self.cache.put(key, completion)
        return completion
