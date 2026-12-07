"""Remember judge replies so reruns cost nothing.

Handy while iterating on a rubric. Change one criterion and only that one goes back
to the model, everything else comes from the cache.

The file is plain sqlite. Replies live in ``replies``, which keeps the layout it
has always had, so older versions of tessera can share a file with newer ones.
Token probabilities live in a side table next to it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tessera import observe
from tessera.judges.base import Completion, Judge, JudgeWrapper, Message, judge_kind
from tessera.judges.base import judge_identity as judge_identity
from tessera.judges.systemone import Answers, SystemOne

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
# token probabilities for a reply. text_sha ties a row to the reply it came with, so
# a reply rewritten by a version that doesn't know this table can't pick up stale
# ones. data is null when probabilities were asked for and the server sent none.
_LOGPROBS = """
create table if not exists logprobs (
    key text primary key,
    text_sha text not null,
    data text
)
"""
_PUT_REPLY = "insert or replace into replies values (?, ?, ?, ?, ?, ?, ?)"
_log = observe.get_logger("cache")
SCHEMA_VERSION = 1
KEY_VERSIONS = (1, 2)


def cache_key(
    model: str,
    messages: Sequence[Message],
    options: dict[str, Any],
    identity: dict[str, Any] | None = None,
) -> str:
    """The key for one call. ``identity`` is left out when empty, as keys used to be."""
    payload: dict[str, Any] = {"model": model, "messages": list(messages), "options": options}
    if identity:
        payload["identity"] = identity
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _warn(action: str, exc: Exception) -> None:
    warnings.warn(f"judge cache {action} failed, carrying on without it, {exc}", stacklevel=3)


_GET = (
    "select r.model, r.text, r.reasoning, r.finish_reason, r.prompt_tokens, "
    "r.completion_tokens, l.text_sha, l.data "
    "from replies r left join logprobs l on l.key = r.key where r.key = ?"
)
# for a read only file from before the logprobs table
_GET_PLAIN = (
    "select model, text, reasoning, finish_reason, prompt_tokens, completion_tokens, "
    "null, null from replies where key = ?"
)


def _open(target: str) -> tuple[sqlite3.Connection, bool]:
    """A connection with the tables in place, and whether it has the logprobs table."""
    db = sqlite3.connect(target, check_same_thread=False, timeout=30)
    try:
        if target != ":memory:":
            try:
                # readers don't wait for writers, handy when several runs share a file
                db.execute("pragma journal_mode=wal")
            except sqlite3.Error:
                pass
        db.execute("pragma busy_timeout = 30000")
        db.execute(_SCHEMA)
        try:
            db.execute(_LOGPROBS)
            version = int(db.execute("pragma user_version").fetchone()[0])
            if version < SCHEMA_VERSION:
                db.execute(f"pragma user_version = {SCHEMA_VERSION}")
            db.commit()
        except sqlite3.Error:
            # a file we can read but not write, its replies still count
            db.rollback()
        found = db.execute(
            "select 1 from sqlite_master where type = 'table' and name = 'logprobs'"
        ).fetchone()
        db.execute("select key from replies limit 1").fetchall()
    except sqlite3.Error:
        db.close()
        raise
    return db, found is not None


class Cache:
    """A small sqlite store. ``path=None`` keeps everything in memory.

    A cache that can't be read or written warns and acts as a miss, it never stops
    a run. New files are readable by their owner only, they hold what you graded.
    """

    def __init__(self, path: str | Path | None = ".tessera-cache.sqlite") -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        on_disk = self.path is not None and str(self.path) != ":memory:"
        if on_disk and self.path is not None and not self.path.exists():
            try:
                # create it private before sqlite does, with the umask's looser default
                os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
            except OSError:
                pass  # sqlite says what is wrong below
        try:
            self._db, self._logprobs = _open(str(self.path) if on_disk else ":memory:")
        except sqlite3.Error as exc:
            _warn("open", exc)
            self._db, self._logprobs = _open(":memory:")

    def get(self, key: str, *, logprobs: bool = False) -> Completion | None:
        """The stored reply, or None.

        With ``logprobs``, a reply stored without its token probabilities is a miss,
        so the call is made again and the probabilities kept this time.
        """
        try:
            with self._lock:
                row = self._db.execute(_GET if self._logprobs else _GET_PLAIN, (key,)).fetchone()
        except sqlite3.Error as exc:
            _warn("read", exc)
            return None
        if row is None:
            return None
        model, text, reasoning, finish, prompt, completion, text_sha, data = row
        known = text_sha is not None and text_sha == _sha(text)
        if logprobs and not known:
            return None
        top = None
        if known and data is not None:
            try:
                top = [[(str(t), float(p)) for t, p in position] for position in json.loads(data)]
            except (ValueError, TypeError):
                if logprobs:
                    return None
        return Completion(
            text=text,
            reasoning=reasoning,
            model=model,
            finish_reason=finish,
            prompt_tokens=prompt,
            completion_tokens=completion,
            top_logprobs=top,
        )

    def put(self, key: str, completion: Completion, *, logprobs: bool = False) -> None:
        """Store a reply, and its token probabilities when it has them or ``logprobs``."""
        reply = (
            key,
            completion.model,
            completion.text,
            completion.reasoning,
            completion.finish_reason,
            completion.prompt_tokens,
            completion.completion_tokens,
        )
        try:
            with self._lock:
                self._db.execute(_PUT_REPLY, reply)
                keep = logprobs or completion.top_logprobs is not None
                if self._logprobs and keep:
                    data = None
                    if completion.top_logprobs is not None:
                        data = json.dumps(completion.top_logprobs, ensure_ascii=False)
                    self._db.execute(
                        "insert or replace into logprobs values (?, ?, ?)",
                        (key, _sha(completion.text), data),
                    )
                elif self._logprobs:
                    self._db.execute("delete from logprobs where key = ?", (key,))
                self._db.commit()
        except sqlite3.Error as exc:
            _warn("write", exc)

    def __len__(self) -> int:
        with self._lock:
            return int(self._db.execute("select count(*) from replies").fetchone()[0])

    def clear(self) -> None:
        with self._lock:
            self._db.execute("delete from replies")
            if self._logprobs:
                self._db.execute("delete from logprobs")
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


class CachedJudge(JudgeWrapper):
    """Wraps a judge and answers repeated prompts from a ``Cache``.

    Sampled calls, with a temperature above zero, skip the cache unless
    ``cache_sampled`` is set, since getting a different answer is the point there.

    Keys cover the model name, the messages, the call options, and the judge settings
    that change its answers when they are not at their defaults, see
    ``cache_identity`` on the HTTP judges. ``key_version=1`` leaves the settings out,
    as keys were before 0.4, to keep hitting entries an older version wrote for a
    judge with such settings.

    Around a :class:`~tessera.judges.SystemOne` client it caches ``decide`` too, see
    :meth:`decide`. Other decision models bring their own cache.
    """

    def __init__(
        self,
        judge: Judge,
        cache: Cache | str | Path | None = None,
        *,
        cache_sampled: bool = False,
        key_version: int = 2,
    ) -> None:
        if key_version not in KEY_VERSIONS:
            raise ValueError(f"key_version should be one of {KEY_VERSIONS}")
        if judge_kind(judge) == "decision" and not isinstance(judge, SystemOne):
            raise TypeError(
                f"CachedJudge caches chat judges and SystemOne clients, give {judge.name} "
                "its own cache"
            )
        super().__init__(judge)
        self.cache = cache if isinstance(cache, Cache) else Cache(cache or ".tessera-cache.sqlite")
        self.cache_sampled = cache_sampled
        self.key_version = key_version
        self.hits = 0
        self.misses = 0

    def key(self, messages: Sequence[Message], options: dict[str, Any]) -> str:
        identity = judge_identity(self.judge) if self.key_version >= 2 else None
        return cache_key(self.name, messages, options, identity)

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        sampled = (options.get("temperature") or 0) > 0
        if sampled and not self.cache_sampled:
            return await self.judge.complete(messages, **options)
        key = self.key(messages, options)
        wants = bool(options.get("logprobs"))
        found = await asyncio.to_thread(self.cache.get, key, logprobs=wants)
        if found is not None:
            self.hits += 1
            observe.note_cache_hit()
            _log.debug("hit for %s, key %s", self.name, key[:12])
            return found
        self.misses += 1
        _log.debug("miss for %s, key %s", self.name, key[:12])
        completion = await self.judge.complete(messages, **options)
        await asyncio.to_thread(self.cache.put, key, completion, logprobs=wants)
        return completion

    async def decide(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> Answers:
        """A SystemOne client's answers, from the cache when it has them.

        Entries are keyed the way ``SystemOne(cache=...)`` and ``tessera grade
        --cache`` key them, so all three share a file. ``key_version`` and
        ``cache_sampled`` are for chat judges and don't apply here.
        """
        if not isinstance(self.judge, SystemOne):
            raise TypeError(f"{self.name} is not a decision model, it has no decide")
        answers, hit = await self.judge._decide(state, questions, self.cache)
        if hit:
            self.hits += 1
            _log.debug("hit for %s decisions", self.name)
        else:
            self.misses += 1
            _log.debug("miss for %s decisions", self.name)
        return answers
