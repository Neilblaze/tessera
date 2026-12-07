"""Judge providers and check types from other packages.

A package adds them with entry points, in the ``tessera.judges`` group for judge
providers and the ``tessera.checks`` group for check types, in its pyproject.toml.

    [project.entry-points."tessera.judges"]
    acme = "acme_tessera:provider"

    [project.entry-points."tessera.checks"]
    wordlist = "acme_tessera:WordList"

Code can do the same with :func:`register`. Built in names always mean what they
did and never come here. A plugin is imported the first time its name is used, and
one that fails to load is named in the error for that name while everything else
keeps working. ``TESSERA_PLUGINS=0`` turns entry points off, names registered in
code still work.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
import os
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

JUDGES = "tessera.judges"
CHECKS = "tessera.checks"
GROUPS = (JUDGES, CHECKS)
ENV = "TESSERA_PLUGINS"

Expect = Callable[[Any], "str | None"]

_NAME = re.compile(r"[a-z][a-z0-9_.-]*")
_OFF = {"0", "false", "no", "off"}
_log = logging.getLogger("tessera.plugins")
# held while a plugin is imported, so two threads never import the same one twice
_lock = threading.RLock()


@dataclass(frozen=True)
class _Offer:
    """One entry point, read from package metadata without importing anything."""

    entry: importlib.metadata.EntryPoint
    distribution: str | None
    version: str | None

    def where(self) -> str:
        if self.distribution is None:
            return self.entry.value
        return f"{self.distribution} {self.version or ''}".strip()


_registered: dict[tuple[str, str], Any] = {}
_offers: dict[str, dict[str, list[_Offer]]] = {}
_scan_errors: dict[str, str] = {}
_loaded: dict[tuple[str, str], Any] = {}
_failed: dict[tuple[str, str], str] = {}
_used: dict[tuple[str, str], dict[str, Any]] = {}
# names a caller may use per group, set by only()
_ONLY: ContextVar[dict[str, tuple[frozenset[str], str]] | None] = ContextVar(
    "tessera_plugins_only", default=None
)


def enabled() -> bool:
    """False when ``TESSERA_PLUGINS=0`` turned entry points off."""
    return os.environ.get(ENV, "").strip().lower() not in _OFF


def _built_in(group: str) -> set[str]:
    if group == JUDGES:
        from tessera.judges.spec import built_in_providers

        return built_in_providers()
    from tessera.checks import BUILT_IN_TYPES

    return set(BUILT_IN_TYPES)


def _group(group: str) -> str:
    if group not in GROUPS:
        raise ValueError(f"unknown plugin group {group!r}, use one of {', '.join(GROUPS)}")
    return group


def register(group: str, name: str, obj: Any, *, replace: bool = False) -> None:
    """Make ``obj`` the plugin called ``name`` in ``group``, without an entry point.

    It wins over installed entry points of the same name, which settles a name two
    packages both offer. Built in names can't be taken, and a name already
    registered is only replaced with ``replace=True``.
    """
    _group(group)
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(
            f"plugin name {name!r} should be lower case letters, digits, '_', '.' or '-', "
            "starting with a letter"
        )
    if name in _built_in(group):
        raise ValueError(f"{name!r} is built in to tessera, a plugin can't take it")
    key = (group, name)
    with _lock:
        if key in _registered and not replace:
            raise ValueError(f"a plugin called {name!r} is registered already, pass replace=True")
        _registered[key] = obj
        _failed.pop(key, None)
        _used.pop(key, None)


def _scan(group: str) -> dict[str, list[_Offer]]:
    """Entry points in ``group`` by name, read once. Nothing is imported."""
    found = _offers.get(group)
    if found is not None:
        return found
    found = {}
    try:
        entries: Iterable[importlib.metadata.EntryPoint] = importlib.metadata.entry_points(
            group=group
        )
        for entry in entries:
            if not _NAME.fullmatch(entry.name):
                _log.warning(
                    "skipping %s plugin %r from %s, names are lower case",
                    group,
                    entry.name,
                    entry.value,
                )
                continue
            dist = getattr(entry, "dist", None)
            offer = _Offer(
                entry,
                getattr(dist, "name", None) if dist is not None else None,
                getattr(dist, "version", None) if dist is not None else None,
            )
            same = found.setdefault(entry.name, [])
            # one package seen twice on the path is still one offer
            if all(
                (o.distribution, o.entry.value) != (offer.distribution, entry.value) for o in same
            ):
                same.append(offer)
    except Exception as exc:
        reason = f"the installed {group} plugins could not be read, {type(exc).__name__}: {exc}"
        _log.warning("%s", reason)
        _scan_errors[group] = reason
    _offers[group] = found
    return found


def _check(expect: Expect, obj: Any) -> str | None:
    try:
        return expect(obj)
    except Exception as exc:
        return f"checking it raised {type(exc).__name__}: {exc}"


def _fail(key: tuple[str, str], reason: str) -> None:
    if _failed.get(key) != reason:
        _log.warning("%s", reason)
    _failed[key] = reason


def _refused(group: str, name: str) -> bool:
    rules = _ONLY.get()
    return rules is not None and group in rules and name not in rules[group][0]


def find(group: str, name: str, expect: Expect) -> Any | None:
    """The plugin called ``name`` in ``group``, or None when there is none to use.

    ``expect`` looks at what was loaded and returns why it can't be used, or None
    when it is fine. Names registered in code come first, then entry points. A
    plugin is imported once, and a failure is remembered, logged once and told by
    :func:`why`. Callers handle built in names before they ask.
    """
    _group(group)
    if _refused(group, name):
        return None
    key = (group, name)
    with _lock:
        if key in _registered:
            obj = _registered[key]
            problem = _check(expect, obj)
            if problem:
                _fail(key, f"the plugin {name!r} registered in code can't be used, {problem}")
                return None
            _used.setdefault(key, {"group": group, "name": name})
            return obj
        if not enabled():
            return None
        if key in _loaded:
            return _loaded[key]
        if key in _failed:
            return None
        offers = _scan(group).get(name, [])
        if not offers:
            return None
        if len(offers) > 1:
            both = " and ".join(o.where() for o in offers)
            _fail(
                key,
                f"the plugin {name!r} is offered by both {both}, so neither is used. "
                "Register the one you want with tessera.plugins.register",
            )
            return None
        offer = offers[0]
        try:
            obj = offer.entry.load()
        except Exception as exc:
            _fail(
                key,
                f"the plugin {name!r} from {offer.where()} failed to load, "
                f"{type(exc).__name__}: {exc}",
            )
            return None
        problem = _check(expect, obj)
        if problem:
            _fail(key, f"the plugin {name!r} from {offer.where()} can't be used, {problem}")
            return None
        _loaded[key] = obj
        _used[key] = {
            "group": group,
            "name": name,
            "distribution": offer.distribution,
            "version": offer.version,
        }
        return obj


def _offered(group: str, name: str) -> bool:
    """True when some plugin offers ``name``, read from metadata without importing."""
    if (group, name) in _registered:
        return True
    if not enabled():
        return False
    with _lock:
        return name in _scan(group)


def why(group: str, name: str) -> str | None:
    """Why the plugin called ``name`` can't be used, or None when nothing says so."""
    _group(group)
    if _refused(group, name):
        if not _offered(group, name):
            return None
        rules = _ONLY.get() or {}
        hint = rules[group][1]
        return f"the plugin {name!r} isn't allowed here" + (f", {hint}" if hint else "")
    key = (group, name)
    with _lock:
        if key in _failed:
            return _failed[key]
        if key not in _registered and enabled():
            return _scan_errors.get(group)
    return None


def names(group: str) -> list[str]:
    """Plugin names in ``group``, from code and from package metadata. Nothing is imported."""
    _group(group)
    with _lock:
        found = {name for g, name in _registered if g == group}
        if enabled():
            found.update(_scan(group))
    return sorted(found)


def used() -> list[dict[str, Any]]:
    """The plugins this process loaded and used, with the package and version of each."""
    with _lock:
        return [dict(_used[key]) for key in sorted(_used)]


@contextmanager
def only(group: str, allowed: Iterable[str], hint: str = "") -> Iterator[None]:
    """Inside the block, :func:`find` refuses plugins in ``group`` not in ``allowed``.

    The refusal comes before anything is imported. ``hint`` goes into what
    :func:`why` says, like which setting lists the allowed names.
    """
    rules = dict(_ONLY.get() or {})
    rules[_group(group)] = (frozenset(allowed), hint)
    token = _ONLY.set(rules)
    try:
        yield
    finally:
        _ONLY.reset(token)


def refresh() -> None:
    """Forget what was read from entry points and loaded, to see newly installed packages.

    Names registered in code stay.
    """
    with _lock:
        _offers.clear()
        _scan_errors.clear()
        _loaded.clear()
        _failed.clear()
        for key in [k for k in _used if k not in _registered]:
            del _used[key]
    importlib.invalidate_caches()
