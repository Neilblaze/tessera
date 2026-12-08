"""Which API keys go to which hosts.

A provider's key, like ``OPENAI_API_KEY``, is read from the environment and always
goes to that provider. When a spec's ``@url`` or a ``base_url`` points somewhere
else, the key only goes along when asked to, with ``forward_keys=True`` or
``TESSERA_FORWARD_KEYS=1``, or pass ``api_key`` yourself. A key held back because
nothing was said is logged on the ``tessera.judge`` logger, once for each key and
host, so a proxy that starts answering 401 has a reason next to it. Keys for servers
you run yourself, laya and systemone, always follow their ``@url``.
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

from tessera import observe

FORWARD_KEYS_ENV = "TESSERA_FORWARD_KEYS"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

_log = observe.get_logger("judge")
# keys and hosts already logged, so each key held back is named once per host
_told: set[tuple[str, str]] = set()


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    return scheme, (parts.hostname or "").lower(), port or {"http": 80, "https": 443}.get(scheme)


def same_host(url: str, home: str) -> bool:
    """True when ``url`` has the same scheme, host and port as ``home``."""
    return _origin(url) == _origin(home)


def forward_keys_setting(forward_keys: bool | None = None) -> bool | None:
    """The choice from the argument, else from ``TESSERA_FORWARD_KEYS``, else None."""
    if forward_keys is not None:
        return forward_keys
    value = os.environ.get(FORWARD_KEYS_ENV, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return None


def env_key(
    provider: str,
    key_env: str,
    url: str,
    home: str,
    forward_keys: bool | None = None,
    *,
    warn: bool = True,
) -> str | None:
    """The key from ``key_env`` that may go to ``url``, or None.

    ``home`` is where the provider lives. Anywhere else the key only goes with
    ``forward_keys=True`` or ``TESSERA_FORWARD_KEYS=1``, and when neither says either
    way it is held back and logged once per key and host. ``warn`` is off for servers people
    run themselves, where pointing ``@url`` at your own box is the normal setup. Their
    keys follow the ``@url`` whatever ``TESSERA_FORWARD_KEYS`` says, and only
    ``forward_keys=False`` holds them back, as the MCP server does for specs a call
    picked.
    """
    key = os.environ.get(key_env) or None
    if key is None or same_host(url, home):
        return key
    if not warn:
        return None if forward_keys is False else key
    choice = forward_keys_setting(forward_keys)
    if choice:
        return key
    if choice is None:
        _held_back(provider, key_env, url)
    return None


def _held_back(provider: str, key_env: str, url: str) -> None:
    # host and port only, a password in the url stays out of the log
    host = urlsplit(url).netloc.rpartition("@")[2].lower()
    if (key_env, host) in _told:
        return
    _told.add((key_env, host))
    _log.warning(
        "%s was not sent to %s, which is not where %s lives. Pass forward_keys=True or "
        "set %s=1 to send it there",
        key_env,
        host,
        provider,
        FORWARD_KEYS_ENV,
    )
