"""Which API keys go to which hosts.

A provider's key, like ``OPENAI_API_KEY``, is read from the environment and always
goes to that provider. When a spec's ``@url`` or a ``base_url`` points somewhere
else, the key only goes along when asked to, with ``forward_keys=True`` or
``TESSERA_FORWARD_KEYS=1``. Until 0.5 it still goes along when nothing was said,
with a ``FutureWarning``. ``TESSERA_FORWARD_KEYS=0`` stops that now. Keys for
servers you run yourself, laya and systemone, always follow their ``@url``.
"""

from __future__ import annotations

import os
import warnings
from urllib.parse import urlsplit

FORWARD_KEYS_ENV = "TESSERA_FORWARD_KEYS"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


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

    ``home`` is where the provider lives. ``warn`` is off for servers people run
    themselves, where pointing ``@url`` at your own box is the normal setup. Their
    keys follow the ``@url`` whatever ``TESSERA_FORWARD_KEYS`` says, and only
    ``forward_keys=False`` holds them back, as the MCP server does for specs a call
    picked.
    """
    key = os.environ.get(key_env) or None
    if key is None or same_host(url, home):
        return key
    choice = forward_keys_setting(forward_keys) if warn else forward_keys
    if choice is False:
        return None
    if choice is None and warn:
        warnings.warn(
            f"sending {key_env} to {urlsplit(url).netloc}, which is not where {provider} "
            f"lives. From 0.5 it only goes there with forward_keys=True or "
            f"{FORWARD_KEYS_ENV}=1, or pass api_key yourself. {FORWARD_KEYS_ENV}=0 stops "
            "it now.",
            FutureWarning,
            stacklevel=3,
        )
    return key
