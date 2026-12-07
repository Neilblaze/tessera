"""How panels answer prompts that aren't a plain criterion against a response.

Agent runs, step labels, pairwise comparisons, blame, grounding and MQM build their
own prompts. Up to 0.4.0 a panel answered those with less than the whole panel: a
Debate asked only its first debater, a Cascade escalated only failed answers and a
Jury voted without a confidence and without its ``method``. ``panels="full"`` makes
them answer as the panel they are, and becomes the default in 0.5. Until then
``TESSERA_PANELS=full`` turns it on everywhere.
"""

from __future__ import annotations

import os
import warnings
from typing import Literal

PanelMode = Literal["legacy", "full"]
MODES: tuple[PanelMode, ...] = ("legacy", "full")

_warned: set[str] = set()


def panel_mode(given: PanelMode | None) -> PanelMode:
    """``given``, or ``TESSERA_PANELS``, or legacy."""
    found = given if given is not None else os.environ.get("TESSERA_PANELS", "").strip().lower()
    if not found:
        return "legacy"
    if found not in MODES:
        raise ValueError(f"panels should be one of {MODES}, got {found!r}")
    return "full" if found == "full" else "legacy"


def explicit(given: PanelMode | None) -> bool:
    """True when the mode was chosen, so there's nothing to warn about."""
    return given is not None or bool(os.environ.get("TESSERA_PANELS", "").strip())


def warn_legacy(kind: str, what: str) -> None:
    """Say once per process that ``kind`` answered with less than the whole panel."""
    if kind in _warned:
        return
    _warned.add(kind)
    warnings.warn(
        f"{kind} {what}. Pass panels='full' or set TESSERA_PANELS=full for the whole "
        "panel, which becomes the default in 0.5, or panels='legacy' to keep this",
        FutureWarning,
        stacklevel=3,
    )
