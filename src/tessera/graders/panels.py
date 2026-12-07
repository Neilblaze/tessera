"""How panels answer prompts that aren't a plain criterion against a response.

Agent runs, step labels, pairwise comparisons, blame, grounding and MQM build their
own prompts. Up to 0.4.0 a panel answered those with less than the whole panel: a
Debate asked only its first debater, a Cascade escalated only failed answers and a
Jury voted without a confidence and without its ``method``. ``panels="full"`` makes
them answer as the panel they are, and becomes the default in 0.5. Until then
``TESSERA_PANELS=full`` turns it on everywhere.

A panel and the members that send prompts use the same fence, see
:mod:`tessera.fence`.
"""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Literal

from tessera.fence import Fence, fence_mode

if TYPE_CHECKING:
    from tessera.graders.base import Grader
    from tessera.judges import Judge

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


def member(judge: Grader | Judge | str, *, concurrency: int, fence: Fence | None) -> Grader:
    """``judge`` as a member of a panel.

    A grader is used as it is. A judge or spec gets Decision or PerCriterion, and the
    panel's fence when one was given.
    """
    from tessera.graders.base import Grader, writes_prompts
    from tessera.graders.decision import grader_for

    if isinstance(judge, Grader):
        return judge
    made = grader_for(judge, concurrency=concurrency)
    if fence is not None and writes_prompts(made):
        made.fence = fence_mode(fence)
    return made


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
