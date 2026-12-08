"""How panels answer prompts that aren't a plain criterion against a response.

Agent runs, step labels, pairwise comparisons, blame, grounding and MQM build their
own prompts. By default, ``panels="full"``, a panel grades the windows of an agent
run as the panel it is. A Jury pools the answers with its ``method`` and gives a
confidence, a Cascade escalates unsure answers and a Debate argues them out. A Jury
and a Debate ask every member about the other prompts, and their verdicts and
pairwise picks go by vote. The reason a Jury or Debate gives also says how many of
its members failed, when any did.

``panels="legacy"``, or ``TESSERA_PANELS=legacy`` for every panel, keeps the 0.4
answers, made with less than the whole panel. A Debate asks only its first
debater, a Cascade escalates only failed answers and a Jury votes without a
confidence and without its ``method``.

A panel and the members that send prompts use the same fence, see
:mod:`tessera.fence`.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Literal

from tessera import constrain as constraining
from tessera.constrain import Constrain
from tessera.fence import Fence, fence_mode

if TYPE_CHECKING:
    from tessera.graders.base import Grader
    from tessera.judges import Judge

PanelMode = Literal["legacy", "full"]
MODES: tuple[PanelMode, ...] = ("legacy", "full")


def panel_mode(given: PanelMode | None) -> PanelMode:
    """``given``, or ``TESSERA_PANELS``, or full."""
    found = given if given is not None else os.environ.get("TESSERA_PANELS", "").strip().lower()
    if not found:
        return "full"
    if found not in MODES:
        raise ValueError(f"panels should be one of {MODES}, got {found!r}")
    return "full" if found == "full" else "legacy"


def member(
    judge: Grader | Judge | str,
    *,
    concurrency: int,
    fence: Fence | None,
    constrain: Constrain | None = None,
) -> Grader:
    """``judge`` as a member of a panel.

    A grader is used as it is. A judge or spec gets Decision or PerCriterion, and the
    panel's fence and ``constrain`` when they were given.
    """
    from tessera.graders.base import Grader, writes_prompts
    from tessera.graders.decision import grader_for

    if isinstance(judge, Grader):
        return judge
    made = grader_for(judge, concurrency=concurrency)
    if fence is not None and writes_prompts(made):
        made.fence = fence_mode(fence)
    if constrain is not None and writes_prompts(made):
        made.constrain = constraining.mode(constrain)
    return made
