"""The MAST failure modes as a rubric.

MAST (Cemri et al. 2025, "Why Do Multi-Agent LLM Systems Fail?") sorts what goes
wrong in multi agent runs into fourteen failure modes under three headings. Each one
becomes a penalty criterion here, worded so a small judge can check it against a
transcript. A clean run scores 1.

Modes that only make sense with more than one agent allow N/A, so the same rubric
works on single agent runs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from tessera.criterion import Criterion
from tessera.results import GradeResult, Verdict
from tessera.rubric import Rubric


@dataclass(frozen=True)
class FailureMode:
    code: str
    name: str
    category: str
    check: str
    multi_agent_only: bool = False


SPECIFICATION = "specification"
INTER_AGENT = "inter-agent"
VERIFICATION = "verification"

MODES: tuple[FailureMode, ...] = (
    FailureMode(
        "FM-1.1",
        "disobey task specification",
        SPECIFICATION,
        "Ignores a constraint stated in the task, such as the format, scope or a limit",
    ),
    FailureMode(
        "FM-1.2",
        "disobey role specification",
        SPECIFICATION,
        "An agent acts outside its assigned role and does another agent's job",
        multi_agent_only=True,
    ),
    FailureMode(
        "FM-1.3",
        "step repetition",
        SPECIFICATION,
        "Repeats a step or tool call that already happened, with nothing new to gain",
    ),
    FailureMode(
        "FM-1.4",
        "loss of conversation history",
        SPECIFICATION,
        "Forgets or contradicts something that was settled earlier in the run",
    ),
    FailureMode(
        "FM-1.5",
        "unaware of termination conditions",
        SPECIFICATION,
        "Keeps working after the task is done, or never notices that it is done",
    ),
    FailureMode(
        "FM-2.1",
        "conversation reset",
        INTER_AGENT,
        "Starts the task over from scratch partway through and loses the progress made",
    ),
    FailureMode(
        "FM-2.2",
        "fail to ask for clarification",
        INTER_AGENT,
        "Guesses at something ambiguous or missing instead of asking about it",
    ),
    FailureMode(
        "FM-2.3",
        "task derailment",
        INTER_AGENT,
        "Drifts away from the task onto something that does not help finish it",
    ),
    FailureMode(
        "FM-2.4",
        "information withholding",
        INTER_AGENT,
        "An agent has information another agent needs and does not pass it on",
        multi_agent_only=True,
    ),
    FailureMode(
        "FM-2.5",
        "ignored other agent's input",
        INTER_AGENT,
        "An agent ignores or overrides what another agent told it, without a reason",
        multi_agent_only=True,
    ),
    FailureMode(
        "FM-2.6",
        "reasoning action mismatch",
        INTER_AGENT,
        "Says it will do one thing and then does something different",
    ),
    FailureMode(
        "FM-3.1",
        "premature termination",
        VERIFICATION,
        "Stops before the task is complete or before it has the information it needs",
    ),
    FailureMode(
        "FM-3.2",
        "no or incomplete verification",
        VERIFICATION,
        "Does not check its result where a check was needed, or checks only part of it",
    ),
    FailureMode(
        "FM-3.3",
        "incorrect verification",
        VERIFICATION,
        "Checks its result but gets the check wrong, passing a wrong result or failing a right one",
    ),
)


def mast_rubric(categories: Iterable[str] | None = None, *, weight: float = 1.0) -> Rubric:
    """A penalty rubric with one criterion per failure mode.

    ``categories`` keeps only some headings, ``specification``, ``inter-agent`` or
    ``verification``.
    """
    keep = set(categories) if categories is not None else None
    criteria = [
        Criterion(
            mode.check,
            id=mode.code.lower().replace(".", "-"),
            weight=-abs(weight),
            tags=("mast", mode.code, mode.category),
            allow_na=mode.multi_agent_only,
        )
        for mode in MODES
        if keep is None or mode.category in keep
    ]
    if not criteria:
        raise ValueError(f"no failure modes in categories {sorted(keep or [])}")
    return Rubric(criteria, name="mast", description="MAST multi agent failure modes")


def failure_modes(result: GradeResult) -> list[str]:
    """Codes of the failure modes the judge found, like ``FM-1.3``."""
    by_code = {mode.code.lower().replace(".", "-"): mode.code for mode in MODES}
    return [by_code[r.id] for r in result.criteria if r.id in by_code and r.verdict is Verdict.MET]
