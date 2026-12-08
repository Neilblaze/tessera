"""JSON schemas for repair prompts, ``constrain="repair"`` on a grader.

When a judge's reply can't be read, the grader asks again with a short repair
prompt. With ``constrain="repair"`` that repair also carries a JSON schema for the
answer, so a server that does constrained decoding can only send an answer of that
shape. The first ask is never constrained, so the judge reasons the way it always
does, and the schema only comes in once it has failed to answer.

The schema goes to the judge as the ``schema`` call option. ``OpenAICompatible``
sends it as ``response_format`` and ``Ollama`` as ``format``. Judges that can't take
one ignore it, the in process judge, decision models and a ``FunctionJudge`` whose
function takes no options among them. A server that refuses the schema with a 400 or
422 naming ``response_format`` or ``format`` gets the repair again without it, the
plain repair a grader without the option sends, and that server's repairs go without
a schema for the rest of the process.

These templates are only sent when the option is on, so they are not part of the
prompts fingerprint a manifest records. The manifest records the option instead.
"""

from __future__ import annotations

import logging
import re
import weakref
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from tessera import observe
from tessera.criterion import Criterion
from tessera.errors import CircuitOpenError, ContextLengthError, JudgeError, RetryableJudgeError
from tessera.judges.base import innermost
from tessera.prompts import batch_label, render

Constrain = Literal["repair"]
MODES: tuple[str, ...] = ("repair",)

REPAIR_VERDICT = """\
I could not find a verdict in that reply. Answer again with only a JSON object like \
this one, where verdict is {{choices}}.
{"reason": "one short sentence", "verdict": "..."}"""

REPAIR_SCORE = """\
I could not find a score in that reply. Answer again with only a JSON object like \
this one, where score is a whole number from {{low}} to {{high}}.
{"reason": "one short sentence", "score": ...}"""

REPAIR_BATCH = """\
I could not read an answer for every criterion in that reply. Answer again with only \
a JSON object that has an entry for {{labels}}, where each verdict is YES or NO, or NA \
for criteria marked [if relevant].
{{example}}"""

REPAIR_PICK = """\
I could not read a winner. Answer again with only a JSON object like this one, where \
winner is A, B or TIE.
{"reason": "one short sentence", "winner": "..."}"""

# how a server says it won't take the schema, the key it was sent under
_REFUSAL = re.compile(r"response_format|json_schema|\bformat\b", re.IGNORECASE)

_log = observe.get_logger("grader")


@dataclass(frozen=True)
class Constraint:
    """The JSON schema a repair carries, and the repair prompt that asks for it."""

    schema: dict[str, Any]
    repair: str


def mode(given: str | None) -> Constrain | None:
    """``given`` checked, None or ``"repair"``."""
    if given is None:
        return None
    if given != "repair":
        raise ValueError(f"constrain should be repair or None, got {given!r}")
    return "repair"


def _labels(criterion: Criterion) -> list[str]:
    return ["YES", "NO", "NA"] if criterion.allow_na else ["YES", "NO"]


def _verdict_schema(criterion: Criterion) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "verdict": {"type": "string", "enum": _labels(criterion)},
        },
        "required": ["reason", "verdict"],
        "additionalProperties": False,
    }


def verdict(criterion: Criterion) -> Constraint:
    """A yes or no answer for ``criterion``, N/A too when it allows one."""
    labels = [f'"{label}"' for label in _labels(criterion)]
    choices = (
        " or ".join(labels) if len(labels) == 2 else f"{labels[0]}, {labels[1]} or {labels[2]}"
    )
    return Constraint(_verdict_schema(criterion), render(REPAIR_VERDICT, choices=choices))


def score(low: int, high: int) -> Constraint:
    """A whole number from ``low`` to ``high``."""
    schema = {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "score": {"type": "integer", "minimum": low, "maximum": high},
        },
        "required": ["reason", "score"],
        "additionalProperties": False,
    }
    return Constraint(schema, render(REPAIR_SCORE, low=str(low), high=str(high)))


def batch(chunk: Sequence[Criterion], missing: Sequence[int]) -> Constraint:
    """Verdicts for the criteria of a batch at ``missing``, keyed C1, C2 and so on as
    the batch prompt numbers them, which is how batched replies are read."""
    labels = [batch_label(i) for i in missing]
    schema = {
        "type": "object",
        "properties": {batch_label(i): _verdict_schema(chunk[i]) for i in missing},
        "required": labels,
        "additionalProperties": False,
    }
    entry = '{"reason": "short reason", "verdict": "..."}'
    example = "{" + ", ".join(f'"{label}": {entry}' for label in labels[:2])
    example += ", ...}" if len(labels) > 2 else "}"
    named = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + f" and {labels[-1]}"
    return Constraint(schema, render(REPAIR_BATCH, labels=named, example=example))


def pick() -> Constraint:
    """A pairwise winner, A, B or TIE."""
    schema = {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "winner": {"type": "string", "enum": ["A", "B", "TIE"]},
        },
        "required": ["reason", "winner"],
        "additionalProperties": False,
    }
    return Constraint(schema, REPAIR_PICK)


def refusal(exc: BaseException) -> bool:
    """Whether ``exc`` is a server saying it won't take the schema it was sent."""
    if not isinstance(exc, JudgeError) or exc.status not in (400, 422):
        return False
    if isinstance(exc, (ContextLengthError, RetryableJudgeError, CircuitOpenError)):
        return False
    return bool(_REFUSAL.search(exc.body or str(exc)))


# servers that refused a schema, by kind, address and model, and judges with no
# address by the object itself
_REFUSED: set[Hashable] = set()
_REFUSED_JUDGES: weakref.WeakSet[Any] = weakref.WeakSet()
_REFUSED_IDS: set[int] = set()


def _where(judge: Any) -> Hashable | None:
    inner = innermost(judge)
    url = getattr(inner, "base_url", None)
    if isinstance(url, str) and url:
        return (type(inner).__name__, url, str(getattr(inner, "model", None) or inner.name))
    return None


def refused(judge: Any) -> bool:
    """Whether ``judge``, or the server it calls, refused a schema before."""
    where = _where(judge)
    if where is not None:
        return where in _REFUSED
    inner = innermost(judge)
    try:
        return inner in _REFUSED_JUDGES
    except TypeError:
        return id(inner) in _REFUSED_IDS


def note_refusal(judge: Any, exc: BaseException) -> None:
    """Remember that ``judge`` refused a schema, and say so once on the log."""
    if refused(judge):
        return
    where = _where(judge)
    if where is not None:
        _REFUSED.add(where)
    else:
        inner = innermost(judge)
        try:
            _REFUSED_JUDGES.add(inner)
        except TypeError:
            _REFUSED_IDS.add(id(inner))
    if _log.isEnabledFor(logging.INFO):
        _log.info(
            "%s refused a JSON schema, %s. Its repairs go without one from now on",
            getattr(judge, "name", type(judge).__name__),
            exc,
        )


def forget_refusals() -> None:
    """Forget every judge that refused a schema, so each is tried with one again."""
    _REFUSED.clear()
    _REFUSED_JUDGES.clear()
    _REFUSED_IDS.clear()
