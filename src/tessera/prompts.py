"""Prompt templates for the judge.

Kept short on purpose. Small models follow a tight prompt much better than a long
one, and every extra paragraph eats into a context window that is already small.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from tessera.criterion import Criterion
from tessera.judges import Message

_SLOT = re.compile(r"\{\{(\w+)\}\}")

BINARY_SYSTEM = """\
You grade a response against one criterion. Decide whether the criterion holds for the \
response and answer YES or NO.

Judge only what the response actually says. Different wording is fine when the meaning \
is the same.
Some criteria describe a mistake. For those, answer YES only when the response makes the \
mistake. Mentioning it to warn against it does not count."""

BINARY_USER = """\
{{query_block}}<response>
{{response}}
</response>

<criterion{{kind}}>
{{requirement}}
</criterion>

Reply with two lines.
reason: one short sentence
verdict: YES or NO"""


REPAIR_BINARY = """\
I could not find a verdict in that reply. Answer again with exactly two lines.
reason: one short sentence
verdict: YES or NO"""

BATCH_SYSTEM = """\
You grade a response against a numbered list of criteria. For each criterion, decide \
whether it holds for the response.

Judge only what the response actually says. Different wording is fine when the meaning \
is the same.
Criteria marked [mistake] describe errors. Answer YES for those only when the response \
makes the mistake. Mentioning it to warn against it does not count."""

BATCH_USER = """\
{{query_block}}<response>
{{response}}
</response>

<criteria>
{{criteria}}
</criteria>

Answer every criterion in order, one line each, like this.
C1: YES | short reason
C2: NO | short reason"""


def render(template: str, **values: str) -> str:
    """Fill ``{{name}}`` slots. Values are inserted as is, braces in them are safe."""

    def sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"missing prompt value {key!r}")
        return values[key]

    return _SLOT.sub(sub, template)


def query_block(query: str | None) -> str:
    return f"<question>\n{query.strip()}\n</question>\n\n" if query else ""


def binary(criterion: Criterion, response: str, *, query: str | None = None) -> list[Message]:
    """Messages asking the judge for a YES or NO on a single criterion."""
    user = render(
        BINARY_USER,
        query_block=query_block(query),
        response=response.strip(),
        kind=' type="mistake"' if criterion.is_penalty else "",
        requirement=criterion.requirement,
    )
    return [
        {"role": "system", "content": BINARY_SYSTEM},
        {"role": "user", "content": user},
    ]


def batch_label(index: int) -> str:
    return f"C{index + 1}"


def batch(
    criteria: Sequence[Criterion], response: str, *, query: str | None = None
) -> list[Message]:
    """Messages asking for a verdict on several criteria at once."""
    lines = []
    for index, criterion in enumerate(criteria):
        marker = "[mistake] " if criterion.is_penalty else ""
        lines.append(f"{batch_label(index)}. {marker}{criterion.requirement}")
    user = render(
        BATCH_USER,
        query_block=query_block(query),
        response=response.strip(),
        criteria="\n".join(lines),
    )
    return [
        {"role": "system", "content": BATCH_SYSTEM},
        {"role": "user", "content": user},
    ]
