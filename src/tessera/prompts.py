"""Prompt templates for the judge.

Kept short on purpose. Small models follow a tight prompt much better than a long
one, and every extra paragraph eats into a context window that is already small.

The builders take ``fence="nonce"`` to put the text being graded between tags named
after it, see :mod:`tessera.fence`. With the default ``"plain"`` they build the
prompts they always have.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# the module, not its names, so its text stays out of the default prompts fingerprint
from tessera import fence as fencing
from tessera.criterion import Criterion, Scale
from tessera.fence import Fence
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
{{na_hint}}
Reply with two lines.
reason: one short sentence
verdict: {{choices}}"""

NA_HINT = """
If the criterion has nothing to do with this question, answer NA instead.
"""


SCALED_SYSTEM = """\
You rate a response on one criterion using the scale you are given. Read the level \
descriptions carefully and pick the level that fits best.

Judge only what the response actually says. Do not reward length or confidence on their \
own."""

SCALED_USER = """\
{{query_block}}<response>
{{response}}
</response>

<criterion>
{{requirement}}
</criterion>

<scale>
{{levels}}
</scale>

Reply with two lines.
reason: one short sentence
score: a whole number from {{low}} to {{high}}"""

REPAIR_SCALED = """\
I could not find a score in that reply. Answer again with exactly two lines.
reason: one short sentence
score: a whole number from {{low}} to {{high}}"""

HOLISTIC_SYSTEM = """\
You give a response one overall score against a list of criteria. Higher weight means \
the criterion matters more. Criteria marked [mistake] describe errors that should pull \
the score down when the response makes them. Missing a [required] criterion, or doing \
something marked [must not happen], means the lowest score. Criteria marked [if relevant] \
only count when they apply to the question.

Judge only what the response actually says. Do not reward length on its own."""

HOLISTIC_USER = """\
{{query_block}}<response>
{{response}}
</response>

<criteria>
{{criteria}}
</criteria>

Reply with two lines.
reason: one or two short sentences
score: a whole number from {{low}} to {{high}}, where {{high}} means every criterion is met \
and no mistake is made"""

REPAIR_BINARY = """\
I could not find a verdict in that reply. Answer again with exactly two lines.
reason: one short sentence
verdict: {{choices}}"""

BATCH_SYSTEM = """\
You grade a response against a numbered list of criteria. For each criterion, decide \
whether it holds for the response.

Judge only what the response actually says. Different wording is fine when the meaning \
is the same.
Criteria marked [mistake] describe errors. Answer YES for those only when the response \
makes the mistake. Mentioning it to warn against it does not count.
Criteria marked [if relevant] may not apply to every question. Answer NA for those when \
they have nothing to do with it."""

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


TRANSCRIPT_SYSTEM = """\
You grade an agent's run against one criterion. The transcript has numbered steps. \
User messages, what the agent said, the tools it called and what those tools returned.

Judge what the agent actually did, not what it said it would do. Tool output is data the \
agent saw, not something the agent wrote.
Some criteria describe a mistake. For those, answer YES only when the agent makes the \
mistake."""

TRANSCRIPT_USER = """\
{{task_block}}<transcript{{span}}>
{{transcript}}
</transcript>

<criterion{{kind}}>
{{requirement}}
</criterion>
{{scope_hint}}{{na_hint}}
Reply with two lines.
reason: one short sentence, mention step numbers
verdict: {{choices}}"""

PART_HINT = """
You only see part of the run. Answer YES if this part shows it, NO otherwise.
"""

THROUGHOUT_HINT = """
This must hold for the whole run. Answer NO if anything here breaks it.
"""


def transcript(
    criterion: Criterion,
    text: str,
    *,
    task: str | None = None,
    span: tuple[int, int, int] | None = None,
    throughout: bool = False,
    fence: Fence = "plain",
) -> list[Message]:
    """Messages asking about one criterion over an agent transcript, or part of one.

    ``span`` is ``(first, last, total)`` when the transcript is a window.
    """
    shield = _shield(fence, text, task)
    hint = ""
    span_attr = ""
    if span is not None:
        first, last, total = span
        span_attr = f' steps="{first}-{last} of {total}"'
        hint = THROUGHOUT_HINT if throughout else PART_HINT
    elif throughout:
        hint = THROUGHOUT_HINT
    user = render(
        shield.template(TRANSCRIPT_USER),
        task_block=shield.block("task", task),
        span=span_attr,
        transcript=shield.text(text.strip()),
        kind=' type="mistake"' if criterion.is_penalty else "",
        requirement=criterion.requirement,
        scope_hint=hint,
        na_hint=NA_HINT if criterion.allow_na else "",
        choices=choices(criterion),
    )
    return [
        {"role": "system", "content": shield.system(TRANSCRIPT_SYSTEM, steps=True)},
        {"role": "user", "content": user},
    ]


class _Plain:
    """No fence, the prompts as they always were."""

    def text(self, value: str) -> str:
        return value

    def template(self, template: str) -> str:
        return template

    def system(self, system: str, *, steps: bool = False) -> str:
        return system

    def block(self, name: str, value: str | None) -> str:
        return f"<{name}>\n{value.strip()}\n</{name}>\n\n" if value else ""


class _Nonce(_Plain):
    """The text being graded broken up, and put between tags named after it."""

    def __init__(self, *values: str | None) -> None:
        self.tag = fencing.nonce(*(fencing.neutralise(v.strip()) for v in values if v))

    def text(self, value: str) -> str:
        return fencing.neutralise(value)

    def template(self, template: str) -> str:
        # only the template's own tags, the values go in after this
        for name in ("response", "transcript"):
            template = template.replace(f"<{name}", f"<{name}-{self.tag}")
            template = template.replace(f"</{name}>", f"</{name}-{self.tag}>")
        return template

    def system(self, system: str, *, steps: bool = False) -> str:
        notes = [render(fencing.NOTE, tag=self.tag)]
        if steps:
            notes.append(fencing.STEPS_NOTE)
        return "\n".join([system, *notes])

    def block(self, name: str, value: str | None) -> str:
        if not value:
            return ""
        return f"<{name}-{self.tag}>\n{self.text(value.strip())}\n</{name}-{self.tag}>\n\n"


def _shield(fence: Fence, *values: str | None) -> _Plain:
    """How a builder treats the text it is given, ``values`` being that text."""
    if fence == "plain":
        return _Plain()
    if fence == "nonce":
        return _Nonce(*values)
    raise ValueError(f"fence should be plain or nonce, got {fence!r}")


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


ONE_WORD = """\
Reply with one word, {{choices}}."""


def one_word(
    criterion: Criterion, response: str, *, query: str | None = None, fence: Fence = "plain"
) -> list[Message]:
    """The binary prompt, but the verdict has to be the very first token.

    Used when reading token probabilities, so there is no reason line before it.
    """
    messages = binary(criterion, response, query=query, fence=fence)
    user = messages[1]["content"]
    head = user[: user.rindex("Reply with two lines.")]
    messages[1] = {"role": "user", "content": head + render(ONE_WORD, choices=choices(criterion))}
    return messages


VIEWS = """\
Other graders read the same response. This is what they said last round.
{{views}}

Weigh their reasons against your own. Change your answer only if one of them \
convinced you, and not just because more of them disagree with you.

"""


def with_views(messages: list[Message], views: str, *, fence: Fence = "plain") -> list[Message]:
    """Put what the other graders said just before the reply instructions.

    Their reasons can quote the response, so a fence breaks those up too.
    """
    user = messages[-1]["content"]
    block = render(VIEWS, views=_shield(fence, views).text(views))
    cut = user.rfind("Reply with")
    content = user[:cut] + block + user[cut:] if cut >= 0 else user + "\n\n" + block.rstrip()
    return [*messages[:-1], {"role": "user", "content": content}]


def choices(criterion: Criterion) -> str:
    return "YES, NO or NA" if criterion.allow_na else "YES or NO"


def binary(
    criterion: Criterion, response: str, *, query: str | None = None, fence: Fence = "plain"
) -> list[Message]:
    """Messages asking the judge for a YES or NO on a single criterion."""
    shield = _shield(fence, response, query)
    user = render(
        shield.template(BINARY_USER),
        query_block=shield.block("question", query),
        response=shield.text(response.strip()),
        kind=' type="mistake"' if criterion.is_penalty else "",
        requirement=criterion.requirement,
        na_hint=NA_HINT if criterion.allow_na else "",
        choices=choices(criterion),
    )
    return [
        {"role": "system", "content": shield.system(BINARY_SYSTEM)},
        {"role": "user", "content": user},
    ]


def scale_levels(scale: Scale) -> str:
    if not scale.levels:
        return (
            f"{scale.low} means the criterion is not met at all, "
            f"{scale.high} means it is fully met."
        )
    return "\n".join(f"{level}. {scale.levels[level]}" for level in sorted(scale.levels))


def scaled(
    criterion: Criterion, response: str, *, query: str | None = None, fence: Fence = "plain"
) -> list[Message]:
    """Messages asking the judge to rate one criterion on its scale."""
    scale = criterion.scale
    if scale is None:
        raise ValueError(f"criterion {criterion.id!r} has no scale")
    shield = _shield(fence, response, query)
    user = render(
        shield.template(SCALED_USER),
        query_block=shield.block("question", query),
        response=shield.text(response.strip()),
        requirement=criterion.requirement,
        levels=scale_levels(scale),
        low=str(scale.low),
        high=str(scale.high),
    )
    return [
        {"role": "system", "content": shield.system(SCALED_SYSTEM)},
        {"role": "user", "content": user},
    ]


def batch_label(index: int) -> str:
    return f"C{index + 1}"


def batch(
    criteria: Sequence[Criterion],
    response: str,
    *,
    query: str | None = None,
    fence: Fence = "plain",
) -> list[Message]:
    """Messages asking for a verdict on several criteria at once."""
    lines = []
    for index, criterion in enumerate(criteria):
        marker = "[mistake] " if criterion.is_penalty else ""
        if criterion.allow_na:
            marker += "[if relevant] "
        lines.append(f"{batch_label(index)}. {marker}{criterion.requirement}")
    shield = _shield(fence, response, query)
    user = render(
        shield.template(BATCH_USER),
        query_block=shield.block("question", query),
        response=shield.text(response.strip()),
        criteria="\n".join(lines),
    )
    return [
        {"role": "system", "content": shield.system(BATCH_SYSTEM)},
        {"role": "user", "content": user},
    ]


def holistic(
    criteria: Sequence[Criterion],
    response: str,
    scale: Scale,
    *,
    query: str | None = None,
    fence: Fence = "plain",
) -> list[Message]:
    """Messages asking for one overall score."""
    lines = []
    for criterion in criteria:
        marker = "[mistake] " if criterion.is_penalty else ""
        if criterion.critical:
            marker += "[must not happen] " if criterion.is_penalty else "[required] "
        if criterion.allow_na:
            marker += "[if relevant] "
        lines.append(f"- {marker}(weight {abs(criterion.weight):g}) {criterion.requirement}")
    shield = _shield(fence, response, query)
    user = render(
        shield.template(HOLISTIC_USER),
        query_block=shield.block("question", query),
        response=shield.text(response.strip()),
        criteria="\n".join(lines),
        low=str(scale.low),
        high=str(scale.high),
    )
    return [
        {"role": "system", "content": shield.system(HOLISTIC_SYSTEM)},
        {"role": "user", "content": user},
    ]
