"""Spot criteria that small judges are likely to read two ways.

These are rules of thumb from ``docs/writing-criteria.md``, checked with plain text
matching. Warnings are worth fixing before you trust a score. Notes are worth a look
and often fine to leave.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from tessera.criterion import Criterion
from tessera.rubric import Rubric

Level = Literal["warning", "note"]

VAGUE = (
    "helpful",
    "high quality",
    "high-quality",
    "good",
    "great",
    "nice",
    "appropriate",
    "appropriately",
    "professional",
    "properly",
    "adequate",
    "adequately",
    "reasonable",
    "comprehensive",
    "well written",
    "well-written",
    "engaging",
    "sufficient",
    "sufficiently",
    "effective",
    "effectively",
    "satisfactory",
)
SIZE = ("concise", "brief", "short", "too long", "lengthy", "succinct")
NEGATION = re.compile(
    r"^(?:does not|doesn't|do not|don't|never|avoids|is not|isn't|no|not)\b", re.I
)
# two third person verbs joined by and, the second one taking an object, like
# "reads the results and acts on them" but not "lists pros and cons"
_AND_VERB = re.compile(
    r"^(\w+s)\b.*?\band (\w+s) (?:the|a|an|them|it|its|their|on|to|what|how|why|that|"
    r"each|every|any|all|with|for|about|from|up|out|back|one|some)\b",
    re.I,
)
_IS_AND = re.compile(r"^(?:is|are|stays|remains|sounds)\b.*\band\b", re.I)
_BETWEEN = re.compile(r"\bbetween\b.*\band\b|\bboth\b", re.I)
_NOT_VERBS = {"is", "was", "has", "does", "its", "this", "plus", "as", "us", "thus", "always"}
LONG = 25


@dataclass(frozen=True)
class Issue:
    criterion: str | None
    level: Level
    code: str
    message: str

    def __str__(self) -> str:
        where = f"{self.criterion}: " if self.criterion else ""
        return f"{self.level} {self.code} {where}{self.message}"


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z'-]*", text.lower()))


def _has(text: str, phrases: Iterable[str]) -> list[str]:
    lowered = f" {text.lower()} "
    words = _words(text)
    found = []
    for phrase in phrases:
        hit = f" {phrase} " in lowered if " " in phrase else phrase in words
        if hit:
            found.append(phrase)
    return found


def compound(text: str) -> bool:
    """Whether the text joins two separate claims with and."""
    if " and " not in f" {text.lower()} " or _BETWEEN.search(text):
        return False
    if _IS_AND.search(text):
        return True
    match = _AND_VERB.search(text)
    if match is None:
        return False
    first, second = (w.lower() for w in match.groups())
    return first not in _NOT_VERBS and second not in _NOT_VERBS


def lint_criterion(c: Criterion) -> list[Issue]:
    if c.check is not None:
        return []
    text = c.requirement.strip()
    out: list[Issue] = []

    def add(level: Level, code: str, message: str) -> None:
        out.append(Issue(c.id, level, code, message))

    if c.weight == 0:
        add("warning", "zero-weight", "a weight of 0 can never change the score")
    if c.weight > 0 and compound(text):
        add("warning", "compound", "asks for two things at once, split it into two criteria")
    vague = _has(text, VAGUE)
    if vague:
        add(
            "warning",
            "vague",
            f"{', '.join(repr(v) for v in vague)} means different things to different "
            "judges, say what it looks like in the response",
        )
    size = _has(text, SIZE)
    if size and not re.search(r"\d", text):
        add("note", "size", f"how {size[0]} is {size[0]}? Give a number or use a length check")
    if NEGATION.search(text):
        if c.weight < 0:
            add(
                "warning",
                "double-negative",
                "a negated mistake flips twice, write the mistake itself with a negative weight",
            )
        elif c.weight > 0:
            add("note", "negated", "write the mistake itself and give it a negative weight")
    if len(text.split()) > LONG:
        add("note", "long", f"{len(text.split())} words, small judges do better with one sentence")
    if c.scale is not None:
        labelled = set(c.scale.levels)
        if not labelled:
            add("warning", "unlabelled-scale", "label at least the lowest and highest levels")
        elif not {c.scale.low, c.scale.high} <= labelled:
            add("note", "scale-ends", "label the lowest and highest levels too")
    return out


def lint(rubric: Rubric) -> list[Issue]:
    """Everything that looks off in ``rubric``, warnings first."""
    issues: list[Issue] = []
    seen: dict[str, str] = {}
    for c in rubric.criteria:
        issues += lint_criterion(c)
        if c.check is None:
            key = " ".join(re.findall(r"\w+", c.requirement.lower()))
            if key in seen:
                issues.append(Issue(c.id, "warning", "duplicate", f"same text as {seen[key]}"))
            seen.setdefault(key, c.id)
    judged = [c for c in rubric.criteria if c.check is None]
    critical = [c for c in judged if c.critical]
    if len(judged) >= 3 and len(critical) * 2 > len(judged):
        issues.append(
            Issue(
                None,
                "warning",
                "too-critical",
                f"{len(critical)} of {len(judged)} criteria are critical, so almost any miss "
                "scores zero. Keep critical for the few that make a response useless",
            )
        )
    if not any(c.weight > 0 for c in rubric.criteria):
        issues.append(
            Issue(None, "note", "penalties-only", "only mistakes, so a response starts at 1")
        )
    return sorted(issues, key=lambda i: i.level != "warning")
