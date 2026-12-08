"""Spot criteria that small judges are likely to read two ways.

These are rules of thumb from ``docs/writing-criteria.md``, checked with plain text
matching. Warnings are worth fixing before you trust a score. Notes are worth a look
and often fine to leave.

:func:`lint_ids` looks at criterion ids, which results, labels and reports are keyed
by. It reads the rubric file rather than a loaded rubric, since only the file says
which ids were written out and which come from the criterion's text.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tessera import loading
from tessera.criterion import Criterion, slugify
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
    # a penalty is met when the mistake is there, which is rarely what requires means
    weights = {c.id: c.weight for c in rubric.criteria}
    for c in rubric.criteria:
        for need in c.requires:
            if weights.get(need, 0) < 0:
                message = f"needs {need}, a penalty, so it is only graded when that mistake is made"
                issues.append(Issue(c.id, "note", "requires-penalty", message))
    return sorted(issues, key=lambda i: i.level != "warning")


RubricSource = str | Path | Mapping[str, Any] | list[Any]
# how alike two criteria's words are for one to count as a reworded copy of the other
REWORDED = 0.6


def read_rubric(source: RubricSource) -> tuple[Rubric, list[str | None]]:
    """A rubric and the ids its file gave each criterion, None where it gave none.

    ``source`` is a path, ``preset:NAME``, or rubric data as loaded from a file.
    """
    if isinstance(source, str) and source.startswith("preset:"):
        from tessera import presets

        data: Any = loading.parse_text(presets.text(source), "yaml")
    elif isinstance(source, (str, Path)):
        data = loading.read_file(source)
    else:
        data = source
    return loading.build_rubric(data, Rubric), loading.given_ids(data)


def lint_ids(rubric: RubricSource, *, against: RubricSource | None = None) -> list[Issue]:
    """What could make criterion ids shift, warnings first.

    An id written out stays as it is. Any other id is made from the first words of
    the criterion's text, so rewording renames it, and when two criteria start alike
    the later one gets ``-2`` on the end, so moving them swaps their ids. ``against``
    is an older copy of the rubric, and ids that changed or went since are named.
    """
    found, given = read_rubric(rubric)
    criteria = list(found.criteria)
    issues: list[Issue] = []
    position = {c.id: n for n, c in enumerate(criteria, 1)}
    for c, own in zip(criteria, given, strict=True):
        meant = own or slugify(c.requirement)
        if c.id != meant:
            holder = position.get(meant)
            if own is None:
                said = f"its text gives the id {meant!r}, which criterion {holder} already has"
                why = "Moving criteria swaps ids, give it an id of its own"
            elif holder is not None and given[holder - 1] == meant:
                said = f"the id {meant!r} is given twice"
                why = "Give each criterion its own id"
            else:
                # the holder's id came from its text, or from a collision of its own
                from_text = (
                    holder is not None
                    and given[holder - 1] is None
                    and slugify(criteria[holder - 1].requirement) == meant
                )
                got = "gets from its text" if from_text else "already has"
                said = f"it is given the id {meant!r}, which criterion {holder} {got}"
                why = "Give it an id no other criterion has"
            message = f"{said}, so it is {c.id!r} only because it comes later. {why}"
            issues.append(Issue(c.id, "warning", "id-collision", message))
        if own is None:
            # a check without text of its own is described by its settings
            source = (
                "the check's settings, changing them"
                if c.check is not None and c.requirement == c.check.describe()
                else "the first words of its text, rewording them"
            )
            message = f"the id comes from {source} renames it. Add id: {c.id} to keep it"
            issues.append(Issue(c.id, "note", "auto-id", message))
    if against is not None:
        old, _ = read_rubric(against)
        name = str(against) if isinstance(against, (str, Path)) else "the older rubric"
        issues += _changed_ids(list(old.criteria), criteria, name)
    return sorted(issues, key=lambda i: i.level != "warning")


def _wording(c: Criterion) -> str:
    # the same normalising the duplicate rule uses
    return " ".join(re.findall(r"\w+", c.requirement.lower()))


def _alike(a: Criterion, b: Criterion) -> float:
    return difflib.SequenceMatcher(None, _wording(a), _wording(b)).ratio()


def _changed_ids(old: list[Criterion], new: list[Criterion], name: str) -> list[Issue]:
    """How the ids of ``new`` line up with those of ``old``, a copy called ``name``."""
    issues: list[Issue] = []
    left_old = list(old)
    left_new: list[Criterion] = []

    def renamed(c: Criterion, was: Criterion, how: str) -> Issue:
        return Issue(
            c.id,
            "warning",
            "id-changed",
            f"{how} {was.id!r} in {name}, so results, labels and reports keyed by {was.id!r} "
            f"won't match. Add id: {was.id} to keep it",
        )

    # the same text first, which is how a swap or a reorder shows
    for c in new:
        same = next((o for o in left_old if _wording(o) == _wording(c)), None)
        if same is None:
            left_new.append(c)
            continue
        left_old.remove(same)
        if same.id != c.id:
            issues.append(renamed(c, same, "was"))
    # then the same id with other text
    for c in list(left_new):
        same = next((o for o in left_old if o.id == c.id), None)
        if same is not None:
            left_old.remove(same)
            left_new.remove(c)
            issues.append(
                Issue(
                    c.id,
                    "note",
                    "id-text-changed",
                    f"the text changed since {name}, so results under this id from before "
                    "were graded against other words",
                )
            )
    # then the closest wording, the most alike pair first
    pairs = sorted(
        ((_alike(o, c), i, j) for i, o in enumerate(left_old) for j, c in enumerate(left_new)),
        key=lambda p: (-p[0], p[1], p[2]),
    )
    used_old: set[int] = set()
    used_new: set[int] = set()
    for ratio, i, j in pairs:
        if ratio < REWORDED or i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        issues.append(renamed(left_new[j], left_old[i], "looks like"))
    for i, o in enumerate(left_old):
        if i not in used_old:
            issues.append(
                Issue(o.id, "note", "id-removed", f"is in {name} and nothing here looks like it")
            )
    return issues
