"""Error spans with severities, in the style of MQM.

Instead of asking whether a response meets a list of criteria, ask the judge to list
what is wrong with it, each error with a category and a severity. It suits texts
where the failures are open ended, translations and summaries most of all
(Freitag et al. 2021, Kocmi and Federmann 2023).

Severities carry the usual MQM weights, 1 for minor, 5 for major and 25 for
critical. The quality score follows the MQM scoring model,

$$Q = \\max\\left(0,\\ 1 - \\frac{\\sum_e w_e}{\\text{words}}\\right)$$

so one minor error in a hundred words costs a point.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from tessera import prompts
from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge, Message
from tessera.parsing import split_reasoning
from tessera.tokens import estimate_messages, estimate_tokens, truncate_middle

SEVERITY_WEIGHTS: dict[str, float] = {"neutral": 0.0, "minor": 1.0, "major": 5.0, "critical": 25.0}

GENERAL = {
    "accuracy": "says something false or contradicts the source",
    "completeness": "leaves out something the request asked for",
    "fluency": "grammar, spelling, punctuation or awkward wording",
    "style": "wrong register or tone for the reader",
    "format": "ignores a requested format or structure",
}

TRANSLATION = {
    "accuracy": "mistranslation, addition, omission or untranslated text",
    "fluency": "grammar, spelling, punctuation, register or inconsistency",
    "terminology": "a term that is wrong for the field or used inconsistently",
    "style": "awkward or unnatural phrasing",
    "locale": "wrong date, number, currency or address conventions",
}

MQM_SYSTEM = """\
You review a text and list its errors. For each error give its severity, its \
category, the exact words it affects and a short note.

Severities
- critical, the error makes the text wrong or useless for its purpose
- major, the meaning is still clear but the error is serious
- minor, a real error that does not get in the way of understanding

List each error once, on its own line. Do not list things that are only a matter \
of taste."""

MQM_USER = """\
{{context}}<text>
{{text}}
</text>

Categories
{{categories}}

List every error, one per line, in this form
- severity | category | "the affected words" | note
If there are no errors, reply with the single line
no errors"""

REPAIR_MQM = """\
I could not read that. List each error on its own line as
- severity | category | "the affected words" | note
or reply with the single line
no errors"""

_SEVERITY = re.compile(r"\b(critical|major|minor|neutral)\b", re.IGNORECASE)
# apostrophes are left out on purpose, they turn up inside spans all the time
_QUOTED = re.compile(
    r"[\"\u201c\u201d\u00ab\u00bb]([^\"\u201c\u201d\u00ab\u00bb]{1,300})[\"\u201c\u201d\u00ab\u00bb]"
)
_NONE = re.compile(r"^\W*(no errors?( found)?|none|no issues)\W*$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class ErrorSpan:
    severity: str
    category: str
    span: str = ""
    note: str = ""


def parse_errors(text: str, categories: Sequence[str]) -> list[ErrorSpan] | None:
    """Errors from a judge reply, an empty list for "no errors", None when unreadable."""
    errors: list[ErrorSpan] = []
    known = sorted(categories, key=len, reverse=True)
    for line in text.splitlines():
        severity = _SEVERITY.search(line)
        if severity is None:
            continue
        parts = [p.strip() for p in line.split("|")]
        # in the asked for form the category is the second column, look there first
        where = parts[1].lower() if len(parts) >= 3 else line.lower()
        category = next((c for c in known if c.lower() in where), None)
        if category is None:
            category = next((c for c in known if c.lower() in line.lower()), "other")
        quoted = _QUOTED.search(line)
        span = quoted.group(1).strip() if quoted else ""
        note = parts[-1] if len(parts) >= 4 else ""
        errors.append(ErrorSpan(severity.group(1).lower(), category, span, note.strip("\"' ")))
    if errors:
        return errors
    if _NONE.search(text):
        return []
    return None


@dataclass
class MQMResult:
    errors: list[ErrorSpan] = field(default_factory=list)
    words: int = 0
    weights: Mapping[str, float] = field(default_factory=lambda: dict(SEVERITY_WEIGHTS))
    calls: int = 0
    error: str | None = None

    @property
    def penalty(self) -> float:
        """Sum of the severity weights, the segment level MQM score with the sign flipped."""
        return sum(self.weights.get(e.severity, 0.0) for e in self.errors)

    @property
    def score(self) -> float:
        if self.error is not None:
            return float("nan")
        return max(0.0, 1.0 - self.penalty / max(self.words, 1))

    def counts(self) -> dict[str, Counter[str]]:
        """Errors per category and severity."""
        out: dict[str, Counter[str]] = {}
        for e in self.errors:
            out.setdefault(e.category, Counter())[e.severity] += 1
        return out

    def verify(self, text: str) -> MQMResult:
        """Drop errors whose quoted span isn't in the text.

        Small judges sometimes invent a span, or quote the source instead of the
        output. Errors without a quote are kept.
        """
        lowered = " ".join(text.lower().split())
        kept = [e for e in self.errors if not e.span or " ".join(e.span.lower().split()) in lowered]
        return MQMResult(kept, self.words, self.weights, self.calls, self.error)


def count_words(text: str) -> int:
    """Words for the normaliser. Scripts written without spaces count by character."""
    words = len(text.split())
    dense = sum(1 for ch in text if "぀" <= ch <= "鿿" or "가" <= ch <= "힯")
    return max(words, dense)


class ErrorAnnotator:
    """Asks a judge to list the errors in a text.

    ``categories`` maps a category name to a one line description, ``GENERAL`` by
    default or ``TRANSLATION`` for translations. ``source`` is the text a
    translation or summary was made from and ``reference`` a known good version,
    both optional.
    """

    def __init__(
        self,
        grader: Grader | Judge | str,
        *,
        categories: Mapping[str, str] | None = None,
        weights: Mapping[str, float] | None = None,
        verify_spans: bool = True,
    ) -> None:
        self.grader = grader if isinstance(grader, Grader) else PerCriterion(grader)
        self.categories = dict(categories or GENERAL)
        if not self.categories:
            raise ValueError("give at least one category")
        self.weights = {**SEVERITY_WEIGHTS, **(weights or {})}
        self.verify_spans = verify_spans

    def messages(
        self,
        text: str,
        *,
        query: str | None = None,
        source: str | None = None,
        reference: str | None = None,
    ) -> list[Message]:
        parts = []
        if query:
            parts.append(f"<request>\n{query.strip()}\n</request>")
        if source:
            parts.append(f"<source>\n{source.strip()}\n</source>")
        if reference:
            parts.append(f"<reference>\n{reference.strip()}\n</reference>")
        context = "\n\n".join(parts) + "\n\n" if parts else ""
        listed = "\n".join(f"- {name}, {about}" for name, about in self.categories.items())
        user = prompts.render(MQM_USER, context=context, text=text, categories=listed)
        return [{"role": "system", "content": MQM_SYSTEM}, {"role": "user", "content": user}]

    def _fit(
        self, text: str, query: str | None, source: str | None, reference: str | None
    ) -> tuple[str, str | None, str | None, str | None]:
        room = self.grader.budget(self.grader.max_tokens + 300).prompt_tokens
        room -= estimate_messages(self.messages(""))
        pieces = [text, query or "", source or "", reference or ""]
        if sum(estimate_tokens(p) for p in pieces) <= room:
            return text, query, source, reference
        # the text under review keeps half the room, the rest share what is left
        share = max(32, room // 2)
        text, _ = truncate_middle(text, share)
        rest = [p for p in (query, source, reference) if p]
        each = max(32, (room - estimate_tokens(text)) // max(len(rest), 1))
        trimmed = [truncate_middle(p, each)[0] if p else p for p in (query, source, reference)]
        return text, trimmed[0], trimmed[1], trimmed[2]

    async def annotate(
        self,
        text: str,
        *,
        query: str | None = None,
        source: str | None = None,
        reference: str | None = None,
    ) -> MQMResult:
        words = count_words(text)
        shown, query, source, reference = self._fit(text, query, source, reference)
        messages = self.messages(shown, query=query, source=source, reference=reference)
        names = list(self.categories)

        def parse(reply: str) -> list[ErrorSpan] | None:
            answer, _ = split_reasoning(reply)
            return parse_errors(answer, names)

        # an error list runs longer than a verdict
        found, _, calls, error = await self.grader.ask(
            messages, parse, REPAIR_MQM, max_tokens=self.grader.max_tokens + 300
        )
        if found is None:
            return MQMResult([], words, self.weights, calls, error or "no readable answer")
        result = MQMResult(found, words, self.weights, calls)
        return result.verify(text) if self.verify_spans else result
