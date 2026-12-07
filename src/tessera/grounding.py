"""Is every sentence of a response backed by the documents it was written from.

The response is split into sentences and each one is checked against the documents
on its own. That is how MiniCheck (Tang et al. 2024) works, and Bespoke-MiniCheck-7B,
a fact checker trained for exactly this, runs in Ollama as ``bespoke-minicheck``.
Any instruct model can do it too with the generic prompt, just less well.

Long documents are cut into chunks and a sentence counts as supported when any
chunk supports it, so a 4k window is enough to check against a 50 page manual.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion
from tessera.judges import Judge, Message
from tessera.parsing import ParsedVerdict, parse_verdict
from tessera.tokens import estimate_messages, estimate_tokens, truncate_middle

Style = Literal["auto", "minicheck", "generic"]

GENERIC_SYSTEM = """\
You check whether a claim is supported by a document. A claim is supported only if \
the document states it or it follows directly from what the document states. \
Background knowledge doesn't count."""

GENERIC_USER = """\
<document>
{document}
</document>

<claim>
{claim}
</claim>

Is the claim supported by the document? Reply with one line.
verdict: YES or NO"""

# the format Bespoke-MiniCheck was trained on, nothing else in the prompt
MINICHECK_USER = "Document: {document}\nClaim: {claim}"

REPAIR = "Answer with one word, Yes or No."

_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "st.",
    "no.",
    "fig.",
    "approx.",
    "inc.",
    "ltd.",
    "jan.",
    "feb.",
    "aug.",
    "sept.",
    "oct.",
    "nov.",
    "dec.",
)
_BOUNDARY = re.compile(r"(?<=[.!?。！？])[\"'”)\]]*\s+(?=[\"'“(\[]?[A-Z0-9])")
_CJK_BOUNDARY = re.compile(r"(?<=[。！？])")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def sentences(text: str, *, min_words: int = 3) -> list[str]:
    """Split ``text`` into sentences, keeping list items and lines apart.

    Fragments shorter than ``min_words`` are dropped, they are headings or filler
    more often than claims.
    """
    out: list[str] = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip()
        if not line or line.startswith("#"):
            continue
        pieces: list[str] = []
        for part in _BOUNDARY.split(line):
            if pieces and pieces[-1].lower().endswith(_ABBREVIATIONS):
                pieces[-1] = f"{pieces[-1]} {part}"
            else:
                pieces.append(part)
        for piece in pieces:
            out.extend(p for p in _CJK_BOUNDARY.split(piece) if p.strip())
    return [s.strip() for s in out if _words(s) >= min_words]


def _words(text: str) -> int:
    dense = sum(1 for ch in text if "぀" <= ch <= "鿿")
    return max(len(text.split()), dense // 2)


def chunks(document: str, size: int) -> list[str]:
    """Cut ``document`` into pieces of about ``size`` tokens.

    Cuts fall on paragraph and sentence breaks, so a sentence never ends up split
    across two chunks.
    """
    if estimate_tokens(document) <= size:
        return [document]
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", document):
        if estimate_tokens(paragraph) <= size:
            units.append(paragraph)
            continue
        for sentence in _BOUNDARY.split(paragraph):
            if estimate_tokens(sentence) <= size:
                units.append(sentence)
            else:
                units.append(truncate_middle(sentence, size)[0])
    out: list[str] = []
    current: list[str] = []
    used = 0
    for unit in units:
        cost = estimate_tokens(unit)
        if current and used + cost > size:
            out.append("\n".join(current))
            current, used = [], 0
        current.append(unit)
        used += cost
    if current:
        out.append("\n".join(current))
    return out


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    supported: bool | None
    # 0 based index of the chunk that supported it, None if none did
    chunk: int | None = None
    calls: int = 0


@dataclass
class GroundingResult:
    claims: list[ClaimCheck] = field(default_factory=list)

    @property
    def checked(self) -> list[ClaimCheck]:
        return [c for c in self.claims if c.supported is not None]

    @property
    def score(self) -> float:
        """Share of the checked sentences that are supported.

        1 when there was nothing to check, and 0 when there were sentences but the
        judge answered for none of them, see ``coverage``.
        """
        checked = self.checked
        if not checked:
            return 0.0 if self.claims else 1.0
        return sum(bool(c.supported) for c in checked) / len(checked)

    @property
    def unsupported(self) -> list[str]:
        return [c.claim for c in self.claims if c.supported is False]

    @property
    def unchecked(self) -> list[str]:
        """Sentences the judge gave no readable answer for."""
        return [c.claim for c in self.claims if c.supported is None]

    @property
    def coverage(self) -> float:
        """Share of the sentences that got an answer, 1 when there were none."""
        return len(self.checked) / len(self.claims) if self.claims else 1.0

    @property
    def calls(self) -> int:
        return sum(c.calls for c in self.claims)


class GroundingChecker:
    """Checks each sentence of a response against the documents.

    ``style`` picks the prompt. ``minicheck`` is the bare "Document, Claim" format the
    MiniCheck models expect, ``generic`` an instruction any chat model can follow,
    and ``auto`` uses the MiniCheck format when the model's name says minicheck.
    """

    def __init__(
        self,
        grader: Grader | Judge | str,
        *,
        style: Style = "auto",
        chunk_tokens: int = 600,
        min_words: int = 3,
    ) -> None:
        self.grader = grader if isinstance(grader, Grader) else PerCriterion(grader)
        if style == "auto":
            name = getattr(self.grader.judge, "model", "") or self.grader.judge.name
            style = "minicheck" if "minicheck" in str(name).lower() else "generic"
        self.style: Style = style
        self.chunk_tokens = chunk_tokens
        self.min_words = min_words

    def messages(self, document: str, claim: str) -> list[Message]:
        if self.style == "minicheck":
            return [
                {"role": "user", "content": MINICHECK_USER.format(document=document, claim=claim)}
            ]
        user = GENERIC_USER.format(document=document, claim=claim)
        return [{"role": "system", "content": GENERIC_SYSTEM}, {"role": "user", "content": user}]

    def chunk_size(self, claims: Sequence[str]) -> int:
        longest = max(claims, key=len, default="")
        room = self.grader.budget().prompt_tokens - estimate_messages(self.messages("", longest))
        return max(64, min(self.chunk_tokens, room))

    async def check_claim(self, claim: str, parts: Sequence[str]) -> ClaimCheck:
        def parse(text: str) -> ParsedVerdict | None:
            found = parse_verdict(text)
            return found if found is not None and found.label != "na" else None

        calls = 0
        answered = False
        for index, part in enumerate(parts):
            found, _, used, _ = await self.grader.ask(self.messages(part, claim), parse, REPAIR)
            calls += used
            if found is None:
                continue
            answered = True
            if found.label == "yes":
                return ClaimCheck(claim, True, index, calls)
        return ClaimCheck(claim, False if answered else None, None, calls)

    async def check(self, response: str, documents: str | Sequence[str]) -> GroundingResult:
        """Check every sentence of ``response`` against ``documents``."""
        claims = sentences(response, min_words=self.min_words)
        if not claims:
            return GroundingResult()
        docs = [documents] if isinstance(documents, str) else list(documents)
        size = self.chunk_size(claims)
        parts = [piece for doc in docs if doc.strip() for piece in chunks(doc, size)]
        if not parts:
            return GroundingResult([ClaimCheck(c, False) for c in claims])
        gate = asyncio.Semaphore(self.grader.concurrency)

        async def one(claim: str) -> ClaimCheck:
            async with gate:
                return await self.check_claim(claim, parts)

        return GroundingResult(list(await asyncio.gather(*(one(c) for c in claims))))
