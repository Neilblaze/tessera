"""Cheap token estimates, no tokenizer needed.

Good enough to decide whether a prompt fits. The estimate leans high on purpose,
since overflowing a 4k context is much worse than leaving a few hundred tokens unused.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# per character costs, rough averages over the tokenizers small models ship with
_ASCII = 0.27
_CJK = 1.0
_OTHER = 0.6
# per message overhead for role tokens and template markup
_PER_MESSAGE = 6


def _is_cjk(code: int) -> bool:
    return (
        0x3040 <= code <= 0x30FF  # hiragana and katakana
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF  # hangul
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_tokens(text: str) -> int:
    """Rough token count for ``text``."""
    if not text:
        return 0
    total = 0.0
    for ch in text:
        code = ord(ch)
        if code < 128:
            total += _ASCII
        elif _is_cjk(code):
            total += _CJK
        else:
            total += _OTHER
    return int(total) + 1


def estimate_messages(messages: Iterable[Mapping[str, object]]) -> int:
    return sum(estimate_tokens(str(m.get("content") or "")) + _PER_MESSAGE for m in messages) + 3


@dataclass(frozen=True)
class Budget:
    """How much of a context window a prompt may use.

    ``margin`` is the share of the window kept free to absorb estimate error.
    """

    context_window: int
    reserve_output: int = 256
    margin: float = 0.1

    def __post_init__(self) -> None:
        if self.context_window <= 0:
            raise ValueError("context_window must be positive")
        if not 0 <= self.margin < 1:
            raise ValueError("margin must be in [0, 1)")

    @property
    def prompt_tokens(self) -> int:
        """Tokens available for the whole prompt."""
        usable = int(self.context_window * (1 - self.margin)) - self.reserve_output
        return max(0, usable)

    def fits(self, tokens: int) -> bool:
        return tokens <= self.prompt_tokens


_MARKER = "\n\n[... about {n} tokens cut so this fits the judge's context ...]\n\n"


def truncate_middle(text: str, max_tokens: int, *, head_share: float = 0.6) -> tuple[str, bool]:
    """Cut the middle out of ``text`` so it fits in ``max_tokens``.

    The start and the end of a response usually carry the most signal, the answer
    up front and the conclusion at the bottom, so those are what we keep.
    Returns the new text and whether anything was cut.
    """
    need = estimate_tokens(text)
    if need <= max_tokens:
        return text, False
    room = max_tokens - estimate_tokens(_MARKER.format(n=need))
    if room <= 0:
        return "", True
    chars_per_token = len(text) / need
    keep = int(room * chars_per_token)
    head_len = int(keep * head_share)
    tail_len = keep - head_len
    head = text[:head_len]
    tail = text[len(text) - tail_len :] if tail_len > 0 else ""
    # avoid chopping words in half when there is a space close by
    space = head.rfind(" ", max(0, len(head) - 40))
    if space > 0:
        head = head[:space]
    space = tail.find(" ", 0, 40)
    if space >= 0:
        tail = tail[space + 1 :]
    cut = need - estimate_tokens(head) - estimate_tokens(tail)
    return head.rstrip() + _MARKER.format(n=max(cut, 1)) + tail.lstrip(), True
