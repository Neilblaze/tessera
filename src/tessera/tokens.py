"""Cheap token estimates, no tokenizer needed.

Good enough to decide whether a prompt fits. The estimate leans high on purpose,
since overflowing a 4k context is much worse than leaving a few hundred tokens unused.

Two estimators ship. ``v2``, the default, reads the text in runs the way tokenizers
split it and stays at or above what the tokenizers of the small judge families
count, apart from base64 and long hex strings. ``v1`` charges a flat rate per
character and undercounts digits, code and minified JSON. It is the estimate
tessera used before v2, and ``TESSERA_TOKENS=v1`` or ``use_estimator("v1")`` keeps
it. :func:`use_estimator` also takes a function, so a real tokenizer can do the
counting.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

Estimator = Callable[[str], int]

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


def estimate_v1(text: str) -> int:
    """The flat per character estimate tessera has used since 0.1."""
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


# letters, one digit, spaces, other whitespace, ascii punctuation, anything else
_RUN = re.compile(
    r"[A-Za-z]+|[0-9]|[ ]+|[\t\n\r\f\v]+|[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e]+|[^\x00-\x7f]"
)


def _run_cost(run: str) -> float:
    # a short word is one token, a longer one a token plus one for every few letters
    cost = 1.0 + 0.3 * max(0, len(run) - 4)
    if len(run) > 3 and not run.islower() and not run.isupper() and not run.istitle():
        # case changes inside a run, like in base64 or camelCase, split it further
        flips = sum(a.isupper() != b.isupper() for a, b in zip(run, run[1:], strict=False))
        cost += 0.7 * max(0, flips - 2)
    return cost


def _char_cost(code: int) -> float:
    if _is_cjk(code) or 0x3000 <= code <= 0x303F:
        return 1.0
    if code > 0xFFFF:  # emoji and other astral characters take a few bytes each
        return 2.0
    if code < 0x0530:  # accented latin, greek and cyrillic
        return 0.5
    if 0x0590 <= code < 0x0700:  # hebrew and arabic
        return 0.6
    if 0x0900 <= code < 0x0E00:  # the indic scripts and thai
        return 1.25
    return 1.0


def estimate_v2(text: str) -> int:
    """Estimate by runs of letters, digits, spaces and punctuation.

    Calibrated against the Qwen3, Llama 3, Gemma 3 and Phi-4 mini tokenizers on
    prose, code, JSON, numbers, logs, tables, URLs and ten languages.
    """
    if not text:
        return 0
    total = 0.0
    for match in _RUN.finditer(text):
        run = match.group(0)
        first = run[0]
        code = ord(first)
        if code >= 128:
            total += _char_cost(code)
        elif first.isalpha():
            total += _run_cost(run)
        elif first.isdigit():
            # most of these tokenizers give every digit its own token
            total += 1.0
        elif first == " ":
            # one space rides along with the next word, a longer run is a token
            if len(run) > 1:
                total += 1.0
            # but a space before a digit stands alone
            if text[match.end() : match.end() + 1].isdigit():
                total += 1.0
        elif first in "\t\n\r\f\v":
            total += 1.0
        else:
            total += 1.0 + 0.5 * (len(run) - 1)
    return int(total) + 1


ESTIMATORS: dict[str, Estimator] = {"v1": estimate_v1, "v2": estimate_v2}

_chosen: Estimator | None = None


def use_estimator(estimator: str | Estimator | None) -> Estimator | None:
    """Count tokens with ``estimator`` from now on, in every thread.

    ``"v1"`` or ``"v2"`` picks a built in one, a function taking the text and
    returning a count plugs in a real tokenizer, and None goes back to what
    ``TESSERA_TOKENS`` says, ``v2`` when it says nothing. Returns what was chosen
    before, to hand back later.
    """
    global _chosen
    if isinstance(estimator, str):
        if estimator not in ESTIMATORS:
            raise ValueError(f"estimator should be v1 or v2, got {estimator!r}")
        estimator = ESTIMATORS[estimator]
    elif estimator is not None and not callable(estimator):
        raise TypeError("estimator should be v1, v2, a function or None")
    before, _chosen = _chosen, estimator
    return before


def current_estimator() -> Estimator:
    """The estimator in use."""
    if _chosen is not None:
        return _chosen
    name = os.environ.get("TESSERA_TOKENS", "").strip().lower() or "v2"
    if name not in ESTIMATORS:
        raise ValueError(f"TESSERA_TOKENS should be v1 or v2, got {name!r}")
    return ESTIMATORS[name]


def estimator_name() -> str:
    """``v1``, ``v2`` or ``custom``, for run manifests."""
    found = current_estimator()
    return next((name for name, fn in ESTIMATORS.items() if fn is found), "custom")


def estimate_tokens(text: str) -> int:
    """Rough token count for ``text``, with the estimator in use."""
    if not text:
        return 0
    return int(current_estimator()(text))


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
    # the same float steps v1 always took, so its cuts land on the very same character
    chars_per_token = len(text) / need
    keep = int(room * chars_per_token)
    out = _keep_ends(text, keep, need, head_share)
    # v1 is close to linear in characters, other estimators can land over the
    # budget after the first cut, so cut a bit more until it fits
    if current_estimator() is not estimate_v1:
        for _ in range(8):
            got = estimate_tokens(out)
            if got <= max_tokens or keep <= 0:
                break
            keep = int(keep * min(0.95, max_tokens / got))
            out = _keep_ends(text, keep, need, head_share)
    return out, True


def _keep_ends(text: str, keep: int, need: int, head_share: float) -> str:
    """``text`` with about ``keep`` characters kept from its two ends."""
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
    return head.rstrip() + _MARKER.format(n=max(cut, 1)) + tail.lstrip()
