"""Pulling verdicts out of whatever a small model decides to write.

Small judges rarely stick to the format. They wrap JSON in code fences, add a
preamble, bold the answer, or repeat the instructions before answering. The
parsers collect every answer they can find, JSON objects and answer lines alike,
and the one written last wins, since models restate the format or show an example
before they answer and sometimes correct themselves. A lone label or number on the
final line is the fallback when there is nothing else.

``TESSERA_PARSER=legacy`` brings back the reading from before 0.4, where any JSON
object beat answer lines wherever they were.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

Label = Literal["yes", "no", "na"]

_FENCE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\n?(.*?)```", re.S)
# a few non english answers too, multilingual judges like qwen drift into them now and then
_FOREIGN_YES = ("是", "是的", "符合", "满足", "はい", "हाँ", "हां", "sí", "si", "oui", "ja", "sim")
_FOREIGN_NO = ("否", "不是", "不符合", "不满足", "いいえ", "नहीं", "non", "nein", "não", "nao")
_FOREIGN_NA = ("不适用", "該当なし", "non applicable", "no aplica", "nicht zutreffend")
_FOREIGN = "|".join(
    re.escape(w).replace(r"\ ", r"[\s_]+")
    for w in sorted(_FOREIGN_YES + _FOREIGN_NO + _FOREIGN_NA, key=len, reverse=True)
)
_LABEL = (
    r"(not[\s_]+met|not[\s_]+applicable|"
    + _FOREIGN
    + r"|unmet|met|yes|no|n/?a|pass|fail|true|false)"
)
_COLON = r"[\"'*\s]*[:=：][\"'*\s]*"
_VERDICT_LINE = re.compile(
    r"(?:\b(?:verdict|answer|decision|judg(?:e)?ment|criterion_status|status)\b|判断|判定|结论|答案)"
    + _COLON
    + _LABEL
    + r"\b(?P<rest>[^\n]*)",
    re.IGNORECASE,
)
_REASON_LINE = re.compile(
    r"(?:\b(?:reason|reasoning|explanation|rationale|justification|feedback)\b|理由|原因)"
    + _COLON
    + r"(?P<reason>[^\n]+)",
    re.IGNORECASE,
)
# a final line that is just the label, maybe after "answer" or "final verdict"
_LONE_LABEL = re.compile(
    r"^[\W_]*(?:(?:final[ \t]+)?(?:answer|verdict|decision)[\W_]*)?" + _LABEL + r"[\W_]*$",
    re.IGNORECASE,
)
_ECHO = re.compile(r"^\s*(?:or|/|\||,)\s*(?:yes|no|met|unmet|n/?a)\b", re.IGNORECASE)

_WORDS: dict[str, Label] = {
    "yes": "yes",
    "met": "yes",
    "pass": "yes",
    "true": "yes",
    "satisfied": "yes",
    "no": "no",
    "unmet": "no",
    "not met": "no",
    "not_met": "no",
    "fail": "no",
    "false": "no",
    "not satisfied": "no",
    "na": "na",
    "n/a": "na",
    "not applicable": "na",
    "does not apply": "na",
}
_WORDS.update(dict.fromkeys(_FOREIGN_YES, "yes"))
_WORDS.update(dict.fromkeys(_FOREIGN_NO, "no"))
_WORDS.update(dict.fromkeys(_FOREIGN_NA, "na"))

VERDICT_KEYS = ("verdict", "criterion_status", "answer", "decision", "result", "label", "met")
REASON_KEYS = ("reason", "explanation", "rationale", "justification", "reasoning")

_THINK_TAGS = ("think", "thinking", "reasoning")
_THINK_BLOCK = re.compile(r"<(think|thinking|reasoning)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_HARMONY_FINAL = "<|channel|>final<|message|>"


@dataclass(frozen=True)
class ParsedVerdict:
    label: Label
    reason: str = ""


@dataclass(frozen=True)
class ParsedScore:
    value: float
    reason: str = ""


SCORE_KEYS = ("score", "rating", "grade", "level", "value")
_NUMBER = r"(-?\d+(?:\.\d+)?)"
_PROMETHEUS = re.compile(r"\[RESULT\]\s*" + _NUMBER, re.IGNORECASE)
# flow judge and glider wrap the number in tags
_SCORE_TAG = re.compile(r"<score>\s*" + _NUMBER + r"\s*</score>", re.IGNORECASE)
_SCORE_LINE = re.compile(
    r"\b(?:score|rating|grade|level|result)\b[\"'*\s]*[:=][\"'*\s]*"
    + _NUMBER
    + r"(?:\s*(?:/|out\s+of)\s*(\d+))?",
    re.IGNORECASE,
)
_LONE_NUMBER = re.compile(r"^[\W_]*" + _NUMBER + r"(?:\s*(?:/|out\s+of)\s*(\d+))?[\W_]*$")


def split_reasoning(text: str) -> tuple[str, str]:
    """Split model output into ``(answer, reasoning)``.

    Handles closed think blocks (Mistral's ``[THINK]`` ones too), templates that put
    the opening tag in the prompt so only the closing one shows up, and blocks cut
    off by the token limit. In the last case the answer is empty, which callers
    treat as no verdict.
    """
    # mistral reasoning models use their own brackets
    text = text.replace("[THINK]", "<think>").replace("[/THINK]", "</think>")
    if _HARMONY_FINAL in text:
        head, _, tail = text.rpartition(_HARMONY_FINAL)
        for end in ("<|return|>", "<|end|>"):
            tail = tail.split(end, 1)[0]
        return tail.strip(), head.strip()

    thoughts = [m.group(2).strip() for m in _THINK_BLOCK.finditer(text)]
    answer = _THINK_BLOCK.sub("", text)

    lowered = answer.lower()
    for tag in _THINK_TAGS:
        close = f"</{tag}>"
        if close in lowered:
            # opening tag lived in the prompt, everything before the last close is thought
            cut = lowered.rindex(close)
            thoughts.append(answer[:cut].strip())
            answer = answer[cut + len(close) :]
            lowered = answer.lower()
        opening = f"<{tag}>"
        if opening in lowered:
            # never closed, the model ran out of tokens mid thought
            cut = lowered.index(opening)
            thoughts.append(answer[cut + len(opening) :].strip())
            answer = answer[:cut]
            lowered = answer.lower()
    return answer.strip(), "\n\n".join(t for t in thoughts if t)


def normalize_label(value: object) -> Label | None:
    """Map yes, met, pass, true and friends onto ``yes``, ``no`` or ``na``."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not isinstance(value, str):
        return None
    key = " ".join(value.strip().strip("\"'*`.!。！").lower().replace("_", " ").split())
    return _WORDS.get(key)


PARSER_ENV = "TESSERA_PARSER"


def _legacy() -> bool:
    return os.environ.get(PARSER_ENV, "").strip().lower() == "legacy"


def extract_json(text: str) -> dict[str, Any] | None:
    """Last JSON object in ``text`` that parses, after a light cleanup.

    Objects in code fences come before bare ones, whatever their position.
    """
    fenced = [m.group(1) for m in _FENCE.finditer(text)]
    for raw in [*reversed(fenced), *reversed(_brace_spans(text))]:
        obj = _loads(raw)
        if isinstance(obj, dict):
            return obj
    return None


def json_objects(text: str) -> list[tuple[int, int, dict[str, Any]]]:
    """Every JSON object in ``text`` that parses, as ``(start, end, object)`` in order.

    A code fence whose content parses counts once, for the whole fence.
    """
    found: list[tuple[int, int, dict[str, Any]]] = []
    for m in _FENCE.finditer(text):
        obj = _loads(m.group(1))
        if isinstance(obj, dict):
            found.append((m.start(), m.end(), obj))
    fences = [(start, end) for start, end, _ in found]
    for start, end in _brace_offsets(text):
        if _inside(start, fences):
            continue
        obj = _loads(text[start:end])
        if isinstance(obj, dict):
            found.append((start, end, obj))
    return sorted(found, key=lambda f: f[0])


def _inside(at: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= at < end for start, end in spans)


def _lowered(obj: dict[str, Any]) -> dict[str, Any]:
    return {str(k).lower(): v for k, v in obj.items()}


def _reason_in(lowered: dict[str, Any]) -> str:
    return next((str(lowered[k]) for k in REASON_KEYS if lowered.get(k)), "").strip()


def _verdict_in(obj: dict[str, Any]) -> ParsedVerdict | None:
    lowered = _lowered(obj)
    for key in VERDICT_KEYS:
        label = normalize_label(lowered.get(key))
        if label is not None:
            return ParsedVerdict(label, _reason_in(lowered))
    return None


def parse_verdict(text: str) -> ParsedVerdict | None:
    """Read a yes or no verdict, or return None when there isn't a clear one."""
    if _legacy():
        return _legacy_verdict(text)
    found: list[tuple[int, ParsedVerdict]] = []
    # lines inside an object that answered are part of that answer, while an object
    # that didn't, say {"verdict": "Yes, it does"}, is read line by line as before
    spans = []
    for start, end, obj in json_objects(text):
        verdict = _verdict_in(obj)
        if verdict is not None:
            found.append((start, verdict))
            spans.append((start, end))
    for match in _VERDICT_LINE.finditer(text):
        if _inside(match.start(), spans) or _ECHO.match(match.group("rest")):
            continue
        label = normalize_label(match.group(1))
        if label is not None:
            at = match.start()
            found.append((at, ParsedVerdict(label, _reason_from_text(text, at))))
    if found:
        return max(found, key=lambda f: f[0])[1]
    return _lone_verdict(text)


def _lone_verdict(text: str) -> ParsedVerdict | None:
    # loosest reading, a lone label on the final line, "no idea" must not count as NO
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if lines:
        lone = _LONE_LABEL.match(lines[-1].strip())
        label = normalize_label(lone.group(1)) if lone else None
        if label is not None:
            return ParsedVerdict(label, _reason_from_text(text, len(text) - len(lines[-1])))
    return None


def _legacy_verdict(text: str) -> ParsedVerdict | None:
    obj = extract_json(text)
    if obj is not None:
        lowered = {str(k).lower(): v for k, v in obj.items()}
        for key in VERDICT_KEYS:
            label = normalize_label(lowered.get(key))
            if label is not None:
                reason = next((str(lowered[k]) for k in REASON_KEYS if lowered.get(k)), "")
                return ParsedVerdict(label, reason.strip())

    # the last verdict line wins, models often restate the format before answering
    for match in reversed(list(_VERDICT_LINE.finditer(text))):
        if _ECHO.match(match.group("rest")):
            continue
        label = normalize_label(match.group(1))
        if label is not None:
            return ParsedVerdict(label, _reason_from_text(text, match.start()))
    return _lone_verdict(text)


# horizontal whitespace only, so one answer line can never swallow the next
_BATCH_LINE = re.compile(
    r"^[ \t>*#-]*(?:c|criterion[ \t]*)?(\d+)[ \t*]*[:.)=-]+[ \t*]*" + _LABEL + r"\b[ \t*]*"
    r"(?:[|:,.\u2014\u2013-]+[ \t]*)?(?P<reason>[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)


def _batch_in(obj: dict[str, Any], count: int) -> dict[int, ParsedVerdict]:
    found: dict[int, ParsedVerdict] = {}
    for key, value in obj.items():
        digits = re.sub(r"\D", "", str(key))
        if not digits:
            continue
        index = int(digits) - 1
        if isinstance(value, dict):
            lowered = _lowered(value)
            label = next((normalize_label(lowered[k]) for k in VERDICT_KEYS if k in lowered), None)
            reason = _reason_in(lowered)
        else:
            label, reason = normalize_label(value), ""
        if label is not None and 0 <= index < count:
            found[index] = ParsedVerdict(label, reason)
    return found


def parse_batch(text: str, count: int) -> dict[int, ParsedVerdict]:
    """Verdicts for a batched prompt, keyed by zero based criterion index.

    Criteria the model skipped are simply missing from the result. When a criterion
    is answered more than once, the answer written last wins.
    """
    if _legacy():
        return _legacy_batch(text, count)
    placed: dict[int, tuple[int, ParsedVerdict]] = {}
    spans = []
    for start, end, obj in json_objects(text):
        answers = _batch_in(obj, count)
        for index, verdict in answers.items():
            placed[index] = (start, verdict)
        if answers:
            spans.append((start, end))
    for match in _BATCH_LINE.finditer(text):
        if _inside(match.start(), spans):
            continue
        index = int(match.group(1)) - 1
        label = normalize_label(match.group(2))
        if label is not None and 0 <= index < count:
            if index not in placed or placed[index][0] <= match.start():
                reason = match.group("reason").strip(" |*")
                placed[index] = (match.start(), ParsedVerdict(label, reason))
    return {index: placed[index][1] for index in sorted(placed)}


def _legacy_batch(text: str, count: int) -> dict[int, ParsedVerdict]:
    found: dict[int, ParsedVerdict] = {}
    obj = extract_json(text)
    if obj is not None:
        found = _batch_in(obj, count)
        if found:
            return found
    for match in _BATCH_LINE.finditer(text):
        index = int(match.group(1)) - 1
        label = normalize_label(match.group(2))
        if label is not None and 0 <= index < count:
            # a later line for the same criterion wins, models sometimes correct themselves
            found[index] = ParsedVerdict(label, match.group("reason").strip(" |*"))
    return found


def parse_score(text: str, low: int, high: int) -> ParsedScore | None:
    """Read a numeric score in ``low..high``.

    Out of range numbers are rejected instead of clamped. A 7 on a 1 to 5 scale
    usually means the model switched scales, and clamping would hide that.
    """

    def accept(raw: str, denominator: str | None, reason: str) -> ParsedScore | None:
        if denominator is not None and int(denominator) != high:
            return None
        value = float(raw)
        return ParsedScore(value, reason) if low <= value <= high else None

    if _legacy():
        obj = extract_json(text)
        if obj is not None:
            found = _score_in(obj)
            if found is not None:
                return accept(found[0], None, found[1])
        for pattern in (_PROMETHEUS, _SCORE_TAG, _SCORE_LINE):
            matches = list(pattern.finditer(text))
            if matches:
                last = matches[-1]
                denominator = last.group(2) if pattern is _SCORE_LINE else None
                return accept(last.group(1), denominator, _reason_from_text(text, last.start()))
    else:
        # (position, number, denominator, reason), None for a reason read from the text
        placed: list[tuple[int, str, str | None, str | None]] = []
        spans = []
        for start, end, obj in json_objects(text):
            found = _score_in(obj)
            if found is not None:
                placed.append((start, found[0], None, found[1]))
                spans.append((start, end))
        for pattern in (_PROMETHEUS, _SCORE_TAG, _SCORE_LINE):
            for m in pattern.finditer(text):
                if not _inside(m.start(), spans):
                    denominator = m.group(2) if pattern is _SCORE_LINE else None
                    placed.append((m.start(), m.group(1), denominator, None))
        if placed:
            at, number, denominator, reason = max(placed, key=lambda p: p[0])
            if reason is None:
                reason = _reason_from_text(text, at)
            return accept(number, denominator, reason)

    lines = [line for line in text.strip().splitlines() if line.strip()]
    if lines:
        lone = _LONE_NUMBER.match(lines[-1].strip())
        if lone:
            reason = _reason_from_text(text, len(text) - len(lines[-1]))
            return accept(lone.group(1), lone.group(2), reason)
    return None


def _score_in(obj: dict[str, Any]) -> tuple[str, str] | None:
    """The score in a JSON object as text, with its reason."""
    lowered = _lowered(obj)
    for key in SCORE_KEYS:
        value = lowered.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) or (
            isinstance(value, str) and re.fullmatch(_NUMBER, value.strip())
        ):
            return str(value).strip(), _reason_in(lowered)
    return None


def _reason_from_text(text: str, verdict_at: int) -> str:
    found = _REASON_LINE.search(text)
    if found:
        return found.group("reason").strip().strip("\"'")
    before = text[:verdict_at].strip()
    return before[-300:].strip()


def _brace_spans(text: str) -> list[str]:
    """Top level ``{...}`` spans, ignoring braces inside JSON strings."""
    return [text[start:end] for start, end in _brace_offsets(text)]


def _brace_offsets(text: str) -> list[tuple[int, int]]:
    """Where the top level ``{...}`` spans are, as ``(start, end)``."""
    spans: list[tuple[int, int]] = []
    depth, start, in_str, escaped = 0, -1, False, False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
    return spans


_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_PY_LITERALS = re.compile(r"\b(True|False|None)\b")
_SMART_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def _loads(raw: str) -> Any:
    try:
        return json.loads(raw)
    except RecursionError:
        # nested deeper than python will follow, as good as unreadable
        return None
    except ValueError:
        pass
    fixed = raw.translate(_SMART_QUOTES)
    fixed = _TRAILING_COMMA.sub(r"\1", fixed)
    fixed = _PY_LITERALS.sub(lambda m: {"True": "true", "False": "false"}.get(m[1], "null"), fixed)
    if '"' not in fixed:
        # python style dict with single quotes
        fixed = fixed.replace("'", '"')
    try:
        return json.loads(fixed)
    except (ValueError, RecursionError):
        return None
