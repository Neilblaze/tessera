import pytest

from tessera.parsing import extract_json, normalize_label, parse_verdict


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("reason: it names Paris\nverdict: YES", "yes"),
        ("Reason: nope\nVerdict: no", "no"),
        ("**Verdict:** **YES**", "yes"),
        ('{"reason": "fine", "verdict": "NO"}', "no"),
        ('```json\n{"verdict": "yes", "reason": "ok"}\n```', "yes"),
        ('Sure! Here is my answer.\n{"criterion_status": "MET", "explanation": "x"}', "yes"),
        ('{"criterion_status": "UNMET"}', "no"),
        ('{"verdict": "NOT MET"}', "no"),
        ("{'verdict': 'yes', 'reason': 'single quotes'}", "yes"),
        ('{"verdict": "yes", "reason": "trailing comma",}', "yes"),
        ('{"met": true}', "yes"),
        ("The response does mention Paris.\n\nYES", "yes"),
        ("Answer: Pass", "yes"),
        ("verdict: unmet", "no"),
    ],
)
def test_parse_verdict(text, label):
    parsed = parse_verdict(text)
    assert parsed is not None
    assert parsed.label == label


def test_restated_format_is_skipped():
    text = "I need to reply with verdict: YES or NO.\nreason: it misses the date\nverdict: NO"
    parsed = parse_verdict(text)
    assert parsed is not None
    assert parsed.label == "no"
    assert parsed.reason == "it misses the date"


def test_last_verdict_wins():
    text = "verdict: YES\nwait, the year is wrong\nverdict: NO"
    assert parse_verdict(text).label == "no"


@pytest.mark.parametrize(
    "text",
    ["", "I am not sure what to say here.", "YES or NO?", "maybe"],
)
def test_unclear_output_is_none(text):
    assert parse_verdict(text) is None


def test_reason_from_json():
    parsed = parse_verdict('{"explanation": "names the city", "verdict": "YES"}')
    assert parsed.reason == "names the city"


def test_extract_json_handles_braces_in_strings_and_nesting():
    text = 'notes {"a": "curly } inside", "b": {"c": 1}} done'
    assert extract_json(text) == {"a": "curly } inside", "b": {"c": 1}}


def test_extract_json_prefers_the_last_object():
    assert extract_json('{"verdict": "YES"} then {"verdict": "NO"}') == {"verdict": "NO"}


def test_normalize_label():
    assert normalize_label(" Met. ") == "yes"
    assert normalize_label("not_met") == "no"
    assert normalize_label(False) == "no"
    assert normalize_label(3) is None
