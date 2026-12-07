import pytest

from tessera.parsing import (
    ParsedScore,
    ParsedVerdict,
    extract_json,
    normalize_label,
    parse_batch,
    parse_score,
    parse_verdict,
    split_reasoning,
)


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
        ("Looks right to me.\n**Final answer: NO**", "no"),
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
    ["", "I am not sure what to say here.", "YES or NO?", "maybe", "no idea", "Yes and no"],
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


@pytest.mark.parametrize(
    ("text", "answer", "reasoning"),
    [
        ("<think>hmm, paris</think>\nverdict: YES", "verdict: YES", "hmm, paris"),
        ("<THINK>a</THINK>b", "b", "a"),
        (
            "opening tag was in the template</think>verdict: NO",
            "verdict: NO",
            "opening tag was in the template",
        ),
        ("<think>still going and then the limit hit", "", "still going and then the limit hit"),
        ("<thinking>x</thinking><reasoning>y</reasoning>verdict: YES", "verdict: YES", "x\n\ny"),
        (
            "<|channel|>analysis<|message|>think<|end|><|start|>assistant<|channel|>final"
            "<|message|>verdict: YES<|return|>",
            "verdict: YES",
            None,
        ),
        ("no tags at all", "no tags at all", ""),
    ],
)
def test_split_reasoning(text, answer, reasoning):
    got_answer, got_reasoning = split_reasoning(text)
    assert got_answer == answer
    if reasoning is not None:
        assert got_reasoning == reasoning


def test_verdict_inside_thinking_is_ignored():
    answer, _ = split_reasoning("<think>verdict: YES? no wait</think>verdict: NO")
    assert parse_verdict(answer).label == "no"


def test_parse_batch_lines():
    text = """Here you go.
C1: YES | names the city
C2: NO - too long
**C3**: **NO**
C4. yes, it apologises
C9: YES | out of range"""
    parsed = parse_batch(text, 4)
    assert {i: p.label for i, p in parsed.items()} == {0: "yes", 1: "no", 2: "no", 3: "yes"}
    assert parsed[0].reason == "names the city"
    assert parsed[1].reason == "too long"


def test_parse_batch_json_and_missing_entries():
    parsed = parse_batch('{"C1": {"verdict": "NO", "reason": "x"}, "C3": "YES"}', 3)
    assert {i: p.label for i, p in parsed.items()} == {0: "no", 2: "yes"}


def test_parse_batch_later_line_wins():
    parsed = parse_batch("C1: YES\nC1: NO | actually the date is wrong", 1)
    assert parsed[0].label == "no"


@pytest.mark.parametrize(
    "text",
    ["verdict: NA", "verdict: N/A", "Verdict: not applicable", '{"verdict": "n/a"}', "\n\nNA"],
)
def test_not_applicable(text):
    assert parse_verdict(text).label == "na"


def test_restated_format_with_na_is_skipped():
    text = "Format is verdict: YES, NO or NA\nreason: the question is about cooking\nverdict: NA"
    assert parse_verdict(text).label == "na"


def test_parse_batch_na():
    parsed = parse_batch("C1: YES | ok\nC2: N/A | not a medical question", 2)
    assert parsed[1].label == "na"


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("理由：回答提到了巴黎\n判断：是", "yes"),
        ("结论：不符合", "no"),
        ("答案：是。", "yes"),
        ("verdict: 否", "no"),
        ("結論 はい", None),
        ("verdict: はい", "yes"),
        ("verdict: Oui", "yes"),
        ("verdict: Nein", "no"),
        ("verdict: Sí, cumple el criterio", "yes"),
        ("verdict: não", "no"),
        ("verdict: नहीं", "no"),
        ("verdict: non applicable", "na"),
        ("结论：不适用", "na"),
        ("verdict: nonsense", None),
    ],
)
def test_other_languages(text, label):
    parsed = parse_verdict(text)
    assert (parsed.label if parsed else None) == label


def test_chinese_reason_is_kept():
    parsed = parse_verdict("理由：没有提到日期\n结论：否")
    assert parsed.reason == "没有提到日期"


def test_mistral_think_brackets():
    answer, thought = split_reasoning("[THINK]The reply has no source.[/THINK]verdict: NO")
    assert answer == "verdict: NO"
    assert thought == "The reply has no source."
    assert parse_verdict("[THINK]long thought[/THINK]\nreason: none\nverdict: YES").label == "yes"


# the answer written last wins, whether it is JSON or a line

POSITIONAL = [
    ('{"verdict": "YES"}\nverdict: NO', "no", "yes"),
    ('verdict: NO\n{"verdict": "YES"}', "yes", "yes"),
    ('The format is {"verdict": "YES"} for met.\nreason: missing\nverdict: NO', "no", "yes"),
    ('```json\n{"verdict": "YES"}\n```\nOn reflection, verdict: NO', "no", "yes"),
    ('{"verdict": "NO"} then later {"verdict": "YES"}', "yes", "yes"),
    ('{"reason": "it says verdict: NO", "verdict": "YES"}', "yes", "yes"),
]


@pytest.mark.parametrize(("text", "label", "legacy"), POSITIONAL)
def test_last_answer_wins(text, label, legacy, monkeypatch):
    assert parse_verdict(text).label == label
    monkeypatch.setenv("TESSERA_PARSER", "legacy")
    assert parse_verdict(text).label == legacy


def test_json_reason_is_kept_when_json_wins():
    parsed = parse_verdict('verdict: NO\n{"verdict": "YES", "reason": "has a date"}')
    assert parsed == ParsedVerdict("yes", "has a date")


def test_batch_merges_json_and_lines(monkeypatch):
    text = 'C1: YES | a\nC2: NO | b\n{"1": "NO"}'
    found = parse_batch(text, 2)
    assert {i: v.label for i, v in found.items()} == {0: "no", 1: "no"}
    found = parse_batch('{"1": "YES", "2": "YES"}\nC2: NO | fixed it', 2)
    assert found[1] == ParsedVerdict("no", "fixed it") and found[0].label == "yes"
    monkeypatch.setenv("TESSERA_PARSER", "legacy")
    assert {i: v.label for i, v in parse_batch(text, 2).items()} == {0: "no"}


def test_score_written_last_wins(monkeypatch):
    text = '```json\n{"score": 5}\n```\nActually score: 3'
    assert parse_score(text, 1, 5).value == 3
    assert parse_score('score: 2\n{"score": 4, "reason": "ok"}', 1, 5) == ParsedScore(4, "ok")
    monkeypatch.setenv("TESSERA_PARSER", "legacy")
    assert parse_score(text, 1, 5).value == 5


# an object with no answer of its own is read line by line, the way 0.3 read it

SINGLE_ANSWERS = [
    ('{"verdict": "Yes, the response lists all three steps"}', "yes"),
    ('{"answer": "No, it does not mention the date"}', "no"),
    ('{"judgment": "yes", "reason": "covers it"}', "yes"),
    ('{"status": "met", "reason": "covers it"}', "yes"),
    ('{"判断": "是", "理由": "满足"}', "yes"),
    ('{"evaluation": {"verdict": "NO", "reason": "missing"}}', "no"),
    ('```json\n{"verdict": "Yes, it does"}\n```', "yes"),
    ('Answer with verdict: YES when it holds.\n{"evaluation": {"verdict": "NO"}}', "no"),
    ('{"verdict": "NO", "reason": "it never says verdict: YES"}', "no"),
]


@pytest.mark.parametrize(("text", "label"), SINGLE_ANSWERS)
def test_one_answer_in_odd_json_is_read(text, label, monkeypatch):
    assert parse_verdict(text).label == label
    monkeypatch.setenv("TESSERA_PARSER", "legacy")
    assert parse_verdict(text).label == label


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ('{"score": "4/5", "reason": "good"}', 4),
        ('{"rating": "4 out of 5"}', 4),
        ('{"result": 4, "feedback": "good"}', 4),
        ('{"evaluation": {"score": 2, "reason": "x"}}', 2),
        ('Use score: 5 for perfect answers.\n{"evaluation": {"score": 2}}', 2),
        ('{"score": 3, "reason": "would be score: 5 if complete"}', 3),
    ],
)
def test_one_score_in_odd_json_is_read(text, value, monkeypatch):
    assert parse_score(text, 1, 5).value == value
    monkeypatch.setenv("TESSERA_PARSER", "legacy")
    assert parse_score(text, 1, 5).value == value


def test_batch_lines_inside_an_object_without_answers():
    found = parse_batch('{"notes": "fine"}\nC1: YES | a\nC2: NO | b', 2)
    assert {i: v.label for i, v in found.items()} == {0: "yes", 1: "no"}


async def test_a_sentence_verdict_is_graded_end_to_end():
    from tessera import FunctionJudge, PerCriterion, Rubric

    reply = '{"verdict": "Yes, the response names Paris", "reason": "names the capital"}'
    calls = []

    def fn(messages):
        calls.append(messages)
        return reply

    result = await PerCriterion(FunctionJudge(fn)).grade(Rubric(["Names the capital"]), "Paris")
    assert (result.score, result.coverage, len(calls)) == (1.0, 1.0, 1)
