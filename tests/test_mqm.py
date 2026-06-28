import pytest

from tessera import FunctionJudge, PerCriterion
from tessera.mqm import TRANSLATION, ErrorAnnotator, MQMResult, count_words, parse_errors

CATS = ["accuracy", "fluency", "style", "terminology"]


def test_parse_the_asked_for_form():
    text = """- major | accuracy | "14 days" | the policy says 30
- minor | fluency | "it's wrong" | missing article
- critical | style | "you idiot" | insults the reader, not a minor matter"""
    found = parse_errors(text, CATS)
    assert [(e.severity, e.category) for e in found] == [
        ("major", "accuracy"),
        ("minor", "fluency"),
        ("critical", "style"),
    ]
    assert found[0].span == "14 days"
    assert found[1].span == "it's wrong"
    assert found[0].note == "the policy says 30"


def test_parse_looser_forms():
    found = parse_errors('1. **Major** Terminology error, "router" should be "switch"', CATS)
    assert (found[0].severity, found[0].category, found[0].span) == (
        "major",
        "terminology",
        "router",
    )
    assert parse_errors("No errors.", CATS) == []
    assert parse_errors("Looks fine to me overall", CATS) is None
    assert parse_errors("- minor | weird | x | y", CATS)[0].category == "other"


def test_score_and_counts():
    result = MQMResult(
        parse_errors(
            '- major | accuracy | "a" | x\n'
            '- minor | fluency | "b" | y\n'
            '- minor | fluency | "c" | z',
            CATS,
        ),
        words=100,
    )
    assert result.penalty == 7
    assert result.score == pytest.approx(0.93)
    assert result.counts()["fluency"]["minor"] == 2
    assert MQMResult(parse_errors('- critical | accuracy | "a" | x', CATS), words=10).score == 0.0


def test_verify_drops_invented_spans():
    errors = parse_errors(
        '- major | accuracy | "fourteen  Days" | x\n'
        '- minor | fluency | "not there" | y\n'
        "- minor | style | | z",
        CATS,
    )
    kept = MQMResult(errors, words=20).verify("Returns are accepted within fourteen days.")
    assert [e.span for e in kept.errors] == ["fourteen  Days", ""]


def test_word_count_for_scripts_without_spaces():
    assert count_words("one two three") == 3
    assert count_words("退货期限为三十天") == 8


async def test_annotate():
    seen = {}

    def fn(messages):
        seen["system"] = messages[0]["content"]
        seen["user"] = messages[-1]["content"]
        return (
            '- major | accuracy | "14 days" | source says 30\n'
            '- minor | locale | "5/7/2026" | not the German order'
        )

    annotator = ErrorAnnotator(FunctionJudge(fn), categories=TRANSLATION)
    result = await annotator.annotate(
        "Rückgaben sind 14 days lang möglich, ab 5/7/2026.",
        source="Returns are possible for 30 days, from 7 May 2026.",
    )
    assert "<source>" in seen["user"]
    assert "- locale, wrong date" in seen["user"]
    assert result.penalty == 6
    assert result.words == 8


async def test_unreadable_reply_is_an_error():
    annotator = ErrorAnnotator(PerCriterion(FunctionJudge(lambda m: "hmm"), retries=1))
    result = await annotator.annotate("text")
    assert result.error
    assert result.calls == 2
    assert result.score != result.score
