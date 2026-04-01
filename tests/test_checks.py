import pytest

from tessera import Criterion, FunctionJudge, PerCriterion, Rubric, Verdict
from tessera.checks import Bullets, Case, Contains, Json, Length, Regex, count


@pytest.mark.parametrize(
    ("check", "text", "value"),
    [
        (Contains(text="paris"), "Paris is lovely", 1.0),
        (Contains(text=("paris", "lyon"), mode="all"), "Paris is lovely", 0.0),
        (Contains(text="Paris", case_sensitive=True), "paris", 0.0),
        (Regex(pattern=r"\bORD-\d{5}\b"), "your order ORD-12345 shipped", 1.0),
        (Regex(pattern=r"^hello", ignore_case=True), "intro\nHello there", 1.0),
        (Length(max=3), "one two three four", 0.0),
        (Length(unit="sentences", min=2), "One. Two!", 1.0),
        (Length(unit="paragraphs", max=1), "a\n\nb", 0.0),
        (Json(keys=("name",)), 'Sure\n```json\n{"name": "x"}\n```', 1.0),
        (Json(strict=True), 'Sure {"name": "x"}', 0.0),
        (Bullets(min=3), "- a\n- b\n* c", 1.0),
        (Bullets(max=1), "1. a\n2) b", 0.0),
        (Case(case="lower"), "all lower, 123", 1.0),
    ],
)
def test_checks(check, text, value):
    assert check.run(text).value == value


def test_count_units():
    assert count("", "words") == 0
    assert count("Hi there. How are you? Fine", "sentences") == 3
    assert count("a\n\n  \nb\nc", "lines") == 3


def test_requirement_defaults_to_description():
    c = Criterion(check=Length(max=100))
    assert c.requirement == "At most 100 words"
    assert c.id == "at-most-100-words"


def test_bad_checks_are_rejected():
    with pytest.raises(ValueError):
        Regex(pattern="(unclosed")
    with pytest.raises(ValueError):
        Length()
    with pytest.raises(ValueError):
        Criterion("x", check={"type": "nope"})


def test_checks_load_from_yaml():
    rubric = Rubric.from_yaml(
        """
criteria:
  - requirement: Keeps it short
    check: {type: length, unit: words, max: 5}
  - check: {type: regex, pattern: "\\\\d+ km"}
    weight: 2
"""
    )
    assert isinstance(rubric[0].check, Length)
    assert rubric[1].requirement == r"Matches /\d+ km/"
    again = Rubric.from_dict(rubric.to_dict())
    assert again == rubric


def test_plain_function_becomes_a_check():
    c = Criterion("Mentions a year", check=lambda text: any(ch.isdigit() for ch in text))
    assert c.check.type == "function"
    with pytest.raises(ValueError, match="python functions"):
        Rubric([c]).to_dict()


async def test_checks_need_no_judge():
    rubric = Rubric(
        [
            Criterion(check=Contains(text="Paris"), weight=2),
            Criterion(check=Length(max=3), weight=1),
            Criterion("Swears", check=Contains(text="damn"), weight=-1),
        ]
    )
    result = await rubric.grade("Paris, damn it all")
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET, Verdict.MET]
    assert result.score == pytest.approx(1 / 3)
    assert all(r.attempts == 0 for r in result.criteria)


async def test_mixed_rubric_only_sends_judged_criteria():
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "verdict: YES"

    rubric = Rubric(
        [Criterion("Is polite"), Criterion(check=Length(max=2)), Criterion("Answers it")]
    )
    result = await PerCriterion(FunctionJudge(fn)).grade(rubric, "Sure thing, here you go")
    assert len(seen) == 2
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET, Verdict.MET]


async def test_checks_see_the_untruncated_response():
    long = "word " * 5000
    rubric = Rubric([Criterion("Is on topic"), Criterion(check=Length(min=4000))])
    grader = PerCriterion(FunctionJudge(lambda m: "verdict: YES"), context_window=1024)
    result = await grader.grade(rubric, long)
    assert result.truncated
    assert result.criteria[1].verdict is Verdict.MET
    assert not result.criteria[1].truncated


async def test_a_crashing_check_is_an_error():
    def broken(text):
        raise KeyError("oops")

    result = await Rubric([Criterion("x", check=broken), Criterion(check=Length(max=9))]).grade(
        "fine"
    )
    assert result.criteria[0].verdict is Verdict.ERROR
    assert "KeyError" in result.criteria[0].error
    assert result.coverage == 0.5
