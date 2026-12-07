import pytest

from tessera import FunctionJudge, Ollama, PerCriterion
from tessera.grounding import GroundingChecker, chunks, sentences
from tessera.profiles import find

DOC = """Returns are accepted within 30 days of delivery.

Items must be unused and in the original packaging. Refunds go back to the original
payment method within 5 to 10 business days.

Opened software can't be returned."""


def checker_from(fact_check, **kwargs):
    """A judge that says yes when every word of the claim appears in the chunk."""
    seen = []

    def fn(messages):
        content = messages[-1]["content"]
        seen.append(content)
        if content.startswith("Document: "):
            document, claim = content[len("Document: ") :].split("\nClaim: ")
        else:
            document = content.split("<document>\n")[1].split("\n</document>")[0]
            claim = content.split("<claim>\n")[1].split("\n</claim>")[0]
        return "Yes" if fact_check(document, claim) else "No"

    return FunctionJudge(fn), seen


def words_in(document, claim):
    text = document.lower()
    return all(w.strip(".,").lower() in text for w in claim.split() if len(w) > 3)


def test_sentences():
    text = """# Refunds
- You can return items within 30 days, e.g. shoes or bags.
- Refunds take 5 to 10 days. Opened software can't be returned!
Short one.
退货期限为三十天。退款需要五到十个工作日。"""
    found = sentences(text)
    assert found[0] == "You can return items within 30 days, e.g. shoes or bags."
    assert found[1:3] == ["Refunds take 5 to 10 days.", "Opened software can't be returned!"]
    assert "Short one." not in found
    assert found[-2:] == ["退货期限为三十天。", "退款需要五到十个工作日。"]


def test_chunks_keep_sentences_whole():
    long = "\n\n".join(f"Paragraph {i} says something about item {i}. " * 10 for i in range(20))
    parts = chunks(long, 200)
    assert len(parts) > 3
    assert all(p.count("Paragraph") % 10 == 0 for p in parts)
    assert chunks("short", 200) == ["short"]


async def test_supported_and_not():
    judge, _ = checker_from(words_in)
    response = "Returns are accepted within 30 days of delivery. Refunds arrive within 24 hours."
    result = await GroundingChecker(judge).check(response, DOC)
    assert [c.supported for c in result.claims] == [True, False]
    assert result.unsupported == ["Refunds arrive within 24 hours."]
    assert result.score == 0.5


async def test_minicheck_prompt_is_bare():
    judge, seen = checker_from(words_in)
    judge = FunctionJudge(judge.fn, "ollama:bespoke-minicheck")
    checker = GroundingChecker(judge)
    assert checker.style == "minicheck"
    await checker.check("Opened software can't be returned at all.", DOC)
    assert seen[0].startswith("Document: Returns are accepted")
    assert "\nClaim: Opened software" in seen[0]


async def test_long_documents_are_chunked_and_any_chunk_counts():
    filler = "\n\n".join(f"Section {i} is about shipping zone {i}." * 8 for i in range(40))
    judge, seen = checker_from(words_in)
    checker = GroundingChecker(PerCriterion(judge, context_window=1024))
    result = await checker.check("Opened software can't be returned.", filler + "\n\n" + DOC)
    assert result.claims[0].supported
    assert result.claims[0].chunk > 0
    assert max(len(s) for s in seen) < 4000


async def test_unreadable_and_empty():
    judge = PerCriterion(FunctionJudge(lambda m: "hmm"), retries=0)
    result = await GroundingChecker(judge).check("Returns are accepted within 30 days.", DOC)
    assert result.claims[0].supported is None
    # nothing was checked, so nothing vouches for the text
    assert result.score == 0.0
    assert result.coverage == 0.0
    assert result.unchecked == ["Returns are accepted within 30 days."]
    empty = await GroundingChecker(judge).check("ok", DOC)
    assert empty.claims == []
    assert (empty.score, empty.coverage, empty.unchecked) == (1.0, 1.0, [])
    nothing = await GroundingChecker(judge).check("Returns are accepted within 30 days.", "  ")
    assert nothing.claims[0].supported is False


def test_profile():
    assert find("bespoke-minicheck").key == "bespoke-minicheck-7b"
    assert GroundingChecker(Ollama("bespoke-minicheck")).style == "minicheck"


@pytest.mark.parametrize("style", ["generic", "minicheck"])
def test_forced_style(style):
    assert GroundingChecker(FunctionJudge(str), style=style).style == style
