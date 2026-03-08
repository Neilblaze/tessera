import pytest

from tessera import Batched, Criterion, FunctionJudge, Rubric
from tessera.tokens import Budget, estimate_messages, estimate_tokens


def test_estimates_scale_with_script():
    assert estimate_tokens("") == 0
    english = estimate_tokens("The quick brown fox jumps over the lazy dog. " * 20)
    assert 200 < english < 300
    # one CJK character is roughly one token
    assert estimate_tokens("你好世界" * 50) >= 200


def test_messages_add_overhead():
    msgs = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}]
    assert estimate_messages(msgs) > estimate_tokens("a") + estimate_tokens("b")


def test_budget():
    budget = Budget(4096, reserve_output=256, margin=0.1)
    assert budget.prompt_tokens == int(4096 * 0.9) - 256
    assert budget.fits(100)
    assert not budget.fits(4000)
    with pytest.raises(ValueError):
        Budget(0)


def test_batched_packs_by_tokens():
    rubric = Rubric([Criterion(f"criterion number {i} " + "detail " * 40) for i in range(6)])
    grader = Batched(FunctionJudge(lambda m: ""), max_criteria=6, context_window=1024)
    chunks = grader.pack(list(rubric), "short answer")
    assert len(chunks) > 1
    assert sum(len(c) for c in chunks) == 6


def test_batched_respects_max_criteria():
    rubric = Rubric([f"c{i}" for i in range(7)])
    grader = Batched(FunctionJudge(lambda m: ""), max_criteria=3, context_window=32768)
    assert [len(c) for c in grader.pack(list(rubric), "x")] == [3, 3, 1]


def test_truncate_middle_keeps_both_ends():
    from tessera.tokens import truncate_middle

    text = "START " + "filler words go here " * 400 + " END"
    out, cut = truncate_middle(text, 200)
    assert cut
    assert out.startswith("START")
    assert out.endswith("END")
    assert "tokens cut" in out
    assert estimate_tokens(out) <= 200


def test_truncate_middle_leaves_short_text_alone():
    from tessera.tokens import truncate_middle

    assert truncate_middle("short", 100) == ("short", False)


async def test_grader_truncates_long_responses():
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "verdict: YES"

    from tessera import PerCriterion

    grader = PerCriterion(FunctionJudge(fn), context_window=1024)
    result = await grader.grade(Rubric(["Mentions the end"]), "word " * 5000 + "THE END")
    assert result.truncated
    assert result.criteria[0].truncated
    assert "THE END" in seen[0]
    assert estimate_tokens(seen[0]) < 1024


async def test_fit_error_raises():
    from tessera import PerCriterion
    from tessera.errors import ContextOverflowError

    grader = PerCriterion(FunctionJudge(lambda m: "verdict: YES"), context_window=1024, fit="error")
    with pytest.raises(ContextOverflowError):
        await grader.grade(Rubric(["x"]), "word " * 5000)
