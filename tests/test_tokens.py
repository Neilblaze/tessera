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
