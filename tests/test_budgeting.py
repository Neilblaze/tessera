import json

import pytest

from tessera import (
    Criterion,
    Debate,
    FunctionJudge,
    Jury,
    PerCriterion,
    Rubric,
    manifest,
    prompts,
    tokens,
)
from tessera.cli import main
from tessera.errors import ContextLengthError, JudgeError
from tessera.judges import Completion
from tessera.results import Verdict
from tessera.tokens import (
    Budget,
    estimate_messages,
    estimate_tokens,
    estimate_v1,
    estimate_v2,
    estimator_name,
    truncate_middle,
    use_estimator,
)


@pytest.fixture(autouse=True)
def default_estimator(monkeypatch):
    monkeypatch.delenv("TESSERA_TOKENS", raising=False)
    use_estimator(None)
    yield
    use_estimator(None)


def size(messages):
    return sum(len(m["content"]) for m in messages)


def test_v1_stays_the_default():
    text = "The quick brown fox, 12345, {'a': [1, 2]}"
    assert estimator_name() == "v1"
    assert estimate_tokens(text) == estimate_v1(text)


def test_env_picks_v2(monkeypatch):
    monkeypatch.setenv("TESSERA_TOKENS", "v2")
    assert estimator_name() == "v2"
    assert estimate_tokens("1234567890") == estimate_v2("1234567890")
    monkeypatch.setenv("TESSERA_TOKENS", "v3")
    with pytest.raises(ValueError, match="TESSERA_TOKENS"):
        estimate_tokens("x")


def test_use_estimator_hands_back_the_one_before():
    assert use_estimator("v2") is None
    assert estimator_name() == "v2"
    before = use_estimator(lambda text: len(text.split()))
    assert before is estimate_v2
    assert estimator_name() == "custom"
    assert estimate_tokens("three little words") == 3
    use_estimator(before)
    assert estimator_name() == "v2"
    with pytest.raises(ValueError):
        use_estimator("v3")
    with pytest.raises(TypeError):
        use_estimator(5)  # type: ignore[arg-type]


def test_v2_counts_what_v1_misses():
    digits = "3141592653" * 20
    rows = [{"id": i, "score": i / 7, "ok": True} for i in range(30)]
    data = json.dumps(rows, separators=(",", ":"))
    code = "def f(x):\n    return {k: v for k, v in x.items() if v}\n" * 10
    for text in (digits, data, code):
        assert estimate_v2(text) > estimate_v1(text)
    # most small model tokenizers give each digit its own token
    assert estimate_v2(digits) >= 200
    assert estimate_v2("") == 0


def test_v2_prose_is_close_to_v1():
    prose = "The quick brown fox jumps over the lazy dog. " * 20
    assert 0.8 < estimate_v2(prose) / estimate_v1(prose) < 1.6


@pytest.mark.parametrize("name", ["v2", "words"])
def test_truncate_middle_fits_any_estimator(name):
    use_estimator("v2" if name == "v2" else (lambda text: len(text.split()) * 2))
    text = "START " + "x = [1, 2, 3]; y = {'k': 42}\n" * 400 + " END"
    out, cut = truncate_middle(text, 300)
    assert cut
    assert out.startswith("START")
    assert out.endswith("END")
    assert estimate_tokens(out) <= 300


def server(limit, *, count=estimate_v2, says=("limit", "prompt"), calls=None, name="judge"):
    """A judge whose server counts tokens with ``count`` and refuses past ``limit``."""

    def fn(messages, **options):
        real = sum(count(m["content"]) + 6 for m in messages) + 3
        if calls is not None:
            calls.append(real)
        if real + options.get("max_tokens", 0) > limit:
            raise ContextLengthError(
                "prompt too long for the judge",
                status=400,
                limit=limit if "limit" in says else None,
                prompt_tokens=real if "prompt" in says else None,
            )
        return "verdict: YES"

    return FunctionJudge(fn, name)


DIGITS = "1 2 3 " * 1500 + "THE END"


async def test_refit_asks_again_with_less():
    calls = []
    grader = PerCriterion(server(4096, calls=calls), context_window=4096, refit=True)
    result = await grader.grade(Rubric(["Mentions the end"]), DIGITS)
    found = result.criteria[0]
    assert found.verdict is Verdict.MET
    assert found.truncated and result.truncated
    assert found.attempts == 2
    assert len(calls) == 2
    assert calls[0] > 4096 > calls[1]


async def test_without_refit_an_overflow_is_a_failure():
    calls = []
    grader = PerCriterion(server(4096, calls=calls), context_window=4096)
    result = await grader.grade(Rubric(["Mentions the end"]), DIGITS)
    assert result.criteria[0].verdict is Verdict.ERROR
    assert "too long" in (result.criteria[0].error or "")
    assert not result.truncated
    assert len(calls) == 1


async def test_refit_halves_when_the_server_gives_no_count():
    def heavy(text):
        return int(estimate_v1(text) * 1.6)

    calls = []
    judge = server(4096, count=heavy, says=(), calls=calls)
    grader = PerCriterion(judge, context_window=4096, refit=True)
    result = await grader.grade(Rubric(["Mentions the end"]), "word " * 2500 + "THE END")
    assert result.criteria[0].verdict is Verdict.MET
    assert len(calls) == 2


async def test_refit_uses_the_limit_the_server_gave():
    calls = []
    judge = server(2048, count=estimate_v1, says=("limit",), calls=calls)
    grader = PerCriterion(judge, context_window=8192, refit=True)
    result = await grader.grade(Rubric(["Mentions the end"]), "word " * 4000 + "THE END")
    assert result.criteria[0].verdict is Verdict.MET
    assert calls[1] < 2048


async def test_refit_only_asks_about_the_criteria_that_overflowed():
    asked = []
    big = server(4096)

    async def fn(messages, **options):
        text = messages[-1]["content"]
        asked.append("alpha" if "alpha" in text else "beta")
        if "beta" in text:
            raise JudgeError("server down")
        return await big.complete(messages, **options)

    grader = PerCriterion(FunctionJudge(fn), context_window=4096, refit=True)
    rubric = Rubric([Criterion("alpha holds", id="a"), Criterion("beta holds", id="b")])
    result = await grader.grade(rubric, DIGITS)
    assert asked.count("alpha") == 2
    assert asked.count("beta") == 1
    assert result.criteria[0].verdict is Verdict.MET
    assert result.criteria[1].verdict is Verdict.ERROR
    assert not result.criteria[1].truncated


async def test_refit_stays_out_of_fit_error():
    calls = []
    grader = PerCriterion(server(4096, calls=calls), context_window=4096, refit=True, fit="error")
    result = await grader.grade(Rubric(["x"]), DIGITS)
    assert result.criteria[0].verdict is Verdict.ERROR
    assert len(calls) == 1


async def test_refit_needs_an_overflow():
    def fn(messages):
        raise JudgeError("server down")

    grader = PerCriterion(FunctionJudge(fn), context_window=4096, refit=True)
    result = await grader.grade(Rubric(["x"]), DIGITS)
    assert result.criteria[0].verdict is Verdict.ERROR
    assert result.criteria[0].attempts == 1


async def test_jurors_refit():
    jurors = [PerCriterion(server(4096, name=n), refit=True) for n in "ab"]
    result = await Jury(jurors).grade(Rubric(["Mentions the end"]), DIGITS)
    assert result.criteria[0].verdict is Verdict.MET
    assert result.truncated


async def test_debate_refits():
    calls = []
    debate = Debate([server(4096, calls=calls), server(4096)], rounds=1, refit=True)
    result = await debate.grade(Rubric(["Mentions the end"]), DIGITS)
    assert result.criteria[0].verdict is Verdict.MET
    assert result.truncated
    assert calls[-1] < 4096


def thinker(seen):
    def fn(messages, **options):
        seen.append(options["max_tokens"])
        return Completion(text="", finish_reason="length")

    return FunctionJudge(fn)


async def test_retries_grow_the_reply_budget_as_before():
    seen = []
    grader = PerCriterion(thinker(seen), max_tokens=200, context_window=4096)
    await grader.grade(Rubric(["x"]), "short")
    assert seen == [200, 400, 800]


async def test_refit_keeps_retries_inside_the_window():
    seen = []
    criterion = Criterion("x")
    grader = PerCriterion(thinker(seen), max_tokens=200, context_window=600, refit=True)
    result = await grader.grade(Rubric([criterion]), "short answer")
    room = Budget(600, reserve_output=0).prompt_tokens - estimate_messages(
        prompts.binary(criterion, "short answer")
    )
    assert 200 < room < 400
    # one retry with what room there is, then no point asking again
    assert seen == [200, room]
    assert "no room" in (result.criteria[0].error or "")


def rambler(seen):
    def fn(messages):
        seen.append(messages)
        return "<think>" + "let me consider this at length. " * 200 + "</think>maybe"

    return FunctionJudge(fn)


async def test_refit_leaves_long_reasoning_out_of_a_repair_turn():
    seen = []
    grader = PerCriterion(rambler(seen), context_window=2048, retries=1, refit=True)
    await grader.grade(Rubric(["x"]), "short answer")
    repair = seen[1]
    assert repair[-2] == {"role": "assistant", "content": "maybe"}


async def test_repair_turn_keeps_the_reply_without_refit():
    seen = []
    grader = PerCriterion(rambler(seen), context_window=2048, retries=1)
    await grader.grade(Rubric(["x"]), "short answer")
    assert seen[1][-2]["content"].startswith("<think>")


async def test_repair_turn_keeps_reasoning_that_fits():
    seen = []

    def fn(messages):
        seen.append(messages)
        return "<think>short</think>maybe"

    grader = PerCriterion(FunctionJudge(fn), context_window=4096, retries=1, refit=True)
    await grader.grade(Rubric(["x"]), "short answer")
    assert seen[1][-2]["content"] == "<think>short</think>maybe"


def test_cli_tokens_and_refit(tmp_path, monkeypatch):
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text("criteria:\n  - check: {type: contains, text: hello}\n")
    data = tmp_path / "in.jsonl"
    data.write_text(json.dumps({"id": "a", "response": "hello"}) + "\n")
    out = tmp_path / "out.jsonl"
    picked = []
    real = manifest.build

    def spy(**kwargs):
        picked.append(tokens.estimator_name())
        return real(**kwargs)

    monkeypatch.setattr(manifest, "build", spy)
    code = main(
        [
            "grade",
            str(rubric),
            "-i",
            str(data),
            "-o",
            str(out),
            "--tokens",
            "v2",
            "--refit",
            "--manifest",
        ]
    )
    assert code == 0
    assert picked == ["v2"]
    # the run hands the estimator back when it's done
    assert estimator_name() == "v1"
    found = manifest.read(manifest.sidecar(out))
    assert found["tokens"] == "v2"
    assert found["options"]["tokens"] == "v2"
    assert found["options"]["refit"] is True
    assert found["grader"]["refit"] is True
