"""The promptfoo assertion, the pytest helpers and the Inspect scorer."""

import asyncio
import json
import math
import re

import pytest

from tessera import Criterion, FunctionJudge, Jury, PerCriterion, Rubric
from tessera.errors import JudgeError
from tessera.integrations import load_rubric, make_grader
from tessera.integrations.promptfoo import get_assert, grading_result
from tessera.testing import assert_grade, assert_grade_async

RUBRIC = """
criteria:
  - id: capital
    requirement: Names Paris as the capital
    weight: 2
  - id: population
    requirement: Makes up a population figure
    weight: -1
  - id: short
    check: {type: length, max: 12}
"""


def says(messages):
    """Yes to Paris, and yes to a made up number when the response has digits."""
    text = messages[-1]["content"]
    found = re.search(r"<((?:response|transcript)[-\w]*)>\n(.*?)\n</\1>", text, re.S)
    response = found.group(2) if found else ""
    if "population" in text:
        return "verdict: YES" if any(c.isdigit() for c in response) else "verdict: NO"
    return "verdict: YES" if "Paris" in response else "reason: it names Lyon\nverdict: NO"


@pytest.fixture
def rubric_file(tmp_path):
    path = tmp_path / "rubric.yaml"
    path.write_text(RUBRIC)
    return path


@pytest.fixture
def judge(monkeypatch):
    found = FunctionJudge(says, name="fake")
    # specs in configs and calls resolve to the fake
    monkeypatch.setattr(
        "tessera.graders.base.resolve", lambda j: found if isinstance(j, str) else j
    )
    return found


# shared pieces


def test_load_rubric_takes_every_form(rubric_file):
    loaded = load_rubric(rubric_file)
    assert load_rubric(loaded) is loaded
    assert load_rubric(str(rubric_file)).fingerprint() == loaded.fingerprint()
    assert load_rubric({"criteria": ["Is polite"]}).criteria[0].requirement == "Is polite"
    assert load_rubric(["Is polite"]).criteria[0].requirement == "Is polite"
    assert len(load_rubric("preset:summary").criteria) > 1


def test_make_grader(judge):
    assert make_grader() is None
    assert isinstance(make_grader("f:m"), PerCriterion)
    batched = make_grader("f:m", "batched", fence="nonce")
    assert type(batched).__name__ == "Batched" and batched.fence == "nonce"
    jury = make_grader(["f:a", "f:b"], concurrency=2)
    assert isinstance(jury, Jury) and len(jury.jurors) == 2
    own = PerCriterion(judge)
    assert make_grader(None, own) is own
    with pytest.raises(ValueError, match="on its own"):
        make_grader("f:m", own)
    with pytest.raises(ValueError, match="unknown grader 'fast'"):
        make_grader("f:m", "fast")
    with pytest.raises(ValueError, match="need a judge"):
        make_grader(None, "batched")


# promptfoo


def context(rubric, *, vars=None, **config):
    return {
        "prompt": "Capital of France?",
        "vars": vars if vars is not None else {"query": "Capital of France?"},
        "test": {},
        "config": {"rubric": str(rubric), **config},
    }


def valid(result, top=True):
    """What promptfoo checks a grading result for before it takes it."""
    assert isinstance(result["pass"], bool)
    assert isinstance(result["score"], float) and math.isfinite(result["score"])
    assert isinstance(result["reason"], str)
    if top:
        assert set(result) == {"pass", "score", "reason", "componentResults"}
        for part in result["componentResults"]:
            valid(part, top=False)
            assert set(part) == {"pass", "score", "reason"}
    json.dumps(result)


def test_promptfoo_passing_output(rubric_file, judge):
    result = get_assert("Paris.", context(rubric_file, judge="f:m"))
    valid(result)
    assert result["pass"] is True and result["score"] == 1.0
    assert result["reason"] == "score 1.000, at least 1"
    assert [c["pass"] for c in result["componentResults"]] == [True, True, True]
    assert [c["score"] for c in result["componentResults"]] == [1.0, 1.0, 1.0]
    assert result["componentResults"][0]["reason"] == "met    +2  Names Paris as the capital"
    assert result["componentResults"][1]["reason"].startswith("unmet  -1  Makes up a population")


def test_promptfoo_failing_output(rubric_file, judge):
    out = "Lyon, home to 90 million people."
    result = get_assert(out, context(rubric_file, judge="f:m", threshold=0.5))
    valid(result)
    assert result["pass"] is False and result["score"] == 0.0
    assert result["reason"].startswith("score 0.000, below 0.5. Names Paris as the capital (it")
    capital, population, short = result["componentResults"]
    assert (capital["pass"], capital["score"]) == (False, 0.0)
    # a penalty that was found fails, and scores 0 for the output
    assert (population["pass"], population["score"]) == (False, 0.0)
    assert population["reason"].startswith("met    -1  Makes up a population figure")
    assert (short["pass"], short["score"]) == (True, 1.0)


def test_promptfoo_threshold(rubric_file, judge):
    # 3 of 3 points, less the 1 the penalty takes
    out = "Paris, 2 million."
    assert get_assert(out, context(rubric_file, judge="f:m"))["pass"] is False
    result = get_assert(out, context(rubric_file, judge="f:m", threshold="0.6"))
    assert result["pass"] is True and result["score"] == pytest.approx(2 / 3)
    assert result["reason"].startswith("score 0.667, at least 0.6. Makes up a population figure")
    with pytest.raises(ValueError, match="between 0 and 1"):
        get_assert(out, context(rubric_file, judge="f:m", threshold=2))


def test_promptfoo_reads_the_question(rubric_file, monkeypatch):
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "verdict: YES"

    found = FunctionJudge(fn, name="fake")
    monkeypatch.setattr("tessera.graders.base.resolve", lambda j: found)
    get_assert("Paris", context(rubric_file, judge="f:m", vars={"question": "Which city?"}))
    assert all("Which city?" in s for s in seen)
    seen.clear()
    get_assert("Paris", context(rubric_file, judge="f:m", vars={}))
    assert not any("<question>" in s for s in seen)


def test_promptfoo_judge_from_the_environment(rubric_file, judge, monkeypatch):
    with pytest.raises(ValueError, match="needs a judge"):
        get_assert("Paris", context(rubric_file))
    monkeypatch.setenv("TESSERA_JUDGE", "f:m")
    assert get_assert("Paris", context(rubric_file))["pass"] is True


def test_promptfoo_jury_grader_and_fence(rubric_file, judge, monkeypatch):
    made = []
    real = make_grader

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr("tessera.integrations.promptfoo.make_grader", spy)
    config = {"judge": ["f:a", "f:b"], "fence": "nonce"}
    assert get_assert("Paris", context(rubric_file, **config))["pass"] is True
    assert isinstance(made[-1], Jury) and made[-1].fence == "nonce"
    get_assert("Paris", context(rubric_file, judge="f:m", grader="batched"))
    assert type(made[-1]).__name__ == "Batched"


def test_promptfoo_checks_need_no_judge(tmp_path):
    rubric = {"criteria": [{"check": {"type": "length", "max": 3}}]}
    result = get_assert("one two", {"config": {"rubric": rubric}, "vars": {}})
    valid(result)
    assert result["pass"] is True
    assert get_assert("a b c d", {"config": {"rubric": rubric}})["pass"] is False


def test_promptfoo_output_that_isnt_text(tmp_path):
    rubric = {"criteria": [{"check": {"type": "json"}}]}
    assert get_assert({"answer": 1}, {"config": {"rubric": rubric}})["pass"] is True


def test_promptfoo_context_as_an_object(rubric_file, judge):
    class Context:
        config = {"rubric": str(rubric_file), "judge": "f:m"}
        vars = {"query": "Capital?"}

    assert get_assert("Paris.", Context())["pass"] is True


def test_promptfoo_needs_a_rubric():
    with pytest.raises(ValueError, match="needs a rubric"):
        get_assert("x", {"config": {}})


def test_grading_result_for_criteria_that_failed_or_did_not_apply():
    def fn(messages):
        text = messages[-1]["content"]
        if "Applies" in text:
            return "verdict: N/A"
        raise JudgeError("server down")

    rubric = Rubric([Criterion("Applies", allow_na=True), "Gets graded"])
    result = rubric.grade_sync("x", judge=FunctionJudge(fn))
    out = grading_result(result)
    valid(out)
    na, failed = out["componentResults"]
    assert (na["pass"], na["score"]) == (True, 1.0)
    assert (failed["pass"], failed["score"]) == (False, 0.0)
    assert failed["reason"].startswith("error  +1  Gets graded, ")


# pytest helpers


def test_assert_grade_passes_and_returns_the_result(rubric_file, judge):
    result = assert_grade("Paris.", rubric_file, "f:m", query="Capital of France?")
    assert result.score == 1.0


def test_assert_grade_message(rubric_file, judge):
    with pytest.raises(AssertionError) as found:
        assert_grade("Lyon, 90 million.", rubric_file, "f:m", min_score=0.8)
    assert str(found.value) == (
        "tessera score 0.000, below the 0.8 asked for\n"
        "  unmet  +2  Names Paris as the capital\n"
        "                it names Lyon\n"
        "  met    -1  Makes up a population figure"
    )


def test_assert_grade_message_with_errors_and_coverage(judge):
    def fn(messages):
        if "Second" in messages[-1]["content"]:
            raise JudgeError("server down")
        return "reason: nothing like it\nverdict: NO"

    rubric = Rubric(["First thing", "Second thing"])
    with pytest.raises(AssertionError) as found:
        assert_grade("x", rubric, FunctionJudge(fn))
    lines = str(found.value).splitlines()
    assert lines[0] == "tessera score 0.000, coverage 50%, below the 1 asked for"
    assert lines[1:4] == [
        "  unmet  +1  First thing",
        "                nothing like it",
        "  error  +1  Second thing",
    ]
    assert "server down" in lines[4]


def test_assert_grade_on_error_fail(judge):
    def fn(messages):
        if "Second" in messages[-1]["content"]:
            raise JudgeError("server down")
        return "verdict: YES"

    rubric = Rubric(["First thing", "Second thing"])
    # the failed criterion is left out by default, and counts against with on_error
    assert assert_grade("x", rubric, FunctionJudge(fn)).score == 1.0
    with pytest.raises(AssertionError, match="score 0.500"):
        assert_grade("x", rubric, FunctionJudge(fn), on_error="fail")


def test_assert_grade_checks_only_and_bad_arguments():
    rubric = {"criteria": [{"check": {"type": "length", "max": 3}}]}
    assert assert_grade("one two", rubric).score == 1.0
    with pytest.raises(AssertionError, match=r"(?s)score 0\.000.*unmet  \+1  At most 3 words"):
        assert_grade("one two three four", rubric)
    with pytest.raises(ValueError, match="needs a judge"):
        assert_grade("x", ["Is polite"])
    with pytest.raises(ValueError, match="min_score"):
        assert_grade("x", rubric, min_score=1.5)


def test_assert_grade_with_a_grader(rubric_file, judge):
    grader = PerCriterion(judge)
    assert assert_grade("Paris.", rubric_file, grader=grader).score == 1.0
    assert assert_grade("Paris.", rubric_file, "f:m", grader="batched").score == 1.0


async def test_assert_grade_async(rubric_file, judge):
    assert (await assert_grade_async("Paris.", rubric_file, "f:m")).score == 1.0
    with pytest.raises(AssertionError, match="below the 1 asked for"):
        await assert_grade_async("Lyon.", rubric_file, "f:m")


async def test_assert_grade_works_inside_a_running_loop(rubric_file, judge):
    # the sync helper grades on a thread of its own here
    assert assert_grade("Paris.", rubric_file, "f:m").score == 1.0


def test_assert_grade_grades_agent_runs(judge):
    from tessera.agents import from_chat

    run = from_chat(
        [{"role": "user", "content": "Capital?"}, {"role": "assistant", "content": "Paris"}]
    )
    assert assert_grade(run, ["Names Paris as the capital"], "f:m").score == 1.0


def test_no_pytest_plugin_is_registered():
    from importlib.metadata import entry_points

    assert not [e for e in entry_points(group="pytest11") if e.value.startswith("tessera")]


# Inspect


def test_rubric_scorer_says_what_is_missing(monkeypatch, rubric_file):
    import builtins

    from tessera.integrations import inspect as adapter

    real = builtins.__import__

    def no_inspect(name, *args, **kwargs):
        if name.startswith("inspect_ai"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    adapter._factory.cache_clear()
    monkeypatch.setattr(builtins, "__import__", no_inspect)
    with pytest.raises(ImportError, match="pip install inspect-ai"):
        adapter.rubric_scorer(rubric_file, "f:m")
    adapter._factory.cache_clear()


class State:
    def __init__(self, completion, question):
        from inspect_ai.model import ModelOutput

        self.output = ModelOutput.from_content("mockllm/model", completion)
        self.input_text = question


def test_rubric_scorer(rubric_file, judge):
    pytest.importorskip("inspect_ai")
    from inspect_ai.scorer import Score, Scorer, Target

    from tessera.integrations.inspect import rubric_scorer

    scorer = rubric_scorer(rubric_file, "f:m")
    assert isinstance(scorer, Scorer)
    good = asyncio.run(scorer(State("Paris.", "Capital of France?"), Target("")))
    assert isinstance(good, Score)
    assert good.value == 1.0
    assert good.answer == "Paris."
    assert good.metadata == {"capital": "met", "population": "unmet", "short": "met"}
    assert good.explanation.splitlines()[0] == "score 1.000"
    bad = asyncio.run(scorer(State("Lyon, 9 million.", "Capital?"), Target("")))
    assert bad.value == 0.0
    assert "it names Lyon" in bad.explanation


def test_rubric_scorer_threshold_and_metrics(rubric_file, judge):
    pytest.importorskip("inspect_ai")
    from inspect_ai._util.registry import registry_info, registry_unqualified_name
    from inspect_ai.scorer import CORRECT, INCORRECT, Target

    from tessera.integrations.inspect import rubric_scorer

    scorer = rubric_scorer(rubric_file, "f:m", threshold=0.5)
    # met capital and a made up figure, 2 - 1 of 3, and the length check counts words
    found = asyncio.run(scorer(State("Paris, 2 million.", "Capital?"), Target("")))
    assert found.value == CORRECT
    assert found.explanation.splitlines()[0] == "score 0.667, at least 0.5"
    missed = asyncio.run(scorer(State("Lyon.", "Capital?"), Target("")))
    assert missed.value == INCORRECT
    assert missed.explanation.splitlines()[0] == "score 0.333, below 0.5"
    info = registry_info(scorer)
    assert (info.type, registry_unqualified_name(scorer)) == ("scorer", "rubric_scorer")
    metrics = info.metadata["metrics"]
    assert [registry_unqualified_name(m) for m in metrics] == ["mean", "stderr"]
    with pytest.raises(ValueError, match="between 0 and 1"):
        rubric_scorer(rubric_file, "f:m", threshold=3)


def test_rubric_scorer_runs_an_eval(rubric_file, judge, tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ModelOutput, get_model
    from inspect_ai.solver import generate

    from tessera.integrations.inspect import rubric_scorer

    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content("mockllm/model", "Paris."),
            ModelOutput.from_content("mockllm/model", "Lyon."),
        ],
    )
    task = Task(
        dataset=[Sample(input="Capital of France?"), Sample(input="Capital of France, again?")],
        solver=generate(),
        scorer=rubric_scorer(rubric_file, "f:m"),
    )
    (log,) = eval(task, model=model, log_dir=str(tmp_path), display="none")
    assert log.status == "success"
    metrics = log.results.scores[0].metrics
    # Paris scores 1 and Lyon 1 of 3, only the length check met
    assert metrics["mean"].value == pytest.approx(2 / 3)
    assert metrics["stderr"].value == pytest.approx(1 / 3)
    sampled = [s.scores["rubric_scorer"] for s in log.samples]
    assert [s.value for s in sampled] == pytest.approx([1.0, 1 / 3])
    assert sampled[1].metadata == {"capital": "unmet", "population": "unmet", "short": "met"}


# a list of judges


def polite_unread(messages):
    """Yes to every criterion but politeness, where the reply never says a verdict, even
    when asked again."""
    asked = " ".join(m["content"] for m in messages)
    return "no idea" if "polite" in asked else "verdict: YES"


TWO = {"criteria": [{"requirement": "Names Paris"}, {"requirement": "Is polite"}]}


def two_jurors():
    return [FunctionJudge(polite_unread, name="a"), FunctionJudge(polite_unread, name="b")]


def test_a_jury_takes_on_error_and_concurrency():
    jury = make_grader(two_jurors(), on_error="fail", concurrency=2)
    assert isinstance(jury, Jury)
    assert (jury.on_error, jury.concurrency) == ("fail", 2)
    assert all((j.on_error, j.concurrency) == ("fail", 2) for j in jury.jurors)
    # left out, the jury keeps its own defaults
    plain = make_grader(two_jurors(), temperature=0.5)
    assert (plain.on_error, plain.concurrency) == ("exclude", 4)
    assert all(j.temperature == 0.5 for j in plain.jurors)


def test_assert_grade_jury_on_error_fail():
    # a criterion every juror failed on is left out by default, and counts against with on_error
    assert assert_grade("Paris", TWO, two_jurors()).score == 1.0
    with pytest.raises(AssertionError, match="score 0.500"):
        assert_grade("Paris", TWO, two_jurors(), on_error="fail")


async def test_assert_grade_async_jury_on_error_fail():
    assert (await assert_grade_async("Paris", TWO, two_jurors())).score == 1.0
    with pytest.raises(AssertionError, match="score 0.500"):
        await assert_grade_async("Paris", TWO, two_jurors(), on_error="fail")


def test_rubric_scorer_jury_on_error_fail():
    pytest.importorskip("inspect_ai")
    from inspect_ai.scorer import CORRECT, INCORRECT, Target

    from tessera.integrations.inspect import rubric_scorer

    state = State("Paris", "Capital of France?")
    loose = asyncio.run(rubric_scorer(TWO, two_jurors(), threshold=1.0)(state, Target("")))
    assert loose.value == CORRECT
    assert loose.metadata == {"names-paris": "met", "is-polite": "error"}
    scorer = rubric_scorer(TWO, two_jurors(), threshold=1.0, on_error="fail")
    strict = asyncio.run(scorer(state, Target("")))
    assert strict.value == INCORRECT
    assert strict.explanation.splitlines()[0] == "score 0.500, below 1"
