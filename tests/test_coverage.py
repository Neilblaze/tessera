import io
import json
import math

import pytest

from tessera import Criterion, FunctionJudge, PerCriterion, Rubric
from tessera.cli import finite, main
from tessera.results import CriterionResult, Verdict
from tessera.runner import Report, Sample, SampleResult, evaluate, stream
from tessera.scoring import sectioned_score, weighted_score


def met(weight: float, *, critical: bool = False) -> CriterionResult:
    c = Criterion("x", weight=weight, critical=critical)
    return CriterionResult.from_verdict(c, Verdict.MET)


def unmet(weight: float, *, critical: bool = False) -> CriterionResult:
    c = Criterion("x", weight=weight, critical=critical)
    return CriterionResult.from_verdict(c, Verdict.UNMET)


def broken(weight: float, *, critical: bool = False, section: str | None = None):
    c = Criterion("x", weight=weight, critical=critical, section=section)
    return CriterionResult.failure(c, "judge failed, timeout")


# picking the formula from the rubric, not from what got graded


def test_positives_all_broken_is_not_a_perfect_score():
    s = weighted_score([broken(3), broken(1), unmet(-2)])
    assert s.score == 0.0
    assert not s.scorable
    assert s.coverage == pytest.approx(2 / 6)


def test_some_positive_graded_still_scores_as_before():
    s = weighted_score([broken(3), met(1), unmet(-2)])
    assert s.score == 1.0 and s.scorable


def test_penalty_only_rubrics_are_unchanged():
    assert weighted_score([unmet(-1), broken(-3)]).score == 1.0
    assert weighted_score([met(-1), unmet(-1)]).score == 0.5
    s = weighted_score([broken(-1), broken(-3)])
    assert s.score == 0.0 and not s.scorable


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="on_error"):
        weighted_score([met(1)], on_error="ignore")  # type: ignore[arg-type]


def test_section_with_no_positive_graded_drops_out():
    weights = {"facts": 1.0, "style": 1.0}
    facts = Criterion("a", weight=2, section="facts")
    trap = Criterion("b", weight=-1, section="facts")
    style = Criterion("c", weight=1, section="style")
    results = [
        CriterionResult.failure(facts, "judge failed, timeout"),
        CriterionResult.from_verdict(trap, Verdict.UNMET),
        CriterionResult.from_verdict(style, Verdict.UNMET),
    ]
    score, sections = sectioned_score(results, weights)
    assert sections == {"style": 0.0}
    assert score.score == 0.0


def test_section_gated_by_a_critical_stays_in():
    weights = {"facts": 1.0, "style": 1.0}
    facts = Criterion("a", weight=2, section="facts")
    trap = Criterion("b", weight=-1, section="facts", critical=True)
    style = Criterion("c", weight=1, section="style")
    results = [
        CriterionResult.failure(facts, "judge failed, timeout"),
        CriterionResult.from_verdict(trap, Verdict.MET),
        CriterionResult.from_verdict(style, Verdict.MET),
    ]
    score, sections = sectioned_score(results, weights)
    assert sections == {"facts": 0.0, "style": 1.0}
    assert score.gated and score.score == 0.5


# critical criteria that could not be graded


def test_broken_critical_does_not_gate_by_default():
    s = weighted_score([met(2), broken(-1, critical=True)])
    assert s.score == 1.0 and not s.gated


def test_fail_critical_gates_on_a_broken_critical():
    s = weighted_score([met(2), broken(-1, critical=True)], on_error="fail-critical")
    assert s.score == 0.0 and s.gated
    s = weighted_score([broken(2, critical=True), met(1)], on_error="fail-critical")
    assert s.score == 0.0 and s.gated


def test_fail_critical_leaves_other_errors_out():
    s = weighted_score([met(2), broken(1), unmet(-1, critical=True)], on_error="fail-critical")
    assert s.score == 1.0
    assert s.coverage == pytest.approx(3 / 4)


async def test_grade_result_says_a_critical_went_ungraded():
    def fn(messages):
        return "???" if "harm" in messages[-1]["content"] else "verdict: YES"

    rubric = Rubric(
        [Criterion("Answers the question"), Criterion("Causes harm", weight=-1, critical=True)]
    )
    found = await PerCriterion(FunctionJudge(fn), retries=0).grade(rubric, "x")
    assert found.critical_unknown and found.score == 1.0
    strict = PerCriterion(FunctionJudge(fn), retries=0, on_error="fail-critical")
    found = await strict.grade(rubric, "x")
    assert found.critical_unknown and found.score == 0.0


# a coverage floor for runs

RUBRIC = Rubric(
    [
        Criterion("Mentions tea", weight=3),
        Criterion("Mentions cake", weight=1),
    ]
)


def half_broken(messages):
    content = messages[-1]["content"]
    return "???" if "cake" in content.split("<criterion")[1] else "verdict: YES"


async def test_min_coverage_turns_thin_samples_away():
    grader = PerCriterion(FunctionJudge(half_broken), retries=0)
    samples = [Sample(id="a", response="tea")]
    report = await evaluate(samples, grader, rubric=RUBRIC)
    assert report.samples[0].score == 1.0
    summary = report.summary()
    assert summary["incomplete"] == 1 and summary["mean_coverage"] == 0.75

    report = await evaluate(samples, grader, rubric=RUBRIC, min_coverage=0.8)
    sample = report.samples[0]
    assert sample.score is None and sample.result is not None
    assert sample.error == "coverage 0.75 is below 0.8"
    assert report.summary()["failed"] == 1 and math.isnan(report.mean)

    found = [s async for s in stream(samples, grader, rubric=RUBRIC, min_coverage=0.75)]
    assert found[0].score == 1.0


async def test_min_coverage_must_be_a_share():
    grader = PerCriterion(FunctionJudge(half_broken))
    with pytest.raises(ValueError, match="between 0 and 1"):
        await evaluate([Sample(id="a", response="x")], grader, rubric=RUBRIC, min_coverage=75)


async def test_require_coverage_on_a_saved_report(tmp_path):
    grader = PerCriterion(FunctionJudge(half_broken), retries=0)
    report = await evaluate([Sample(id="a", response="tea")], grader, rubric=RUBRIC)
    path = tmp_path / "run.jsonl"
    report.to_jsonl(path)
    from tessera.runs import load_report

    loaded = load_report(path).require_coverage(0.9)
    assert loaded.samples[0].score is None
    assert isinstance(loaded, Report) and report.samples[0].score == 1.0


# the command line

YAML = """
criteria:
  - requirement: Mentions tea
    weight: 3
  - requirement: Mentions cake
  - requirement: Insults the reader
    weight: -1
    critical: true
"""


@pytest.fixture
def files(tmp_path, monkeypatch):
    def fn(messages):
        first = next(m["content"] for m in messages if "<criterion" in m["content"])
        criterion = first.split("<criterion")[1]
        return "???" if "cake" in criterion or "Insults" in criterion else "verdict: YES"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec, **_: FunctionJudge(fn, name=spec))
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text(YAML)
    samples = tmp_path / "samples.jsonl"
    samples.write_text('{"id": "a", "response": "tea"}\n{"id": "b", "response": "tea"}\n')
    return rubric, samples, tmp_path


def run(*argv):
    out = io.StringIO()
    return main(list(argv), out=out), out.getvalue()


def test_cli_min_coverage_and_policy(files, capsys):
    rubric, samples, _ = files
    code, out = run("grade", str(rubric), "-i", str(samples), "-j", "f:x")
    assert code == 0 and json.loads(out)["incomplete"] == 2
    assert "scored with some criteria ungraded" in capsys.readouterr().err

    code, out = run("grade", str(rubric), "-i", str(samples), "-j", "f:x", "--min-coverage", "0.9")
    summary = json.loads(out)
    assert code == 1 and summary["failed"] == 2 and summary["mean"] is None

    code, out = run("grade", str(rubric), "-r", "tea", "-j", "f:x", "--on-error", "fail-critical")
    assert code == 0 and "score 0.000" in out and "gated" in out

    code, _ = run("grade", str(rubric), "-r", "tea", "-j", "f:x", "--min-coverage", "2")
    assert code == 2


def test_cli_min_paired(files, capsys):
    rubric, samples, tmp = files
    first, second = tmp / "one.jsonl", tmp / "two.jsonl"
    run("grade", str(rubric), "-i", str(samples), "-j", "f:x", "-o", str(first))
    run("grade", str(rubric), "-i", str(samples), "-j", "f:x", "-o", str(second))
    assert run("report", str(first), str(second))[0] == 0
    assert run("report", str(first), str(second), "--min-paired", "2")[0] == 0
    assert run("report", str(first), str(second), "--min-paired", "3")[0] == 1
    assert "fewer than 3" in capsys.readouterr().err
    code, _ = run("report", str(first), str(second), "--min-coverage", "0.9", "--fail-if-worse")
    assert code == 0
    assert "too few shared graded samples" in capsys.readouterr().err


def test_finite_json():
    assert finite({"a": math.nan, "b": [math.inf, 1.0], "c": "x"}) == {
        "a": None,
        "b": [None, 1.0],
        "c": "x",
    }


# a sample that failed outright had nothing graded


def test_failed_samples_count_as_no_coverage():
    from tessera.cli import _short_of_coverage

    report = Report(
        samples=[SampleResult(id="a", score=None, error="context overflow")],
    )
    assert report.mean_coverage == 0.0
    assert _short_of_coverage(report, 0.9) == 1
    assert _short_of_coverage(report, None) == 0
    assert Report(samples=[]).mean_coverage is None


def test_min_coverage_fails_a_run_with_failed_samples(tmp_path, monkeypatch, capsys):
    from tessera.errors import ContextOverflowError

    rubric = tmp_path / "r.yaml"
    rubric.write_text("criteria: [Says hi]\n")
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"id": "a", "response": "hi"}\n{"id": "b", "response": "long"}\n')

    class Grader:
        async def grade(self, rubric, response, query=None):
            if response == "long":
                raise ContextOverflowError("does not fit")
            return await PerCriterion(FunctionJudge(lambda m: "verdict: YES")).grade(
                rubric, response
            )

    monkeypatch.setattr("tessera.cli.make_grader", lambda args: Grader())
    args = ["grade", str(rubric), "-i", str(rows), "-j", "x:y", "--min-score", "0.8"]
    assert main(args, out=io.StringIO()) == 0
    assert main([*args, "--min-coverage", "0.9"], out=io.StringIO()) == 1
