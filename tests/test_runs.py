import json
import re

import pytest

from tessera import FunctionJudge, PerCriterion, Rubric
from tessera.cli import main, run_names
from tessera.runner import Report, SampleResult, evaluate
from tessera.runs import compare_runs, delta, load_report

RUBRIC = Rubric(["Is polite", "Cites a source"])


def run_of(scores):
    return Report(samples=[SampleResult(id=f"s{i}", score=s) for i, s in enumerate(scores)])


async def graded(answers):
    # the judge says yes to politeness when the response has please, to sources when it has http
    def fn(messages):
        content = messages[-1]["content"]
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        response = re.search(r"<response>\n(.*?)\n</response>", content, re.S).group(1)
        hit = "please" in response if criterion == "Is polite" else "http" in response
        return "verdict: YES" if hit else "verdict: NO"

    samples = [{"id": f"s{i}", "response": a} for i, a in enumerate(answers)]
    return await evaluate(samples, PerCriterion(FunctionJudge(fn)), rubric=RUBRIC)


async def test_round_trip_and_markdown(tmp_path):
    old = await graded(["please", "no", "http", "please http", "meh", "please"])
    new = await graded(["please http", "please", "please http", "please http", "please", "please"])
    old.to_jsonl(tmp_path / "old.jsonl")
    new.to_jsonl(tmp_path / "new.jsonl")
    back = load_report(tmp_path / "old.jsonl")
    assert back.mean == old.mean
    text = compare_runs({"old": back, "new": load_report(tmp_path / "new.jsonl")})
    assert text.startswith("# Eval report\n")
    assert "| **old** | 6 | 0 | 0.417 |" in text
    assert "## Against old" in text
    assert "Better on 4, worse on 0 of 6 shared samples." in text
    assert "| is-polite | 0.50 | 1.00 (+0.50) |" in text
    assert "## Samples that moved most" in text
    assert "| s1 | 0.000 | 0.500 | +0.500 |" in text


def test_unshared_and_repeated_ids():
    base = Report(
        samples=[
            SampleResult(id="a", score=0.5),
            SampleResult(id="a", score=0.7),
            SampleResult(id="b", score=1.0),
        ]
    )
    run = Report(samples=[SampleResult(id="a", score=0.5), SampleResult(id="c", score=0.0)])
    found = delta(base, run, "run")
    assert (found.paired, found.only_here, found.only_baseline) == (1, 1, 2)
    assert found.comparison is None
    text = compare_runs({"base": base, "run": run})
    assert "too few shared samples" in text
    assert "Left out 1 only in run, 2 only in base." in text


def test_no_difference_and_ungraded():
    a = run_of([0.5, 0.6, 0.7, 0.8, None])
    b = run_of([0.6, 0.5, 0.8, 0.7, 0.9])
    text = compare_runs({"a": a, "b": b}, title="Prompts")
    assert text.startswith("# Prompts")
    assert "no clear difference" in text
    assert "| **a** | 5 | 1 |" in text


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        compare_runs({})
    with pytest.raises(ValueError, match="no run called"):
        compare_runs({"a": run_of([1.0])}, baseline="b")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "score": 1}\n{"oops": true}\n')
    with pytest.raises(ValueError, match="line 2"):
        load_report(bad)
    assert "a" in compare_runs({"a": run_of([1.0])})


def test_run_names(tmp_path):
    assert list(run_names(["x/out.jsonl", "y/out.jsonl"])) == ["x/out", "y/out"]
    assert list(run_names(["old=a.jsonl", "b.jsonl"])) == ["old", "b"]
    with pytest.raises(Exception, match="two runs"):
        run_names(["a=x.jsonl", "a=y.jsonl"])


def test_cli_report(tmp_path, capsys):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    for path, scores in (
        (old, [0.9, 0.8, 1.0, 0.9, 0.95, 0.85]),
        (new, [0.2, 0.3, 0.1, 0.2, 0.3, 0.1]),
    ):
        path.write_text(
            "".join(json.dumps({"id": f"s{i}", "score": s}) + "\n" for i, s in enumerate(scores))
        )
    assert main(["report", str(old), str(new)]) == 0
    assert "## Against old" in capsys.readouterr().out
    out = tmp_path / "r.md"
    assert main(["report", str(old), str(new), "-o", str(out), "--fail-if-worse"]) == 1
    assert "worse" in out.read_text()
    assert main(["report", str(new), str(old), "--fail-if-worse"]) == 0
