import json
import random
import re
import warnings

import pytest

from tessera import FunctionJudge, PerCriterion, Rubric, runs
from tessera.cli import main, run_names
from tessera.results import CriterionResult, GradeResult, Verdict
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


def test_unshared_and_repeated_ids(monkeypatch):
    monkeypatch.setattr(runs, "_warned", False)
    base = Report(
        samples=[
            SampleResult(id="a", score=0.5),
            SampleResult(id="a", score=0.7),
            SampleResult(id="b", score=1.0),
        ]
    )
    run = Report(samples=[SampleResult(id="a", score=0.5), SampleResult(id="c", score=0.0)])
    # only the first try of a has a partner, so no id repeats among the pairs
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = delta(base, run, "run")
    assert (found.paired, found.only_here, found.only_baseline) == (1, 1, 2)
    assert found.comparison is None
    with pytest.warns(FutureWarning, match="ids repeat"):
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


# how much a task moved between runs, -0.05 on average but up on some and down on others
SHIFTS = [-0.25, 0.15, -0.2, 0.1, -0.15, 0.05, -0.2, 0.1, -0.1, 0.0, -0.15, 0.05]


def tried(shifts=SHIFTS, each=4):
    """Two runs of repeated tries, three tasks to a document."""
    base, run = [], []
    for t, shift in enumerate(shifts):
        level = 0.3 + 0.04 * t
        for k in range(each):
            meta = {"doc": t // 3}
            base.append(SampleResult(id=f"t{t}", score=level, metadata=meta))
            run.append(
                SampleResult(id=f"t{t}", score=level + shift + 0.01 * (k - 1.5), metadata=meta)
            )
    return Report(samples=base), Report(samples=run)


def judged(sid, verdicts, **metadata):
    criteria = [
        CriterionResult(id=cid, requirement=cid, weight=1.0, verdict=v)
        for cid, v in verdicts.items()
    ]
    result = GradeResult(score=0.5, raw_score=0.5, max_score=1.0, criteria=criteria)
    return SampleResult(id=sid, score=0.5, result=result, metadata=metadata)


def test_report_ci_by_group():
    rng = random.Random(2)
    samples = [
        SampleResult(id=f"t{t}", score=level + rng.gauss(0, 0.05), metadata={"task": t // 2})
        for t, level in enumerate([rng.random() for _ in range(10)])
        for _ in range(4)
    ]
    # an ungraded sample doesn't need the key
    report = Report(samples=[*samples, SampleResult(id="x", error="down")])
    plain, by_id, by_task = report.ci(), report.ci(cluster="id"), report.ci(cluster="task")
    assert plain.estimate == by_id.estimate == by_task.estimate
    assert by_id.width > 1.5 * plain.width
    assert by_task.width > plain.width
    assert report.summary()["ci95"] == [plain.low, plain.high]
    unique = run_of([0.2, 0.5, 0.9, 0.4])
    assert unique.ci(cluster="id") == unique.ci()
    for sample in samples:
        sample.metadata["dataset"] = "faq"
    with pytest.raises(ValueError, match="one group"):
        report.ci(cluster="dataset")
    # one graded sample is what it is without groups
    alone = Report(samples=[SampleResult(id="a", score=0.5), SampleResult(id="b", error="down")])
    assert alone.ci(cluster="id") == alone.ci()
    missing = Report(
        samples=[
            SampleResult(id="a", score=0.5, metadata={"task": 1}),
            SampleResult(id="b", score=0.7),
        ]
    )
    with pytest.raises(ValueError, match="'b' has no 'task'"):
        missing.ci(cluster="task")


def test_delta_by_group():
    base, run = tried()
    plain = delta(base, run, cluster=False)
    by_id = delta(base, run, cluster="id")
    by_doc = delta(base, run, cluster="doc")
    assert plain.comparison and by_id.comparison and by_doc.comparison
    assert plain.clusters is None and plain.comparison.clusters is None
    assert (by_id.clusters, by_doc.clusters) == (12, 4)
    assert by_id.comparison.clusters == 12
    assert by_id.comparison.difference.estimate == plain.comparison.difference.estimate
    assert by_id.comparison.difference.width > 1.5 * plain.comparison.difference.width
    # each try on its own looks clearly worse, task by task it doesn't
    assert plain.comparison.significant and not by_id.comparison.significant
    same = (plain.paired, plain.better, plain.worse, plain.moved)
    assert (by_id.paired, by_id.better, by_id.worse, by_id.moved) == same


def test_one_group_says_too_little():
    base = Report(samples=[SampleResult(id="a", score=0.5), SampleResult(id="a", score=0.6)])
    run = Report(samples=[SampleResult(id="a", score=0.7), SampleResult(id="a", score=0.9)])
    found = delta(base, run, cluster="id")
    assert (found.comparison, found.clusters, found.paired) == (None, 1, 2)
    text = compare_runs({"base": base, "run": run}, cluster="id")
    assert "too few shared groups to say" in text
    assert "of 2 shared samples in 1 group." in text
    # and no interval from a single group
    assert "| **base** | 2 | 0 | 0.550 |  |" in text
    # every run in one group of many samples, by id and by a metadata key
    for sample in [*base.samples, *run.samples]:
        sample.metadata["doc"] = 1
    for key in ("id", "doc"):
        assert delta(base, run, cluster=key).comparison is None
        assert "too few shared groups to say" in compare_runs({"b": base, "r": run}, cluster=key)


def test_grouping_only_adds_lines():
    a = run_of([0.5, 0.6, 0.7, 0.8, 0.4, 0.3])
    b = run_of([0.6, 0.6, 0.9, 0.7, 0.5, 0.5])
    plain = compare_runs({"a": a, "b": b})
    grouped = compare_runs({"a": a, "b": b}, cluster="id")
    line = "\nIntervals resample whole groups of samples by `id`.\n"
    assert line in grouped
    assert " of 6 shared samples in 6 groups." in grouped
    assert grouped.replace(line, "").replace(" in 6 groups.", ".") == plain
    assert compare_runs({"a": a, "b": b}, cluster=False) == plain


def test_margin_phrases():
    scores = [0.2, 0.4, 0.5, 0.6, 0.8, 0.3, 0.7, 0.5, 0.4, 0.6]
    a = run_of(scores)
    rng = random.Random(1)
    cases = {
        "at most 0.020 worse than a": run_of([s + 0.01 for s in scores]),
        "may be more than 0.020 worse than a": run_of([s + rng.gauss(0, 0.1) for s in scores]),
        "more than 0.020 worse than a": run_of([s - 0.1 for s in scores]),
    }
    for phrase, b in cases.items():
        text = compare_runs({"a": a, "b": b}, margin=0.02)
        line = next(x for x in text.splitlines() if x.startswith("- **b**"))
        assert f", {phrase}. Better on" in line
        assert compare_runs({"a": a, "b": b}) == text.replace(f", {phrase}", "")
    with pytest.raises(ValueError, match="0 or more"):
        compare_runs({"a": a, "b": a}, margin=-0.1)


def holm_runs():
    # cites goes from unmet to met on 20 of 30 samples, polite goes up on 3 and down on 1
    moved = {0: Verdict.MET, 2: Verdict.MET, 4: Verdict.MET, 1: Verdict.UNMET}
    base, run = [], []
    for i in range(30):
        polite = Verdict.MET if i % 2 else Verdict.UNMET
        cites = Verdict.MET if i < 20 else Verdict.UNMET
        meta = {"doc": i // 10}
        base.append(judged(f"s{i}", {"cites": Verdict.UNMET, "polite": polite}, **meta))
        run.append(judged(f"s{i}", {"cites": cites, "polite": moved.get(i, polite)}, **meta))
    return Report(samples=base), Report(samples=run)


def test_holm_marks_changes_that_hold_up():
    base, run = holm_runs()
    plain = compare_runs({"a": base, "b": run})
    assert " * |" not in plain and "A * marks" not in plain
    marked = compare_runs({"a": base, "b": run}, holm=True)
    assert "| cites | 0.00 | 0.67 (+0.67) * |" in marked
    # a move of 0.07 is shown as before, but four samples are too few to back it
    assert "| polite | 0.50 | 0.57 (+0.07) |" in marked
    assert "A * marks a change from a that holds up on the samples both runs graded" in marked
    # by document only two went up, too few to back it on their own
    grouped = compare_runs({"a": base, "b": run}, holm=True, cluster="doc")
    assert "| cites | 0.00 | 0.67 (+0.67) |" in grouped
    assert "counting each group by `doc` once" in grouped


def test_holm_leaves_out_what_one_run_didnt_grade():
    base = Report(samples=[judged(f"s{i}", {"cites": Verdict.UNMET}) for i in range(12)])
    run = Report(
        samples=[judged(f"s{i}", {"cites": Verdict.MET, "new": Verdict.MET}) for i in range(12)]
    )
    text = compare_runs({"a": base, "b": run}, holm=True)
    assert "| cites | 0.00 | 1.00 (+1.00) * |" in text
    assert "| new |  | 1.00 |" in text
    # with one run there is nothing to mark
    assert "A * marks" not in compare_runs({"a": base}, holm=True)


def test_repeated_ids_warn_once(monkeypatch):
    monkeypatch.setattr(runs, "_warned", False)
    base, run = tried()
    with pytest.warns(FutureWarning, match="cluster='id'"):
        compare_runs({"a": base, "b": run})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compare_runs({"a": base, "b": run})
    monkeypatch.setattr(runs, "_warned", False)
    with pytest.warns(FutureWarning, match="grouped by id"):
        delta(base, run)
    monkeypatch.setattr(runs, "_warned", False)
    unique = run_of([0.1, 0.2, 0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compare_runs({"a": base, "b": run}, cluster=False)
        compare_runs({"a": base, "b": run}, cluster="id")
        delta(base, run, cluster=False)
        compare_runs({"a": unique, "b": unique})
        delta(unique, unique)
    assert not runs._warned


def test_delta_warns_only_when_paired_ids_repeat(monkeypatch):
    monkeypatch.setattr(runs, "_warned", False)
    ids = [f"s{i}" for i in range(12)]
    base = Report(samples=[SampleResult(id=i, score=0.5 + 0.03 * n) for n, i in enumerate(ids)])
    # the run tried every sample twice and the baseline once, so the pairs are unique
    run = Report(
        samples=[
            SampleResult(id=i, score=0.4 + 0.05 * ((n * 7 + t) % 9))
            for n, i in enumerate(ids)
            for t in range(2)
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = delta(base, run)
    assert not runs._warned
    grouped = delta(base, run, cluster="id")
    assert found.comparison.difference == grouped.comparison.difference
    assert found.comparison.p_better == grouped.comparison.p_better
    assert (found.paired, found.only_here, grouped.clusters) == (12, 12, 12)
    # the run's own interval does change, so compare_runs still warns
    with pytest.warns(FutureWarning, match="ids repeat"):
        compare_runs({"base": base, "run": run})
    # tried more than once in both, the pairs repeat
    monkeypatch.setattr(runs, "_warned", False)
    with pytest.warns(FutureWarning, match="grouped by id"):
        delta(run, run)


def write_run(path, report):
    report.to_jsonl(path)
    return str(path)


def test_cli_report_by_group(tmp_path, capsys):
    base, run = tried()
    a, b = write_run(tmp_path / "a.jsonl", base), write_run(tmp_path / "b.jsonl", run)
    # the exit status follows the markdown, both come from one set of deltas
    assert main(["report", a, b, "--fail-if-worse"]) == 1
    found = capsys.readouterr()
    assert ", worse." in found.out
    assert "sample ids repeat in a, b" in found.err and "--cluster id" in found.err
    assert "FutureWarning" not in found.err
    assert main(["report", a, b, "--fail-if-worse", "--cluster", "id"]) == 0
    found = capsys.readouterr()
    assert "no clear difference" in found.out and "in 12 groups." in found.out
    assert found.err == ""
    assert main(["report", a, b, "--fail-if-worse", "--no-cluster"]) == 1
    assert "ids repeat" not in capsys.readouterr().err
    assert main(["report", a, b, "--cluster", "page"]) == 2
    assert "no 'page' in its metadata" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["report", a, b, "--cluster", "id", "--no-cluster"])


def test_cli_no_worse_than(tmp_path, capsys):
    base, run = tried()
    a, b = write_run(tmp_path / "a.jsonl", base), write_run(tmp_path / "b.jsonl", run)
    assert main(["report", a, b, "--cluster", "id", "--no-worse-than", "0.2"]) == 0
    assert "at most 0.200 worse than a." in capsys.readouterr().out
    assert main(["report", a, b, "--cluster", "id", "--no-worse-than", "0.05"]) == 1
    found = capsys.readouterr()
    assert "may be more than 0.050 worse than a." in found.out
    assert "not shown to be at most 0.05 worse than a, b" in found.err
    other = write_run(tmp_path / "c.jsonl", run_of([0.5, 0.6]))
    assert main(["report", a, other, "--no-cluster", "--no-worse-than", "0.5"]) == 1
    found = capsys.readouterr()
    assert "too few shared graded samples to compare c with a" in found.err
    assert "not shown to be at most 0.5 worse than a, c" in found.err
    assert main(["report", a, b, "--no-worse-than", "-0.1"]) == 2
    assert "0 or more" in capsys.readouterr().err


def test_cli_holm_never_changes_the_exit(tmp_path, capsys):
    base, run = holm_runs()
    a, b = write_run(tmp_path / "a.jsonl", base), write_run(tmp_path / "b.jsonl", run)
    assert main(["report", a, b, "--holm", "--fail-if-worse"]) == 0
    assert "(+0.67) * |" in capsys.readouterr().out
    old, new = tried()
    x, y = write_run(tmp_path / "x.jsonl", old), write_run(tmp_path / "y.jsonl", new)
    assert main(["report", x, y, "--no-cluster", "--fail-if-worse"]) == 1
    assert main(["report", x, y, "--no-cluster", "--fail-if-worse", "--holm"]) == 1
