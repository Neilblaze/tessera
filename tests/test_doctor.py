"""The rubric doctor, read from results already graded."""

import io
import json

import pytest

from tessera import CriterionResult, GradeResult, Rubric, Verdict
from tessera.cli import main
from tessera.doctor import (
    ERROR_RATE,
    KAPPA_N,
    LOW_KAPPA,
    PANEL_SPLIT,
    SAME_N,
    UNSTABLE,
    diagnose,
)
from tessera.errors import TesseraError
from tessera.metrics import krippendorff_alpha
from tessera.runner import Report, SampleResult

RUBRIC = """
criteria:
  - id: cites
    requirement: Cites a source for each claim
  - id: french
    requirement: Answers in French
  - id: tone
    requirement: Rates the tone of the reply
    scale: {low: 1, high: 5, levels: {1: rude, 5: warm}}
"""
TEXT = {
    "cites": "Cites a source for each claim",
    "french": "Answers in French",
    "tone": "Rates the tone of the reply",
}
MET, UNMET, NA, ERROR = Verdict.MET, Verdict.UNMET, Verdict.NA, Verdict.ERROR


def answer(cid, verdict, *, confidence=None, level=None, truncated=False):
    value = None
    if verdict in (MET, UNMET):
        value = 1.0 if verdict is MET else 0.0
    if level is not None:
        value = (level - 1) / 4
    return CriterionResult(
        id=cid,
        requirement=TEXT.get(cid, cid),
        weight=1,
        verdict=verdict,
        value=value,
        level=level,
        confidence=confidence,
        truncated=truncated,
        error="judge failed" if verdict is ERROR else None,
    )


def sample(sid, *results):
    found = GradeResult(score=0.5, raw_score=0.5, max_score=1, criteria=list(results))
    return SampleResult(id=sid, score=0.5, result=found)


def mixed(n, cid="cites"):
    """n answers for ``cid`` that alternate, so nothing is the same every time."""
    return [answer(cid, MET if i % 2 else UNMET) for i in range(n)]


def report(*columns):
    """A report whose sample i holds the ith answer of each column."""
    return Report(
        samples=[sample(f"s{i}", *row) for i, row in enumerate(zip(*columns, strict=True))]
    )


@pytest.fixture
def rubric():
    return Rubric.from_yaml(RUBRIC)


def health(found, cid):
    return next(h for h in found.criteria if h.id == cid)


def kinds(found, cid):
    return [f.kind for f in found.flags if f.criterion == cid]


def write(path, found, *, grader=None, rubric=None, input_sha=None):
    found.to_jsonl(path)
    record = {}
    if grader is not None:
        record["grader"] = {"type": grader} if isinstance(grader, str) else grader
    if rubric is not None:
        record["rubric"] = {"fingerprint": rubric.fingerprint(), "criteria": len(rubric)}
    if input_sha is not None:
        record["input"] = {"path": "in.jsonl", "sha256": input_sha}
    if record:
        (path.parent / (path.name + ".manifest.json")).write_text(json.dumps(record))
    return path


def test_rates(rubric):
    cites = [
        answer("cites", MET),
        answer("cites", UNMET, truncated=True),
        answer("cites", NA),
        answer("cites", ERROR),
    ]
    found = diagnose(rubric, [report(cites)])
    h = health(found, "cites")
    assert (h.n, h.met, h.na, h.errors, h.truncated) == (4, 0.25, 0.25, 0.25, 0.25)
    # the rubric's other criteria have no results
    assert health(found, "french").n == 0 and health(found, "french").met is None


def test_error_flag_at_its_threshold(rubric):
    assert ERROR_RATE == 0.10
    at = mixed(9) + [answer("cites", ERROR)]
    found = diagnose(rubric, [report(at)])
    assert [str(f) for f in found.flags] == ["cites: ungraded on 10% of 10 samples"]
    below = mixed(10) + [answer("cites", ERROR)]
    assert diagnose(rubric, [report(below)]).flags == []


def test_same_every_time_at_its_threshold(rubric):
    assert SAME_N == 10
    found = diagnose(rubric, [report([answer("cites", MET)] * 10)])
    assert [f.message for f in found.flags] == ["met on all 10 samples that got a verdict"]
    found = diagnose(rubric, [report([answer("cites", UNMET)] * 10 + [answer("cites", NA)])])
    assert [f.message for f in found.flags] == ["met on none of the 10 samples that got a verdict"]
    assert diagnose(rubric, [report([answer("cites", MET)] * 9)]).flags == []
    tone = [answer("tone", MET, level=4)] * 10
    found = diagnose(rubric, [report(tone)])
    assert [str(f) for f in found.flags] == ["tone: level 4 on all 10 samples that got one"]
    # levels that differ but all read as met are not the same every time
    tone = [answer("tone", MET, level=4 + i % 2) for i in range(10)]
    assert diagnose(rubric, [report(tone)]).flags == []


def test_panel_split_at_its_threshold(rubric, tmp_path):
    assert PANEL_SPLIT == 0.30
    cites = [
        answer("cites", MET if i % 2 else UNMET, confidence=2 / 3 if i < 3 else 1.0)
        for i in range(10)
    ]
    path = write(tmp_path / "jury.jsonl", report(cites), grader="Jury")
    found = diagnose(rubric, [path])
    h = health(found, "cites")
    assert (h.split, h.split_n, h.unsure) == (0.3, 10, None)
    assert [str(f) for f in found.flags] == ["cites: jury split on 30% of 10 samples"]
    assert "jury split" in found.markdown()
    cites = [
        answer("cites", MET if i % 2 else UNMET, confidence=2 / 3 if i < 2 else 1.0)
        for i in range(10)
    ]
    write(path, report(cites), grader="Jury")
    assert diagnose(rubric, [path]).flags == []
    write(path, report(cites), grader="Debate")
    cites[2] = answer("cites", UNMET, confidence=0.5)
    write(path, report(cites), grader="Debate")
    assert [f.message for f in diagnose(rubric, [path]).flags] == [
        "debate split on 30% of 10 samples"
    ]


def test_unsure_is_measured_without_a_panel(rubric, tmp_path):
    cites = [
        answer("cites", MET if i % 2 else UNMET, confidence=0.55 if i < 4 else 0.9)
        for i in range(10)
    ]
    path = write(tmp_path / "logprob.jsonl", report(cites), grader="Logprob")
    found = diagnose(rubric, [path])
    h = health(found, "cites")
    assert (h.unsure, h.unsure_n, h.split) == (0.4, 10, None)
    # unsure is never flagged
    assert found.flags == []
    assert "| unsure |" in found.markdown()
    # without a manifest the grader is unknown, so it counts as no panel
    assert health(diagnose(rubric, [report(cites)]), "cites").unsure == 0.4


def test_unstable_at_its_threshold(rubric):
    assert UNSTABLE == 0.15
    first = mixed(20)
    second = list(first)
    for i in range(3):
        second[i] = answer("cites", UNMET if first[i].verdict is MET else MET)
    found = diagnose(rubric, {"a": report(first), "b": report(second)})
    h = health(found, "cites")
    assert (h.unstable, h.shared) == (0.15, 20)
    units = [[a.verdict.value, b.verdict.value] for a, b in zip(first, second, strict=True)]
    assert h.alpha == pytest.approx(krippendorff_alpha(units))
    assert [str(f) for f in found.flags] == [
        "cites: came out differently on 15% of 20 samples graded more than once"
    ]
    second[2] = first[2]
    assert diagnose(rubric, {"a": report(first), "b": report(second)}).flags == []


def test_unstable_lines_up_repeated_tries_and_ignores_errors(rubric):
    a = Report(
        samples=[
            sample("x", answer("cites", MET)),
            sample("x", answer("cites", UNMET)),
            sample("y", answer("cites", ERROR)),
        ]
    )
    b = Report(
        samples=[
            sample("x", answer("cites", MET)),
            sample("x", answer("cites", MET)),
            sample("y", answer("cites", MET)),
        ]
    )
    h = health(diagnose(rubric, [a, b]), "cites")
    # the first tries agree, the second tries don't, y failed once so isn't compared
    assert (h.shared, h.unstable) == (2, 0.5)
    scaled = health(
        diagnose(
            rubric,
            [
                report([answer("tone", MET, level=4), answer("tone", MET, level=5)]),
                report([answer("tone", MET, level=4), answer("tone", MET, level=4)]),
            ],
        ),
        "tone",
    )
    assert (scaled.shared, scaled.unstable) == (2, 0.5)


def test_one_file_has_nothing_to_compare(rubric):
    h = health(diagnose(rubric, [report(mixed(20))]), "cites")
    assert (h.unstable, h.shared, h.alpha) == (None, 0, None)
    assert "unstable" not in diagnose(rubric, [report(mixed(20))]).markdown()


def test_files_of_other_inputs_are_not_compared(rubric, tmp_path):
    first = mixed(20)
    flipped = [answer("cites", UNMET if r.verdict is MET else MET) for r in first]
    a = write(tmp_path / "a.jsonl", report(first), input_sha="1" * 64)
    b = write(tmp_path / "b.jsonl", report(flipped), input_sha="2" * 64)
    found = diagnose(rubric, [a, b])
    assert health(found, "cites").shared == 0
    assert found.flags == []
    assert any("2 different input files" in n for n in found.notes)
    c = write(tmp_path / "c.jsonl", report(flipped), input_sha="1" * 64)
    found = diagnose(rubric, [a, b, c])
    h = health(found, "cites")
    assert (h.shared, h.unstable) == (20, 1.0)


def test_files_graded_another_way_are_noted(rubric, tmp_path):
    a = write(
        tmp_path / "a.jsonl",
        report(mixed(20)),
        grader={"type": "PerCriterion", "judge": {"name": "x"}},
    )
    b = write(
        tmp_path / "b.jsonl",
        report(mixed(20)),
        grader={"type": "PerCriterion", "judge": {"name": "y"}},
    )
    found = diagnose(rubric, [a, b])
    assert any("graded with different graders or judges" in n for n in found.notes)
    # only how fast they ran differs, which is the same grading
    a = write(
        tmp_path / "a.jsonl",
        report(mixed(20)),
        grader={"type": "PerCriterion", "concurrency": 2, "judge": {"name": "y"}},
    )
    assert diagnose(rubric, [a, b]).notes == []


def test_kappa_flag_at_its_threshold(rubric):
    assert (LOW_KAPPA, KAPPA_N) == (0.4, 20)
    # the judge says met on every other sample, people on the first half
    n = KAPPA_N
    results = report(mixed(n))
    labels = {f"s{i}": {"cites": i < n // 2} for i in range(n)}
    found = diagnose(rubric, [results], labels=labels)
    h = health(found, "cites")
    assert h.labelled == n and h.kappa is not None and h.kappa < LOW_KAPPA
    assert [str(f) for f in found.flags] == [
        f"cites: kappa {h.kappa:.2f} against people on {n} labelled samples"
    ]
    fewer = {k: v for k, v in labels.items() if k != "s0"}
    found = diagnose(rubric, [results], labels=fewer)
    assert health(found, "cites").labelled == n - 1
    assert found.flags == []
    # agreeing labels are fine
    good = {f"s{i}": {"cites": bool(i % 2)} for i in range(n)}
    found = diagnose(rubric, [results], labels=good)
    assert health(found, "cites").kappa == 1.0 and found.flags == []


def test_lint_warnings_are_flagged_and_notes_listed():
    rubric = Rubric.from_yaml(
        """
criteria:
  - id: helpful
    requirement: Gives a helpful answer
  - id: brief
    requirement: Keeps it brief
"""
    )
    found = diagnose(rubric, [Report(samples=[])])
    h = health(found, "helpful")
    assert h.lint and h.lint[0].startswith("warning vague, ")
    assert [f.kind for f in found.flags] == ["lint"]
    assert found.flags[0].message.startswith("lint vague, 'helpful' means different things")
    # a note is listed, not flagged
    assert health(found, "brief").lint[0].startswith("note size, ")
    critical = Rubric(
        [{"requirement": t, "critical": True} for t in ("Says hi", "Says bye", "Says why")]
    )
    found = diagnose(critical, [Report(samples=[])])
    assert [(f.criterion, f.kind) for f in found.flags] == [(None, "lint")]
    assert "too-critical" in str(found.flags[0])


def test_refuses_results_of_another_rubric(rubric, tmp_path):
    path = write(tmp_path / "a.jsonl", report(mixed(3)), rubric=Rubric(["Something else"]))
    with pytest.raises(TesseraError, match="graded with another rubric"):
        diagnose(rubric, [path])
    write(tmp_path / "a.jsonl", report(mixed(3)), rubric=rubric)
    assert diagnose(rubric, [path]).flags == []


def test_notes_ids_the_rubric_lacks(rubric):
    found = diagnose(rubric, [report(mixed(3), mixed(3, "gone"))])
    assert found.notes == [
        "1 criterion ids in the results are not in the rubric, like 'gone', and are left out. "
        "Were they graded with another version of it?"
    ]


def run(*argv):
    out = io.StringIO()
    code = main([str(a) for a in argv], out=out)
    return code, out.getvalue()


def test_command(rubric, tmp_path, capsys):
    rubric_path = tmp_path / "rubric.yaml"
    rubric_path.write_text(RUBRIC)
    cites = [
        answer("cites", MET if i % 2 else UNMET, confidence=2 / 3 if i < 4 else 1.0)
        for i in range(10)
    ]
    a = write(
        tmp_path / "a.jsonl",
        report(cites, [answer("french", MET)] * 10),
        grader="Jury",
        rubric=rubric,
    )
    code, out = run("doctor", rubric_path, a)
    assert code == 0
    assert out.startswith(
        "# Rubric doctor\n\n1 result file with 10 samples, read without calling a judge."
    )
    assert "| criterion | n | met | n/a | ungraded | truncated | jury split |" in out
    assert "| cites | 10 | 0.50 | 0.00 | 0.00 | 0.00 | 0.40 |" in out
    assert "- `cites` jury split on 40% of 10 samples" in out
    assert "- `french` met on all 10 samples that got a verdict" in out
    code, _ = run("doctor", rubric_path, a, "--strict")
    assert code == 1
    code, out = run("doctor", rubric_path, f"mine={a}", "--json")
    assert code == 0
    data = json.loads(out)
    assert list(data) == ["rubric", "runs", "criteria", "flags", "notes"]
    assert data["runs"] == [{"name": "mine", "samples": 10, "grader": "Jury"}]
    assert data["flags"][0] == {
        "criterion": "cites",
        "kind": "split",
        "message": "jury split on 40% of 10 samples",
    }
    assert data["criteria"][0]["split"] == 0.4
    # nothing flagged, and --strict passes
    calm = write(tmp_path / "calm.jsonl", report(mixed(4)), rubric=rubric)
    code, out = run("doctor", rubric_path, calm, "--strict")
    assert code == 0 and "Nothing flagged." in out
    # a file of another rubric
    other = tmp_path / "other.yaml"
    other.write_text(RUBRIC.replace("Answers in French", "Answers in German"))
    capsys.readouterr()
    code, _ = run("doctor", other, a)
    assert code == 2
    assert "graded with another rubric" in capsys.readouterr().err


def test_command_with_labels(rubric, tmp_path):
    rubric_path = tmp_path / "rubric.yaml"
    rubric_path.write_text(RUBRIC)
    a = write(tmp_path / "a.jsonl", report(mixed(KAPPA_N)))
    labelled = tmp_path / "labelled.jsonl"
    # by requirement text, and a row with only a score
    rows = [{"id": f"s{i}", "response": "x", "labels": {TEXT["cites"]: i < 10}} for i in range(20)]
    rows.append({"id": "s99", "score": 0.5})
    labelled.write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, out = run("doctor", rubric_path, a, "--labels", labelled, "--strict")
    assert code == 1
    assert "| labelled | accuracy | kappa |" in out
    assert "- `cites` kappa 0.00 against people on 20 labelled samples" in out
