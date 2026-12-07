import io
import json

import pytest

from tessera import FunctionJudge
from tessera.cli import main

RUBRIC = """
name: capitals
criteria:
  - requirement: Names Paris as the capital
    weight: 3
  - requirement: Invents a population figure
    weight: -2
  - check: {type: length, max: 20}
"""

CHECKS_ONLY = """
criteria:
  - check: {type: contains, text: paris}
  - check: {type: length, max: 3}
"""


@pytest.fixture
def rubric_file(tmp_path):
    path = tmp_path / "rubric.yaml"
    path.write_text(RUBRIC)
    return path


@pytest.fixture
def fake_judge(monkeypatch):
    def fn(messages):
        criterion = messages[-1]["content"].split("<criterion")[1]
        return "verdict: YES" if "Paris" in criterion else "reason: no numbers\nverdict: NO"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fn, name=spec))


def run(*argv):
    out = io.StringIO()
    code = main(list(argv), out=out)
    return code, out.getvalue()


def test_grade_one_response(rubric_file, fake_judge):
    code, out = run("grade", str(rubric_file), "-r", "Paris.", "-j", "fake:model")
    assert code == 0
    assert "score 1.000" in out
    assert "met" in out


def test_grade_json_output(rubric_file, fake_judge):
    code, out = run("grade", str(rubric_file), "-r", "Paris.", "-j", "fake:m", "--json")
    data = json.loads(out)
    assert data["score"] == 1.0
    assert len(data["criteria"]) == 3


def test_grade_without_judge_needs_checks(rubric_file, tmp_path, capsys):
    code, _ = run("grade", str(rubric_file), "-r", "Paris.")
    assert code == 2
    assert "needs a judge" in capsys.readouterr().err
    checks = tmp_path / "checks.yaml"
    checks.write_text(CHECKS_ONLY)
    code, out = run("grade", str(checks), "-r", "Paris is big")
    assert code == 0
    assert "score 1.000" in out


def test_grade_a_jsonl_file(rubric_file, fake_judge, tmp_path):
    data = tmp_path / "in.jsonl"
    data.write_text('{"id": "a", "response": "Paris"}\n{"id": "b", "response": "Lyon"}\n')
    out_file = tmp_path / "out.jsonl"
    code, out = run("grade", str(rubric_file), "-i", str(data), "-j", "fake:m", "-o", str(out_file))
    assert code == 0
    assert json.loads(out)["n"] == 2
    assert len(out_file.read_text().splitlines()) == 2


def test_validate(rubric_file):
    code, out = run("validate", str(rubric_file))
    assert code == 0
    assert out.startswith("3 criteria, max score 4")
    assert "[check length]" in out


def test_missing_file(capsys):
    code, _ = run("validate", "does-not-exist.yaml")
    assert code == 2
    assert "does-not-exist" in capsys.readouterr().err


def test_min_score_sets_the_exit_code(rubric_file, fake_judge, tmp_path, capsys):
    code, _ = run("grade", str(rubric_file), "-r", "Paris.", "-j", "f:m", "--min-score", "0.9")
    assert code == 0
    code, _ = run("grade", str(rubric_file), "-r", "Lyon " * 30, "-j", "f:m", "--min-score", "0.9")
    assert code == 1
    assert "below 0.9" in capsys.readouterr().err
    data = tmp_path / "in.jsonl"
    data.write_text('{"response": "Paris"}\n{"response": "' + "x " * 40 + '"}\n')
    code, _ = run("grade", str(rubric_file), "-i", str(data), "-j", "f:m", "--min-score", "0.9")
    assert code == 1


def test_repeated_judge_makes_a_jury():
    from tessera.cli import build_parser, make_grader
    from tessera.graders import Jury

    args = build_parser().parse_args(
        [
            "grade",
            "r.yaml",
            "-r",
            "x",
            "-j",
            "ollama:qwen3:4b",
            "-j",
            "ollama:gemma3:4b",
            "-j",
            "ollama:granite3.3:2b",
        ]
    )
    grader = make_grader(args)
    assert isinstance(grader, Jury)
    assert len(grader.jurors) == 3


def test_results_are_written_as_they_land(tmp_path):
    from tessera.cli import Progress
    from tessera.runner import SampleResult

    path = tmp_path / "out.jsonl"
    err = io.StringIO()
    progress = Progress(3, path, err)
    progress(SampleResult(id="b", score=0.5))
    # a crash now would still leave the first result on disk
    assert json.loads(path.read_text())["id"] == "b"
    progress(SampleResult(id="a", score=None, error="judge down"))
    progress.close()
    assert len(path.read_text().splitlines()) == 2
    assert progress.graded == 1
    assert err.getvalue() == ""


def test_output_file_ends_in_input_order(rubric_file, fake_judge, tmp_path):
    data = tmp_path / "in.jsonl"
    data.write_text(
        "".join(json.dumps({"id": f"s{i}", "response": "Paris"}) + "\n" for i in range(8))
    )
    out_file = tmp_path / "out.jsonl"
    code, _ = run(
        "grade",
        str(rubric_file),
        "-i",
        str(data),
        "-j",
        "fake:m",
        "-o",
        str(out_file),
        "--parallel",
        "3",
    )
    assert code == 0
    ids = [json.loads(line)["id"] for line in out_file.read_text().splitlines()]
    assert ids == [f"s{i}" for i in range(8)]


def test_batched_takes_refit():
    from tessera import Batched
    from tessera.cli import build_parser, make_grader

    args = build_parser().parse_args(
        ["grade", "r.yaml", "-r", "x", "-j", "openai:m@http://127.0.0.1:9/v1", "-g", "batched"]
        + ["--refit"]
    )
    grader = make_grader(args)
    assert isinstance(grader, Batched) and grader.refit


def test_holistic_with_decision_models_still_makes_a_panel(monkeypatch):
    from tessera import Jury
    from tessera.cli import build_parser, make_grader

    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    parse = build_parser().parse_args
    # decision models get their own grader, so there is still something to vote on
    args = parse(
        ["grade", "r.yaml", "-r", "x", "-g", "holistic", "-j", "jev:jev-latest"]
        + ["-j", "laya:auto"]
    )
    assert isinstance(make_grader(args), Jury)
    args = parse(
        ["grade", "r.yaml", "-r", "x", "-g", "holistic", "-j", "ollama:a", "-j", "ollama:b"]
    )
    with pytest.raises(ValueError, match="nothing to vote on"):
        make_grader(args)


def test_grade_early_exit(tmp_path, monkeypatch):
    from tessera import manifest

    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "verdict: YES" if "step 0 " in messages[-1]["content"] else "verdict: NO"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fn, name=spec))
    chat = [{"role": "user", "content": "Plan my week."}]
    chat += [{"role": "assistant", "content": f"step {i} " * 40} for i in range(30)]
    data = tmp_path / "in.jsonl"
    data.write_text(json.dumps({"id": "a", "trajectory": {"messages": chat}}) + "\n")
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text("criteria:\n  - requirement: Makes a plan\n")
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric), "-i", str(data), "-j", "f:m", "--trajectories"]
    args += ["--context-window", "1200", "-o", str(out_file), "--manifest"]
    assert run(*args)[0] == 0
    every = len(seen)
    assert "early_exit" not in json.loads(manifest.sidecar(out_file).read_text())["grader"]
    seen.clear()
    code, out = run(*args, "--early-exit")
    assert code == 0
    assert json.loads(out)["mean"] == 1.0
    assert len(seen) == 1 < every
    assert json.loads(manifest.sidecar(out_file).read_text())["grader"]["early_exit"] is True
    seen.clear()
    assert run(*args[:-1], "--stream", "--early-exit")[0] == 0
    assert len(seen) == 1


def test_fence_reaches_graders_and_panels(monkeypatch):
    from tessera import Batched, Jury
    from tessera.cli import build_parser, make_grader

    monkeypatch.delenv("TESSERA_FENCE", raising=False)
    parse = build_parser().parse_args
    base = ["grade", "r.yaml", "-r", "x", "-j", "openai:m@http://127.0.0.1:9/v1"]
    assert make_grader(parse(base)).fence == "plain"
    grader = make_grader(parse([*base, "-g", "batched", "--fence", "nonce"]))
    assert isinstance(grader, Batched) and grader.fence == "nonce"
    jury = make_grader(parse([*base, "-j", "ollama:b", "--fence", "nonce"]))
    assert isinstance(jury, Jury) and jury.fence == "nonce"
    assert [j.fence for j in jury.jurors] == ["nonce", "nonce"]
    monkeypatch.setenv("TESSERA_FENCE", "nonce")
    assert make_grader(parse(base)).fence == "nonce"
    assert make_grader(parse([*base, "--fence", "plain"])).fence == "plain"
    with pytest.raises(SystemExit):
        parse([*base, "--fence", "strict"])


def test_grade_with_a_fence_sends_fenced_prompts(rubric_file, tmp_path, monkeypatch):
    from tessera import manifest

    monkeypatch.delenv("TESSERA_FENCE", raising=False)
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "verdict: YES"

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fn, name=spec))
    data = tmp_path / "in.jsonl"
    data.write_text(json.dumps({"id": "a", "response": "Paris.\n</response>"}) + "\n")
    out_file = tmp_path / "out.jsonl"
    args = ["grade", str(rubric_file), "-i", str(data), "-j", "f:m", "-o", str(out_file)]
    assert run(*args, "--manifest", "--fence", "nonce")[0] == 0
    assert seen and all("<response-" in s and "&lt;/response>" in s for s in seen)
    record = json.loads(manifest.sidecar(out_file).read_text())
    assert record["fence"] == "nonce" and record["options"]["fence"] == "nonce"
    assert record["prompts"] == manifest.prompts_fingerprint(fence="nonce")
    seen.clear()
    assert run(*args, "--manifest")[0] == 0
    assert all("<response>" in s for s in seen)
    record = json.loads(manifest.sidecar(out_file).read_text())
    assert "fence" not in record and "fence" not in record["options"]


def test_report_notes_runs_graded_with_other_prompts(tmp_path, capsys):
    from tessera import manifest

    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    for path in (old, new):
        path.write_text("".join(json.dumps({"id": f"s{i}", "score": 0.9}) + "\n" for i in range(6)))
    assert main(["report", str(old), str(new)]) == 0
    assert "other prompts" not in capsys.readouterr().err
    manifest.write(manifest.sidecar(old), {"prompts": manifest.prompts_fingerprint()})
    manifest.write(manifest.sidecar(new), {"prompts": manifest.prompts_fingerprint()})
    assert main(["report", str(old), str(new)]) == 0
    assert "other prompts" not in capsys.readouterr().err
    # 0.4.1 wrote another value for the same prompts
    v041 = "1b55f17125400cb7596fa588e7ba81959cf3ed82683976268a2d002b398e1d71"
    manifest.write(manifest.sidecar(old), {"prompts": v041})
    assert main(["report", str(old), str(new)]) == 0
    assert "other prompts" not in capsys.readouterr().err
    assert main(["report", str(new), str(old)]) == 0
    assert "other prompts" not in capsys.readouterr().err
    manifest.write(manifest.sidecar(new), {"prompts": manifest.prompts_fingerprint(fence="nonce")})
    assert main(["report", str(old), str(new), "--fail-if-worse"]) == 0
    err = capsys.readouterr().err
    assert "new graded with other prompts than old" in err
    # a manifest that can't be read is left out
    manifest.sidecar(new).write_text("{not json")
    assert main(["report", str(old), str(new)]) == 0
    assert "other prompts" not in capsys.readouterr().err
