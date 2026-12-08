"""The GitHub Action in action.yml, its declarations and its scripts run for real."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
ACTION = ROOT / "action.yml"
INPUTS = {
    "rubric",
    "input",
    "judge",
    "output",
    "baseline",
    "margin",
    "min-score",
    "args",
    "python-version",
    "comment",
}
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")


def action():
    return yaml.safe_load(ACTION.read_text())


def steps():
    return action()["runs"]["steps"]


def test_action_is_composite_with_the_inputs_and_outputs():
    found = action()
    assert found["runs"]["using"] == "composite"
    assert set(found["inputs"]) == INPUTS
    assert set(found["outputs"]) == {"score", "report"}
    for name, spec in found["inputs"].items():
        assert spec.get("description"), name
        assert spec.get("required") or "default" in spec, name


def test_every_input_used_is_declared_and_every_declared_one_used():
    text = ACTION.read_text()
    used = set(re.findall(r"\binputs\.([A-Za-z0-9_-]+)", text))
    assert used == INPUTS


def test_no_run_script_holds_an_expression():
    for step in steps():
        if "run" in step:
            assert "${{" not in step["run"], step.get("id")
            assert "inputs." not in step["run"], step.get("id")


def test_inputs_only_reach_scripts_through_env():
    for step in steps():
        for value in (step.get("env") or {}).values():
            for found in EXPRESSION.findall(str(value)):
                # one value per variable, nothing built around it
                assert EXPRESSION.fullmatch(str(value).strip()), value
                assert re.fullmatch(r"[\w.-]+", found), found


def test_actions_are_pinned_to_a_commit_with_its_release():
    text = ACTION.read_text()
    uses = [step["uses"] for step in steps() if "uses" in step]
    assert [u.split("@")[0] for u in uses] == ["actions/setup-python"]
    for used in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", used), used
        assert re.search(re.escape(used) + r" # v\d+\.\d+\.\d+\n", text), used


def test_outputs_come_from_steps_that_write_them():
    found = action()
    by_id = {step.get("id"): step for step in steps()}
    for name, spec in found["outputs"].items():
        (expression,) = EXPRESSION.findall(spec["value"])
        _, step_id, _, key = expression.split(".")
        assert f'echo "{key}=' in by_id[step_id]["run"], name


def test_no_workflow_was_added():
    workflows = {p.name for p in (ROOT / ".github" / "workflows").iterdir()}
    assert workflows == {"build.yml", "ci.yml", "docs.yml"}


# the scripts, run in order by a small stand in for the runner


def resolve(value, inputs, outputs, github):
    def one(match):
        head, _, rest = match.group(1).partition(".")
        if head == "inputs":
            return inputs[rest]
        if head == "steps":
            step_id, _, key = rest.partition(".outputs.")
            return outputs.get(step_id, {}).get(key, "")
        if head == "github":
            return github.get(rest, "")
        raise AssertionError(f"unknown expression {match.group(0)}")

    return EXPRESSION.sub(one, str(value))


def run_action(tmp_path, given, *, github=None, path=()):
    """Run the action's scripts as the runner would. Returns the status, the
    outputs of each step, the job summary and what went to stderr."""
    declared = action()["inputs"]
    inputs = {k: str(v.get("default", "")) for k, v in declared.items()}
    inputs.update(given)
    github = {"token": "secret-token", "repository": "someone/somewhere", **(github or {})}
    temp = tmp_path / "runner-temp"
    temp.mkdir(exist_ok=True)
    summary = tmp_path / "summary.md"
    summary.touch()
    outputs: dict[str, dict[str, str]] = {}
    errors = []
    search = [*map(str, path), str(Path(sys.executable).parent), os.environ.get("PATH", "")]
    for step in steps():
        if "run" not in step or step["id"] == "install":
            continue
        if step["id"] == "comment":
            wanted = inputs["comment"] == "true" and github.get("event.pull_request.number")
            if not wanted:
                continue
        written = tmp_path / f"{step['id']}.out"
        written.write_text("")
        env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("TESSERA_")},
            "PATH": os.pathsep.join(search),
            "RUNNER_TEMP": str(temp),
            "GITHUB_OUTPUT": str(written),
            "GITHUB_STEP_SUMMARY": str(summary),
            "GITHUB_ACTION_PATH": str(ROOT),
        }
        for key, value in (step.get("env") or {}).items():
            env[key] = resolve(value, inputs, outputs, github)
        script = tmp_path / f"{step['id']}.sh"
        script.write_text(step["run"])
        done = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        errors.append(done.stderr)
        lines = written.read_text().splitlines()
        outputs[step["id"]] = dict(line.split("=", 1) for line in lines)
        if done.returncode:
            return done.returncode, outputs, summary.read_text(), "".join(errors)
    return 0, outputs, summary.read_text(), "".join(errors)


pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

RUBRIC = """
criteria:
  - check: {type: length, max: 3}
  - check: {type: contains, text: Paris}
"""


@pytest.fixture
def files(tmp_path):
    (tmp_path / "rubric.yaml").write_text(RUBRIC)
    rows = [{"id": "a", "response": "Paris it is"}, {"id": "b", "response": "Paris"}]
    (tmp_path / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def test_action_grades_and_reports(files):
    code, outputs, summary, _ = run_action(files, {"rubric": "rubric.yaml", "input": "evals.jsonl"})
    assert code == 0
    assert outputs["grade"]["score"] == "1.0"
    report = outputs["report"]["report"]
    assert report == str(files / "runner-temp" / "tessera-report.md")
    assert Path(report).read_text() == summary
    assert "current" in summary
    graded = [
        json.loads(line) for line in (files / "tessera-results.jsonl").read_text().split("\n")[:-1]
    ]
    assert [r["id"] for r in graded] == ["a", "b"]
    assert (files / "tessera-results.jsonl.manifest.json").is_file()


def test_action_fails_below_min_score_after_reporting(files):
    rows = [{"id": "a", "response": "Lyon is the one"}, {"id": "b", "response": "Paris"}]
    (files / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    given = {"rubric": "rubric.yaml", "input": "evals.jsonl", "min-score": "0.9"}
    code, outputs, summary, err = run_action(files, given)
    assert code == 1
    assert outputs["grade"]["status"] == "1"
    assert outputs["grade"]["score"] == "0.5"
    assert summary
    assert "grading failed a gate" in err


def test_action_compares_with_a_baseline(files):
    given = {"rubric": "rubric.yaml", "input": "evals.jsonl", "output": "base.jsonl"}
    assert run_action(files, given)[0] == 0
    same = {"rubric": "rubric.yaml", "input": "evals.jsonl", "baseline": "base.jsonl"}
    code, outputs, summary, _ = run_action(files, same)
    assert code == 0 and outputs["report"]["status"] == "0"
    assert "baseline" in summary and "current" in summary
    rows = [{"id": "a", "response": "Lyon is the one"}, {"id": "b", "response": "Rome"}]
    (files / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, outputs, _, err = run_action(files, same)
    assert code == 1 and outputs["report"]["status"] == "1"
    assert "not shown to be within the margin" in err


def fake(folder, name, body):
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)
    return folder


def test_inputs_reach_tessera_as_plain_arguments(files):
    record = files / "argv.jsonl"
    keep = "import json, sys; open(sys.argv[1], 'a').write(json.dumps(sys.argv[2:]) + chr(10))"
    body = (
        f'python -c "{keep}" "{record}" "$@"\n'
        'if [ "$1" = grade ]; then echo \'{"mean": null}\'; fi\n'
        # the report goes to the last argument, after -o
        'if [ "$1" = report ]; then for last; do :; done; echo "# report" > "$last"; fi\n'
    )
    bin_dir = fake(files / "bin", "tessera", body)
    sneaky = 'x"; touch pwned; echo "'
    given = {
        "rubric": "$(touch pwned).yaml",
        "input": sneaky,
        "judge": "  ollama:qwen3:4b \n\nvllm:m@http://gpu:8000/v1\n `touch pwned`\n",
        "args": "--grader batched\n--cache   judge.sqlite",
        "min-score": "0.5",
        "baseline": "old; touch pwned",
        "margin": "0.05",
    }
    code, outputs, *_ = run_action(files, given, path=[bin_dir])
    assert code == 0
    # a run with nothing graded has no score
    assert outputs["grade"]["score"] == ""
    graded, reported = (json.loads(line) for line in record.read_text().splitlines())
    assert graded == [
        "grade",
        "$(touch pwned).yaml",
        "-i",
        sneaky,
        "-o",
        "tessera-results.jsonl",
        "--manifest",
        "-j",
        "ollama:qwen3:4b",
        "-j",
        "vllm:m@http://gpu:8000/v1",
        "-j",
        "`touch pwned`",
        "--min-score",
        "0.5",
        "--grader",
        "batched",
        "--cache",
        "judge.sqlite",
    ]
    assert reported[:4] == [
        "report",
        "baseline=old; touch pwned",
        "current=tessera-results.jsonl",
        "--baseline",
    ]
    assert reported[4:7] == ["baseline", "--no-worse-than", "0.05"]
    assert not (files / "pwned").exists()


def test_action_refuses_a_comment_that_isnt_true_or_false(files):
    given = {"rubric": "rubric.yaml", "input": "evals.jsonl", "comment": "yes"}
    code, _, _, err = run_action(files, given)
    assert code == 2 and "comment input is true or false" in err


def test_action_comments_on_the_pull_request(files):
    calls = files / "gh.txt"
    body = (
        f'echo "$GH_TOKEN $GH_REPO $*" >> "{calls}"\ncase "$*" in *--edit-last*) exit 1 ;; esac\n'
    )
    bin_dir = fake(files / "bin", "gh", body)
    given = {"rubric": "rubric.yaml", "input": "evals.jsonl", "comment": "true"}
    pull = {"event.pull_request.number": "17"}
    code, outputs, *_ = run_action(files, given, github=pull, path=[bin_dir])
    assert code == 0
    report = outputs["report"]["report"]
    assert calls.read_text().splitlines() == [
        f"secret-token someone/somewhere pr comment 17 --body-file {report} --edit-last",
        f"secret-token someone/somewhere pr comment 17 --body-file {report}",
    ]
    calls.unlink()
    # not on a pull request, or not asked, no comment
    assert run_action(files, given, path=[bin_dir])[0] == 0
    assert run_action(files, {**given, "comment": "false"}, github=pull, path=[bin_dir])[0] == 0
    assert not calls.exists()
