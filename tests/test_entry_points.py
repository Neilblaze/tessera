import argparse
import json

import pytest

from tessera import Cascade, Debate, FunctionJudge, Holistic, Jury, Logprob, Rubric
from tessera.cli import build_parser, main, make_grader
from tessera.errors import JudgeError
from tessera.judges import Ollama, OpenAICompatible
from tessera.results import Verdict
from tessera.server import grade


def cli_args(*extra):
    return build_parser().parse_args(["grade", "r.yaml", "-r", "x", *extra])


def test_cli_defaults_build_what_they_built_before():
    grader = make_grader(cli_args("-j", "ollama:qwen3:4b"))
    assert grader.retries == 2 and grader.temperature == 0.0
    judge = grader.judge
    assert isinstance(judge, Ollama)
    # no tuning unless asked
    assert judge.num_ctx is None and judge.think is None


def test_cli_tune_and_num_ctx():
    tuned = make_grader(cli_args("-j", "ollama:qwen3:4b", "--tune")).judge
    assert tuned.num_ctx == 8192 and tuned.think is False
    sized = make_grader(cli_args("-j", "ollama:qwen3:4b", "--tune", "--num-ctx", "4096")).judge
    assert sized.num_ctx == 4096
    vllm = make_grader(cli_args("-j", "vllm:Qwen/Qwen3-4B", "--tune")).judge
    assert isinstance(vllm, OpenAICompatible)
    assert vllm.extra_body["chat_template_kwargs"] == {"enable_thinking": False}
    with pytest.raises(ValueError, match="num-ctx"):
        make_grader(cli_args("-j", "ollama:qwen3:4b", "--num-ctx", "0"))


def test_cli_temperature_and_retries():
    grader = make_grader(cli_args("-j", "ollama:a", "--temperature", "0.3", "--retries", "0"))
    assert grader.temperature == 0.3 and grader.retries == 0


def test_cli_logprob_grader():
    assert isinstance(make_grader(cli_args("-j", "vllm:m", "-g", "logprob")), Logprob)


def test_cli_panels():
    two = ["-j", "ollama:a", "-j", "ollama:b"]
    assert isinstance(make_grader(cli_args(*two)), Jury)
    cascade = make_grader(cli_args(*two, "--panel", "cascade", "--threshold", "0.9"))
    assert isinstance(cascade, Cascade) and cascade.thresholds == [0.9]
    assert isinstance(make_grader(cli_args(*two, "--panel", "debate")), Debate)


def test_cli_refuses_holistic_with_several_judges(tmp_path, capsys):
    rubric = tmp_path / "r.yaml"
    rubric.write_text("criteria: [Names Paris]\n")
    args = ["grade", str(rubric), "-r", "x", "-g", "holistic", "-j", "ollama:a", "-j", "ollama:b"]
    assert main(args) == 2
    assert "-g holistic gives one score" in capsys.readouterr().err


def test_cli_row_rubric_that_needs_a_judge(tmp_path, capsys):
    rubric = tmp_path / "r.yaml"
    rubric.write_text("criteria:\n  - check: {type: contains, text: paris}\n")
    data = tmp_path / "in.jsonl"
    rows = [
        {"id": "a", "response": "paris"},
        {"id": "b", "response": "paris", "rubric": {"criteria": ["Is polite"]}},
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert main(["grade", str(rubric), "-i", str(data), "--row-rubrics", "allow"]) == 2
    assert "row 'b' carries a rubric that needs a judge" in capsys.readouterr().err
    # ignoring the row rubrics leaves nothing that needs a judge
    assert main(["grade", str(rubric), "-i", str(data), "--row-rubrics", "ignore"]) == 0


RUBRIC = Rubric(
    [
        "Names Paris",
        {"requirement": "Explains why", "weight": 2},
        {"check": {"type": "contains", "text": "paris"}, "critical": True},
        {"check": {"type": "length", "max": 50}, "weight": 1},
    ]
)


def judge_says(level):
    return FunctionJudge(lambda m: f"reason: fine\nscore: {level}")


async def test_holistic_leaves_checks_to_the_judge_by_default():
    result = await Holistic(judge_says(10)).grade(RUBRIC, "London is big")
    assert result.score == 1.0 and result.criteria == []


async def test_holistic_can_run_checks():
    grader = Holistic(judge_says(10), run_checks=True)
    passed = await grader.grade(RUBRIC, "Paris, because it is")
    assert passed.score == 1.0
    assert [r.verdict for r in passed.criteria] == [Verdict.MET, Verdict.MET]
    gated = await grader.grade(RUBRIC, "London is big")
    assert gated.score == 0.0 and gated.gated
    # a judge score of 4 on 1 to 10 is 1/3, carrying the weight of the 3 it read, then
    # the contains check passes and the length check fails
    mixed = await Holistic(judge_says(4), run_checks=True).grade(RUBRIC, "paris " * 60)
    assert mixed.score == pytest.approx((3 * (1 / 3) + 1 + 0) / 5)
    assert mixed.level == 4


async def test_holistic_run_checks_when_the_judge_fails():
    def down(messages):
        raise JudgeError("server down")

    result = await Holistic(FunctionJudge(down), run_checks=True).grade(RUBRIC, "paris")
    assert result.coverage == pytest.approx(2 / 5)
    assert result.score == 1.0


async def test_holistic_run_checks_with_only_penalties_left():
    rubric = Rubric(
        [
            {"requirement": "Makes things up", "weight": -2},
            {"check": {"type": "contains", "text": "paris"}},
        ]
    )
    clean = await Holistic(judge_says(10), run_checks=True).grade(rubric, "paris")
    assert clean.score == 1.0
    bad = await Holistic(judge_says(1), run_checks=True).grade(rubric, "paris")
    assert bad.score == 0.0


def yes(messages):
    return "verdict: YES"


def down(messages):
    raise JudgeError("server down")


async def test_mcp_min_coverage():
    rubric = "- Names Paris\n- Is polite"
    found = await grade(rubric, "Paris", judge=FunctionJudge(yes), min_coverage=0.5)
    assert found["score"] == 1.0 and "error" not in found
    found = await grade(rubric, "Paris", judge=FunctionJudge(down), min_coverage=0.5)
    assert found["score"] is None
    assert found["error"] == "coverage 0.00 is below 0.5"
    with pytest.raises(ValueError, match="min_coverage"):
        await grade(rubric, "Paris", judge=FunctionJudge(yes), min_coverage=2)


def test_cli_namespace_without_new_flags_still_works():
    # code that builds its own namespace, as older tests and scripts do
    args = argparse.Namespace(
        cache=None,
        grader="per-criterion",
        judge=["ollama:a"],
        concurrency=4,
        context_window=None,
        on_error="exclude",
    )
    assert make_grader(args).judge.model == "a"
