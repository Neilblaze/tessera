"""Places where a broken judge or a hostile response used to read as a pass."""

import io
import json
import random
import re
import time

import pytest

from tessera import Criterion, FunctionJudge, PerCriterion, Rubric
from tessera.agents import Step, Trajectory
from tessera.agents.blame import Blamer
from tessera.checks import Bullets, FunctionCheck, Json, Length, count
from tessera.cli import main
from tessera.graders.base import run_check
from tessera.parsing import extract_json
from tessera.results import Verdict
from tessera.runner import load_samples

DEEP = "[" * 100_000 + "]" * 100_000


# json nested deeper than python follows


def test_deep_json_is_not_valid_json():
    assert extract_json('{"a": ' + DEEP + "}") is None
    assert Json(strict=True).run(DEEP).value == 0.0
    assert Json(strict=True).run(DEEP).reason == "not valid json"


def test_deep_or_odd_rows_are_bad_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"response": ' + DEEP + "}\n")
    with pytest.raises(ValueError, match="line 1 nests too deep"):
        load_samples(path)
    for row in ("5", "[1, 2]", '"response"', "null"):
        path.write_text(row + "\n")
        with pytest.raises(ValueError, match="line 1 is not a json object"):
            load_samples(path)


# a built in check that raises counts against the response


def test_built_in_check_that_raises_counts_as_failed(monkeypatch):
    def boom(self, response):
        raise RecursionError("too deep")

    monkeypatch.setattr(Length, "run", boom)
    wanted = run_check(Criterion(check=Length(max=10), critical=True), "hi")
    assert wanted.verdict == Verdict.UNMET and wanted.value == 0.0
    assert wanted.reason == "check raised RecursionError('too deep'), counted as failed"
    penalty = run_check(Criterion(check=Length(max=10), weight=-2), "hi")
    assert penalty.verdict == Verdict.MET and penalty.value == 1.0


def test_function_check_that_raises_stays_an_error():
    def boom(text):
        raise KeyError("x")

    result = run_check(Criterion(check=FunctionCheck(fn=boom)), "hi")
    assert result.verdict == Verdict.ERROR
    assert result.error == "check raised KeyError('x')"


async def test_a_critical_check_that_raises_gates_the_score(monkeypatch):
    def boom(self, response):
        raise ValueError("odd")

    monkeypatch.setattr(Length, "run", boom)
    rubric = Rubric(["Says hi", Criterion(check=Length(max=10), critical=True)])
    result = await PerCriterion(FunctionJudge(lambda m: "verdict: YES")).grade(rubric, "hi")
    assert result.score == 0.0 and result.gated


# the two counting patterns stay linear and count what they used to

OLD_SENTENCE_END = re.compile(r"[.!?。！？]+(?:\s+|$)")
OLD_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)


def test_counting_matches_the_old_patterns():
    from tessera.checks import _BULLET, _SENTENCE_END

    rng = random.Random(7)
    alphabet = list(".!?。！？ \t\n\r -*•1)a2x")
    for _ in range(20_000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert _SENTENCE_END.split(text) == OLD_SENTENCE_END.split(text), repr(text)
        assert len(_BULLET.findall(text)) == len(OLD_BULLET.findall(text)), repr(text)


@pytest.mark.parametrize(
    "text",
    [
        "!" * 40_000 + "x",
        "。" * 40_000 + "x",
        "\n" * 40_000 + "x",
        " \n" * 20_000 + "x",
        "-" + " \n" * 20_000,
        "1" * 40_000,
    ],
)
def test_counting_is_linear(text):
    start = time.perf_counter()
    count(text, "sentences")
    Bullets(min=1).run(text)
    assert time.perf_counter() - start < 1.0


# grounding with nothing checked is not grounded


async def test_grounding_with_nothing_checked():
    from tessera.grounding import GroundingChecker

    judge = PerCriterion(FunctionJudge(lambda m: "hmm"), retries=0)
    text = "Returns are accepted within 30 days. Shipping is free."
    found = await GroundingChecker(judge).check(text, "Returns are accepted within 30 days.")
    assert found.score == 0.0
    assert found.coverage == 0.0
    assert found.unchecked == ["Returns are accepted within 30 days.", "Shipping is free."]


# blame needs at least one answer to point anywhere


def run_of(n: int) -> Trajectory:
    steps = [Step(role="user", content="Do the thing.")]
    steps += [Step(role="assistant", agent=f"a{i}", content=f"step {i}") for i in range(n)]
    return Trajectory(steps=steps)


async def test_binary_search_with_no_answers_blames_nobody():
    judge = PerCriterion(FunctionJudge(lambda m: "no idea"), retries=0)
    found = await Blamer(judge).blame(run_of(8), method="binary_search")
    assert (found.step, found.agent) == (None, None)
    assert found.reason == "could not read an answer"
    assert found.calls > 0


async def test_binary_search_with_some_answers_still_points():
    answered = []

    def fn(messages):
        if not answered:
            answered.append(1)
            return "reason: early\nanswer: FIRST"
        return "no idea"

    judge = PerCriterion(FunctionJudge(fn), retries=0)
    found = await Blamer(judge).blame(run_of(8), method="binary_search")
    assert found.step is not None


# rows that bring their own rubric


def rows_with_own_rubric(tmp_path):
    rubric = tmp_path / "gate.json"
    rubric.write_text(json.dumps({"criteria": [{"check": {"type": "contains", "text": ["ok"]}}]}))
    rows = tmp_path / "rows.jsonl"
    lenient = {"criteria": [{"check": {"type": "length", "max": 1000}}]}
    rows.write_text(
        json.dumps({"id": "a", "response": "nope", "rubric": lenient})
        + "\n"
        + json.dumps({"id": "b", "response": "ok"})
        + "\n"
    )
    return str(rubric), str(rows)


@pytest.mark.parametrize(
    ("flag", "mean", "noted"),
    [
        ([], 1.0, True),
        (["--row-rubrics", "allow"], 1.0, False),
        (["--row-rubrics", "ignore"], 0.5, False),
    ],
)
def test_row_rubrics(tmp_path, capsys, flag, mean, noted):
    rubric, rows = rows_with_own_rubric(tmp_path)
    out = io.StringIO()
    assert main(["grade", rubric, "-i", rows, *flag], out=out) == 0
    assert json.loads(out.getvalue())["mean"] == mean
    err = capsys.readouterr().err
    assert ("1 of 2 rows carry their own rubric" in err) is noted


def test_row_rubrics_error(tmp_path, capsys):
    rubric, rows = rows_with_own_rubric(tmp_path)
    assert main(["grade", rubric, "-i", rows, "--row-rubrics", "error"], out=io.StringIO()) == 2
    assert "1 rows carry their own rubric, the first is 'a'" in capsys.readouterr().err


def test_rows_without_their_own_rubric_say_nothing(tmp_path, capsys):
    rubric, _ = rows_with_own_rubric(tmp_path)
    rows = tmp_path / "plain.jsonl"
    rows.write_text(json.dumps({"id": "b", "response": "ok"}) + "\n")
    for flag in ([], ["--row-rubrics", "error"]):
        assert main(["grade", rubric, "-i", str(rows), *flag], out=io.StringIO()) == 0
        assert "own rubric" not in capsys.readouterr().err
