import asyncio
import json
import math
import re
from contextlib import aclosing

import pytest

from tessera import Completion, Criterion, FunctionJudge, PerCriterion, Rubric
from tessera.errors import GradingError, TesseraError
from tessera.runner import Report, Sample, evaluate, load_samples, stream


def judge_says_yes_when(word: str) -> FunctionJudge:
    def fn(messages):
        content = messages[-1]["content"]
        response = content.split("<response>")[1].split("</response>")[0]
        return "verdict: YES" if word in response else "verdict: NO"

    return FunctionJudge(fn)


RUBRIC = Rubric([Criterion("Mentions tea", weight=3), Criterion("Mentions cake", weight=1)])
RUBRIC_ONE = Rubric(["Says something"])


async def test_evaluate_shared_rubric():
    samples = [
        Sample(id="a", response="tea and cake"),
        Sample(id="b", response="just tea"),
        {"id": "c", "response": "nothing", "tag": "x"},
    ]

    def fn(messages):
        content = messages[-1]["content"]
        response = content.split("<response>")[1].split("</response>")[0]
        criterion = content.split("<criterion>")[1]
        word = "tea" if "tea" in criterion else "cake"
        return "verdict: YES" if word in response else "verdict: NO"

    report = await evaluate(samples, PerCriterion(FunctionJudge(fn)), rubric=RUBRIC)
    assert [s.score for s in report.samples] == [1.0, 0.75, 0.0]
    assert report.mean == pytest.approx(1.75 / 3)
    assert report.samples[2].metadata == {"tag": "x"}
    rates = report.criterion_rates()
    assert rates[RUBRIC[0].id] == pytest.approx(2 / 3)
    assert rates[RUBRIC[1].id] == pytest.approx(1 / 3)


async def test_per_sample_rubrics():
    samples = [
        Sample(id="1", response="tea", rubric=Rubric(["Mentions tea"])),
        Sample(id="2", response="coffee", rubric=Rubric(["Mentions coffee"])),
    ]
    report = await evaluate(samples, PerCriterion(FunctionJudge(lambda m: "verdict: YES")))
    assert report.mean == 1.0


async def test_missing_rubric_is_an_error():
    with pytest.raises(ValueError, match="no rubric"):
        await evaluate([Sample(id="1", response="x")], PerCriterion(FunctionJudge(str)))


async def test_failed_samples_are_kept():
    grader = PerCriterion(FunctionJudge(lambda m: "???"), retries=0, on_error="raise")
    report = await evaluate([Sample(id="1", response="x")], grader, rubric=RUBRIC)
    assert report.samples[0].score is None
    assert "not graded" in report.samples[0].error
    assert math.isnan(report.mean)
    assert report.summary()["failed"] == 1
    with pytest.raises(GradingError):
        await evaluate([Sample(id="1", response="x")], grader, rubric=RUBRIC, fail_fast=True)


async def test_callback_and_jsonl_round_trip(tmp_path):
    path = tmp_path / "in.jsonl"
    rows = [
        {"id": "q1", "answer": "tea", "rubric": {"criteria": ["Mentions tea"]}},
        {"id": "q2", "answer": "cake", "rubric": {"criteria": ["Mentions tea"]}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    samples = load_samples(path, response_key="answer")
    seen = []
    report = await evaluate(
        samples, PerCriterion(judge_says_yes_when("tea")), on_result=seen.append
    )
    assert sorted(s.id for s in seen) == ["q1", "q2"]
    out = tmp_path / "out.jsonl"
    report.to_jsonl(out)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["score"] for line in lines] == [1.0, 0.0]
    again = Report(samples=[json.loads(x) for x in out.read_text().splitlines()])
    assert again.mean == 0.5


def test_bad_jsonl_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"response": "ok"}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        load_samples(path)


class SlowJudge:
    """Answers YES after a delay read from the response, and records what is in flight."""

    name = "slow"

    def __init__(self):
        self.live = 0
        self.peak = 0
        self.started = []

    async def complete(self, messages, **options):
        content = messages[-1]["content"]
        delay = float(re.search(r"wait (\d+\.?\d*)", content).group(1))
        self.started.append(delay)
        self.live += 1
        self.peak = max(self.peak, self.live)
        try:
            await asyncio.sleep(delay)
        finally:
            self.live -= 1
        return Completion(text="verdict: YES", model="slow")


def slow_samples(*delays):
    return [{"id": f"s{i}", "response": f"wait {d}"} for i, d in enumerate(delays)]


async def test_stream_yields_in_finishing_order():
    judge = SlowJudge()
    grader = PerCriterion(judge, concurrency=1)
    found = [
        r.id
        async for r in stream(slow_samples(0.05, 0.0, 0.02), grader, rubric=RUBRIC_ONE, parallel=3)
    ]
    assert found == ["s1", "s2", "s0"]


async def test_evaluate_keeps_input_order_and_bounds_parallel():
    judge = SlowJudge()
    seen = []
    report = await evaluate(
        slow_samples(0.03, 0.0, 0.02, 0.0, 0.01),
        PerCriterion(judge, concurrency=1),
        rubric=RUBRIC_ONE,
        parallel=2,
        on_result=lambda r: seen.append(r.id),
    )
    assert [s.id for s in report.samples] == ["s0", "s1", "s2", "s3", "s4"]
    assert seen != [s.id for s in report.samples]
    assert judge.peak == 2


async def test_closing_the_stream_cancels_the_rest():
    judge = SlowJudge()
    grader = PerCriterion(judge, concurrency=1)
    async with aclosing(
        stream(slow_samples(0.0, 5, 5, 5), grader, rubric=RUBRIC_ONE, parallel=2)
    ) as results:
        first = await anext(results)
    assert first.id == "s0"
    await asyncio.sleep(0)
    assert judge.live == 0
    assert len(judge.started) == 2


async def test_fail_fast_stops_the_stream():
    grader = PerCriterion(FunctionJudge(lambda m: "nonsense"), retries=0, on_error="raise")
    with pytest.raises(TesseraError):
        async for _ in stream(
            [{"id": "a", "response": "x"}], grader, rubric=RUBRIC_ONE, fail_fast=True
        ):
            pass
    assert [r async for r in stream([], grader, rubric=RUBRIC_ONE)] == []
