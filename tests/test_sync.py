import asyncio

import httpx

from tessera import FunctionJudge, OpenAICompatible, PerCriterion, Rubric
from tessera._sync import run_sync

RUBRIC = Rubric(["Says hello"])


def test_grade_sync_from_plain_code():
    result = RUBRIC.grade_sync("hello", judge=FunctionJudge(lambda m: "verdict: YES"))
    assert result.score == 1.0


def test_grade_sync_inside_a_running_loop():
    # what a notebook cell looks like, a loop is already running in this thread
    async def cell():
        return RUBRIC.grade_sync("hi", judge=FunctionJudge(lambda m: "verdict: NO"))

    assert asyncio.run(cell()).score == 0.0


def test_errors_cross_the_thread():
    def boom(messages):
        raise RuntimeError("judge exploded")

    async def cell():
        return run_sync(PerCriterion(FunctionJudge(boom)).grade(RUBRIC, "x"))

    try:
        asyncio.run(cell())
    except RuntimeError as exc:
        assert "exploded" in str(exc)
    else:
        raise AssertionError("expected the error to propagate")


def test_http_judge_survives_repeated_sync_calls():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "verdict: YES"}}]})

    judge = OpenAICompatible("m", transport=httpx.MockTransport(handler))
    grader = PerCriterion(judge)
    # each call makes a fresh loop, the client has to follow it
    assert grader.grade_sync(RUBRIC, "hello").score == 1.0
    assert grader.grade_sync(RUBRIC, "hello again").score == 1.0


def test_usage_is_counted_inside_a_running_loop():
    from tessera.observe import track_usage

    # a notebook grades on a helper thread, its calls still count toward the block
    async def cell():
        with track_usage() as usage:
            RUBRIC.grade_sync("hi", judge=FunctionJudge(lambda m: "verdict: YES"))
        return usage.calls

    assert asyncio.run(cell()) == 1
