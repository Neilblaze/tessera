import contextlib
import hashlib
import importlib
import json
import random
import re
import warnings

import pytest

from tessera import FunctionJudge, PerCriterion
from tessera.agents import Step, ToolCall, Trajectory, by_agent, render_step
from tessera.agents.blame import STEP_USER, Blamer, blame
from tessera.errors import JudgeError
from tessera.prompts import render
from tessera.tokens import estimate_messages, estimate_tokens, use_estimator

# the package hands out the blame function under the module's name
blame_module = importlib.import_module("tessera.agents.blame")


def failed_run(filler: int = 0) -> Trajectory:
    steps = [
        Step(role="user", content="Book the cheapest flight to Lisbon."),
        Step(role="assistant", agent="planner", content="I will search first."),
        Step(
            role="assistant",
            agent="searcher",
            tool_calls=[ToolCall(name="search", arguments={"to": "LIS"})],
        ),
        Step(role="tool", name="search", content="TP1234 120 EUR, FR88 95 EUR"),
    ]
    steps += [
        Step(role="assistant", agent="planner", content=f"checking option {i} " * 10)
        for i in range(filler)
    ]
    steps += [
        Step(role="assistant", agent="booker", content="Booking TP1234, the cheapest."),
        Step(
            role="assistant",
            agent="booker",
            tool_calls=[ToolCall(name="book", arguments={"f": "TP1234"})],
        ),
        Step(role="tool", name="book", content="confirmed"),
        Step(role="assistant", agent="planner", content="Done."),
    ]
    return Trajectory(steps=steps)


def culprit(run: Trajectory) -> int:
    return next(i for i, s in enumerate(run.steps, 1) if "Booking TP1234" in s.content)


def oracle(run: Trajectory):
    """A judge that knows where the mistake is and answers in the format asked."""
    target = culprit(run)
    calls = []

    def fn(messages):
        content = messages[-1]["content"]
        calls.append(content)
        if "step: the number" in content:
            return f"reason: booked the pricier flight\nstep: {target}\nagent: booker"
        asked = re.search(r"Is step (\d+) the decisive mistake", content)
        if asked:
            return "verdict: YES" if int(asked.group(1)) == target else "verdict: NO"
        halves = re.search(r"Is it in steps (\d+) to (\d+), or in steps (\d+) to (\d+)", content)
        first = int(halves.group(1)) <= target <= int(halves.group(2))
        return f"reason: look there\nanswer: {'FIRST' if first else 'SECOND'}"

    return FunctionJudge(fn), calls


@pytest.mark.parametrize("method", ["all_at_once", "step_by_step", "binary_search"])
async def test_methods_find_the_mistake(method):
    run = failed_run()
    judge, _ = oracle(run)
    found = await blame(run, judge, method=method, expected="FR88 at 95 EUR")
    assert found.step == culprit(run)
    assert found.agent == "booker"
    assert found.method == method


async def test_binary_search_is_cheap_on_long_runs():
    run = failed_run(filler=40)
    judge, calls = oracle(run)
    found = await Blamer(PerCriterion(judge, context_window=2048)).blame(run)
    assert found.method == "binary_search"
    assert found.step == culprit(run)
    assert len(calls) <= 7


async def test_auto_uses_one_call_when_it_fits():
    run = failed_run()
    judge, calls = oracle(run)
    found = await blame(run, judge)
    assert found.method == "all_at_once"
    assert len(calls) == 1
    assert found.reason == "booked the pricier flight"


async def test_tool_steps_move_to_the_agent_step():
    run = failed_run()
    judge = FunctionJudge(lambda m: "step: 4\nagent: none")
    found = await blame(run, judge, method="all_at_once")
    assert found.step == 3
    assert found.agent == "searcher"


async def test_no_agent_steps():
    found = await blame(Trajectory(steps=[Step(role="user", content="hi")]), FunctionJudge(str))
    assert found.step is None
    assert found.calls == 0


# ---------------------------------------------------------------------------
# bounded prompts, unknown answers, hybrid and top_k


@contextlib.contextmanager
def quiet():
    """Fails on any warning, since no setting of ``bounded`` gives one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def long_run(n: int = 800) -> Trajectory:
    """A user message then ``n`` steps, agent turns on even steps and tool results on odd."""
    steps = [Step(role="user", content="Settle the March refunds.")]
    for i in range(2, n + 2):
        if i % 2 == 0:
            steps.append(
                Step(role="assistant", agent="worker", content=f"checking refund {i} " * 8)
            )
        else:
            steps.append(Step(role="tool", name="lookup", content=f"refund {i} looks fine " * 6))
    return Trajectory(steps=steps)


def window_oracle(target: int):
    """Knows the mistake is at ``target`` and answers every blame question, windows too."""
    sent = []

    def fn(messages):
        sent.append(messages)
        content = messages[-1]["content"]
        if "step: the number" in content:
            return f"reason: there\nstep: {target}\nagent: none"
        window = re.search(r"Is the decisive mistake one of steps (\d+) to (\d+)\?", content)
        if window:
            inside = int(window.group(1)) <= target <= int(window.group(2))
            return f"reason: looked\nverdict: {'YES' if inside else 'NO'}"
        asked = re.search(r"Is step (\d+) the decisive mistake", content)
        if asked:
            return "verdict: YES" if int(asked.group(1)) == target else "verdict: NO"
        halves = re.search(r"Is it in steps (\d+) to (\d+), or in steps (\d+) to (\d+)", content)
        first = int(halves.group(1)) <= target <= int(halves.group(2))
        return f"reason: look there\nanswer: {'FIRST' if first else 'SECOND'}"

    return FunctionJudge(fn), sent


@pytest.mark.parametrize("target", [4, 500, 800])
@pytest.mark.parametrize("method", ["auto", "all_at_once", "binary_search"])
async def test_bounded_prompts_fit_the_window(target, method):
    run = long_run()
    judge, sent = window_oracle(target)
    grader = PerCriterion(judge, context_window=4096)
    found = await Blamer(grader, bounded=True).blame(run, method=method)
    assert max(estimate_messages(m) for m in sent) <= grader.budget().prompt_tokens
    assert found.step == target
    assert found.candidates == (target,)
    assert not found.guessed
    assert found.calls < 40


async def test_blame_is_bounded_by_default():
    judge = FunctionJudge(str)
    assert Blamer(judge).bounded is True
    assert Blamer(judge, bounded=None).bounded is True
    assert Blamer(judge, bounded=False).bounded is False
    run = long_run()
    for options in ({}, {"bounded": None}):
        judge, sent = window_oracle(500)
        grader = PerCriterion(judge, context_window=4096)
        found = await blame(run, grader, **options)
        assert max(estimate_messages(m) for m in sent) <= grader.budget().prompt_tokens
        assert found.step == 500


async def test_unbounded_prompts_overflow_as_0_4_did():
    run = long_run()
    judge, sent = window_oracle(500)
    grader = PerCriterion(judge, context_window=4096)
    with quiet():
        found = await Blamer(grader, bounded=False).blame(run)
    assert found.method == "binary_search"
    assert found.step == 500
    assert max(estimate_messages(m) for m in sent) > grader.budget().prompt_tokens


async def test_no_setting_warns():
    with quiet():
        for options in ({}, {"bounded": None}, {"bounded": True}, {"bounded": False}):
            judge, _ = window_oracle(500)
            await Blamer(PerCriterion(judge, context_window=4096), **options).blame(long_run())
            run = failed_run(filler=40)
            judge, _ = oracle(run)
            await Blamer(PerCriterion(judge, context_window=2048), **options).blame(run)


@pytest.mark.parametrize("method", ["auto", "all_at_once", "step_by_step", "binary_search"])
async def test_runs_that_fit_send_the_same_prompts_bounded(method):
    run = failed_run(filler=40)
    prompts = []
    for options in ({}, {"bounded": None}, {"bounded": True}, {"bounded": False}):
        judge, calls = oracle(run)
        await Blamer(PerCriterion(judge, context_window=2048), **options).blame(run, method=method)
        prompts.append(calls)
    assert prompts[0] == prompts[1] == prompts[2] == prompts[3]


async def test_bounded_needs_some_room():
    judge, _ = window_oracle(500)
    blamer = Blamer(PerCriterion(judge, context_window=400), bounded=True)
    with pytest.raises(ValueError, match="too small"):
        await blamer.blame(long_run(), method="binary_search")


async def test_bounded_with_no_window_singled_out():
    judge = FunctionJudge(lambda m: "reason: no\nverdict: NO")
    found = await Blamer(PerCriterion(judge, context_window=4096), bounded=True).blame(
        long_run(), method="all_at_once"
    )
    assert found.step is None
    assert found.reason == "no part of the run was singled out"
    assert not found.unknown
    assert found.asked == found.answered > 1


def dead(messages):
    raise JudgeError("server down")


@pytest.mark.parametrize("method", ["all_at_once", "step_by_step", "binary_search", "hybrid"])
async def test_a_dead_judge_is_unknown(method):
    found = await blame(failed_run(), FunctionJudge(dead), method=method)
    assert found.step is None
    assert found.unknown
    assert found.guessed
    assert found.answered == 0
    assert found.asked >= 1


async def test_bounded_dead_judge_is_unknown():
    blamer = Blamer(PerCriterion(FunctionJudge(dead), context_window=4096), bounded=True)
    found = await blamer.blame(long_run(), method="binary_search")
    assert found.step is None
    assert found.unknown
    assert found.reason == "could not read an answer"


async def test_binary_search_marks_guessed_halvings():
    run = failed_run(filler=20)
    replies = iter(["reason: early\nanswer: FIRST"])

    def fn(messages):
        reply = next(replies, None)
        if reply is None:
            raise JudgeError("server down")
        return reply

    found = await blame(run, FunctionJudge(fn), method="binary_search")
    assert found.step is not None
    assert found.answered == 1
    assert found.asked > 1
    assert found.guessed
    assert not found.unknown


async def test_a_clean_answer_is_neither_unknown_nor_guessed():
    run = failed_run()
    judge, _ = oracle(run)
    found = await blame(run, judge, method="step_by_step")
    assert (found.unknown, found.guessed) == (False, False)
    assert found.asked == found.answered == found.calls


async def test_hybrid_walks_the_named_agents_steps():
    run = failed_run(filler=10)
    target = culprit(run)
    judge, calls = oracle(run)
    found = await blame(run, judge, method="hybrid")
    assert found.step == target
    assert found.agent == "booker"
    assert found.method == "hybrid"
    assert found.candidates == (target,)
    walked = len(calls)
    judge, calls = oracle(run)
    assert (await blame(run, judge, method="step_by_step")).step == target
    assert walked < len(calls)


async def test_hybrid_without_an_agent_walks_every_step():
    run = Trajectory(steps=[s.model_copy(update={"agent": None}) for s in failed_run().steps])
    target = culprit(run)
    asked = []

    def fn(messages):
        content = messages[-1]["content"]
        if "step: the number" in content:
            return "reason: somewhere\nstep: 2\nagent: none"
        step = int(re.search(r"Is step (\d+) the", content).group(1))
        asked.append(step)
        return "verdict: YES" if step == target else "verdict: NO"

    found = await blame(run, FunctionJudge(fn), method="hybrid")
    assert asked == [2, 3, target]
    assert found.step == target
    assert found.candidates == (target, 2)


async def test_hybrid_keeps_the_all_at_once_step_when_no_step_is_confirmed():
    run = failed_run()

    def fn(messages):
        if "step: the number" in messages[-1]["content"]:
            return "reason: that booking\nstep: 5\nagent: booker"
        return "verdict: NO"

    found = await blame(run, FunctionJudge(fn), method="hybrid")
    assert found.step == 5
    assert found.reason == "that booking"
    assert found.candidates == (5,)
    assert found.calls == 3


async def test_top_k_keeps_asking():
    run = failed_run(filler=6)
    yes = {3, 6, 8, 9}

    def fn(messages):
        step = int(re.search(r"Is step (\d+) the", messages[-1]["content"]).group(1))
        return "reason: hmm\nverdict: YES" if step in yes else "verdict: NO"

    found = await blame(run, FunctionJudge(fn), method="step_by_step", top_k=3)
    assert found.step == 3
    assert found.candidates == (3, 6, 8)
    one = await blame(run, FunctionJudge(fn), method="step_by_step")
    assert one.candidates == (3,)
    assert one.calls == 2
    with pytest.raises(ValueError, match="top_k"):
        await blame(run, FunctionJudge(fn), method="step_by_step", top_k=0)


async def test_context_steps_are_shown_but_never_blamed():
    run = failed_run(filler=3)
    part = by_agent(run, "booker", context=2)
    kept = [s for s in part.steps if s.metadata.get("context_only")]
    assert [s.agent for s in kept] == ["planner", "planner"]
    asked = []

    def fn(messages):
        content = messages[-1]["content"]
        asked.append(int(re.search(r"Is step (\d+) the", content).group(1)))
        assert "checking option 2" in content
        return "verdict: NO"

    await blame(part, FunctionJudge(fn), method="step_by_step")
    assert [part.steps[i - 1].agent for i in asked] == ["booker", "booker"]


# ---------------------------------------------------------------------------
# the faster step by step walk sends the prompts the old one did


def old_step_by_step(blamer: Blamer, run: Trajectory, failure: str | None) -> list[str]:
    """The loop 0.4.1 ran, kept here to check the new one against."""
    candidates = [i for i, s in enumerate(run.steps, 1) if s.role == "assistant"]
    context = blamer._context(run, failure, None)
    shown = [i for i, s in enumerate(run.steps, 1) if s.role != "system"]
    out = []
    for step in candidates:
        visible = [i for i in shown if i <= step]
        room = blamer._room(STEP_USER, context, step=str(step))
        while len(visible) > 1 and estimate_tokens(blamer._render(run, visible, 10**9)) > room:
            visible = visible[1:]
        text = blamer._render(run, visible, room)
        out.append(render(STEP_USER, context=context, transcript=text, step=str(step)))
    return out


def random_run(
    rng: random.Random, n: int, sizes: tuple[int, ...] = (1, 5, 20, 80, 300)
) -> Trajectory:
    words = ["refund", "order", "4417", "ch_2", '{"id": 7}', "def f(x):", "ok", "Ünïcode"]
    steps = [Step(role="user", content="Refund the duplicate charge on order 4417.")]
    for _ in range(n):
        role = rng.choice(["assistant", "assistant", "tool", "system", "user"])
        text = " ".join(rng.choice(words) for _ in range(rng.choice(sizes)))
        if role == "assistant":
            calls = [ToolCall(name="refund", arguments={"id": rng.randint(1, 99)})]
            agent = rng.choice([None, "triage", "billing"])
            steps.append(
                Step(role=role, agent=agent, content=text, tool_calls=calls[: rng.randint(0, 1)])
            )
        else:
            steps.append(Step(role=role, content=text))
    return Trajectory(steps=steps)


@pytest.mark.parametrize("estimator", ["v1", "v2"])
async def test_step_by_step_prompts_are_unchanged(estimator):
    rng = random.Random(f"walk-{estimator}")
    before = use_estimator(estimator)
    # the old loop is slow, more so under v2, so the one long run, past step 100, has
    # short steps
    count = 24 if estimator == "v1" else 12
    sizes = [(n, (1, 5, 20, 80, 200)) for n in (rng.randint(3, 24) for _ in range(count))]
    try:
        for n, size in [*sizes, (110, (1, 3, 8))]:
            run = random_run(rng, n, size)
            failure = rng.choice([None, "it refunded the wrong charge"])
            sent: list[str] = []

            def fn(messages, sent=sent):
                sent.append(messages[-1]["content"])
                return "verdict: NO"

            # the smallest leaves less room than one long step needs, so it gets cut too
            window = rng.choice([560, 700, 900, 1500, 4096])
            blamer = Blamer(PerCriterion(FunctionJudge(fn), context_window=window))
            await blamer.blame(run, method="step_by_step", failure=failure)
            assert sent == old_step_by_step(blamer, run, failure)
    finally:
        use_estimator(before)


async def test_step_by_step_renders_each_step_about_once(monkeypatch):
    rendered = []

    def counting(index, step, max_tokens=300):
        rendered.append(index)
        return render_step(index, step, max_tokens)

    monkeypatch.setattr(blame_module, "render_step", counting)
    run = long_run(400)
    judge = FunctionJudge(lambda m: "verdict: NO")
    found = await Blamer(PerCriterion(judge, context_window=4096)).blame(run, method="step_by_step")
    assert found.step is None
    assert found.asked == 200
    assert len(rendered) <= 2 * len(run.steps)


# ---------------------------------------------------------------------------
# a step too big to show, which only bounded cuts


def big_step_run(steps: int = 4, words: int = 4000) -> Trajectory:
    """Agent steps whose tool calls carry a long argument, which render_step never cuts."""
    out = [Step(role="user", content="Write the report file")]
    for i in range(steps):
        call = ToolCall(name="write_file", arguments={"path": f"p{i}.md", "body": "word " * words})
        out.append(Step(role="assistant", content=f"writing part {i}", tool_calls=[call]))
        out.append(Step(role="tool", name="write_file", content="ok"))
    return Trajectory(task="Write the report", steps=out)


def recording(reply: str = "reason: r\nverdict: NO"):
    sent: list[list] = []

    def fn(messages):
        sent.append(messages)
        content = messages[-1]["content"]
        if "step: the number" in content:
            return "reason: r\nstep: 4\nagent: none"
        if "FIRST or SECOND" in content:
            return "reason: r\nanswer: FIRST"
        return reply

    return FunctionJudge(fn), sent


async def test_step_by_step_with_a_step_too_big():
    run = big_step_run()
    sent: dict[object, list] = {}
    with quiet():
        for bounded in ("default", None, True, False):
            judge, sent[bounded] = recording()
            grader = PerCriterion(judge, context_window=4096)
            options = {} if bounded == "default" else {"bounded": bounded}
            await Blamer(grader, **options).blame(run, method="step_by_step")
    budget = grader.budget().prompt_tokens
    sizes = {b: [estimate_messages(m) for m in sent[b]] for b in sent}
    # the default cuts each big step so every prompt fits, and keeps the step's header
    assert sent["default"] == sent[None] == sent[True]
    assert max(sizes["default"]) <= budget
    for messages in sent["default"]:
        asked = re.search(r"Is step (\d+) the", messages[-1]["content"]).group(1)
        assert f"[{asked}] assistant: writing part" in messages[-1]["content"]
    # false sends the 0.4 prompts, too big
    assert max(sizes[False]) > budget
    assert sent[False] != sent["default"]
    blamer = Blamer(PerCriterion(FunctionJudge(str), context_window=4096), bounded=False)
    assert [m[-1]["content"] for m in sent[False]] == old_step_by_step(blamer, run, None)


@pytest.mark.parametrize("estimator", ["v1", "v2"])
@pytest.mark.parametrize(
    "method", ["auto", "all_at_once", "step_by_step", "binary_search", "hybrid"]
)
async def test_bounded_fits_a_step_too_big_for_any_method(method, estimator):
    before = use_estimator(estimator)
    try:
        judge, sent = recording("reason: r\nverdict: YES")
        grader = PerCriterion(judge, context_window=4096)
        found = await Blamer(grader, bounded=True).blame(big_step_run(8), method=method)
        assert max(estimate_messages(m) for m in sent) <= grader.budget().prompt_tokens
        assert found.step is not None
    finally:
        use_estimator(before)


def billing_run() -> Trajectory:
    steps = [Step(role="user", content="Refund the duplicate charge.")]
    for i in range(4):
        call = ToolCall(name="lookup", arguments={"q": "x" * 400})
        steps.append(
            Step(
                role="assistant",
                agent="billing",
                content=f"step {i} " + "word " * 300,
                tool_calls=[call],
            )
        )
        steps.append(Step(role="tool", name="lookup", content="result " * 300))
    return Trajectory(steps=steps)


@pytest.mark.parametrize("method", ["all_at_once", "step_by_step", "binary_search", "hybrid"])
async def test_bounded_with_a_long_failure(method):
    failure = "the refund went to the wrong card " * 50
    judge, sent = recording()
    grader = PerCriterion(judge, context_window=1024)
    await Blamer(grader, bounded=True).blame(billing_run(), method=method, failure=failure)
    assert sent
    assert max(estimate_messages(m) for m in sent) <= grader.budget().prompt_tokens
    # a failure that fills the window leaves no room to show any of the run
    judge, sent = recording()
    blamer = Blamer(PerCriterion(judge, context_window=1024), bounded=True)
    with pytest.raises(ValueError, match="too small to show any part of the run"):
        await blamer.blame(billing_run(), method=method, failure=failure * 2)
    assert not sent


async def test_bounded_never_sends_a_prompt_too_big(monkeypatch):
    # should a prompt slip past the cutting, the last check still stops it
    judge, sent = recording()
    blamer = Blamer(PerCriterion(judge, context_window=4096), bounded=True)
    monkeypatch.setattr(blamer, "_user", lambda *args, **slots: "word " * 20000, raising=False)
    with pytest.raises(ValueError, match="too small for a blame prompt"):
        await blamer.blame(failed_run(), method="step_by_step")
    assert not sent


def random_big_run(rng: random.Random, n: int) -> Trajectory:
    run = random_run(rng, n)
    steps = []
    for step in run.steps:
        if step.role == "assistant" and rng.random() < 0.3:
            body = " ".join(rng.choice(["def f(x):", "ok", "4417", "Ünïcode"]) for _ in range(900))
            step = step.model_copy(
                update={"tool_calls": [ToolCall(name="write_file", arguments={"body": body})]}
            )
        if step.role == "assistant" and rng.random() < 0.1:
            step = step.model_copy(update={"error": "trace " * rng.randint(300, 1500)})
        steps.append(step)
    return Trajectory(steps=steps, task=rng.choice([None, "Refund it", "long task " * 60]))


@pytest.mark.parametrize("estimator", ["v1", "v2"])
async def test_bounded_prompts_always_fit(estimator):
    rng = random.Random(f"bounded-{estimator}")
    before = use_estimator(estimator)
    try:
        for _ in range(30):
            run = random_big_run(rng, rng.choice([3, 8, 20]))
            failure = rng.choice([None, "it refunded the wrong charge", "bad " * 200])
            method = rng.choice(["auto", "all_at_once", "step_by_step", "binary_search", "hybrid"])
            window = rng.choice([700, 1024, 2048, 4096])
            judge, sent = recording(rng.choice(["verdict: NO", "verdict: YES"]))
            grader = PerCriterion(judge, context_window=window)
            blamer = Blamer(grader, max_step_tokens=rng.choice([60, 250]), bounded=True)
            try:
                await blamer.blame(run, method=method, failure=failure)
            except ValueError as exc:
                assert "too small" in str(exc)
            budget = grader.budget().prompt_tokens
            assert all(estimate_messages(m) <= budget for m in sent), (method, window)
    finally:
        use_estimator(before)


# ---------------------------------------------------------------------------
# what blame sends, pinned to tessera 0.4.2

METHODS = ["auto", "all_at_once", "step_by_step", "binary_search", "hybrid"]


async def sent_for(estimator: str, name: str, method: str, **options) -> list:
    """Step, method, calls, the biggest prompt and a digest of the prompts, on a long run."""
    before = use_estimator(estimator)
    try:
        if name == "long":
            run, (judge, sent) = long_run(240), window_oracle(120)
        else:
            run, (judge, sent) = big_step_run(6), recording("reason: r\nverdict: YES")
        grader = PerCriterion(judge, context_window=4096)
        found = await Blamer(grader, **options).blame(run, method=method, failure="went wrong")
        biggest = max(estimate_messages(m) for m in sent)
    finally:
        use_estimator(before)
    raw = json.dumps([m[-1]["content"] for m in sent], ensure_ascii=False)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return [found.step, found.method, found.calls, biggest, digest]


# what tessera 0.4.2 sent with bounded left out
UNBOUNDED_042 = {
    ("v1", "long", "auto"): [120, "binary_search", 6, 7927, "3d52bdba8bb44293"],
    ("v1", "long", "all_at_once"): [120, "all_at_once", 1, 7964, "fbb129ffbceee2af"],
    ("v1", "long", "step_by_step"): [120, "step_by_step", 60, 3484, "f4257eb7949f8291"],
    ("v1", "long", "binary_search"): [120, "binary_search", 6, 7927, "3d52bdba8bb44293"],
    ("v1", "long", "hybrid"): [120, "hybrid", 61, 7964, "8f272a2d7db27f60"],
    ("v1", "big", "auto"): [2, "binary_search", 3, 32711, "8623f2c808efc4ef"],
    ("v1", "big", "all_at_once"): [4, "all_at_once", 1, 32723, "c91f05eb35b5c681"],
    ("v1", "big", "step_by_step"): [2, "step_by_step", 1, 5560, "b1cf30fe71dda349"],
    ("v1", "big", "binary_search"): [2, "binary_search", 3, 32711, "8623f2c808efc4ef"],
    ("v1", "big", "hybrid"): [2, "hybrid", 2, 32723, "c12c9fe25d39629e"],
    ("v2", "long", "auto"): [120, "binary_search", 6, 9286, "cd7a095aa05facd7"],
    ("v2", "long", "all_at_once"): [120, "all_at_once", 1, 9311, "e8584c6272734996"],
    ("v2", "long", "step_by_step"): [120, "step_by_step", 60, 3484, "fb5866d844de99d1"],
    ("v2", "long", "binary_search"): [120, "binary_search", 6, 9286, "cd7a095aa05facd7"],
    ("v2", "long", "hybrid"): [120, "hybrid", 61, 9311, "4665a807bba103ca"],
    ("v2", "big", "auto"): [2, "binary_search", 3, 24431, "8623f2c808efc4ef"],
    ("v2", "big", "all_at_once"): [4, "all_at_once", 1, 24436, "c91f05eb35b5c681"],
    ("v2", "big", "step_by_step"): [2, "step_by_step", 1, 4187, "b1cf30fe71dda349"],
    ("v2", "big", "binary_search"): [2, "binary_search", 3, 24431, "8623f2c808efc4ef"],
    ("v2", "big", "hybrid"): [2, "hybrid", 2, 24436, "c12c9fe25d39629e"],
}
# what tessera 0.4.2 sent with bounded=True
BOUNDED_042 = {
    ("v1", "long", "auto"): [120, "binary_search", 7, 3368, "7f69c2e6cf676870"],
    ("v1", "long", "all_at_once"): [120, "all_at_once", 3, 3379, "add5f5c35a214503"],
    ("v1", "long", "step_by_step"): [120, "step_by_step", 60, 3484, "f4257eb7949f8291"],
    ("v1", "long", "binary_search"): [120, "binary_search", 7, 3368, "7f69c2e6cf676870"],
    ("v1", "long", "hybrid"): [120, "hybrid", 63, 3484, "0b99e0bb820366c2"],
    ("v1", "big", "auto"): [2, "binary_search", 1, 3485, "74afc3895ccc6a59"],
    ("v1", "big", "all_at_once"): [2, "all_at_once", 2, 3485, "a0b975abfb75903a"],
    ("v1", "big", "step_by_step"): [2, "step_by_step", 1, 3484, "a743208eaed2687b"],
    ("v1", "big", "binary_search"): [2, "binary_search", 1, 3485, "74afc3895ccc6a59"],
    ("v1", "big", "hybrid"): [2, "hybrid", 3, 3485, "67bbfc9bcaf3c7c6"],
    ("v2", "long", "auto"): [120, "binary_search", 7, 3387, "1a244f2ed5ac498e"],
    ("v2", "long", "all_at_once"): [120, "all_at_once", 4, 3413, "c9d983c6b7e0ca3a"],
    ("v2", "long", "step_by_step"): [120, "step_by_step", 60, 3484, "fb5866d844de99d1"],
    ("v2", "long", "binary_search"): [120, "binary_search", 7, 3387, "1a244f2ed5ac498e"],
    ("v2", "long", "hybrid"): [120, "hybrid", 64, 3484, "ee615d576a2bffb6"],
    ("v2", "big", "auto"): [2, "binary_search", 1, 3486, "34af2288cd3cbf82"],
    ("v2", "big", "all_at_once"): [2, "all_at_once", 2, 3486, "a7298729704ce18a"],
    ("v2", "big", "step_by_step"): [2, "step_by_step", 1, 3486, "1a37ec74a22cdd90"],
    ("v2", "big", "binary_search"): [2, "binary_search", 1, 3486, "34af2288cd3cbf82"],
    ("v2", "big", "hybrid"): [2, "hybrid", 3, 3486, "407e983c86cda0b1"],
}


@pytest.mark.parametrize("key", sorted(UNBOUNDED_042), ids="/".join)
async def test_bounded_false_sends_what_0_4_2_sent(key):
    with quiet():
        assert await sent_for(*key, bounded=False) == UNBOUNDED_042[key]


@pytest.mark.parametrize("key", sorted(BOUNDED_042), ids="/".join)
async def test_the_default_sends_what_bounded_did_in_0_4_2(key):
    with quiet():
        assert await sent_for(*key) == BOUNDED_042[key]
