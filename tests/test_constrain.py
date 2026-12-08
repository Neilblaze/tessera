import json
import logging

import httpx
import pytest

from tessera import (
    Batched,
    Criterion,
    FunctionJudge,
    Holistic,
    Jury,
    PerCriterion,
    Rubric,
    Scale,
    Verdict,
    compare,
    prompts,
)
from tessera import constrain as constraining
from tessera.cache import Cache, CachedJudge
from tessera.cli import build_parser, make_grader
from tessera.errors import ContextLengthError, JudgeError
from tessera.judges import Ollama, OpenAICompatible
from tessera.manifest import describe_grader
from tessera.pairwise import _read_pick
from tessera.parsing import parse_batch, parse_score, parse_verdict


@pytest.fixture(autouse=True)
def fresh_memory():
    constraining.forget_refusals()
    yield
    constraining.forget_refusals()


def scripted(*replies):
    """Replies in turn, and keeps every call's messages and options."""
    calls = []
    queue = list(replies)

    def fn(messages, **options):
        calls.append((messages, options))
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    return FunctionJudge(fn), calls


VERDICT = '{"reason": "it gives them", "verdict": "YES"}'


# ---------------------------------------------------------------------------
# the schemas, and the parsers reading what they allow


def test_the_parsers_read_the_json_each_schema_allows():
    assert parse_verdict(VERDICT).label == "yes"
    assert parse_verdict('{"reason": "no dose", "verdict": "NA"}').label == "na"
    assert parse_verdict('{"reason": "r", "verdict": "NO"}').reason == "r"
    found = parse_score('{"reason": "fine", "score": 4}', 1, 5)
    assert found.value == 4 and found.reason == "fine"
    batch = parse_batch(
        '{"C2": {"reason": "a, b", "verdict": "NO"}, "C3": {"reason": "c", "verdict": "YES"}}', 3
    )
    assert {i: v.label for i, v in batch.items()} == {1: "no", 2: "yes"}
    pick = _read_pick('{"reason": "shorter", "winner": "B"}')
    assert pick.winner == "b" and pick.reason == "shorter"
    assert _read_pick('{"reason": "same", "winner": "TIE"}').winner == "tie"
    # anything else is read as before
    assert _read_pick("reason: x\nwinner: A").winner == "a"


def test_schemas_for_each_answer():
    plain = constraining.verdict(Criterion("x"))
    assert plain.schema["properties"]["verdict"]["enum"] == ["YES", "NO"]
    assert plain.schema["required"] == ["reason", "verdict"]
    assert plain.schema["additionalProperties"] is False
    assert '"YES" or "NO"' in plain.repair
    maybe = constraining.verdict(Criterion("x", allow_na=True))
    assert maybe.schema["properties"]["verdict"]["enum"] == ["YES", "NO", "NA"]
    assert '"YES", "NO" or "NA"' in maybe.repair
    scored = constraining.score(1, 5)
    assert scored.schema["properties"]["score"] == {"type": "integer", "minimum": 1, "maximum": 5}
    assert "from 1 to 5" in scored.repair
    chunk = [Criterion("a"), Criterion("b", allow_na=True), Criterion("c")]
    batch = constraining.batch(chunk, [1, 2])
    assert batch.schema["required"] == ["C2", "C3"]
    assert batch.schema["properties"]["C2"]["properties"]["verdict"]["enum"] == ["YES", "NO", "NA"]
    assert "C2 and C3" in batch.repair
    assert constraining.pick().schema["properties"]["winner"]["enum"] == ["A", "B", "TIE"]


def test_only_repair_is_a_mode():
    with pytest.raises(ValueError, match="constrain should be repair or None"):
        PerCriterion("ollama:qwen3:4b", constrain="always")


# ---------------------------------------------------------------------------
# the grader loop


async def test_the_first_ask_is_never_constrained():
    fn, calls = scripted("hmm", VERDICT)
    grader = PerCriterion(fn, constrain="repair")
    result = await grader.grade(Rubric(["Gives the steps"]), "x")
    found = result.criteria[0]
    assert found.verdict is Verdict.MET and found.reason == "it gives them"
    assert found.attempts == 2
    (first, first_options), (second, second_options) = calls
    assert "schema" not in first_options
    assert second_options["schema"]["properties"]["verdict"]["enum"] == ["YES", "NO"]
    assert first == second[:-2]
    assert second[-2] == {"role": "assistant", "content": "hmm"}
    assert second[-1]["content"].startswith("I could not find a verdict in that reply.")


async def test_a_reply_read_at_once_sends_no_schema():
    fn, calls = scripted("verdict: NO")
    result = await PerCriterion(fn, constrain="repair").grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.UNMET
    assert len(calls) == 1 and "schema" not in calls[0][1]


async def test_each_repair_carries_the_schema():
    fn, calls = scripted("hmm", "still thinking", '{"reason": "ok", "score": 2}')
    rubric = Rubric([Criterion("Clear", scale=Scale(low=1, high=3))])
    result = await PerCriterion(fn, constrain="repair").grade(rubric, "y")
    assert result.criteria[0].level == 2 and result.criteria[0].attempts == 3
    assert [("schema" in options) for _, options in calls] == [False, True, True]
    assert calls[2][1]["schema"]["properties"]["score"]["maximum"] == 3
    # the second repair follows the first in the same conversation
    assert calls[2][0][:-2] == calls[1][0]


async def test_holistic_repairs_its_score_with_a_schema():
    fn, calls = scripted("well", '{"reason": "fine", "score": 7}')
    result = await Holistic(fn, constrain="repair").grade(Rubric(["a", "b"]), "y")
    assert result.level == 7
    assert calls[1][1]["schema"]["properties"]["score"]["maximum"] == 10


async def test_with_the_option_off_nothing_changes():
    on, on_calls = scripted("hmm", "verdict: YES")
    off, off_calls = scripted("hmm", "verdict: YES")
    rubric = Rubric(["Gives the steps"])
    await PerCriterion(on, constrain="repair").grade(rubric, "x")
    await PerCriterion(off).grade(rubric, "x")
    assert all(set(options) == {"temperature", "max_tokens"} for _, options in off_calls)
    assert off_calls[1][0][-1]["content"] == prompts.render(
        prompts.REPAIR_BINARY, choices=prompts.choices(rubric.criteria[0])
    )
    # the first ask is the same either way
    assert on_calls[0] == off_calls[0]


async def test_cache_keys_are_the_same_with_the_option_off_and_new_with_it_on(tmp_path):
    rubric = Rubric(["Gives the steps"])
    keys = {}
    for mode in (None, "repair"):
        fn, calls = scripted("hmm", "verdict: YES")
        # a cache each, so every call reaches the judge
        cached = CachedJudge(fn, Cache(tmp_path / f"{mode}.sqlite"))
        await PerCriterion(cached, constrain=mode).grade(rubric, "x")
        keys[mode] = [cached.key(messages, options) for messages, options in calls]
    plain = PerCriterion(FunctionJudge(lambda m: "x"))
    first = prompts.binary(rubric.criteria[0], "x", query=None)
    options = {"temperature": plain.temperature, "max_tokens": plain.max_tokens}
    assert keys[None][0] == cached.key(first, options)
    assert keys["repair"][0] == keys[None][0]
    assert keys["repair"][1] != keys[None][1]

    # the schema reaches the judge through the cache
    seen = []
    fn = FunctionJudge(lambda m, **o: seen.append(o) or "verdict: YES")
    await CachedJudge(fn, Cache(tmp_path / "s.sqlite")).complete(
        [{"role": "user", "content": "q"}], schema={"a": 1}
    )
    assert seen[0]["schema"] == {"a": 1}


async def test_panels_hand_constrain_to_the_members_they_build():
    jury = Jury([FunctionJudge(lambda m: "verdict: YES")] * 2, constrain="repair")
    assert all(j.constrain == "repair" for j in jury.jurors)
    assert jury.constrain == "repair"
    made = [PerCriterion(FunctionJudge(lambda m: "x"), constrain="repair") for _ in range(2)]
    assert Jury(made).constrain == "repair"
    mixed = [made[0], PerCriterion(FunctionJudge(lambda m: "x"))]
    assert Jury(mixed).constrain is None
    assert "constrain" not in describe_grader(PerCriterion(FunctionJudge(lambda m: "x")))
    described = describe_grader(PerCriterion(FunctionJudge(lambda m: "x"), constrain="repair"))
    assert described["constrain"] == "repair"


async def test_a_jury_repairs_with_a_schema():
    first, first_calls = scripted("hmm", VERDICT)
    second, second_calls = scripted("verdict: YES")
    result = await Jury([first, second], constrain="repair").grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert "schema" in first_calls[1][1] and len(second_calls) == 1


def test_the_command_line_flag(monkeypatch):
    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(lambda m: "x"))
    args = build_parser().parse_args(
        ["grade", "r.yaml", "-r", "x", "-j", "a", "--constrain", "repair"]
    )
    assert make_grader(args).constrain == "repair"
    args = build_parser().parse_args(["grade", "r.yaml", "-r", "x", "-j", "a"])
    assert make_grader(args).constrain is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["grade", "r.yaml", "--constrain", "always"])


# ---------------------------------------------------------------------------
# what servers are sent


def openai_reply(content):
    return {
        "model": "m",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
    }


def openai_server(replies, refuse=None):
    """Answers in turn, or with ``refuse`` as a 400 when a schema was sent."""
    bodies = []
    queue = list(replies)

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if refuse is not None and "response_format" in body:
            return httpx.Response(400, json={"error": {"message": refuse}})
        return httpx.Response(200, json=openai_reply(queue.pop(0) if len(queue) > 1 else queue[0]))

    judge = OpenAICompatible(
        "m", base_url="http://test/v1", transport=httpx.MockTransport(handler), max_retries=0
    )
    return judge, bodies


async def test_openai_compatible_sends_a_strict_json_schema_on_repair():
    judge, bodies = openai_server(["hmm", VERDICT])
    result = await PerCriterion(judge, constrain="repair").grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert "response_format" not in bodies[0]
    fmt = bodies[1]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "answer" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["properties"]["verdict"]["enum"] == ["YES", "NO"]
    assert "schema" not in bodies[1]


async def test_ollama_sends_the_schema_as_its_format():
    bodies = []
    queue = ["hmm", VERDICT]

    def handler(request):
        bodies.append(json.loads(request.content))
        content = queue.pop(0)
        return httpx.Response(
            200,
            json={"model": "q", "message": {"role": "assistant", "content": content}, "done": True},
        )

    judge = Ollama("q", host="http://test:11434", transport=httpx.MockTransport(handler))
    result = await PerCriterion(judge, constrain="repair").grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert "format" not in bodies[0]
    assert bodies[1]["format"]["properties"]["verdict"]["enum"] == ["YES", "NO"]
    assert "schema" not in bodies[1] and "schema" not in bodies[1].get("options", {})
    # a format the caller set still wins
    payload = judge.build_payload(
        [{"role": "user", "content": "q"}], format="json", schema={"a": 1}
    )
    assert payload["format"] == "json"


async def test_a_refused_schema_falls_back_and_is_not_sent_again(caplog):
    refusal = "response_format json_schema is not supported by this server"
    judge, bodies = openai_server(["hmm", VERDICT, "hmm", VERDICT], refuse=refusal)
    grader = PerCriterion(judge, constrain="repair")
    with caplog.at_level(logging.INFO, logger="tessera.grader"):
        first = await grader.grade(Rubric(["x"]), "y")
        second = await grader.grade(Rubric(["x"]), "z")
    assert first.criteria[0].verdict is Verdict.MET
    assert second.criteria[0].verdict is Verdict.MET
    # ask, refused repair, plain repair, then ask and plain repair
    assert ["response_format" in b for b in bodies] == [False, True, False, False, False]
    assert first.criteria[0].attempts == 3 and second.criteria[0].attempts == 2
    # the plain repair is the one a grader without the option sends
    assert bodies[2]["messages"][-1]["content"] == prompts.render(
        prompts.REPAIR_BINARY, choices=prompts.choices(Criterion("x"))
    )
    lines = [r for r in caplog.records if "refused a JSON schema" in r.getMessage()]
    assert len(lines) == 1 and lines[0].levelno == logging.INFO
    assert constraining.refused(judge)
    # another judge for the same model on the same server is remembered too
    twin = OpenAICompatible("m", base_url="http://test/v1")
    assert constraining.refused(twin)
    assert not constraining.refused(OpenAICompatible("other", base_url="http://test/v1"))


async def test_the_fallback_never_makes_a_run_worse():
    refusal = "unknown field: format"
    for retries in (1, 2):
        judge, _ = openai_server(["hmm", "verdict: NO"], refuse=refusal)
        on = await PerCriterion(judge, retries=retries, constrain="repair").grade(
            Rubric(["x"]), "y"
        )
        constraining.forget_refusals()
        plain, _ = openai_server(["hmm", "verdict: NO"])
        off = await PerCriterion(plain, retries=retries).grade(Rubric(["x"]), "y")
        assert on.criteria[0].verdict is off.criteria[0].verdict is Verdict.UNMET
        assert on.score == off.score


async def test_other_errors_are_not_taken_for_a_refusal():
    judge, bodies = openai_server(["hmm"], refuse="model not found")
    result = await PerCriterion(judge, retries=1, constrain="repair").grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.ERROR
    assert not constraining.refused(judge)
    assert not constraining.refusal(ContextLengthError("too long, format", status=400))
    assert not constraining.refusal(JudgeError("format", status=500))
    assert constraining.refusal(JudgeError("x", status=422, body='{"detail": "bad format"}'))


async def test_judges_without_an_address_are_remembered_one_by_one():
    refusing, calls = scripted("hmm", JudgeError("x", status=400, body="response_format"), VERDICT)
    result = await PerCriterion(refusing, constrain="repair").grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert constraining.refused(refusing)
    assert not constraining.refused(FunctionJudge(lambda m: "x"))


# ---------------------------------------------------------------------------
# batches and pairs


def batch_judge(first, repair=None):
    calls = []

    def fn(messages, **options):
        calls.append((messages, options))
        if len(calls) == 1:
            return first
        if "schema" in options:
            return repair
        # one at a time
        return "verdict: YES"

    return FunctionJudge(fn), calls


async def test_batched_asks_once_more_for_what_its_reply_left_out():
    rubric = Rubric(["a", "b", "c"])
    fn, calls = batch_judge(
        "C1: YES | fine",
        '{"C2": {"reason": "r", "verdict": "NO"}, "C3": {"reason": "s", "verdict": "YES"}}',
    )
    result = await Batched(fn, constrain="repair").grade(rubric, "x")
    assert len(calls) == 2
    assert calls[1][1]["schema"]["required"] == ["C2", "C3"]
    assert calls[1][0][-1]["content"].startswith("I could not read an answer for every criterion")
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET, Verdict.MET]
    assert [r.attempts for r in result.criteria] == [1, 2, 2]

    # what the repair still leaves out is asked one at a time
    fn, calls = batch_judge("C1: YES | fine", '{"C2": {"reason": "r", "verdict": "NO"}}')
    result = await Batched(fn, constrain="repair").grade(rubric, "x")
    assert len(calls) == 3 and "schema" not in calls[2][1]
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET, Verdict.MET]

    # without the option, one at a time as always
    fn, calls = batch_judge("C1: YES | fine")
    await Batched(fn).grade(rubric, "x")
    assert len(calls) == 3 and not any("schema" in o for _, o in calls)


async def test_a_batch_repair_that_is_refused_goes_one_at_a_time():
    rubric = Rubric(["a", "b"])
    calls = []

    def fn(messages, **options):
        calls.append(options)
        if len(calls) == 1:
            return "C1: YES | fine"
        if "schema" in options:
            raise JudgeError("400", status=400, body="json_schema not supported")
        return "verdict: NO"

    judge = FunctionJudge(fn)
    result = await Batched(judge, constrain="repair").grade(rubric, "x")
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET]
    assert constraining.refused(judge)
    calls.clear()
    await Batched(judge, constrain="repair").grade(rubric, "x")
    assert not any("schema" in o for o in calls)


async def test_compare_repairs_a_pick_with_a_schema():
    seen = []

    def fn(messages, **options):
        seen.append(options)
        if "schema" in options:
            return '{"reason": "both are short", "winner": "TIE"}'
        return "not sure"

    grader = PerCriterion(FunctionJudge(fn), constrain="repair")
    result = await compare("a", "b", grader, rubric=Rubric(["Is short"]))
    # each order is asked, then repaired with the schema
    assert ["schema" in o for o in seen] == [False, True, False, True]
    assert all(o["schema"]["properties"]["winner"]["enum"] == ["A", "B", "TIE"] for o in seen[1::2])
    verdict = result.criteria[0]
    assert verdict.first == verdict.second == verdict.winner == "tie"
    assert "both are short" in verdict.reason
