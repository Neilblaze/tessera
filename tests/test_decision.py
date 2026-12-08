import json

import httpx
import pytest

from tessera import (
    Cascade,
    Criterion,
    Decision,
    FunctionJudge,
    Jury,
    PerCriterion,
    Rubric,
    Scale,
    SystemOne,
    Verdict,
)
from tessera.cache import Cache
from tessera.cli import build_parser, make_grader
from tessera.errors import JudgeError
from tessera.judges import decision_model, from_spec, is_decision_spec
from tessera.metrics import PlattScaler


def default(qid, question):
    kind = question["type"]
    if kind == "noul":
        return {"type": "noul", "noul": 0.9}
    if kind == "choice":
        return {
            "type": "choice",
            "choice": "yes",
            "confidence": 0.8,
            "probabilities": {"yes": 0.8, "no": 0.15, "na": 0.05},
        }
    top = len(question["criteria"]) - 1
    probs = {str(i): 0.0 for i in range(top + 1)}
    probs[str(top)] = 1.0
    legend = {str(i): c for i, c in enumerate(question["criteria"])}
    return {
        "type": "score",
        "score": top,
        "confidence": 0.9,
        "legend": legend,
        "probabilities": probs,
    }


def server(answer=default, *, replies=None, wrap=False, usage=None):
    """A fake System One server, ``replies`` overrides the status of the first calls."""
    calls = []
    queued = list(replies or [])

    def handler(request):
        body = json.loads(request.content)
        calls.append((request, body))
        if queued:
            return queued.pop(0)
        answers = {qid: answer(qid, q) for qid, q in body["questions"].items()}
        answers = {k: v for k, v in answers.items() if v is not None}
        reply = {
            "model": body.get("model", "english"),
            "answers": answers,
            "usage": usage or {"input_tokens": 10, "output_tokens": 1},
        }
        if wrap:
            reply = {"result": reply, "success": True, "errors": [], "messages": []}
        # json.dumps, not json=, so a NaN can go over the wire like a sloppy server sends it
        return httpx.Response(200, content=json.dumps(reply).encode())

    return httpx.MockTransport(handler), calls


def client(transport, **options):
    options.setdefault("api_key", "key")
    return SystemOne("jev-latest", transport=transport, **options)


RUBRIC = Rubric(
    [
        Criterion("Says that Paris is the capital of France", weight=3),
        Criterion("Makes up a population figure", weight=-2),
        Criterion("Warns about pickpockets near the Louvre", allow_na=True),
        Criterion(
            "Is easy to follow",
            scale=Scale(low=1, high=5, levels={1: "Hard to follow", 5: "Clear throughout"}),
        ),
    ]
)


async def test_whole_rubric_goes_in_one_request():
    transport, calls = server()
    result = await Decision(client(transport)).grade(
        RUBRIC, "Paris is the capital of France.", query="What is the capital of France?"
    )
    assert len(calls) == 1
    request, body = calls[0]
    assert request.url == "https://api.typesafe.ai/v1/systemone"
    assert request.headers["authorization"] == "Bearer key"
    assert body["model"] == "jev-latest"
    assert body["state"] == {
        "query": "What is the capital of France?",
        "response": "Paris is the capital of France.",
    }
    questions = body["questions"]
    assert [q["type"] for q in questions.values()] == ["noul", "noul", "choice", "score"]
    assert "criteria" not in questions["c0"]
    # the mistake gets spelled out, a literal reader would count a warning
    assert set(questions["c1"]["criteria"]) == {"true", "false"}
    assert set(questions["c2"]["criteria"]) == {"yes", "no", "na"}
    levels = questions["c3"]["criteria"]
    assert levels[0] == "Hard to follow" and levels[4] == "Clear throughout"
    assert levels[2] == "3 on a scale of 1 to 5"

    met, mistake, na_ok, scaled = result.criteria
    assert met.verdict is Verdict.MET and met.value == pytest.approx(0.9)
    assert met.confidence == pytest.approx(0.9)
    assert mistake.verdict is Verdict.MET and mistake.value == pytest.approx(0.9)
    assert na_ok.value == pytest.approx(0.8 / 0.95)
    assert scaled.level == 5 and scaled.value == 1.0
    assert json.loads(met.raw) == {"type": "noul", "noul": 0.9}
    assert not result.truncated


async def test_soft_values_na_and_expected_levels():
    def answer(qid, question):
        if question["type"] == "noul":
            return {"type": "noul", "noul": 0.3}
        if question["type"] == "choice":
            probs = {"yes": 0.1, "no": 0.1, "na": 0.8}
            return {"type": "choice", "choice": "na", "confidence": 0.8, "probabilities": probs}
        probs = {"0": 0.25, "1": 0.25, "2": 0.25, "3": 0.25, "4": 0.0}
        return {"type": "score", "score": 1.5, "confidence": 0.3, "probabilities": probs}

    transport, _ = server(answer)
    rubric = Rubric([c for c in RUBRIC.criteria if c.weight > 0])
    result = await Decision(client(transport)).grade(rubric, "Paris.")
    met, na_ok, scaled = result.criteria
    assert met.verdict is Verdict.UNMET and met.value == pytest.approx(0.3)
    assert met.confidence == pytest.approx(0.7)
    assert na_ok.verdict is Verdict.NA and na_ok.confidence == pytest.approx(0.8)
    assert scaled.level == pytest.approx(2.5)
    # the server said 0.3, but the figure comes from the probabilities on every server
    assert scaled.confidence == pytest.approx(0.25)
    # without a query there is nothing to point the N/A option at
    assert "query" not in json.dumps(Decision.question(rubric.criteria[1], with_query=False))


async def test_a_bad_answer_only_fails_its_own_criterion():
    def answer(qid, question):
        return {
            "c0": None,
            "c1": {"type": "noul", "noul": 1.7},
            "c2": {"type": "choice", "choice": "yes", "probabilities": {"yes": 1.0}},
            "c3": {"type": "noul", "noul": float("nan")},
            "c4": {"type": "noul", "noul": 1.0000000001},
        }[qid]

    transport, _ = server(answer)
    rubric = Rubric(
        [
            Criterion("A"),
            Criterion("B"),
            Criterion("C"),
            Criterion("D"),
            Criterion("E"),
        ]
    )
    result = await Decision(client(transport)).grade(rubric, "text")
    found = result.criteria
    assert [r.verdict for r in found[:4]] == [Verdict.ERROR] * 4
    assert "no answer" in found[0].error
    assert "outside 0 to 1" in found[1].error
    assert "expected a noul answer" in found[2].error
    assert "not a probability" in found[3].error
    # float noise at the edge is clipped, not refused
    assert found[4].verdict is Verdict.MET and found[4].value == 1.0
    assert result.coverage == pytest.approx(0.2)


async def test_a_refused_request_fails_its_criteria_or_raises():
    refused = httpx.Response(422, json={"detail": [{"msg": "Field required"}]})
    transport, _ = server(replies=[refused])
    result = await Decision(client(transport)).grade(RUBRIC, "text")
    assert all(r.verdict is Verdict.ERROR for r in result.criteria)
    assert "decision model failed" in result.criteria[0].error

    transport, _ = server(replies=[refused])
    with pytest.raises(JudgeError, match="422"):
        await Decision(client(transport), on_error="raise").grade(RUBRIC, "text")


async def test_too_long_for_jev_reads_as_a_context_error():
    overflow = httpx.Response(400, json={"detail": {"code": "max_tokens_exceeded"}})
    transport, _ = server(replies=[overflow])
    result = await Decision(client(transport)).grade(RUBRIC, "text")
    assert "too long" in result.criteria[0].error


async def test_overloaded_is_retried():
    busy = httpx.Response(529, headers={"retry-after": "0"}, json={"detail": "overloaded"})
    transport, calls = server(replies=[busy])
    result = await Decision(client(transport, max_retries=1)).grade(RUBRIC, "text")
    assert len(calls) == 2
    assert result.criteria[0].verdict is Verdict.MET


async def test_big_rubrics_are_split_and_keep_their_order():
    transport, calls = server(lambda qid, q: {"type": "noul", "noul": int(qid[1:]) % 2})
    rubric = Rubric([Criterion(f"Criterion number {i}") for i in range(7)])
    result = await Decision(client(transport, max_questions=3)).grade(rubric, "text")
    assert [len(body["questions"]) for _, body in calls] == [3, 3, 1]
    assert [r.value for r in result.criteria] == [0, 1, 0, 1, 0, 1, 0]


async def test_scales_past_ten_levels_are_not_sent():
    transport, calls = server()
    wide = Criterion("Is accurate", scale=Scale(low=0, high=10))
    result = await Decision(client(transport)).grade(Rubric([wide]), "text")
    assert calls == []
    assert result.criteria[0].verdict is Verdict.ERROR
    assert "11 levels" in result.criteria[0].error
    assert result.criteria[0].attempts == 0


async def test_long_responses_are_trimmed_to_the_window():
    transport, calls = server()
    result = await Decision(client(transport), context_window=1000).grade(
        Rubric(["Is polite"]), "word " * 5000
    )
    assert len(calls[0][1]["state"]["response"]) < len("word " * 5000)
    assert result.truncated and result.criteria[0].truncated


async def test_checks_never_reach_the_model():
    transport, calls = server()
    rubric = Rubric([Criterion(check={"type": "length", "max": 5})])
    result = await Decision(client(transport)).grade(rubric, "short")
    assert calls == []
    assert result.score == 1.0


async def test_workers_ai(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    transport, calls = server(wrap=True)
    model = decision_model("cloudflare:clef", transport=transport)
    assert model.context_window == 65_536
    result = await Decision(model).grade(Rubric(["Is polite"]), "Thanks!")
    request, body = calls[0]
    assert str(request.url) == (
        "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef"
    )
    assert request.headers["authorization"] == "Bearer tok"
    assert body["model"] == "clef"
    assert result.criteria[0].verdict is Verdict.MET

    flash = decision_model("cloudflare:@cf/cloudflare/clef-flash")
    assert flash.path == "/@cf/cloudflare/clef-flash" and flash.model == "clef-flash"
    assert flash.context_window == 24_576

    failed = httpx.Response(200, json={"success": False, "errors": [{"code": 5006}], "result": {}})
    transport, _ = server(replies=[failed])
    model = decision_model("cloudflare:clef", transport=transport)
    with pytest.raises(JudgeError, match="5006"):
        await model.decide("text", {"q": {"type": "noul"}})

    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID")
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        decision_model("cloudflare:clef")


async def test_laya_picks_its_own_checkpoint_and_reports_cuts(monkeypatch):
    monkeypatch.delenv("LAYA_API_KEY", raising=False)
    usage = {"input_tokens": 512, "output_tokens": 0, "truncated": True}
    usage["truncated_questions"] = ["c0"]
    transport, calls = server(usage=usage)
    model = decision_model("laya:auto", transport=transport)
    result = await Decision(model).grade(Rubric(["Is polite", "Is short"]), "Thanks!")
    request, body = calls[0]
    assert str(request.url) == "http://localhost:8000/v1/systemone"
    assert "model" not in body and "authorization" not in request.headers
    assert [r.truncated for r in result.criteria] == [True, False]
    assert result.truncated
    assert decision_model("laya:multilingual").model == "multilingual"


def test_specs(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
        decision_model("jev:jev-latest")
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    jev = decision_model("jev:jev-latest")
    assert (jev.base_url, jev.model, jev.api_key) == ("https://api.typesafe.ai", "jev-latest", "k")
    assert jev.context_window == 32_768
    long = decision_model("jev:jev-1.14.0", long_context=True)
    assert long.headers["TypeSafe-Danger-Zone-Long-Context"] == "true"
    assert long.context_window == 262_144

    # the key stays behind at another host unless asked for
    monkeypatch.delenv("TESSERA_FORWARD_KEYS", raising=False)
    other = decision_model("jev:openjev-latest@https://decide.example.com")
    assert other.base_url == "https://decide.example.com" and other.api_key is None
    other = decision_model("jev:openjev-latest@https://decide.example.com", forward_keys=True)
    assert other.api_key == "k"

    clef = decision_model("systemone:Cloudflare/clef")
    assert clef.base_url == "http://localhost:30000" and clef.model == "Cloudflare/clef"
    assert clef.context_window == 16_384
    assert decision_model("systemone:auto@http://gpu:8080").model == ""

    assert is_decision_spec("laya:auto") and is_decision_spec("JEV:jev-latest")
    assert not is_decision_spec("ollama:qwen3:4b")
    with pytest.raises(ValueError, match="Decision"):
        from_spec("jev:jev-latest")
    with pytest.raises(ValueError, match="not a decision model provider"):
        decision_model("ollama:qwen3:4b")


async def test_chat_graders_refuse_decision_models():
    model = SystemOne("jev-latest", api_key="k")
    with pytest.raises(TypeError, match="Decision"):
        PerCriterion(model)
    with pytest.raises(JudgeError, match="writes no"):
        await model.complete([{"role": "user", "content": "hi"}])


async def test_jury_and_cascade_take_decision_models():
    first, _ = server(lambda qid, q: {"type": "noul", "noul": 0.95})
    second, _ = server(lambda qid, q: {"type": "noul", "noul": 0.85})
    jury = Jury([Decision(client(first)), Decision(client(second))], method="mean")
    result = await jury.grade(Rubric(["Is polite"]), "Thanks!")
    assert result.criteria[0].verdict is Verdict.MET

    # the decision model settles what it is sure of, the chat judge gets the rest
    unsure, _ = server(lambda qid, q: {"type": "noul", "noul": 0.97 if qid == "c0" else 0.6})
    asked = []

    def chat(messages):
        asked.append(messages[-1]["content"])
        return "reason: fine\nverdict: NO"

    cascade = Cascade([Decision(client(unsure)), FunctionJudge(chat)], threshold=0.9)
    result = await cascade.grade(Rubric(["Is polite", "Cites a source"]), "Thanks!")
    assert len(asked) == 1 and "Cites a source" in asked[0]
    assert [r.verdict for r in result.criteria] == [Verdict.MET, Verdict.UNMET]


async def test_cache_keeps_replies(tmp_path):
    transport, calls = server()
    cache = Cache(tmp_path / "cache.sqlite")
    grader = Decision(client(transport, cache=cache))
    first = await grader.grade(RUBRIC, "Paris.")
    second = await grader.grade(RUBRIC, "Paris.")
    assert len(calls) == 1
    assert [r.value for r in first.criteria] == [r.value for r in second.criteria]
    await grader.grade(RUBRIC, "Lyon.")
    assert len(calls) == 2


def test_cli_picks_the_decision_grader(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    parse = build_parser().parse_args
    grader = make_grader(parse(["grade", "r.yaml", "-r", "hi", "-j", "laya:auto"]))
    assert isinstance(grader, Decision)
    both = make_grader(
        parse(["grade", "r.yaml", "-r", "hi", "-j", "jev:jev-latest", "-j", "ollama:qwen3:4b"])
    )
    assert isinstance(both, Jury)
    assert [type(j).__name__ for j in both.jurors] == ["Decision", "PerCriterion"]


async def test_a_decision_model_works_wherever_a_judge_goes(monkeypatch):
    from tessera.server import grade, pick_judge

    transport, calls = server()
    result = await RUBRIC.grade("Paris.", judge=client(transport))
    assert len(calls) == 1 and result.criteria[0].verdict is Verdict.MET

    summary = await grade("Is polite", "Thanks!", judge=client(transport))
    assert summary["criteria"][0]["verdict"] == "met"
    monkeypatch.setenv("TESSERA_JUDGE", "laya:auto")
    assert isinstance(pick_judge(None), SystemOne)


async def test_a_calibrator_maps_yes_or_no_answers_only():
    scaler = PlattScaler(a=0.5, b=1.0)
    transport, plain_calls = server()
    plain = await Decision(client(transport)).grade(RUBRIC, "Paris.")
    transport, calls = server()
    result = await Decision(client(transport), calibrator=scaler).grade(RUBRIC, "Paris.")
    met, mistake, na_ok, scaled = result.criteria
    # noul answers, the mistake included
    assert met.value == pytest.approx(scaler(0.9))
    assert met.confidence == pytest.approx(scaler(0.9))
    assert mistake.value == pytest.approx(scaler(0.9))
    # the yes or no part of a choice
    assert na_ok.value == pytest.approx(scaler(0.8 / 0.95))
    assert na_ok.verdict is Verdict.MET
    # scaled answers stay as they were, and so does the request
    assert scaled == plain.criteria[3]
    assert met.raw == plain.criteria[0].raw
    assert calls[0][1] == plain_calls[0][1]


async def test_a_calibrator_leaves_na_answers_alone():
    def answer(qid, question):
        probs = {"yes": 0.1, "no": 0.1, "na": 0.8}
        return {"type": "choice", "choice": "na", "probabilities": probs}

    transport, _ = server(answer)
    rubric = Rubric([Criterion("Warns about pickpockets", allow_na=True)])
    result = await Decision(client(transport), calibrator=lambda p: 1.0).grade(rubric, "Paris.")
    assert result.criteria[0].verdict is Verdict.NA
    assert result.criteria[0].confidence == pytest.approx(0.8)


def test_a_bad_calibrator_raises_instead_of_failing_the_criterion():
    from tessera.graders.decision import from_answer, read
    from tessera.judges.systemone import Answers

    criterion = Criterion("Is polite")
    reply = Answers(model="m", answers={"c0": {"type": "noul", "noul": 0.9}})
    with pytest.raises(ValueError, match="not a probability"):
        read(criterion, reply, "c0", calibrator=lambda p: 2.0)
    found = from_answer(criterion, {"type": "noul", "noul": 0.9}, calibrator=lambda p: 0.2)
    assert found.verdict is Verdict.UNMET and found.value == 0.2
    assert found.confidence == pytest.approx(0.8)
    with pytest.raises(TypeError, match="calibrator"):
        Decision(client(server()[0]), calibrator="platt")
