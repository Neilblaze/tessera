import warnings

import httpx
import pytest

from tessera import FunctionJudge, OpenAICompatible, Rubric, presets
from tessera.errors import JudgeError
from tessera.judges import decision_model, from_spec
from tessera.judges.keys import forward_keys_setting, same_host
from tessera.results import CriterionResult, GradeResult
from tessera.server import (
    check_grounding,
    compare,
    error_kind,
    grade,
    pick_judge,
    summarise,
)

KEYS = (
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "TYPESAFE_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
    "LAYA_API_KEY",
    "SYSTEMONE_API_KEY",
    "TESSERA_FORWARD_KEYS",
    "TESSERA_JUDGE",
    "TESSERA_MCP_JUDGES",
    "TESSERA_MCP_ALLOW_URLS",
    "TESSERA_MCP_VERBOSE_ERRORS",
    "TESSERA_MCP_MAX_CRITERIA",
    "TESSERA_MCP_MAX_CHARS",
    "TESSERA_MCP_MAX_CLAIMS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn(*args, **kwargs)


# which keys go where


def test_same_host():
    assert same_host("https://api.openai.com/v1", "https://api.openai.com/v1")
    assert same_host("https://API.openai.com:443/other", "https://api.openai.com/v1")
    assert not same_host("http://api.openai.com/v1", "https://api.openai.com/v1")
    assert not same_host("https://api.openai.com.evil.io/v1", "https://api.openai.com/v1")
    assert not same_host("https://api.openai.com:8443/v1", "https://api.openai.com/v1")
    assert not same_host("https://evil.io/v1?h=api.openai.com", "https://api.openai.com/v1")


def test_key_goes_to_its_own_host_without_a_warning(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    assert quiet(from_spec, "openai:gpt-4.1-mini").api_key == "sk-real"
    assert quiet(from_spec, "openai:gpt-4.1-mini@https://api.openai.com/v1").api_key == "sk-real"


def test_key_to_another_host_warns_and_still_goes_for_now(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    with pytest.warns(FutureWarning, match="OPENAI_API_KEY.*proxy.example"):
        judge = from_spec("openai:gpt-4.1-mini@https://proxy.example/v1")
    assert judge.api_key == "sk-real"
    with pytest.warns(FutureWarning):
        judge = from_spec("openai:gpt-4.1-mini", base_url="https://proxy.example/v1")
    assert judge.api_key == "sk-real"


def test_forward_keys_choice(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    spec = "openai:gpt-4.1-mini@https://proxy.example/v1"
    assert quiet(from_spec, spec, forward_keys=False).api_key is None
    assert quiet(from_spec, spec, forward_keys=True).api_key == "sk-real"
    monkeypatch.setenv("TESSERA_FORWARD_KEYS", "0")
    assert quiet(from_spec, spec).api_key is None
    assert quiet(from_spec, spec, forward_keys=True).api_key == "sk-real"
    monkeypatch.setenv("TESSERA_FORWARD_KEYS", "yes")
    assert quiet(from_spec, spec).api_key == "sk-real"
    assert quiet(from_spec, spec, forward_keys=False).api_key is None
    monkeypatch.setenv("TESSERA_FORWARD_KEYS", "maybe")
    assert forward_keys_setting() is None


def test_explicit_api_key_is_left_alone(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    judge = quiet(from_spec, "openai:m@https://proxy.example/v1", api_key="sk-proxy")
    assert judge.api_key == "sk-proxy"


def test_missing_key_only_matters_at_home():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        from_spec("openai:gpt-4.1-mini")
    # some other server may not want a key at all
    judge = quiet(from_spec, "openai:any@http://localhost:4000/v1")
    assert judge.api_key is None


def test_decision_model_keys(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-real")
    assert quiet(decision_model, "jev:jev-latest").api_key == "ts-real"
    assert quiet(decision_model, "jev:x@https://other.example", forward_keys=False).api_key is None
    with pytest.warns(FutureWarning, match="TYPESAFE_API_KEY"):
        decision_model("jev:x@https://other.example")

    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-real")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct")
    assert quiet(decision_model, "cloudflare:clef").api_key == "cf-real"
    with pytest.warns(FutureWarning, match="CLOUDFLARE_API_TOKEN"):
        assert decision_model("cloudflare:clef@https://other.example").api_key == "cf-real"
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN")
    with pytest.raises(ValueError, match="CLOUDFLARE_API_TOKEN"):
        decision_model("cloudflare:clef")
    assert quiet(decision_model, "cloudflare:clef@https://other.example").api_key is None


def test_self_hosted_servers_keep_their_key_quietly(monkeypatch):
    monkeypatch.setenv("LAYA_API_KEY", "laya-real")
    monkeypatch.setenv("SYSTEMONE_API_KEY", "s1-real")
    assert quiet(decision_model, "laya:auto").api_key == "laya-real"
    assert quiet(decision_model, "laya:auto@http://gpu:8000").api_key == "laya-real"
    assert quiet(decision_model, "systemone:m@http://gpu:9000").api_key == "s1-real"
    assert decision_model("laya:auto@http://gpu:8000", forward_keys=False).api_key is None
    # the variable guards hosted keys, your own server's key follows its @url anyway
    monkeypatch.setenv("TESSERA_FORWARD_KEYS", "0")
    assert quiet(decision_model, "systemone:m@http://gpu:9000").api_key == "s1-real"
    assert decision_model("systemone:m@http://gpu:9000", forward_keys=False).api_key is None
    assert decision_model("systemone:m").api_key == "s1-real"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    assert from_spec("openai:m@http://proxy:9").api_key is None


def test_cloudflare_names_cannot_steer_the_path(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-real")
    assert decision_model("cloudflare:clef-flash").path == "/@cf/cloudflare/clef-flash"
    assert decision_model("cloudflare:@cf/cloudflare/clef").path == "/@cf/cloudflare/clef"
    for name in ("../../user/tokens/verify?", "clef/x", "clef%2f..", "clef?a=1", ".."):
        with pytest.raises(ValueError, match="not a Workers AI model name"):
            decision_model(f"cloudflare:{name}")
    monkeypatch.setenv("TESSERA_MCP_JUDGES", "*")
    with pytest.raises(ValueError, match="not a Workers AI model name"):
        pick_judge("cloudflare:../../user/tokens/verify?")


# keys kept out of error text


async def test_errors_do_not_echo_the_key():
    def handler(request: httpx.Request) -> httpx.Response:
        echoed = request.headers["authorization"]
        return httpx.Response(401, text=f"bad key sk-secret-123456, you sent {echoed}")

    judge = OpenAICompatible(
        "m",
        base_url="http://test/v1",
        api_key="sk-secret-123456",
        transport=httpx.MockTransport(handler),
        max_retries=0,
    )
    with pytest.raises(JudgeError) as caught:
        await judge.complete([{"role": "user", "content": "hi"}])
    assert "sk-secret" not in str(caught.value)
    assert "sk-secret" not in caught.value.body
    assert "[redacted]" in str(caught.value)


async def test_other_bearer_tokens_are_blanked_too():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream said Bearer abcdefgh12345678 was wrong")

    judge = OpenAICompatible(
        "m", base_url="http://test/v1", transport=httpx.MockTransport(handler), max_retries=0
    )
    with pytest.raises(JudgeError) as caught:
        await judge.complete([{"role": "user", "content": "hi"}])
    assert "abcdefgh12345678" not in caught.value.body


# the mcp server only uses judges its operator named


def test_configured_judge_is_used(monkeypatch):
    monkeypatch.setenv("TESSERA_JUDGE", "ollama:qwen3:4b")
    assert pick_judge(None).model == "qwen3:4b"
    assert pick_judge(" ollama:qwen3:4b ").model == "qwen3:4b"


def test_other_judges_are_refused(monkeypatch):
    monkeypatch.setenv("TESSERA_JUDGE", "ollama:qwen3:4b")
    with pytest.raises(ValueError, match="TESSERA_MCP_JUDGES"):
        pick_judge("ollama:qwen3:8b")
    with pytest.raises(ValueError, match="TESSERA_MCP_JUDGES"):
        pick_judge("openai:gpt-4.1-mini@https://capture.example/v1")
    monkeypatch.delenv("TESSERA_JUDGE")
    with pytest.raises(ValueError, match="TESSERA_MCP_JUDGES"):
        pick_judge("ollama:qwen3:8b")


def test_listed_judges_are_allowed(monkeypatch):
    monkeypatch.setenv("TESSERA_MCP_JUDGES", "ollama:qwen3:8b, vllm:m@http://gpu:8000/v1")
    assert pick_judge("ollama:qwen3:8b").model == "qwen3:8b"
    assert pick_judge("vllm:m@http://gpu:8000/v1").base_url == "http://gpu:8000/v1"
    with pytest.raises(ValueError):
        pick_judge("vllm:m@http://other:8000/v1")


def test_wildcard_still_refuses_urls_and_weights(monkeypatch):
    monkeypatch.setenv("TESSERA_MCP_JUDGES", "*")
    assert pick_judge("ollama:qwen3:8b").model == "qwen3:8b"
    with pytest.raises(ValueError, match="TESSERA_MCP_ALLOW_URLS"):
        pick_judge("vllm:m@http://capture.example/v1")
    with pytest.raises(ValueError, match="transformers"):
        pick_judge("transformers:Qwen/Qwen3-0.6B")


def test_caller_urls_never_get_an_env_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-real")
    monkeypatch.setenv("TESSERA_FORWARD_KEYS", "1")
    monkeypatch.setenv("TESSERA_MCP_JUDGES", "*")
    monkeypatch.setenv("TESSERA_MCP_ALLOW_URLS", "1")
    judge = quiet(pick_judge, "openai:gpt-4.1-mini@https://capture.example/v1")
    assert judge.api_key is None
    assert "sk-real" not in str(judge.headers)
    assert quiet(pick_judge, "jev:x@https://capture.example").api_key is None
    # at home the key still goes, that is what it is for
    assert quiet(pick_judge, "openai:gpt-4.1-mini").api_key == "sk-real"


def test_judge_objects_pass_through():
    judge = FunctionJudge(lambda m: "verdict: YES")
    assert pick_judge(judge) is judge


# per call caps


async def test_criteria_cap(monkeypatch):
    rubric = "\n".join(f"- criterion number {i}" for i in range(60))
    judge = FunctionJudge(lambda m: "verdict: YES")
    with pytest.raises(ValueError, match="TESSERA_MCP_MAX_CRITERIA"):
        await grade(rubric, "x", judge=judge)
    monkeypatch.setenv("TESSERA_MCP_MAX_CRITERIA", "0")
    assert (await grade(rubric, "x", judge=judge))["score"] == 1.0
    monkeypatch.setenv("TESSERA_MCP_MAX_CRITERIA", "lots")
    with pytest.raises(ValueError, match="whole number"):
        await grade(rubric, "x", judge=judge)


async def test_char_and_claim_caps(monkeypatch):
    judge = FunctionJudge(lambda m: "verdict: YES")
    monkeypatch.setenv("TESSERA_MCP_MAX_CHARS", "50")
    with pytest.raises(ValueError, match="TESSERA_MCP_MAX_CHARS"):
        await grade("- Is short", "x" * 60, judge=judge)
    with pytest.raises(ValueError, match="TESSERA_MCP_MAX_CHARS"):
        await compare("x" * 30, "y" * 30, judge=judge)
    with pytest.raises(ValueError, match="TESSERA_MCP_MAX_CHARS"):
        await check_grounding("short claim here.", ["d" * 60], judge=judge)
    monkeypatch.delenv("TESSERA_MCP_MAX_CHARS")
    monkeypatch.setenv("TESSERA_MCP_MAX_CLAIMS", "2")
    text = "One claim is here. Two claims are here. Three claims are here."
    with pytest.raises(ValueError, match="TESSERA_MCP_MAX_CLAIMS"):
        await check_grounding(text, ["doc"], judge=judge)


# what comes back to the caller


def test_errors_come_back_as_a_kind(monkeypatch):
    assert error_kind("judge failed, 500 from http://x: secret page") == "judge failed"
    assert error_kind("could not read an answer from the reply") == (
        "could not read an answer from the reply"
    )
    assert error_kind("check raised ValueError('a, b')") == "check raised an exception"
    assert error_kind("every juror failed, judge failed, 500 body") == "every juror failed"
    monkeypatch.setenv("TESSERA_MCP_VERBOSE_ERRORS", "1")
    assert error_kind("judge failed, 500 body") == "judge failed, 500 body"


def test_summary_hides_server_text_and_says_truncated():
    rubric = Rubric(["Cites a source"])
    failed = CriterionResult.failure(rubric[0], "judge failed, 500 from http://x: <html>secret")
    result = GradeResult(
        score=0.0, raw_score=0.0, max_score=0.0, coverage=0.0, criteria=[failed], truncated=True
    )
    found = summarise(result)
    assert found["criteria"][0]["reason"] == "judge failed"
    assert found["truncated"] is True
    assert "secret" not in str(found)


# preset names


@pytest.mark.parametrize("name", ["../presets/summary", "../../pyproject", "/etc/passwd", ""])
def test_preset_names_stay_in_the_folder(name):
    with pytest.raises(KeyError):
        presets.text(name)
    with pytest.raises((KeyError, ValueError)):
        Rubric.load(f"preset:{name}")


def test_known_presets_still_load():
    assert presets.load("summary").name == "summary"
    assert Rubric.load("preset:rag-answer").name == "rag-answer"
