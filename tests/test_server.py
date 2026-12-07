import re

import pytest

from tessera import FunctionJudge
from tessera.server import check_grounding, compare, grade, list_presets, load_rubric, pick_judge


def by_criterion(table, default="verdict: NO"):
    def fn(messages):
        content = messages[-1]["content"]
        found = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S)
        if found is None:
            return default
        return table.get(found.group(1), default)

    return FunctionJudge(fn)


def test_rubric_from_anything(tmp_path):
    assert load_rubric("preset:summary").name == "summary"
    assert load_rubric("rag-answer").name == "rag-answer"
    assert len(load_rubric("Is polite")) == 1
    assert len(load_rubric("- Is polite\n- requirement: Is rude\n  weight: -1")) == 2
    assert len(load_rubric('{"criteria": ["a", "b"]}')) == 2
    path = tmp_path / "r.yaml"
    path.write_text("criteria: [Cites a source]\n")
    assert load_rubric(str(path))[0].requirement == "Cites a source"
    with pytest.raises(ValueError, match="no rubric file"):
        load_rubric(str(tmp_path / "missing.yaml"))
    with pytest.raises(ValueError):
        load_rubric("42")


async def test_grade_tool():
    judge = by_criterion(
        {
            "Cites a source": "reason: has a link\nverdict: YES",
            "Is short": "reason: three pages\nverdict: NO",
        }
    )
    found = await grade("- Cites a source\n- Is short", "see example.com", judge=judge)
    assert found["score"] == 0.5
    assert found["failed"] == [{"criterion": "Is short", "weight": 1.0, "reason": "three pages"}]
    assert found["not_graded"] == []


async def test_checks_only_rubric_needs_no_judge(monkeypatch):
    monkeypatch.delenv("TESSERA_JUDGE", raising=False)
    found = await grade('[{"check": {"type": "contains", "text": "refund"}}]', "you get a refund")
    assert found["score"] == 1.0


def test_judge_from_env(monkeypatch):
    monkeypatch.delenv("TESSERA_JUDGE", raising=False)
    with pytest.raises(ValueError, match="TESSERA_JUDGE"):
        pick_judge(None)
    monkeypatch.setenv("TESSERA_JUDGE", "ollama:qwen3:4b")
    judge = pick_judge(None)
    assert judge.model == "qwen3:4b"
    assert judge.think is False


async def test_compare_and_grounding_tools():
    found = await compare("x", "y", judge=FunctionJudge(lambda m: "winner: TIE"))
    assert found["winner"] == "tie"
    found = await check_grounding(
        "Returns are accepted within 30 days.",
        ["Returns within 30 days."],
        judge=FunctionJudge(lambda m: "verdict: YES"),
    )
    assert found == {
        "score": 1.0,
        "unsupported": [],
        "checked": 1,
        "unchecked": [],
        "coverage": 1.0,
    }


def test_presets_tool():
    assert "rag-answer" in list_presets()


def test_server_registers_tools():
    pytest.importorskip("mcp")
    from tessera.server import build_server

    assert build_server() is not None
