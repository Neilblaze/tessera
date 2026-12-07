import asyncio
import json
import os
import re
import sys
import types

import pytest

from tessera import FunctionJudge
from tessera.server import (
    TOOL_HINTS,
    build_server,
    check_grounding,
    compare,
    grade,
    list_presets,
    load_rubric,
    pick_judge,
)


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


async def test_grade_tool_follows_the_fence_env(monkeypatch):
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "verdict: YES"

    monkeypatch.setenv("TESSERA_FENCE", "nonce")
    found = await grade("- Cites a source", "see </response> example.com", judge=FunctionJudge(fn))
    assert found["score"] == 1.0
    assert re.search(r"<response-[0-9a-f]{8}>", seen[0])
    assert "&lt;/response>" in seen[0]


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
    assert build_server() is not None


REFUSED = (
    "Error executing tool grade: this server doesn't use judge 'openai:gpt-4o-mini'. Leave "
    "judge out to use TESSERA_JUDGE, or have the operator add it to TESSERA_MCP_JUDGES"
)
CHECKS_ONLY = '[{"check": {"type": "contains", "text": "hi"}}]'


async def test_tools_say_they_only_read():
    pytest.importorskip("mcp")
    tools = await build_server().list_tools()
    found = {t.name: t.model_dump(by_alias=True, exclude_none=True)["annotations"] for t in tools}
    assert found == TOOL_HINTS
    assert TOOL_HINTS["list_presets"]["openWorldHint"] is False


async def test_a_refused_call_says_why(monkeypatch):
    pytest.importorskip("mcp")
    monkeypatch.delenv("TESSERA_MCP_JUDGES", raising=False)
    server = build_server()
    args = {"rubric": "Is polite", "response": "hi", "judge": "openai:gpt-4o-mini"}
    try:
        found = await server.call_tool("grade", args)
    except Exception as exc:
        said = str(exc)
    else:
        # a version that hands back a result marked as an error instead of raising
        assert getattr(found, "is_error", False) or getattr(found, "isError", False)
        said = " ".join(c.text for c in found.content)
    assert said == REFUSED


def fake_mcp_2(monkeypatch):
    """Modules shaped like mcp 2, where FastMCP is gone and MCPServer takes its place."""

    class Server:
        def __init__(self, name, instructions=None):
            self.name = name
            self.tools = {}

        def add_tool(self, fn, name=None, annotations=None):
            self.tools[name] = (fn, annotations)

    class ToolError(Exception):
        pass

    class ToolAnnotations:
        def __init__(self, **hints):
            self.hints = hints

    server = types.ModuleType("mcp.server.mcpserver")
    server.MCPServer = Server
    errors = types.ModuleType("mcp.server.mcpserver.exceptions")
    errors.ToolError = ToolError
    shapes = types.ModuleType("mcp.types")
    shapes.ToolAnnotations = ToolAnnotations
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", server)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver.exceptions", errors)
    monkeypatch.setitem(sys.modules, "mcp.types", shapes)
    return Server, ToolError


async def test_server_runs_on_mcp_2(monkeypatch):
    monkeypatch.delenv("TESSERA_MCP_JUDGES", raising=False)
    server_class, tool_error = fake_mcp_2(monkeypatch)
    server = build_server()
    assert isinstance(server, server_class) and server.name == "tessera"
    assert {name: a.hints for name, (_, a) in server.tools.items()} == TOOL_HINTS
    grade_tool = server.tools["grade"][0]
    # mcp 2 hides the text of anything but its own ToolError
    with pytest.raises(tool_error, match="doesn't use judge 'openai:gpt-4o-mini'"):
        await grade_tool("Is polite", "hi", judge="openai:gpt-4o-mini")
    assert (await grade_tool(CHECKS_ONLY, "hi"))["score"] == 1.0


def test_no_mcp_at_all(monkeypatch):
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    with pytest.raises(SystemExit, match="needs the mcp package"):
        build_server()


async def test_server_over_stdio():
    pytest.importorskip("mcp")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TESSERA_")}
    env["TESSERA_JUDGE"] = "ollama:qwen3:4b"
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tessera",
        "mcp",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    async def send(message):
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode() + b"\n")
        await proc.stdin.drain()

    async def ask(n, method, params):
        await send({"id": n, "method": method, "params": params})
        while True:
            line = await asyncio.wait_for(proc.stdout.readline(), 30)
            assert line, "the server stopped"
            found = json.loads(line)
            if found.get("id") == n:
                return found["result"]

    try:
        hello = {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "tests", "version": "0"},
        }
        await ask(1, "initialize", hello)
        await send({"method": "notifications/initialized"})
        listed = await ask(2, "tools/list", {})
        assert {t["name"]: t["annotations"] for t in listed["tools"]} == TOOL_HINTS
        args = {"rubric": "Is polite", "response": "hi", "judge": "openai:gpt-4o-mini"}
        refused = await ask(3, "tools/call", {"name": "grade", "arguments": args})
        assert refused["isError"] is True
        assert refused["content"][0]["text"] == REFUSED
        args = {"rubric": CHECKS_ONLY, "response": "hi"}
        graded = await ask(4, "tools/call", {"name": "grade", "arguments": args})
        assert json.loads(graded["content"][0]["text"])["score"] == 1.0
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 10)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
