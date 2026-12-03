"""Tessera as an MCP server, so an agent or an editor can grade with it.

Run ``tessera mcp`` and point an MCP client at it over stdio. The judge comes from
the ``judge`` argument of each tool, or from ``TESSERA_JUDGE`` when that is left out,
for example ``TESSERA_JUDGE=ollama:qwen3:4b``.

Needs the ``mcp`` extra, ``pip install "tessera-evals[mcp]"``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from tessera import presets
from tessera.grounding import GroundingChecker
from tessera.judges import Judge, decision_model, is_decision_spec, resolve
from tessera.pairwise import Pairwise
from tessera.profiles import tune
from tessera.results import GradeResult, Verdict
from tessera.rubric import Rubric

INSTRUCTIONS = """\
Grades text against weighted rubrics with a small local judge model. Use grade to \
score a response against a rubric, compare to pick the better of two responses, \
check_grounding to find sentences that the source documents don't support, and \
list_presets to see the ready made rubrics."""

_SUFFIXES = {".yaml", ".yml", ".json", ".toml"}


def load_rubric(spec: str) -> Rubric:
    """A rubric from a preset name, a rubric file path, or YAML or JSON text."""
    spec = spec.strip()
    if spec.startswith("preset:"):
        return Rubric.load(spec)
    if spec in presets.names():
        return presets.load(spec)
    if "\n" not in spec and Path(spec).suffix.lower() in _SUFFIXES:
        path = Path(spec).expanduser()
        if not path.is_file():
            raise ValueError(f"no rubric file at {path}")
        return Rubric.load(path)
    data = yaml.safe_load(spec)
    if isinstance(data, str):
        # one line of text is one criterion
        return Rubric([data])
    if not isinstance(data, (dict, list)):
        raise ValueError("rubric should be a preset name, a file path, or YAML or JSON text")
    return Rubric.from_dict(data)


def pick_judge(judge: Judge | str | None) -> Judge:
    if judge is None or judge == "":
        judge = os.environ.get("TESSERA_JUDGE")
        if not judge:
            raise ValueError("no judge given, pass judge or set TESSERA_JUDGE")
    if isinstance(judge, str) and is_decision_spec(judge):
        # grade picks the Decision grader for these, compare and grounding refuse them
        return decision_model(judge)
    return tune(resolve(judge))


def summarise(result: GradeResult) -> dict[str, Any]:
    """The parts of a grade an agent can act on, kept short for its context."""
    return {
        "score": round(result.score, 4),
        "coverage": round(result.coverage, 4),
        "gated": result.gated,
        "sections": result.sections,
        "failed": [
            {"criterion": r.requirement, "weight": r.weight, "reason": r.reason}
            for r in result.failed
        ],
        "criteria": [
            {"id": r.id, "verdict": r.verdict.value, "reason": r.reason or r.error or ""}
            for r in result.criteria
        ],
        "not_graded": [r.id for r in result.criteria if r.verdict is Verdict.ERROR],
    }


async def grade(
    rubric: str, response: str, query: str | None = None, judge: Judge | str | None = None
) -> dict[str, Any]:
    found = load_rubric(rubric)
    needs_judge = any(c.check is None for c in found.criteria)
    result = await found.grade(
        response, judge=pick_judge(judge) if needs_judge else None, query=query
    )
    return summarise(result)


async def compare(
    a: str,
    b: str,
    query: str | None = None,
    rubric: str | None = None,
    judge: Judge | str | None = None,
) -> dict[str, Any]:
    found = await Pairwise(pick_judge(judge)).compare(
        a, b, query=query, rubric=load_rubric(rubric) if rubric else None
    )
    return {
        "winner": found.winner,
        "preference": round(found.preference, 4),
        "consistency": round(found.consistency, 4),
        "criteria": [{"id": v.id, "winner": v.winner, "reason": v.reason} for v in found.criteria],
    }


async def check_grounding(
    response: str, documents: list[str], judge: Judge | str | None = None
) -> dict[str, Any]:
    found = await GroundingChecker(pick_judge(judge)).check(response, documents)
    return {
        "score": round(found.score, 4),
        "unsupported": found.unsupported,
        "checked": len(found.checked),
    }


def list_presets() -> dict[str, str]:
    return presets.describe()


def build_server() -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit(
            'the mcp server needs the mcp package, pip install "tessera-evals[mcp]"'
        ) from exc

    server = FastMCP("tessera", instructions=INSTRUCTIONS)

    async def grade_tool(
        rubric: str, response: str, query: str | None = None, judge: str | None = None
    ) -> dict[str, Any]:
        """Grade a response against a rubric and return the score and what was missed.

        rubric is a preset name like rag-answer, a path to a rubric file, or the rubric
        itself as YAML. query is the question the response answers. judge is a spec
        like ollama:qwen3:4b, TESSERA_JUDGE is used when it is left out.
        """
        return await grade(rubric, response, query, judge)

    async def compare_tool(
        a: str,
        b: str,
        query: str | None = None,
        rubric: str | None = None,
        judge: str | None = None,
    ) -> dict[str, Any]:
        """Say which of two responses is better, asked in both orders to cancel position bias."""
        return await compare(a, b, query, rubric, judge)

    async def grounding_tool(
        response: str, documents: list[str], judge: str | None = None
    ) -> dict[str, Any]:
        """List the sentences of a response that the documents don't support."""
        return await check_grounding(response, documents, judge)

    def presets_tool() -> dict[str, str]:
        """Names and descriptions of the rubrics that ship with tessera."""
        return list_presets()

    server.add_tool(grade_tool, name="grade")
    server.add_tool(compare_tool, name="compare")
    server.add_tool(grounding_tool, name="check_grounding")
    server.add_tool(presets_tool, name="list_presets")
    return server


def main() -> None:
    build_server().run()
