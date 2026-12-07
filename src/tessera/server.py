"""Tessera as an MCP server, so an agent or an editor can grade with it.

Run ``tessera mcp`` and point an MCP client at it over stdio. The judge comes from
``TESSERA_JUDGE``, for example ``TESSERA_JUDGE=ollama:qwen3:4b``.

Whoever calls the tools may be a model reading untrusted text, so the server only
uses judges its operator set up. A tool's ``judge`` argument has to match
``TESSERA_JUDGE`` or be listed in ``TESSERA_MCP_JUDGES``, a comma separated list.
``*`` in that list lets any spec for a provider tessera ships through except ones
with an ``@url``, which also need ``TESSERA_MCP_ALLOW_URLS=1``, and
``transformers:`` ones, which have to be listed by name, as do specs for plugin
providers. Specs that came in this way never get an env API key sent to a host
other than the provider's own. A rubric a call passes in can only use a plugin's
check type when ``TESSERA_MCP_CHECKS`` lists it.

Each call is capped on criteria, characters and grounding claims, see
:data:`LIMITS`. Errors come back as a short kind, like ``judge failed``, without
whatever the server said, unless ``TESSERA_MCP_VERBOSE_ERRORS=1``.

Needs the ``mcp`` extra, ``pip install "tessera-evals[mcp]"``. Version 1 and
version 2 of the mcp package both work.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from tessera import plugins, presets
from tessera.errors import TesseraError
from tessera.grounding import GroundingChecker, sentences
from tessera.judges import Judge, decision_model, from_spec, is_decision_spec, judge_kind
from tessera.judges.spec import built_in_providers, parse_spec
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
_TRUE = {"1", "true", "yes", "on"}

# what each tool tells a client about itself. The keys are camel case, the way they go
# on the wire, which both versions of the mcp package accept
TOOL_HINTS: dict[str, dict[str, Any]] = {
    "grade": {
        "title": "Grade a response against a rubric",
        "readOnlyHint": True,
        "openWorldHint": True,
    },
    "compare": {
        "title": "Compare two responses",
        "readOnlyHint": True,
        "openWorldHint": True,
    },
    "check_grounding": {
        "title": "Check a response against documents",
        "readOnlyHint": True,
        "openWorldHint": True,
    },
    "list_presets": {
        "title": "List the preset rubrics",
        "readOnlyHint": True,
        "openWorldHint": False,
    },
}

# per call caps, each can be changed with its env variable, 0 turns one off
LIMITS = {
    "TESSERA_MCP_MAX_CRITERIA": 50,
    "TESSERA_MCP_MAX_CHARS": 100_000,
    "TESSERA_MCP_MAX_CLAIMS": 200,
}


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _listed(name: str) -> list[str]:
    return [part.strip() for part in os.environ.get(name, "").split(",") if part.strip()]


def limit(name: str) -> int:
    """The cap called ``name``, from its env variable or the default in :data:`LIMITS`."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return LIMITS[name]
    try:
        return max(0, int(raw))
    except ValueError as exc:
        raise ValueError(f"{name} should be a whole number, got {raw!r}") from exc


def _within(name: str, size: int, what: str) -> None:
    cap = limit(name)
    if cap and size > cap:
        raise ValueError(f"{what} is {size}, over this server's limit of {cap}, set by {name}")


def _check_chars(*texts: str | None) -> None:
    _within("TESSERA_MCP_MAX_CHARS", sum(len(t) for t in texts if t), "the text to grade")


# refusals that 0.4.1 raised as other errors. each is a ValueError, so mcp 2 shows the
# caller why, and still the type it was, for code that catches that. the text is the same


class _NoPreset(ValueError, KeyError):
    # the text as given, a KeyError would quote it once more
    __str__ = Exception.__str__


class _BadYAML(ValueError, yaml.YAMLError):
    pass


class _WritesNoText(ValueError, TypeError):
    pass


def _writes_text(judge: Judge) -> Judge:
    """``judge``, refused if it is a decision model, which compare and grounding can't use."""
    if judge_kind(judge) == "decision":
        # what PerCriterion would refuse it with
        raise _WritesNoText(
            f"{judge.name} is a decision model and writes no text, grade with "
            "Decision instead of PerCriterion"
        )
    return judge


def load_rubric(spec: str) -> Rubric:
    """A rubric from a preset name, a rubric file path, or YAML or JSON text.

    Check types from plugins are refused, before the plugin is imported, unless
    ``TESSERA_MCP_CHECKS`` lists them.
    """
    allowed = _listed("TESSERA_MCP_CHECKS")
    with plugins.only(plugins.CHECKS, allowed, "list it in TESSERA_MCP_CHECKS to allow it"):
        return _read_rubric(spec)


def _read_rubric(spec: str) -> Rubric:
    spec = spec.strip()
    if spec.startswith("preset:"):
        try:
            text = presets.text(spec)
        except KeyError as exc:
            raise _NoPreset(str(exc)) from exc
        return Rubric.from_yaml(text)
    if spec in presets.names():
        return presets.load(spec)
    if "\n" not in spec and Path(spec).suffix.lower() in _SUFFIXES:
        path = Path(spec).expanduser()
        if not path.is_file():
            raise ValueError(f"no rubric file at {path}")
        return Rubric.load(path)
    try:
        data = yaml.safe_load(spec)
    except yaml.YAMLError as exc:
        raise _BadYAML(str(exc)) from exc
    if isinstance(data, str):
        # one line of text is one criterion
        return Rubric([data])
    if not isinstance(data, (dict, list)):
        raise ValueError("rubric should be a preset name, a file path, or YAML or JSON text")
    return Rubric.from_dict(data)


def _build(spec: str, forward_keys: bool | None) -> Judge:
    if is_decision_spec(spec):
        # grade picks the Decision grader for these, compare and grounding refuse them
        return decision_model(spec, forward_keys=forward_keys)
    return tune(from_spec(spec, forward_keys=forward_keys))


def allow_spec(spec: str) -> None:
    """Raise unless a tool call may use ``spec``, a judge its operator didn't name."""
    allowed = _listed("TESSERA_MCP_JUDGES")
    if "*" not in allowed:
        raise ValueError(
            f"this server doesn't use judge {spec!r}. Leave judge out to use "
            "TESSERA_JUDGE, or have the operator add it to TESSERA_MCP_JUDGES"
        )
    provider, _, url = parse_spec(spec)
    if provider not in built_in_providers():
        # a plugin is code the operator installed, but * shouldn't reach all of it
        raise ValueError(
            f"judge provider {provider!r} doesn't ship with tessera, so * doesn't cover it. "
            "Have the operator list the spec in TESSERA_MCP_JUDGES"
        )
    if url and not _flag("TESSERA_MCP_ALLOW_URLS"):
        raise ValueError("judge urls are off on this server, TESSERA_MCP_ALLOW_URLS=1 allows them")
    if provider == "transformers":
        raise ValueError(
            "transformers judges load model weights into the server, list the spec in "
            "TESSERA_MCP_JUDGES to allow it"
        )


def pick_judge(judge: Judge | str | None) -> Judge:
    """The judge for a tool call, from its ``judge`` argument or ``TESSERA_JUDGE``."""
    configured = os.environ.get("TESSERA_JUDGE", "").strip()
    if judge is None or (isinstance(judge, str) and not judge.strip()):
        if not configured:
            raise ValueError("no judge given, pass judge or set TESSERA_JUDGE")
        return _build(configured, None)
    if not isinstance(judge, str):
        return tune(judge)
    spec = judge.strip()
    if spec == configured or spec in _listed("TESSERA_MCP_JUDGES"):
        return _build(spec, None)
    allow_spec(spec)
    # a spec the caller made up never takes an env key to some other host
    return _build(spec, False)


def error_kind(error: str) -> str:
    """What kind of failure ``error`` was, without the detail a server sent back."""
    if _flag("TESSERA_MCP_VERBOSE_ERRORS"):
        return error
    if error.startswith("check raised"):
        return "check raised an exception"
    return error.split(", ", 1)[0][:80]


def summarise(result: GradeResult) -> dict[str, Any]:
    """The parts of a grade an agent can act on, kept short for its context."""
    return {
        "score": round(result.score, 4),
        "coverage": round(result.coverage, 4),
        "gated": result.gated,
        "critical_unknown": result.critical_unknown,
        "truncated": result.truncated,
        "sections": result.sections,
        "failed": [
            {"criterion": r.requirement, "weight": r.weight, "reason": r.reason}
            for r in result.failed
        ],
        "criteria": [
            {
                "id": r.id,
                "verdict": r.verdict.value,
                "reason": r.reason or (error_kind(r.error) if r.error else ""),
            }
            for r in result.criteria
        ],
        "not_graded": [r.id for r in result.criteria if r.verdict is Verdict.ERROR],
    }


async def grade(
    rubric: str,
    response: str,
    query: str | None = None,
    judge: Judge | str | None = None,
    min_coverage: float | None = None,
) -> dict[str, Any]:
    if min_coverage is not None and not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage is a share of the criteria weight, between 0 and 1")
    _check_chars(response, query)
    found = load_rubric(rubric)
    asked = sum(1 for c in found.criteria if c.check is None)
    _within("TESSERA_MCP_MAX_CRITERIA", asked, "the number of criteria")
    needs_judge = asked > 0
    result = await found.grade(
        response, judge=pick_judge(judge) if needs_judge else None, query=query
    )
    out = summarise(result)
    if min_coverage is not None and result.coverage < min_coverage:
        # too little was graded for the score to mean anything
        out["score"] = None
        out["error"] = f"coverage {result.coverage:.2f} is below {min_coverage:g}"
    return out


async def compare(
    a: str,
    b: str,
    query: str | None = None,
    rubric: str | None = None,
    judge: Judge | str | None = None,
) -> dict[str, Any]:
    _check_chars(a, b, query)
    criteria = load_rubric(rubric) if rubric else None
    if criteria is not None:
        _within("TESSERA_MCP_MAX_CRITERIA", len(criteria), "the number of criteria")
    found = await Pairwise(_writes_text(pick_judge(judge))).compare(
        a, b, query=query, rubric=criteria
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
    _check_chars(response, *documents)
    _within("TESSERA_MCP_MAX_CLAIMS", len(sentences(response)), "the number of sentences")
    found = await GroundingChecker(_writes_text(pick_judge(judge))).check(response, documents)
    return {
        "score": round(found.score, 4),
        "unsupported": found.unsupported,
        "checked": len(found.checked),
        "unchecked": found.unchecked,
        "coverage": round(found.coverage, 4),
    }


def list_presets() -> dict[str, str]:
    return presets.describe()


def sdk() -> tuple[Any, type[Exception]]:
    """The server class and the tool error class of the mcp package installed.

    Version 1 is tried first, so whatever runs on it today runs the same class.
    Version 2 renamed ``FastMCP`` to ``MCPServer``.
    """
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.server.fastmcp.exceptions import ToolError
    except ImportError:
        pass
    else:
        return FastMCP, ToolError
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError as ServerToolError
    except ImportError as exc:
        message = 'the mcp server needs the mcp package, pip install "tessera-evals[mcp]"'
        if exc.name != "mcp":
            # mcp is there but has neither server class
            message += f", {exc}"
        raise SystemExit(message) from exc
    return MCPServer, ServerToolError


def build_server() -> Any:
    server_class, tool_error = sdk()
    from mcp.types import ToolAnnotations

    server = server_class("tessera", instructions=INSTRUCTIONS)

    @contextmanager
    def refusals() -> Iterator[None]:
        # mcp 2 only shows the caller the text of a ToolError, so a refused call
        # says why there too. The text reads the same on mcp 1
        try:
            yield
        except (ValueError, TesseraError) as exc:
            raise tool_error(str(exc)) from exc

    async def grade_tool(
        rubric: str,
        response: str,
        query: str | None = None,
        judge: str | None = None,
        min_coverage: float | None = None,
    ) -> dict[str, Any]:
        """Grade a response against a rubric and return the score and what was missed.

        rubric is a preset name like rag-answer, a path to a rubric file, or the rubric
        itself as YAML. query is the question the response answers. Leave judge out to
        use the server's own judge. With min_coverage, between 0 and 1, score is null
        when less than that share of the rubric's weight could be graded.
        """
        with refusals():
            return await grade(rubric, response, query, judge, min_coverage)

    async def compare_tool(
        a: str,
        b: str,
        query: str | None = None,
        rubric: str | None = None,
        judge: str | None = None,
    ) -> dict[str, Any]:
        """Say which of two responses is better, asked in both orders to cancel position bias."""
        with refusals():
            return await compare(a, b, query, rubric, judge)

    async def grounding_tool(
        response: str, documents: list[str], judge: str | None = None
    ) -> dict[str, Any]:
        """List the sentences of a response that the documents don't support."""
        with refusals():
            return await check_grounding(response, documents, judge)

    def presets_tool() -> dict[str, str]:
        """Names and descriptions of the rubrics that ship with tessera."""
        return list_presets()

    for name, fn in (
        ("grade", grade_tool),
        ("compare", compare_tool),
        ("check_grounding", grounding_tool),
        ("list_presets", presets_tool),
    ):
        server.add_tool(fn, name=name, annotations=ToolAnnotations(**TOOL_HINTS[name]))
    return server


def main() -> None:
    build_server().run()
