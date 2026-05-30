"""Working out which local server is behind a URL, and what it allows.

Every OpenAI style server answers ``/v1/chat/completions`` but they differ in the
details that matter for grading, mostly the real context window. A few cheap GET
requests are usually enough to tell them apart.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from tessera.judges.base import Judge
from tessera.judges.ollama import Ollama
from tessera.judges.openai import OpenAICompatible


@dataclass
class ServerInfo:
    """What a probe found. ``context`` is the window the server will actually use."""

    kind: str
    base_url: str
    models: list[str] = field(default_factory=list)
    context: int | None = None
    notes: list[str] = field(default_factory=list)


# servers with a quirk worth telling the user about
NOTES = {
    "ollama": "the default num_ctx is small and prompts past it are cut silently, tune() sets it",
    "lmstudio": "only accepts json_schema response formats, json_object is rejected",
    "mlx": "returns top_logprobs unsorted, the logprob grader copes",
    "llamacpp": "the context is split between parallel slots, -np 4 means a quarter each",
    "jan": "runs llama.cpp underneath, the context window is set per model in its settings",
}


def _root(base_url: str) -> str:
    url = base_url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


async def _get(client: httpx.AsyncClient, url: str) -> httpx.Response | None:
    try:
        response = await client.get(url)
    except httpx.HTTPError:
        return None
    return response if response.status_code < 400 else None


def _json(response: httpx.Response | None) -> Any:
    if response is None:
        return None
    try:
        return response.json()
    except ValueError:
        return None


async def detect(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout: float = 5.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ServerInfo:
    """Probe ``base_url`` and say what kind of server it is.

    Never raises for an unknown server, ``kind`` is just ``"openai"`` then.
    """
    root = _root(base_url)
    v1 = root + "/v1"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=timeout, headers=headers, transport=transport) as client:
        version = _json(await _get(client, root + "/api/version"))
        if isinstance(version, Mapping) and "version" in version:
            tags = _json(await _get(client, root + "/api/tags")) or {}
            names = [m.get("name", "") for m in tags.get("models", []) if isinstance(m, Mapping)]
            notes = [f"ollama {version['version']}", NOTES["ollama"]]
            return ServerInfo("ollama", root, names, None, notes)

        studio = _json(await _get(client, root + "/api/v0/models"))
        if isinstance(studio, Mapping) and isinstance(studio.get("data"), list):
            models = [m for m in studio["data"] if isinstance(m, Mapping)]
            loaded = [m for m in models if m.get("state") == "loaded"] or models
            context = next(
                (m.get("loaded_context_length") or m.get("max_context_length") for m in loaded),
                None,
            )
            names = [m.get("id", "") for m in models]
            return ServerInfo("lmstudio", v1, names, context, [NOTES["lmstudio"]])

        props = _json(await _get(client, root + "/props"))
        if isinstance(props, Mapping) and "default_generation_settings" in props:
            # n_ctx in the generation settings is per slot, which is what one request gets
            settings = props["default_generation_settings"] or {}
            context = settings.get("n_ctx") or props.get("n_ctx")
            kind = "jan" if root.endswith(":1337") else "llamacpp"
            names = await _model_ids(client, v1)
            return ServerInfo(kind, v1, names, context, [NOTES[kind]])

        response = await _get(client, v1 + "/models")
        listing = _json(response)
        server = response.headers.get("server", "").lower() if response is not None else ""
        data = listing.get("data", []) if isinstance(listing, Mapping) else []
        data = [m for m in data if isinstance(m, Mapping)]
        names = [str(m.get("id", "")) for m in data]
        owners = {str(m.get("owned_by", "")).lower() for m in data}
        context = next((m["max_model_len"] for m in data if m.get("max_model_len")), None)
        if "vllm" in owners:
            return ServerInfo("vllm", v1, names, context)
        if "sglang" in owners:
            return ServerInfo("sglang", v1, names, context)
        if "llama.cpp" in server or "llamacpp" in owners:
            return ServerInfo("llamacpp", v1, names, None, [NOTES["llamacpp"]])
        if root.endswith(":1337"):
            return ServerInfo("jan", v1, names, None, [NOTES["jan"]])
        # mlx_lm.server is a plain http.server, and nearly everything it runs comes from
        # the mlx-community org
        if "basehttp" in server and any("mlx" in n.lower() for n in names):
            return ServerInfo("mlx", v1, names, None, [NOTES["mlx"]])
        return ServerInfo("openai", v1, names, context)


async def _model_ids(client: httpx.AsyncClient, v1: str) -> list[str]:
    data = _json(await _get(client, v1 + "/models")) or {}
    return [m.get("id", "") for m in data.get("data", []) if isinstance(m, Mapping)]


async def autoconfigure(
    judge: Judge, *, transport: httpx.AsyncBaseTransport | None = None
) -> ServerInfo:
    """Detect the server behind ``judge`` and fill in what was left unset.

    Sets the context window of an OpenAI style judge from what the server reports,
    and adds a note when the judge's model is not one the server has. A window set by
    hand is left alone.
    """
    if not isinstance(judge, (Ollama, OpenAICompatible)):
        raise TypeError("only HTTP judges can be detected")
    api_key = judge.api_key if isinstance(judge, OpenAICompatible) else None
    info = await detect(judge.base_url, api_key=api_key, transport=transport or judge._transport)
    if info.models and not _served(judge.model, info.models):
        info.notes.append(f"{judge.model} is not among the models the server lists")
    if isinstance(judge, OpenAICompatible) and info.context and judge.context_window is None:
        judge.context_window = int(info.context)
    return info


def _served(model: str, names: list[str]) -> bool:
    if model in names:
        return True
    # ollama tags a bare model name as latest
    return ":" not in model and f"{model}:latest" in names
