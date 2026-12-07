"""Build a judge from a short string like ``ollama:qwen3:4b``.

The part before the first colon picks the backend, the rest is the model name.
A trailing ``@url`` points at a server somewhere other than the default port.

    ollama:qwen3:4b
    vllm:Qwen/Qwen3-4B-Instruct-2507@http://gpu-box:8000/v1
    llamacpp:any
    openrouter:qwen/qwen3-8b
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tessera.judges.base import Judge
from tessera.judges.keys import env_key, same_host
from tessera.judges.ollama import Ollama
from tessera.judges.openai import OpenAICompatible
from tessera.judges.systemone import DECISION_PROVIDERS


@dataclass(frozen=True)
class Provider:
    base_url: str
    # environment variable holding the api key, if the server wants one
    key_env: str | None = None


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "vllm": Provider("http://localhost:8000/v1"),
    "sglang": Provider("http://localhost:30000/v1"),
    "llamacpp": Provider("http://localhost:8080/v1"),
    "lmstudio": Provider("http://localhost:1234/v1"),
    "localai": Provider("http://localhost:8080/v1"),
    "mlx": Provider("http://localhost:8080/v1"),
    "jan": Provider("http://localhost:1337/v1"),
    "openrouter": Provider("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": Provider("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "together": Provider("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "hf": Provider("https://router.huggingface.co/v1", "HF_TOKEN"),
}

ALIASES = {"llama.cpp": "llamacpp", "llama-cpp": "llamacpp", "lm-studio": "lmstudio"}
OLLAMA_URL = "http://localhost:11434"


def default_urls() -> set[str]:
    """Every address a spec uses when it has no ``@url``."""
    return {p.base_url.rstrip("/") for p in PROVIDERS.values()} | {OLLAMA_URL}


def parse_spec(spec: str) -> tuple[str, str, str | None]:
    """Split a spec into ``(provider, model, url)``."""
    provider, sep, rest = spec.strip().partition(":")
    provider = ALIASES.get(provider.lower(), provider.lower())
    if not sep or not rest:
        raise ValueError(f"judge spec {spec!r} should look like 'provider:model'")
    model, at, url = rest.rpartition("@")
    if at and url.startswith(("http://", "https://")):
        return provider, model, url
    return provider, rest, None


def from_spec(spec: str, *, forward_keys: bool | None = None, **options: Any) -> Judge:
    """Make a judge from ``spec``. Extra keyword arguments go to the judge class.

    A hosted provider's key, like ``OPENAI_API_KEY``, comes from the environment.
    ``forward_keys`` says whether it goes along when ``@url`` points somewhere else,
    see :mod:`tessera.judges.keys`.
    """
    provider, model, url = parse_spec(spec)
    if provider in DECISION_PROVIDERS:
        raise ValueError(
            f"{spec!r} is a decision model, it answers with probabilities and writes no "
            f"text, grade with tessera.Decision({spec!r})"
        )
    if provider == "transformers":
        from tessera.judges.local import Transformers

        return Transformers(model, **options)
    if provider == "ollama":
        if url:
            options.setdefault("host", url)
        local = Ollama(model, **options)
        local.home_url = OLLAMA_URL
        return local
    known = PROVIDERS.get(provider)
    if known is None:
        names = ", ".join(sorted(["ollama", "transformers", *PROVIDERS]))
        raise ValueError(f"unknown judge provider {provider!r}, try one of {names}")
    options.setdefault("base_url", url or known.base_url)
    if known.key_env and "api_key" not in options:
        target = str(options["base_url"])
        key = env_key(provider, known.key_env, target, known.base_url, forward_keys)
        if key is None and same_host(target, known.base_url):
            raise ValueError(f"{provider} needs an api key, set {known.key_env}")
        options["api_key"] = key
    judge = OpenAICompatible(model, **options)
    judge.home_url = known.base_url
    return judge


def resolve(judge: Judge | str) -> Judge:
    """Pass judges through and turn spec strings into judges."""
    return from_spec(judge) if isinstance(judge, str) else judge
