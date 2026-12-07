"""Build a judge from a short string like ``ollama:qwen3:4b``.

The part before the first colon picks the backend, the rest is the model name.
A trailing ``@url`` points at a server somewhere other than the default port.

    ollama:qwen3:4b
    vllm:Qwen/Qwen3-4B-Instruct-2507@http://gpu-box:8000/v1
    llamacpp:any
    openrouter:qwen/qwen3-8b

Other packages can add providers, see :mod:`tessera.plugins`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tessera import plugins
from tessera.judges.base import Judge, judge_kind
from tessera.judges.keys import env_key, same_host
from tessera.judges.ollama import Ollama
from tessera.judges.openai import OpenAICompatible
from tessera.judges.systemone import DECISION_PROVIDERS


@dataclass(frozen=True)
class Provider:
    """Where an OpenAI compatible provider lives and which variable holds its key.

    A judge provider plugin can be one of these, and its specs then work like the
    built in providers', keys and caching included.
    """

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


def built_in_providers() -> set[str]:
    """Every provider name tessera knows without plugins, aliases and decision models too."""
    return {"ollama", "transformers", *PROVIDERS, *ALIASES, *DECISION_PROVIDERS}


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
        found = plugins.find(plugins.JUDGES, provider, _is_provider)
        if found is None:
            names = ", ".join(
                sorted({"ollama", "transformers", *PROVIDERS, *plugins.names(plugins.JUDGES)})
            )
            reason = plugins.why(plugins.JUDGES, provider)
            raise ValueError(
                f"unknown judge provider {provider!r}, try one of {names}"
                + (f". {reason[:1].upper()}{reason[1:]}" if reason else "")
            )
        if not isinstance(found, Provider):
            return _from_factory(provider, found, model, url, forward_keys, options)
        known = found
    return _openai_compatible(provider, known, model, url, forward_keys, options)


def _openai_compatible(
    provider: str,
    known: Provider,
    model: str,
    url: str | None,
    forward_keys: bool | None,
    options: dict[str, Any],
) -> Judge:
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


def _is_provider(found: Any) -> str | None:
    if isinstance(found, Provider):
        if not isinstance(found.base_url, str) or not found.base_url.startswith(
            ("http://", "https://")
        ):
            return f"its base_url {found.base_url!r} is not an http address"
        return None
    if callable(found):
        return None
    return f"{type(found).__name__} is neither a Provider nor a function that makes a judge"


def _from_factory(
    provider: str,
    factory: Any,
    model: str,
    url: str | None,
    forward_keys: bool | None,
    options: dict[str, Any],
) -> Judge:
    judge: Judge = factory(model, url, forward_keys=forward_keys, **options)
    if not isinstance(getattr(judge, "name", None), str) or not callable(
        getattr(judge, "complete", None)
    ):
        raise TypeError(
            f"the {provider!r} judge plugin made a {type(judge).__name__}, which is not a "
            "judge. A judge has a name and an async complete method"
        )
    if judge_kind(judge) == "decision":
        raise TypeError(
            f"the {provider!r} judge plugin made a decision model, judge plugins make chat "
            "judges. Pass a decision model to tessera.Decision in code instead"
        )
    return judge


def resolve(judge: Judge | str) -> Judge:
    """Pass judges through and turn spec strings into judges."""
    return from_spec(judge) if isinstance(judge, str) else judge
