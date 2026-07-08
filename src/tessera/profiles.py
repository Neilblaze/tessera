"""What we know about common small models when they act as judges.

A profile records the context window a model was trained for, whether it thinks
before answering and how to switch that off, plus a few quirks worth knowing. The
graders use it to pick sane defaults, and :func:`tune` applies the switches to a
judge so you don't have to remember which template wants which flag.

Profiles are matched by Hugging Face id, Ollama tag or the short key, and quantised
variants resolve to their base model. The table itself lives in ``data/profiles.yaml``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources
from typing import Literal

from tessera.judges.base import Judge
from tessera.judges.http import HTTPJudge

Thinking = Literal["off", "on", "toggle"]
# how to turn thinking off when it is a toggle
#   kwarg    chat_template_kwargs enable_thinking false, or think false on ollama
#   flag     a /no_think line in the system prompt
#   default  already off unless you ask for it
NoThink = Literal["kwarg", "flag", "default"]

# grading prompts are short, so there is no reason to ask a server for more than this
GRADING_CONTEXT = 8192


@dataclass(frozen=True)
class Profile:
    key: str
    hf: str
    params: float
    context: int
    released: str
    license: str
    thinking: Thinking = "off"
    no_think: NoThink | None = None
    ollama: str | None = None
    system_role: bool = True
    kind: Literal["chat", "judge"] = "chat"
    notes: str = ""

    @property
    def grading_context(self) -> int:
        return min(self.context, GRADING_CONTEXT)

    @property
    def max_tokens(self) -> int:
        """A reply budget that leaves room for thinking when the model does it."""
        return 200 if self.thinking == "off" else 1024


def _load() -> tuple[Profile, ...]:
    import yaml

    text = resources.files("tessera").joinpath("data/profiles.yaml").read_text("utf-8")
    return tuple(Profile(**row) for row in yaml.safe_load(text))


PROFILES: tuple[Profile, ...] = _load()

_BY_NAME: dict[str, Profile] = {}
for _profile in PROFILES:
    for _name in (_profile.key, _profile.hf, _profile.hf.split("/")[-1], _profile.ollama):
        if _name:
            _BY_NAME.setdefault(_name.lower(), _profile)

# quantisation and packaging suffixes that don't change which model it is
_SUFFIX = re.compile(
    r"([-_.:](gguf|mlx|awq|gptq|qat|fp8|fp16|bf16|int4|int8|nvfp4|mxfp4|dynamic|latest|"
    r"\d+bit|q\d(_[a-z0-9]+)*|w\d+a\d+))+$",
    re.IGNORECASE,
)


def find(model: str) -> Profile | None:
    """Look up a profile by HF id, Ollama tag or key. Returns None when unknown."""
    name = model.strip().lower()
    for prefix in ("hf.co/", "huggingface.co/"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    candidates = [name, name.split("/")[-1]]
    for candidate in list(candidates):
        stripped = candidate
        while True:
            shorter = _SUFFIX.sub("", stripped)
            if shorter == stripped:
                break
            stripped = shorter
        candidates.append(stripped)
        # ollama tags carry the quant after a dash, like the q8_0 in qwen3 4b-q8_0
        if ":" in candidate:
            base, _, tag = candidate.partition(":")
            candidates.append(f"{base}:{tag.split('-')[0]}")
    for candidate in candidates:
        if candidate in _BY_NAME:
            return _BY_NAME[candidate]
    return None


def for_judge(judge: Judge) -> Profile | None:
    model = getattr(judge, "model", None) or getattr(judge, "name", "")
    return find(str(model)) if model else None


def tune(judge: Judge) -> Judge:
    """Apply what the profile knows to ``judge`` in place and return it.

    Turns thinking off on models where it is optional, asks Ollama for a context
    window big enough to grade in, and folds the system prompt into the user turn
    for templates without a system role. Unknown models are left alone.
    """
    from tessera.judges.local import Transformers
    from tessera.judges.ollama import Ollama
    from tessera.judges.openai import OpenAICompatible

    profile = for_judge(judge)
    if profile is None:
        return judge
    if isinstance(judge, Ollama):
        if judge.num_ctx is None:
            judge.num_ctx = profile.grading_context
        if profile.thinking == "toggle" and profile.no_think != "default" and judge.think is None:
            judge.think = False
    elif isinstance(judge, OpenAICompatible):
        if judge.context_window is None:
            judge.context_window = profile.grading_context
        if profile.thinking == "toggle" and profile.no_think == "kwarg":
            kwargs = judge.extra_body.setdefault("chat_template_kwargs", {})
            kwargs.setdefault("enable_thinking", False)
    elif isinstance(judge, Transformers):
        if profile.thinking == "toggle" and profile.no_think == "kwarg":
            judge.template_kwargs.setdefault("enable_thinking", False)
    if isinstance(judge, (HTTPJudge, Transformers)):
        if profile.thinking == "toggle" and profile.no_think == "flag" and not judge.system_suffix:
            judge.system_suffix = "/no_think"
        if not profile.system_role:
            judge.fold_system = True
    return judge
