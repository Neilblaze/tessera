"""Judges that run inside the Python process with Hugging Face transformers.

No server to start, which suits notebooks, CI jobs on a GPU box and models no server
supports yet. It is slower than vLLM or llama.cpp, generation runs one request at a
time, so keep the grader's concurrency at 1 or 2.

Needs the ``local`` extra, ``pip install "tessera-evals[local]"``.
"""

from __future__ import annotations

import asyncio
import re
import threading
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from tessera.errors import JudgeError
from tessera.judges.base import Completion, Message, shape_messages

SpecialTokens = Literal["escape", "keep"]

_warned = False


class Transformers:
    """A causal language model loaded with transformers.

    ``model`` is a Hugging Face id or a local path. Pass ``model`` and ``tokenizer``
    objects you already loaded to skip loading. ``template_kwargs`` go to the chat
    template on every call, ``{"enable_thinking": False}`` for Qwen3 and friends,
    which :func:`tessera.profiles.tune` sets for you.

    The chat template reads a control token like ``<|im_end|>`` in a message as the
    real thing, so a response holding one can end its turn and write the judge's
    reply. ``special_tokens="escape"`` puts a space after the first character of each
    control token the model's template uses, and of its bos and eos tokens, in every
    message before the template reads it. ``"keep"`` leaves the messages as they are.
    Left out, it keeps them too, with a ``FutureWarning`` the first time a message
    holds one, and escaping becomes the default in 0.5.
    """

    def __init__(
        self,
        model: str | Any,
        *,
        tokenizer: Any = None,
        device: str | None = None,
        dtype: str = "auto",
        context_window: int | None = None,
        template_kwargs: Mapping[str, Any] | None = None,
        fold_system: bool = False,
        system_suffix: str = "",
        special_tokens: SpecialTokens | None = None,
    ) -> None:
        if special_tokens not in (None, "escape", "keep"):
            raise ValueError(
                f"special_tokens should be escape, keep or None, got {special_tokens!r}"
            )
        self.special_tokens = special_tokens
        # read from the tokenizer once it is loaded
        self._controls: re.Pattern[str] | None = None
        self._controls_read = False
        if isinstance(model, str):
            self.model = model
            self._model: Any = None
        else:
            self.model = str(getattr(getattr(model, "config", None), "_name_or_path", "local"))
            self._model = model
        self._tokenizer = tokenizer
        self.name = f"transformers:{self.model}"
        self.device = device
        self.dtype = dtype
        self._context_window = context_window
        self.template_kwargs: dict[str, Any] = dict(template_kwargs or {})
        self.fold_system = fold_system
        self.system_suffix = system_suffix
        self._lock = threading.Lock()

    def cache_identity(self) -> dict[str, Any]:
        """Settings that change the answer where not at default, like thinking on or off."""
        found: dict[str, Any] = {}
        if self.template_kwargs:
            found["template_kwargs"] = self.template_kwargs
        if self.fold_system:
            found["fold_system"] = True
        if self.system_suffix:
            found["system_suffix"] = self.system_suffix
        if self.special_tokens == "escape":
            # only when on, so the keys of every judge that leaves it out stay the same
            found["special_tokens"] = "escape"
        return found

    def _guard(self, tokenizer: Any, messages: list[Message]) -> list[Message]:
        """``messages`` with the model's control tokens broken up, when escaping is on."""
        if self.special_tokens == "keep":
            return messages
        if not self._controls_read:
            self._controls = control_pattern(tokenizer)
            self._controls_read = True
        pattern = self._controls
        if pattern is None:
            return messages
        if self.special_tokens is None:
            found = next((m for m in (pattern.search(x["content"]) for x in messages) if m), None)
            if found is not None:
                _warn_once(self.model, found.group())
            return messages

        def escape(match: re.Match[str]) -> str:
            token = match.group()
            return token[0] + " " + token[1:]

        return [{"role": m["role"], "content": pattern.sub(escape, m["content"])} for m in messages]

    def _load(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise JudgeError(
                'in process judges need transformers, pip install "tessera-evals[local]"'
            ) from exc
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        if self._model is None:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model, torch_dtype=self.dtype, device_map=self.device or "auto"
            )
            self._model.eval()
        return self._tokenizer, self._model

    @property
    def context_window(self) -> int | None:
        if self._context_window is not None:
            return self._context_window
        config = getattr(self._model, "config", None)
        size = getattr(config, "max_position_embeddings", None)
        return int(size) if isinstance(size, int) else None

    @context_window.setter
    def context_window(self, value: int | None) -> None:
        self._context_window = value

    async def complete(self, messages: Sequence[Message], **options: Any) -> Completion:
        return await asyncio.to_thread(self._generate, list(messages), options)

    def _template_kwargs(self, options: Mapping[str, Any]) -> dict[str, Any]:
        kwargs = dict(self.template_kwargs)
        extra = options.get("extra_body") or {}
        # the guardian grader and friends send template kwargs the vllm way
        kwargs.update(extra.get("chat_template_kwargs") or {})
        return kwargs

    def _generate(self, messages: list[Message], options: Mapping[str, Any]) -> Completion:
        with self._lock:
            tokenizer, model = self._load()
            shaped = shape_messages(
                messages, fold_system=self.fold_system, system_suffix=self.system_suffix
            )
            shaped = self._guard(tokenizer, shaped)
            try:
                inputs = tokenizer.apply_chat_template(
                    shaped,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                    **self._template_kwargs(options),
                )
            except Exception as exc:
                raise JudgeError(f"chat template failed for {self.model}, {exc}") from exc
            inputs = inputs.to(model.device)
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            limit = self.context_window
            if limit is not None and prompt_tokens >= limit:
                raise JudgeError(f"prompt has {prompt_tokens} tokens, the model takes {limit}")

            temperature = float(options.get("temperature") or 0.0)
            budget = int(options.get("max_tokens") or 256)
            settings: dict[str, Any] = {
                "max_new_tokens": budget,
                "do_sample": temperature > 0,
                "pad_token_id": tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id,
                "return_dict_in_generate": True,
            }
            if temperature > 0:
                settings["temperature"] = temperature
                if options.get("top_p") is not None:
                    settings["top_p"] = options["top_p"]
            if options.get("stop"):
                stop = options["stop"]
                settings["stop_strings"] = [stop] if isinstance(stop, str) else list(stop)
                settings["tokenizer"] = tokenizer
            want = bool(options.get("logprobs"))
            if want:
                # raw logits, the processed scores have the sampling settings baked in
                settings["output_logits"] = True
            if options.get("seed") is not None:
                import torch

                torch.manual_seed(int(options["seed"]))

            output = model.generate(**inputs, **settings)
            new = output.sequences[0][prompt_tokens:]
            text = tokenizer.decode(new, skip_special_tokens=True)
            top = (
                self._top_logprobs(tokenizer, output, int(options.get("top_logprobs") or 5))
                if want
                else None
            )
            return Completion(
                text=text,
                model=self.model,
                finish_reason="length" if len(new) >= budget else "stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=len(new),
                top_logprobs=top,
            )

    @staticmethod
    def _top_logprobs(tokenizer: Any, output: Any, k: int) -> list[list[tuple[str, float]]]:
        import torch

        out = []
        for logits in output.logits or ():
            logprobs = torch.log_softmax(logits[0].float(), dim=-1)
            values, ids = logprobs.topk(k)
            out.append(
                [
                    (tokenizer.decode([int(i)]), float(v))
                    for v, i in zip(values.tolist(), ids.tolist(), strict=True)
                ]
            )
        return out


def control_tokens(tokenizer: Any) -> list[str]:
    """The special tokens ``tokenizer``'s chat template writes, and its bos and eos.

    Longest first, so a token that starts another one is matched after it.
    """
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, Mapping):
        # named templates, tool use and the like
        template = "\n".join(str(t) for t in template.values())
    if not isinstance(template, str):
        template = ""
    found: set[str] = set()
    added = getattr(tokenizer, "added_tokens_decoder", None)
    for token in added.values() if isinstance(added, Mapping) else ():
        content = getattr(token, "content", None)
        if getattr(token, "special", False) and isinstance(content, str) and content.strip():
            if content in template:
                found.add(content)
    for name in ("bos_token", "eos_token"):
        value = getattr(tokenizer, name, None)
        if isinstance(value, str) and value.strip():
            found.add(value)
    return sorted(found, key=lambda t: (-len(t), t))


def control_pattern(tokenizer: Any) -> re.Pattern[str] | None:
    """A pattern for :func:`control_tokens`, None when the tokenizer has none."""
    tokens = control_tokens(tokenizer)
    return re.compile("|".join(re.escape(t) for t in tokens)) if tokens else None


def _warn_once(model: str, token: str) -> None:
    global _warned
    if _warned:
        return
    _warned = True
    warnings.warn(
        f"a message to {model} holds {token!r}, one of its control tokens, and the chat "
        "template reads it as one, so graded text can end its turn early. Pass "
        "special_tokens='escape' to break such tokens up, which becomes the default in "
        "0.5, or special_tokens='keep' to keep this",
        FutureWarning,
        stacklevel=2,
    )
