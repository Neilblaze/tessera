"""Judges are the models that do the grading.

Anything with an async ``complete`` method works. Wrap a plain function with
``FunctionJudge`` when you already have client code you like, point
``OpenAICompatible`` at a local server, or just pass a spec string such as
``"ollama:qwen3:4b"``. Subclass ``JudgeWrapper`` to wrap a judge in code of your own.
"""

from tessera.judges.base import (
    Completion,
    FunctionJudge,
    Judge,
    JudgeWrapper,
    Message,
    Role,
    innermost,
    judge_kind,
)
from tessera.judges.detect import ServerInfo, autoconfigure, detect
from tessera.judges.http import HTTPJudge
from tessera.judges.local import Transformers
from tessera.judges.ollama import Ollama
from tessera.judges.openai import OpenAICompatible
from tessera.judges.pool import JudgePool
from tessera.judges.spec import PROVIDERS, Provider, from_spec, parse_spec, resolve
from tessera.judges.systemone import (
    Answers,
    DecisionModel,
    SystemOne,
    decision_model,
    is_decision_spec,
)

__all__ = [
    "PROVIDERS",
    "Answers",
    "Completion",
    "DecisionModel",
    "FunctionJudge",
    "HTTPJudge",
    "Judge",
    "JudgePool",
    "JudgeWrapper",
    "Message",
    "Ollama",
    "OpenAICompatible",
    "Provider",
    "Role",
    "ServerInfo",
    "SystemOne",
    "Transformers",
    "autoconfigure",
    "decision_model",
    "detect",
    "from_spec",
    "innermost",
    "is_decision_spec",
    "judge_kind",
    "parse_spec",
    "resolve",
]
