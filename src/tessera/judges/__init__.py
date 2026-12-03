"""Judges are the models that do the grading.

Anything with an async ``complete`` method works. Wrap a plain function with
``FunctionJudge`` when you already have client code you like, point
``OpenAICompatible`` at a local server, or just pass a spec string such as
``"ollama:qwen3:4b"``.
"""

from tessera.judges.base import Completion, FunctionJudge, Judge, Message, Role
from tessera.judges.detect import ServerInfo, autoconfigure, detect
from tessera.judges.http import HTTPJudge
from tessera.judges.local import Transformers
from tessera.judges.ollama import Ollama
from tessera.judges.openai import OpenAICompatible
from tessera.judges.spec import PROVIDERS, from_spec, parse_spec, resolve
from tessera.judges.systemone import Answers, SystemOne, decision_model, is_decision_spec

__all__ = [
    "PROVIDERS",
    "Answers",
    "Completion",
    "FunctionJudge",
    "HTTPJudge",
    "Judge",
    "Message",
    "Ollama",
    "OpenAICompatible",
    "Role",
    "ServerInfo",
    "SystemOne",
    "Transformers",
    "autoconfigure",
    "decision_model",
    "detect",
    "from_spec",
    "is_decision_spec",
    "parse_spec",
    "resolve",
]
