"""Weighted rubric evaluation with small language models as judges."""

from tessera.criterion import Criterion
from tessera.graders import Grader, PerCriterion
from tessera.judges import Completion, FunctionJudge, Judge, Message, Ollama, OpenAICompatible
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric

__version__ = "0.1.0.dev0"

__all__ = [
    "Completion",
    "Criterion",
    "CriterionResult",
    "FunctionJudge",
    "GradeResult",
    "Grader",
    "Judge",
    "Message",
    "Ollama",
    "OpenAICompatible",
    "PerCriterion",
    "Rubric",
    "Verdict",
]
