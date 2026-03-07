"""Graders turn a rubric and a judge into a score."""

from tessera.graders.base import Grader
from tessera.graders.per_criterion import PerCriterion

__all__ = ["Grader", "PerCriterion"]
