"""A rubric an agent can call on its own draft before it answers.

Give an agent this tool and it can check a draft against the same rubric it will be
graded with, read what it missed, and try again. Small agents improve a lot from
one round of this and very little from the third, and they will happily call it
forever, so the number of checks per run is capped.

Keep in mind the agent sees the criteria it failed. That is the point, but it also
means a rubric used here should not be the only one used to grade the final answer.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from tessera._sync import run_sync
from tessera.graders.base import Grader
from tessera.judges import Judge
from tessera.rubric import Rubric

DESCRIPTION = (
    "Check a draft answer against the grading rubric before giving it. Returns a score "
    "between 0 and 1 and the criteria the draft misses, with reasons. Fix those and "
    "check again, or answer if it passes."
)

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "draft": {"type": "string", "description": "The full answer you plan to give."},
        "question": {
            "type": "string",
            "description": "The question the draft answers, if it isn't obvious.",
        },
    },
    "required": ["draft"],
    "additionalProperties": False,
}


class RubricTool:
    """A rubric wrapped as a function tool.

    ``threshold`` is the score that counts as passing. ``max_calls`` caps how many
    checks one run gets, call :meth:`reset` between runs. ``question`` is used when
    the agent doesn't pass one.
    """

    def __init__(
        self,
        rubric: Rubric,
        judge: Grader | Judge | str,
        *,
        name: str = "check_draft",
        description: str = DESCRIPTION,
        threshold: float = 0.8,
        max_calls: int = 3,
        question: str | None = None,
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls should be at least 1")
        self.rubric = rubric
        self.judge = judge
        self.name = name
        self.description = description
        self.threshold = threshold
        self.max_calls = max_calls
        self.question = question
        self.calls = 0

    def reset(self) -> None:
        self.calls = 0

    def chat_schema(self) -> dict[str, Any]:
        """The tool in Chat Completions form, for the ``tools`` list."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": PARAMETERS,
            },
        }

    def responses_schema(self) -> dict[str, Any]:
        """The tool in Responses API form."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": PARAMETERS,
        }

    def input_schema(self) -> dict[str, Any]:
        """Name, description and a JSON schema, for APIs that call it input_schema."""
        return {"name": self.name, "description": self.description, "input_schema": PARAMETERS}

    async def run(self, arguments: Mapping[str, Any] | str) -> str:
        """Run a check from the arguments the model sent and return text for it to read."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                return 'The arguments were not valid JSON. Send {"draft": "..."}.'
        if not isinstance(arguments, Mapping):
            return "Send the arguments as an object with a draft field."
        draft = arguments.get("draft")
        if not isinstance(draft, str) or not draft.strip():
            return "The draft was empty. Send the full answer you plan to give as draft."
        if self.calls >= self.max_calls:
            return (
                f"You have used all {self.max_calls} checks for this task. Stop checking "
                "and give your best answer now."
            )
        self.calls += 1
        question = arguments.get("question") if isinstance(arguments.get("question"), str) else None
        return await self.check(draft, question or self.question)

    async def check(self, draft: str, question: str | None = None) -> str:
        if isinstance(self.judge, Grader):
            result = await self.rubric.grade(draft, grader=self.judge, query=question)
        else:
            result = await self.rubric.grade(draft, judge=self.judge, query=question)
        left = self.max_calls - self.calls
        lines = [f"score {result.score:.2f}, passing is {self.threshold:.2f}"]
        missed = result.failed
        if result.score >= self.threshold and not result.gated:
            lines.append("The draft passes. Give it as your answer.")
            if missed:
                lines.append("Small things you could still fix:")
        elif result.gated:
            lines.append("A must have criterion failed, the draft can't pass until it is fixed.")
        for r in missed:
            kind = "avoid" if r.weight < 0 else "missing"
            note = f" ({r.reason})" if r.reason else ""
            lines.append(f"- {kind}: {r.requirement}{note}")
        if result.errors:
            lines.append(f"{len(result.errors)} criteria could not be checked this time.")
        if result.score < self.threshold:
            lines.append(
                f"Fix these and check again, {left} checks left."
                if left
                else "No checks left, answer now."
            )
        return "\n".join(lines)

    def run_sync(self, arguments: Mapping[str, Any] | str) -> str:
        return run_sync(self.run(arguments))

    def to_smolagents(self) -> Any:
        """The same tool as a smolagents ``Tool`` instance."""
        try:
            from smolagents import Tool
        except ImportError as exc:
            raise ImportError("to_smolagents needs smolagents installed") from exc

        owner = self

        class _RubricCheck(Tool):  # type: ignore[misc]
            name = owner.name
            description = owner.description
            inputs = {
                "draft": {"type": "string", "description": "The full answer you plan to give."},
                "question": {
                    "type": "string",
                    "description": "The question the draft answers.",
                    "nullable": True,
                },
            }
            output_type = "string"

            def forward(self, draft: str, question: str | None = None) -> str:
                return owner.run_sync({"draft": draft, "question": question})

        return _RubricCheck()
