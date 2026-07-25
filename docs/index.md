# tessera

Grade model outputs against weighted rubrics, with small local models doing the
judging.

Most LLM-as-a-judge setups assume a large hosted model. Tessera goes the other way. It
expects a 1B to 8B model running on your own machine through Ollama, llama.cpp or
vLLM, and keeps every prompt small enough for that to work. Larger and hosted models
work too, through any OpenAI style endpoint.

## Install

Not on PyPI yet.

```bash
pip install "tessera-evals @ git+https://github.com/Neilblaze/tessera"
```

Extras are `local` for judges that run inside Python with transformers and `mcp` for
the MCP server.

## A first rubric

```python
import asyncio

from tessera import Criterion, Ollama, Rubric

rubric = Rubric(
    [
        Criterion("Says that Paris is the capital of France", weight=3),
        Criterion("Answers in one or two sentences", weight=1),
        Criterion("Makes up a population figure", weight=-2),
    ]
)


async def main() -> None:
    judge = Ollama("qwen3:4b", think=False)
    result = await rubric.grade(
        "Paris is the capital of France.",
        judge=judge,
        query="What is the capital of France?",
    )
    print(result.score)
    for r in result.criteria:
        print(r.verdict.value, r.requirement)


asyncio.run(main())
```

Not in async code? `rubric.grade_sync(...)` takes the same arguments and also works
inside a Jupyter notebook, where a loop is already running.

## Where next

- [Rubrics](rubrics.md) covers files, sections, checks and the presets that ship
  with tessera.
- [Scoring](scoring.md) has the formulas.
- [Graders](graders.md) are the different ways of asking the judge.
- [Grading agent runs](agents.md) and [multi agent runs](multi-agent.md) for
  trajectories, handoffs and blame.
- [More than one judge](panels.md) for juries, cascades, debates and checking the
  judges against people.
