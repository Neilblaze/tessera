<div class="tx-hero" markdown>

<p class="tx-kicker"><span>tessera</span>&ensp;rubric grading with small local judges</p>

# Grade big&nbsp;models *with small ones.*

<p class="tx-lead">A small model on your own machine answers each criterion of a weighted rubric as a plain yes or no, and every score shows the answers behind it.</p>

<div class="tx-actions" markdown="span">[Install](#install) [A first rubric](#a-first-rubric)</div>

</div>

Most LLM-as-a-judge setups assume a large hosted model. Tessera goes the other way. It expects a 1B to 8B model running on your own machine through Ollama, llama.cpp or vLLM, and keeps every prompt small enough for that to work. Larger and hosted models work too, through any OpenAI style endpoint.

## Install

Not on PyPI yet.

```bash
pip install "tessera-evals @ git+https://github.com/Neilblaze/tessera"
```

Extras are `local` for judges that run inside Python with transformers and `mcp` for the MCP server.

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

Not in async code? `rubric.grade_sync(...)` takes the same arguments and also works inside a Jupyter notebook, where a loop is already running.

## Where next

<div class="tx-cards" markdown>

- [Rubrics](rubrics.md)<br>
  Files, sections, checks and the presets that ship with tessera.
- [Scoring](scoring.md)<br>
  The formulas, from one verdict to the score of a whole rubric.
- [Graders](graders.md)<br>
  The different ways of asking the judge.
- [Grading agent runs](agents.md)<br>
  Trajectories, handoffs and blame, for one agent or [several](multi-agent.md).
- [More than one judge](panels.md)<br>
  Juries, cascades, debates and checking the judges against people.
- [Measuring the judge](calibrate.md)<br>
  Which criteria a small judge gets right, from a few dozen hand labels.

</div>
