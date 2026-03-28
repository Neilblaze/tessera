# tessera

Grade model outputs against weighted rubrics, with small local models doing the judging.

Most LLM-as-a-judge setups assume a large hosted model. Tessera goes the other way. It
expects a 1B to 8B model running on your own machine through Ollama, llama.cpp or vLLM,
and keeps every prompt small enough for that to work.

> Early days. Expect the API to move around.

## Install

Not on PyPI yet, so install from a checkout.

```bash
git clone https://github.com/Neilblaze/tessera
cd tessera
uv sync
```

## Quick look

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

## Judges

A judge can be an object or a short spec string. The part before the first colon picks
the backend.

```python
await rubric.grade(answer, judge="ollama:qwen3:4b")
await rubric.grade(answer, judge="llamacpp:any")
await rubric.grade(answer, judge="vllm:Qwen/Qwen3-4B-Instruct-2507@http://gpu-box:8000/v1")
```

Known backends are `ollama`, `vllm`, `sglang`, `llamacpp`, `lmstudio`, `localai`, `mlx`
and `jan` for local servers, plus `openai`, `openrouter`, `groq`, `together` and `hf`
for hosted ones (those read their key from the usual environment variable).

## Scoring

Every criterion has a weight. Positive weights are things you want to see, negative
weights are mistakes. The judge answers YES or NO for each criterion on its own, and the
score is

$$
s = \mathrm{clip}\left(\frac{\sum_i w_i v_i}{\sum_{i \mid w_i > 0} w_i},\ 0,\ 1\right)
$$

where $v_i$ is 1 when the judge said YES and 0 otherwise. A rubric that only lists
mistakes starts at 1 and loses points for each one it finds.

## License

Apache 2.0, see [LICENSE](LICENSE).
