# tessera

Grade model outputs against weighted rubrics, with small local models doing the judging.

Most LLM-as-a-judge setups assume a large hosted model. Tessera goes the other way. It
expects a 1B to 8B model running on your own machine through Ollama, llama.cpp or vLLM,
and keeps every prompt small enough for that to work.

> Early days. Expect the API to move around.

## Install

Not on PyPI yet. Install straight from GitHub, or from a checkout if you want to hack on it.

```bash
pip install "tessera-evals @ git+https://github.com/Neilblaze/tessera"
```

```bash
git clone https://github.com/Neilblaze/tessera
cd tessera
uv sync
```

The distribution is called `tessera-evals` because the plain name is taken on PyPI.
The import name is still `tessera`.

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

## Model profiles

Tessera keeps notes on about seventy small models in
[`profiles.yaml`](src/tessera/data/profiles.yaml): trained context, whether the model
thinks before answering and how to turn that off, and template quirks. Graders read it
to pick a context window and a reply budget. `tune` goes further and applies the
switches to your judge.

```python
from tessera.profiles import tune

judge = tune(Ollama("qwen3:4b"))  # think=False, num_ctx=8192
```

Unknown models are left alone, so a private fine tune works the same as before.

## Checks

Some criteria don't need a model at all. Give them a `check` and they are decided in
Python, on the full response, before the judge sees anything.

```python
from tessera.checks import Contains, Json, Length, Regex

rubric = Rubric(
    [
        Criterion("Explains the refund policy", weight=3),
        Criterion(check=Length(max=120), weight=1),
        Criterion(check=Regex(pattern=r"ORD-\d{6}"), weight=1),
        Criterion("Promises a refund date", check=Contains(text="guarantee"), weight=-2),
    ]
)
```

Built in checks are `contains`, `regex`, `length`, `json`, `starts_with`, `ends_with`,
`bullets` and `case`. A plain function that takes the response and returns a bool or a
float works too. A rubric made only of checks can be graded without a judge.

## Command line

```bash
tessera validate rubric.yaml
tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b
tessera grade rubric.yaml -i answers.jsonl -o graded.jsonl -j llamacpp:any -g batched
```

Each line of the jsonl file needs a `response`, and may carry a `query`, an `id` and
its own `rubric`. Anything else is kept as metadata. Add `--cache judge.sqlite` to skip
repeat calls while you tune a rubric, and `--min-score 0.8` to make the command fail in
CI when the score drops.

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
