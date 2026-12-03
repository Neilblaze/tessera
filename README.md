# tessera

Grade model outputs against weighted rubrics, with small local models doing the judging.

Most LLM-as-a-judge setups assume a large hosted model. Tessera goes the other way. It
expects a 1B to 9B model running on your own machine through Ollama, llama.cpp, vLLM
or plain transformers, and every prompt it sends is built to fit that. Bigger and
hosted models work too, through any OpenAI style endpoint.

It grades plain answers, whole agent runs, and runs where several agents hand work to
each other.

**Docs** at [neilblaze.github.io/tessera](https://neilblaze.github.io/tessera/).

> Early days. The API may still change before 1.0.

## Install

Not on PyPI yet.

```bash
pip install "tessera-evals @ git+https://github.com/Neilblaze/tessera"
```

The distribution is called `tessera-evals` because the plain name is taken on PyPI.
The import name is `tessera`. Extras are `local`, for judges that run inside Python
with transformers, and `mcp`, for the MCP server.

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
    result = await rubric.grade(
        "Paris is the capital of France.",
        judge=Ollama("qwen3:4b", think=False),
        query="What is the capital of France?",
    )
    print(result.score)
    for r in result.criteria:
        print(r.verdict.value, r.requirement)


asyncio.run(main())
```

Each criterion is asked about on its own, as a yes or no question, which is what a
small judge does best. The score is the weighted share of what the response earned.

$$
s = \mathrm{clip}\left(\frac{\sum_i w_i v_i}{\sum_{i \mid w_i > 0} w_i},\ 0,\ 1\right)
$$

Negative weights are mistakes. Critical criteria, criteria that may not apply,
scales, and sections with their own weights are covered in
[Scoring](https://neilblaze.github.io/tessera/scoring/).

Not in async code? `rubric.grade_sync(...)` takes the same arguments, and works in a
notebook too.

## What is in it

- **Rubrics** in YAML, JSON or TOML, with sections, criteria checked in plain Python
  (length, regex, JSON and so on), presets for common tasks, and a linter for
  criteria a small judge is likely to read two ways.
- **Graders** that ask one criterion at a time, a few at a time, read token
  probabilities, or vote as a jury, escalate to a bigger judge only when unsure, or
  debate. All of them retry replies they can't read and trim long responses to fit
  the judge's context.
- **Judges** for Ollama, llama.cpp, vLLM, SGLang, LM Studio, mlx-lm, Jan, hosted
  OpenAI style APIs and in process transformers, plus Granite Guardian with your own
  criteria. Notes on about ninety small models, so thinking gets switched off and
  context windows are set right without you looking it up.
- **Decision models** such as Jev, Clef and Laya, which grade a whole rubric in one
  request and put a probability on every criterion.
- **Agent runs** from chat messages, the Responses API, smolagents or OpenTelemetry
  spans. Rubrics over the whole run, step by step labels, handoff graphs and loops
  for multi agent runs, the MAST failure modes, blame for the step that broke a run,
  pipelines graded stage by stage, and numbers on how a team of agents split the
  work.
- **Comparisons** of two responses with the order swapped, Bradley-Terry and Elo
  ratings, and reports that compare whole runs with paired intervals.
- **Checking the judge** against people, with kappa, Krippendorff's alpha,
  calibration and a benchmark script.

## Command line

```bash
tessera lint rubric.yaml
tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b
tessera grade rubric.yaml -i answers.jsonl -o new.jsonl -j llamacpp:any
tessera report old.jsonl new.jsonl -o report.md --fail-if-worse
tessera presets
tessera mcp
```

`tessera mcp` serves grading as tools over MCP, so an agent can check its own
drafts. The [command line page](https://neilblaze.github.io/tessera/cli/) has the
rest.

## Contributing

Bug reports with the judge's raw reply are the most useful kind, there is an issue
template for them. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup.

## License

Apache 2.0, see [LICENSE](LICENSE).
