# tessera

Grade model outputs against weighted rubrics, with small local models doing the judging.

Most LLM-as-a-judge setups assume a large hosted model. Tessera goes the other way. It
expects a 1B to 8B model running on your own machine through Ollama, llama.cpp or vLLM,
and keeps every prompt small enough for that to work.

> Early days. The API may still change before 1.0.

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

## Rubric files

Rubrics load from YAML, JSON or TOML. A few common field names from other rubric dumps
(`criterion`, `points`) are understood too.

```yaml
name: refund answers
criteria:
  - requirement: Explains how to request a refund
    weight: 3
    critical: true
  - requirement: Mentions the 30 day window
    weight: 2
  - requirement: Warns about restocking fees on opened items
    weight: 1
    allow_na: true
  - requirement: Promises a refund the policy does not allow
    weight: -3
  - requirement: Tone
    scale:
      low: 1
      high: 5
      levels:
        1: Rude or dismissive
        3: Neutral
        5: Warm and clear
```

```python
rubric = Rubric.load("refunds.yaml")
```

Longer rubrics can be split into sections, each with its own weight. Every section is
scored on its own and the rubric score is the weighted mean of the sections, so ten
style criteria can't outvote two about correctness.

```yaml
name: support reply
sections:
  - name: accuracy
    weight: 3
    criteria:
      - Gives the right refund window
      - requirement: Makes up a policy
        weight: -2
  - name: tone
    criteria:
      - Is polite
      - Doesn't blame the customer
```

## Graders

| Grader | Judge calls | When to use it |
| --- | --- | --- |
| `PerCriterion` | one per criterion | the default, most stable on small judges |
| `Batched` | one per few criteria | long rubrics on a slow machine, skipped lines are re asked |
| `Holistic` | one per response | a quick overall score, no breakdown |
| `Logprob` | one per criterion | servers that return token probabilities, gives $p(\text{yes})$ |
| `Jury` | one per criterion per juror | a few small judges from different families that vote |
| `Cascade` | small first, bigger only when unsure | most criteria are easy, save the big judge for the rest |
| `Debate` | one per criterion per debater per round | judges that split, and one of them can say why |

All of them retry replies they can't read with a short repair prompt, give thinking
models more room when they run out mid thought, and cut long responses down the middle
so the prompt fits the judge's context window.

## Comparing two responses

```python
from tessera import compare

result = await compare(old_answer, new_answer, "ollama:qwen3:4b", rubric=rubric)
print(result.winner, result.preference, result.consistency)
```

Every question is asked twice with the order swapped. Small judges tend to favour
one position, and an answer that flips with the order is counted as a tie.

## Agent runs

Pass a trajectory instead of a string and the judge sees a compact, numbered transcript
of the run. Adapters cover chat completion messages, Responses API items, content block
messages, smolagents memory and OpenTelemetry GenAI spans. `from_any` guesses which one
it is looking at.

```python
from tessera.agents import from_chat

run = from_chat(messages)
result = await rubric.grade(run, judge="ollama:qwen3:4b")
```

Runs that don't fit the judge's context are split into overlapping windows of steps.
Most criteria pass when any window shows them. Tag a criterion `throughout` when it has
to hold everywhere, or `final` when it is only about the answer.

For runs with several agents there are handoff graphs, loop detection, the MAST
failure modes as a rubric, stage by stage pipeline grading, and a way to find the step
and agent that broke a failed run. See [docs/agents.md](docs/agents.md),
[docs/multi-agent.md](docs/multi-agent.md) and, for juries, cascades and debates of
small judges, [docs/panels.md](docs/panels.md).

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
`transformers:<model id>` loads the model inside the Python process instead, no
server needed, after `pip install "tessera-evals[local] @ git+https://github.com/Neilblaze/tessera"`.

Not sure what is running on a port, or what context window it was started with?

```python
from tessera.judges import autoconfigure

info = await autoconfigure(judge)
print(info.kind, info.context, info.notes)
```

It reads the real window from vLLM, SGLang, llama-server and LM Studio and sets it on
the judge, so prompts get trimmed to what the server will take instead of failing.

## Model profiles

Tessera keeps notes on about ninety small models in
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
tessera lint rubric.yaml
tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b
tessera grade rubric.yaml -i answers.jsonl -o graded.jsonl -j llamacpp:any -g batched
```

Each line of the jsonl file needs a `response`, and may carry a `query`, an `id` and
its own `rubric`. Anything else is kept as metadata. Add `--cache judge.sqlite` to skip
repeat calls while you tune a rubric, and `--min-score 0.8` to make the command fail in
CI when the score drops.

A few rubrics ship with tessera as starting points, for RAG answers, summaries,
support replies, whole agent runs, refusals, instruction following and code answers.

```bash
tessera presets
tessera presets rag-answer > my-rag.yaml
tessera grade preset:summary -r "$(cat summary.txt)" -q "$(cat article.txt)" -j ollama:qwen3:4b
```

To see whether a change helped, grade the same file before and after and compare.

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -o old.jsonl
# change the prompt, then
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -o new.jsonl
tessera report old.jsonl new.jsonl -o report.md --fail-if-worse
```

The report is markdown, ready for a pull request comment. It lines samples up by id,
gives the gap with a paired bootstrap interval, lists each criterion's pass rate per
run and the samples that moved most. `--fail-if-worse` exits with status 1 only when
the interval is clearly below zero, so noise alone won't fail the build.

### As an MCP server

`tessera mcp` serves `grade`, `compare`, `check_grounding` and `list_presets` over
stdio, so an agent or an editor can grade its own output. It needs the `mcp` extra.

```json
{
  "mcpServers": {
    "tessera": {
      "command": "tessera",
      "args": ["mcp"],
      "env": {"TESSERA_JUDGE": "ollama:qwen3:4b"}
    }
  }
}
```

## Scoring

Every criterion has a weight. Positive weights are things you want to see, negative
weights are mistakes. The judge answers YES or NO for each criterion on its own, and the
score is

$$
s = \mathrm{clip}\left(\frac{\sum_i w_i v_i}{\sum_{i \mid w_i > 0} w_i},\ 0,\ 1\right)
$$

where $v_i$ is 1 when the judge said YES and 0 otherwise. A rubric that only lists
mistakes starts at 1 and loses points for each one it finds.

$$
s_{\text{penalties only}} = 1 + \frac{\sum_i w_i v_i}{\sum_i \lvert w_i \rvert}
$$

A few things change the picture.

- **Scales.** A criterion with a `scale` is rated instead of checked, and the level is
  mapped onto $[0, 1]$ before it goes into the sum.
- **Critical criteria** multiply the final score by $v_i$, or by $1 - v_i$ for a
  critical mistake, so missing one sends the score to zero.
- **N/A.** Criteria with `allow_na` that don't apply to the question drop out of both
  sums.
- **Errors.** A criterion the judge never answered is left out by default and lowers
  `coverage` instead of the score. Set `on_error="fail"` to count it as missed, or
  `"raise"` to stop.

With sections, each section $k$ gets a score $s_k$ as above, a critical criterion
gates only its own section, and

$$
s = \frac{\sum_k W_k s_k}{\sum_k W_k}
$$

over the sections that had anything to grade.

## License

Apache 2.0, see [LICENSE](LICENSE).
