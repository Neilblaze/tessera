# Inside other tools

You may already run evals with Inspect, promptfoo or pytest. Tessera fits into each of them as the part that grades, so a rubric and a small judge can sit next to the checks you have. Each piece imports its tool only when you use it, and none of the tools is needed to install or import tessera.

What they share: `rubric` is a rubric file, `preset:NAME`, a `Rubric`, or a rubric's data as a mapping. `judge` is a judge or a spec string like `ollama:qwen3:4b`, a list of them to vote as a [jury](panels.md#jury), or nothing for a rubric made only of [checks](rubrics.md). `grader` names a grader as `tessera grade -g` does, `per-criterion` by default, or is a grader you built yourself, and other options go to the grader, like `fence="nonce"` or `on_error="fail"`. A jury takes `on_error` and `concurrency` too, as `tessera grade` gives them to its panel.

## Inspect

`rubric_scorer` is an [Inspect](https://inspect.aisi.org.uk/) scorer. It grades each sample's output, `state.output.completion`, with the sample's input as the question.

```python
from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.solver import generate

from tessera.integrations.inspect import rubric_scorer


@task
def support() -> Task:
    return Task(
        dataset=json_dataset("questions.jsonl"),
        solver=generate(),
        scorer=rubric_scorer("rubrics/support.yaml", "ollama:qwen3:4b"),
    )
```

Each score's value is the rubric score, its answer is the output, its explanation has the score line and every criterion's verdict and reason, and its metadata maps each criterion id to its verdict, `met`, `unmet`, `na` or `error`. The scorer reports the `mean` and `stderr` of the values. With `threshold=0.8` the value is `CORRECT` at or above it and `INCORRECT` below, so the mean is the share that passed, and the score moves to the explanation.

Inspect isn't installed with tessera, since it brings a large tree of its own. Install it next to tessera with `pip install inspect-ai`, and `rubric_scorer` says so when it is missing.

## promptfoo

promptfoo runs a Python assertion by calling `get_assert(output, context)` in a file. Make that file two lines,

```python
from tessera.integrations.promptfoo import get_assert

__all__ = ["get_assert"]
```

and point an assertion at it, with the rubric and the judge in its `config`.

```yaml
prompts:
  - "Answer the customer in two sentences: {{query}}"
providers:
  - ollama:chat:qwen3:8b
tests:
  - vars:
      query: Where is my refund?
    assert:
      - type: python
        value: file://tessera_assert.py
        config:
          rubric: rubrics/support.yaml
          judge: ollama:qwen3:4b
          threshold: 0.8
```

| `config` key | What it does |
| --- | --- |
| `rubric` | the rubric, a file, `preset:NAME` or the rubric itself |
| `judge` | a judge spec, or a list of them to vote as a jury. `TESSERA_JUDGE` when left out, and none is needed for a rubric of checks |
| `threshold` | the score the output needs to pass, 1 by default, so every criterion has to come out right |
| `grader` | `per-criterion`, `batched`, `holistic` or `logprob` |
| `fence` | `nonce` to fence the output and the question, see [Text that tries to steer the judge](graders.md#text-that-tries-to-steer-the-judge) |

The question comes from the test's `query` variable, or `question`. An output that isn't text, like a JSON reply, is graded as its JSON.

The assertion gives back `pass`, `score`, a `reason` with the score and the criteria that were missed, and a `componentResults` entry per criterion, which promptfoo shows under the test. A criterion's `pass` says whether it helped the output, and its `score` is how much, so a penalty that was found fails with a score of 0, and one that didn't apply passes. Put the threshold in `config` rather than on the assertion: promptfoo's own `threshold` can fail a result the rubric passed, but never pass one it failed.

promptfoo calls `python` unless `PROMPTFOO_PYTHON` names another, so point it at the one tessera is installed in.

## pytest

`assert_grade` grades a response and raises `AssertionError` when it scores below `min_score`, 1 by default. It returns the `GradeResult` for any checks of your own.

```python
from tessera.testing import assert_grade


def test_refund_reply():
    reply = support_bot("Where is my refund?")
    assert_grade(
        reply,
        "rubrics/support.yaml",
        "ollama:qwen3:4b",
        min_score=0.8,
        query="Where is my refund?",
    )
```

A failing check says what was missed, one line per criterion with its weight, and the judge's reason under it, the way `tessera grade` prints a result.

```
AssertionError: tessera score 0.400, below the 0.8 asked for
  unmet  +2  Says when the refund will arrive
                it never gives a date
  met    -1  Blames the customer
                says the card details were wrong
```

`assert_grade_async` does the same in async tests. `assert_grade` works from a running event loop as well, by grading on a thread of its own. A response can be an agent run, a `Trajectory`, and is then graded step by step as in [Grading agent runs](agents.md).

A criterion the judge failed on is left out of the score, as it is everywhere in tessera, so the score covers only what was graded, and is 0 when nothing was. Pass `on_error="fail"` to count such criteria against the response. Nothing here registers a pytest plugin, so installing tessera changes nothing about your test runs until a test calls it.
