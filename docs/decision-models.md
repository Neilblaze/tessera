# Decision models

Some models don't write text at all. You hand them a `state` and a few typed questions, and they answer every question with probabilities in one request, usually in well under a second. TypeSafe's Jev introduced the API, which it calls System One. Cloudflare's Clef and the open Laya models answer the same request, so one client covers all of them.

For grading that means a whole rubric in one call, no reply to parse, and a probability on every criterion instead of a bare yes or no.

```python
result = await rubric.grade(answer, judge="jev:jev-latest", query=question)
```

A decision model spec picks the `Decision` grader by itself, here, in `tessera grade -j` and in the MCP server's `TESSERA_JUDGE`. Build it yourself to change its settings.

```python
from tessera import Decision

grader = Decision("jev:jev-1.14.0", concurrency=8)
result = await rubric.grade(answer, grader=grader, query=question)
```

## Where they run

| Spec | Where | Needs |
| --- | --- | --- |
| `jev:jev-latest` | TypeSafe's API | `TYPESAFE_API_KEY` |
| `cloudflare:clef`, `cloudflare:clef-flash` | Workers AI | `CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_API_TOKEN` with Workers AI read and edit |
| `laya:auto` | `laya-serve` on `localhost:8000` | `LAYA_API_KEY`, only if the server sets one |
| `systemone:MODEL` | any other server, `localhost:30000` unless an `@url` says otherwise | `SYSTEMONE_API_KEY`, if it wants one |

For Jev, `jev-latest` follows each new release, so its answers can move when the alias does. Pin a version such as `jev:jev-1.14.0` for evals you want to compare over time. `jev:` with an `@url` points at any other server that takes a TypeSafe style key. `TYPESAFE_API_KEY` only goes to that server when you say so, with `forward_keys=True` or `TESSERA_FORWARD_KEYS=1`, or pass `api_key` yourself, and otherwise the `tessera` logger says it stayed behind. `CLOUDFLARE_API_TOKEN` works the same way. Laya and SystemOne servers are your own, so their keys follow the `@url`.

Laya is small enough to run on a laptop CPU, and fast there. It is also a much weaker judge than Jev or Clef, and on rubric criteria it leans towards no. Measure it on your own labels before trusting it alone, or put it first in a cascade.

```bash
pip install "laya[serve]"
laya-serve
```

`laya:auto` lets the server pick a checkpoint. `laya:english`, `laya:multilingual` and `laya:typed-decisions` pin one.

The open Clef weights serve with SGLang. On a single H200:

```bash
docker run --gpus all --shm-size 32g -p 127.0.0.1:30000:30000 --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:dev-clef \
  sglang serve --model-path Cloudflare/clef --host 0.0.0.0 --port 30000
```

The server has no key, so the port is published on loopback only. Inside the container it listens on `0.0.0.0`, which is what lets Docker reach it.

Then grade with `systemone:Cloudflare/clef`.

## How criteria become questions

The state is a JSON object with the `response`, plus the `query` when there is one, and each question points at those fields by name.

| Criterion | Question | Value |
| --- | --- | --- |
| yes or no | `noul` | probability that it holds |
| a mistake, negative weight | `noul`, with what counts as the mistake spelled out | probability the response makes it |
| `allow_na` | `choice` between yes, no and n/a | $p_{yes} / (p_{yes} + p_{no})$, or N/A when n/a outweighs both |
| scaled | `score` over the levels | the expected level |

Spelling out the mistake matters more here than with a chat judge. These models read a question literally, and "makes up a population figure" asked plainly can come back true for a response that warns against doing exactly that.

A scale from $\ell_{low}$ to $\ell_{high}$ is sent as an ordered list of its level descriptions, and the answer lands on the expected level

$$
\ell = \ell_{low} + \sum_{i} i \cdot p_i
$$

where $p_i$ is the probability of the level $i$ steps above $\ell_{low}$. Levels without a description go out as "3 on a scale of 1 to 5".

Since the values are probabilities, a criterion the model is unsure of counts for about half its weight, the same as with the `Logprob` grader. `confidence` is $\max(p, 1 - p)$ on yes or no criteria and the probability of the most likely level on scales. Servers send a confidence of their own too, but each works it out differently, so tessera doesn't use it where it has the probabilities.

## A cheap first stage

A confident decision model settles most criteria, so it makes a good first stage for a cascade. Whatever it is unsure of goes on to a chat judge.

```python
from tessera import Cascade, Decision

cascade = Cascade([Decision("laya:auto"), "ollama:qwen3:8b"], threshold=0.9)
```

A model that leans one way, as Laya leans towards no, is better fixed before the threshold is applied. Fit a `PlattScaler` on its probabilities against your labels and pass it as `calibrator`, and its answers are scaled once they come back. N/A answers and scaled criteria are left as they are. [Thresholds with a guarantee](panels.md#thresholds-with-a-guarantee) shows how to pick the threshold from the same labels.

```python
from tessera.metrics import PlattScaler, probabilities

scaler = PlattScaler.fit(*probabilities(laya_results, labels))
cascade = Cascade([Decision("laya:auto", calibrator=scaler), "ollama:qwen3:8b"], threshold=0.9)
```

Juries take decision models too. The other graders refuse them, wrapped in `CachedJudge` or not, since they need a judge that writes text.

## Checking one against people

`benchmarks/agreement.py` takes decision model specs next to chat judges, so you can see how often each one agrees with your labels and how well its probabilities are calibrated.

```bash
python benchmarks/agreement.py -j laya:auto -j jev:jev-latest -j ollama:qwen3:4b
```

## Limits worth knowing

- Score questions take at most 10 levels. A criterion on a 0 to 10 scale comes back as an error that says so, and is never sent.
- Up to 64 questions go in one request. Longer rubrics are split over several.
- Jev reads 32k tokens per question and 64k per request. `long_context=True` sends TypeSafe's long context header, which lifts both to 262k. Clef reads 65,536 tokens on Workers AI, Clef-flash 24,576, and the open weights 16,384 by default. Tessera trims the response to fit, the same as for chat judges.
- Laya's checkpoints read 512 to 1,024 tokens. `laya-serve` cuts longer state itself and says so, and tessera marks those criteria as truncated. Workers AI trims long state without saying.
- They are good at plain judgments of meaning and weak at counting, arithmetic and comparing dates. TypeSafe says as much about Jev. Use a [check](rubrics.md) for those.
- There is no reason with each answer. The `raw` field on a result holds the answer the model sent.

## The client on its own

`SystemOne` is the client underneath, for questions that aren't a rubric.

```python
from tessera import SystemOne

model = SystemOne("jev-latest", api_key="...")
answers = await model.decide(
    {"message": "I was charged twice this month."},
    {"billing": {"type": "noul", "instructions": "Is `message` about billing?"}},
)
print(answers.answers["billing"]["noul"])
```

Pass `cache=Cache("decisions.sqlite")` to keep replies on disk while you tune a rubric. On the command line `--cache` covers decision models too.

```bash
tessera grade rubric.yaml -i answers.jsonl -j jev:jev-latest --cache decisions.sqlite
```

`CachedJudge` works around a client as well, and keeps its replies in the same entries, so a file written one way answers the other. It counts its hits and misses as it does for chat judges, and `rubric.grade`, `Jury` and `Cascade` grade it with `Decision`.

```python
from tessera.cache import CachedJudge

model = CachedJudge(SystemOne("jev-latest", api_key="..."), "decisions.sqlite")
result = await rubric.grade(answer, judge=model)
```

A wrapper that subclasses [`JudgeWrapper`](judges.md#wrapping-a-judge) says it holds a decision model, so chat graders still refuse it and `Decision` still takes it.

## Other decision APIs

`Decision` takes any object with what it needs, described by `DecisionModel`. It has a `name`, `max_questions` for how many questions one request may hold, an async `decide(state, questions)` that returns `Answers`, and `kind = "decision"`, which is how graders tell it from a chat judge. The answers have the shape System One sends, a `noul` probability for yes or no questions and `probabilities` for choices and scores.

```python
from tessera import Decision
from tessera.judges import Answers


class MyModel:
    kind = "decision"
    name = "my-model"
    max_questions = 32

    async def decide(self, state, questions):
        found = await my_client.ask(state, questions)
        return Answers(model=self.name, answers=found)


grader = Decision(MyModel())
```

Such a model brings its own cache, `CachedJudge` only knows how to key System One requests.
