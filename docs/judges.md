# Judges

A judge is whatever answers the grading prompts. Tessera talks to it through one method, `complete(messages, **options)`, so anything that speaks the OpenAI chat format works, and so does a plain Python function.

## Spec strings

Everywhere a judge is taken, a short string works too. The part before the first colon picks the backend, the rest is the model, and an `@url` on the end points at a server somewhere other than the default port.

```python
await rubric.grade(answer, judge="ollama:qwen3:4b")
await rubric.grade(answer, judge="llamacpp:any")
await rubric.grade(answer, judge="vllm:Qwen/Qwen3-4B-Instruct-2507@http://gpu-box:8000/v1")
```

| Backend | Default address | Notes |
| --- | --- | --- |
| `ollama` | `localhost:11434` | native API, so `think` and `num_ctx` work |
| `llamacpp` | `localhost:8080/v1` | start llama-server with `--jinja` for template kwargs |
| `vllm` | `localhost:8000/v1` | |
| `sglang` | `localhost:30000/v1` | |
| `lmstudio` | `localhost:1234/v1` | |
| `localai` | `localhost:8080/v1` | |
| `mlx` | `localhost:8080/v1` | `mlx_lm.server` |
| `jan` | `localhost:1337/v1` | |
| `transformers` | in process | needs the `local` extra |
| `openai`, `openrouter`, `groq`, `together`, `hf` | hosted | key from `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, `TOGETHER_API_KEY` or `HF_TOKEN` |

A hosted provider's key goes to that provider. If an `@url` points it somewhere else, say a proxy, the key only goes along with `forward_keys=True` or `TESSERA_FORWARD_KEYS=1`, or pass `api_key` yourself. Otherwise it stays behind, and the `tessera` logger says so once for each key and host, naming the key, so a proxy that answers 401 has a reason next to it. On the command line `-v` shows that line. `TESSERA_FORWARD_KEYS=0` holds keys back without it.

Decision models such as Jev, Clef and Laya have specs of their own, `jev:`, `cloudflare:`, `laya:` and `systemone:`, and a grader of their own. See [Decision models](decision-models.md).

Other packages can add providers of their own, so `acme:model` works once the package that offers `acme` is installed. The names above always mean what they say here, a plugin can't take them. See [Plugins](plugins.md).

There is a runnable example for each local server in [`examples/servers`](https://github.com/Neilblaze/tessera/tree/main/examples/servers), with the command that starts it.

## Judge objects

Build the judge yourself when you need more control.

```python
from tessera import Ollama, OpenAICompatible

judge = Ollama("qwen3:4b", think=False, num_ctx=8192)
judge = OpenAICompatible(
    "Qwen/Qwen3-4B",
    base_url="http://localhost:8000/v1",
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

`FunctionJudge` wraps a function that takes the messages and returns text. It is handy in tests, and for models behind an API tessera doesn't know.

```python
from tessera import FunctionJudge

judge = FunctionJudge(lambda messages: "reason: fine\nverdict: YES")
```

## Wrapping a judge

To do something around every call, like logging it or taking email addresses out of the text, wrap the judge in a subclass of `JudgeWrapper` and override `complete`.

```python
import re

from tessera import Ollama
from tessera.judges import JudgeWrapper

EMAIL = re.compile(r"\S+@\S+")


class NoEmails(JudgeWrapper):
    async def complete(self, messages, **options):
        clean = [{**m, "content": EMAIL.sub("[email]", m["content"])} for m in messages]
        return await self.judge.complete(clean, **options)

    def cache_identity(self):
        # the judge sees other text than the prompt, so cached replies are kept apart
        return {**super().cache_identity(), "no_emails": True}


judge = NoEmails(Ollama("qwen3:4b"))
```

A `JudgeWrapper` passes on the inner judge's name, context window, cache identity and kind. That is how the cache keeps two servers apart, how a run manifest knows where the judge was, and how graders know a [decision model](decision-models.md) from a chat judge. A wrapper you write from scratch hides all of that, so a cache can mix up replies from two servers, and a decision model inside it fails every criterion instead of being refused. Subclass `JudgeWrapper`, or pass on `cache_identity` and `kind` yourself. A wrapper that changes what the judge sees, like the one above, adds an entry of its own to `cache_identity`.

Run manifests describe the judge inside and list the wrappers around it under `wrappers`.

## Finding out what is running

Servers differ in small ways that matter for grading. Ollama cuts prompts past its `num_ctx` without a word, llama-server splits its context between parallel slots, LM Studio rejects some response formats. `detect` asks the server what it is and `autoconfigure` also sets the real context window on the judge.

```python
from tessera.judges import autoconfigure

info = await autoconfigure(judge)
print(info.kind, info.context, info.notes)
```

## In process

`transformers:<model id>` loads the model with Hugging Face transformers inside the Python process. No server to start, which suits notebooks and CI jobs on a GPU box, but it runs one request at a time, so keep the grader's concurrency low.

```bash
pip install "tessera-evals[local] @ git+https://github.com/Neilblaze/tessera"
```

```python
from tessera.judges import Transformers

judge = Transformers("Qwen/Qwen3-1.7B", template_kwargs={"enable_thinking": False})
```

It returns token probabilities too, so the `Logprob` grader works with it.

The chat template reads a control token like `<|im_end|>` in a message as the real thing, so a response that holds one can end its turn and write the judge's reply. To stop that, the judge puts a space after the first character of each control token before the template reads the messages. That is `special_tokens="escape"`, the default. The control tokens are the tokenizer's special tokens that its chat template writes, plus its bos and eos tokens. This only changes messages that hold one.

`special_tokens="keep"` leaves the messages as they are, and `TESSERA_SPECIAL_TOKENS=keep` does the same for every `transformers` judge not given a setting, the ones built from a spec on the command line or in the MCP server included.

```python
judge = Transformers("Qwen/Qwen3-1.7B", special_tokens="keep")
```

A judge that escapes says so in its cache key, since a reply to a message whose control tokens went through as they were can't stand for the escaped one. Replies cached while control tokens were kept are missed once, and `special_tokens="keep"` still hits them.

## Context windows

Every grader trims the response to fit the judge's context window, cutting from the middle and leaving a note in the text where it did. The window is the first of these that is set. What you pass to the grader as `context_window`, the judge's own `context_window` (which `autoconfigure` fills in), and the model's profile. A window from the profile is capped at 8192 tokens, since small judges get worse well before their trained limit.

Tessera doesn't load a tokenizer to decide what fits, it estimates. The estimate, `v2`, reads the text in runs of letters, digits, spaces and punctuation, the way tokenizers split it. Against the Qwen3, Llama 3, Gemma 3 and Phi-4 mini tokenizers it comes out at or above their count on prose, code, JSON, numbers, logs, tables and ten languages, apart from base64 and long hex strings, and about a fifth above on ordinary prose. The older estimate, `v1`, charges a flat rate per character and undercounts digits about 3.7 times, minified JSON 2.7 times and code a little, so a prompt full of numbers can still be too long for the server. `TESSERA_TOKENS=v1`, `tessera.tokens.use_estimator("v1")` or `tessera grade --tokens v1` keep it, and cut long responses in the same places as before. A function works too, so a real tokenizer can do the counting.

```python
from tokenizers import Tokenizer
from tessera.tokens import use_estimator

tokenizer = Tokenizer.from_pretrained("Qwen/Qwen3-4B")
use_estimator(lambda text: len(tokenizer.encode(text).ids))
```

`refit=True` on a grader, or `--refit` on the command line, covers the times the estimate is still off. When the server says a prompt was too long, the response is cut to fit and the criteria that overflowed are asked once more, and their results are marked truncated. Most servers say how long they counted the prompt and the cut is sized by that, otherwise it halves what went out. A thinking model that ran out of tokens gets no more room on a retry than the window has left, and a repair prompt leaves out the reasoning of the reply before it when keeping it would overflow. `PerCriterion`, `Batched`, `Logprob` and `Debate` refit, and the jurors of a Jury and the stages of a Cascade each refit on their own. Ollama cuts a prompt that's too long without saying so, so give it a big enough `num_ctx`, which `tune` does.

## Thinking models

Many small models think before they answer. That helps on hard criteria and costs a lot of tokens on easy ones, and a model that runs out of tokens mid thought gives no verdict at all. Tessera strips think blocks from replies, gives thinking models a bigger reply budget, and retries with more room when a reply was cut off. For yes or no criteria, turning thinking off is usually the better trade, and `tune` does that for models where it is optional. See [Models](models.md).

## Reading replies

Small judges drift from the format. They wrap JSON in code fences, bold the answer, restate the instructions or show an example before they answer, and sometimes change their mind halfway. Tessera collects every answer it can find in a reply, JSON objects and `verdict:` or `score:` lines alike, and the one written last wins. A lone YES, NO or number on the last line is the fallback. A reply with nothing readable gets a repair prompt, and after the retries the criterion is left ungraded. Before 0.4 any JSON object beat answer lines wherever it stood; `TESSERA_PARSER=legacy` brings that back.

## Busy and broken servers

A run can send a server far more requests at once than `parallel` suggests. Each sample in flight makes up to `concurrency` calls, each juror of a panel makes its own, and retries add more. `max_in_flight` caps the requests in flight to one server, shared by every judge with the same address and cap.

```python
from tessera.judges import OpenAICompatible
from tessera.judges.limits import CircuitBreaker

breaker = CircuitBreaker(failures=5, cooldown=30)
small = OpenAICompatible(
    "qwen3-4b", base_url="http://gpu:8000/v1", max_in_flight=8, breaker=breaker
)
large = OpenAICompatible(
    "qwen3-8b", base_url="http://gpu:8000/v1", max_in_flight=8, breaker=breaker
)
```

A circuit breaker stops calling a server once several requests in a row failed after their retries, because it couldn't be reached or kept saying it was busy. For `cooldown` seconds every call fails at once and the criterion is left ungraded, instead of each one waiting out its own timeout and retries. Then one call goes through to see whether the server is back. A request the server turned down, like one for a model it doesn't have, doesn't count. Give the judges that share a server the same breaker.

On the command line, `--max-in-flight 8` and `--circuit-breaker 5` do the same for every judge, with one breaker per server. Both are off unless you ask.

## Caching

While you tune a rubric you grade the same responses again and again. `CachedJudge` keeps replies in a SQLite file keyed on the prompt and settings, and skips the cache for sampled calls. Token probabilities are kept too, so `Logprob`, `Guardian` and cascades give the same result from the cache as they did live.

The key covers the model name, the messages and the call options, plus any judge setting that changes the answer when it isn't at its default, like an `@url` other than the provider's usual address, thinking switched on or off, or `extra_body`. Two servers that both call their model `any` don't share replies, unless both sit at their providers' usual addresses. Keys for judges at their defaults are the same as before 0.4, so old cache files keep working. The one exception is a `transformers` judge, which escapes control tokens by default and says so in its key, so it misses replies cached while it kept them, and with `special_tokens="keep"` it hits them, see [In process](#in-process). `CachedJudge(..., key_version=1)` leaves the settings out entirely, as older versions did. A cache file that can't be opened warns and the run carries on with an empty one in memory, and one that can be read but not written still answers from what it holds. Several runs can share one file.

```python
from tessera.cache import CachedJudge

judge = CachedJudge(Ollama("qwen3:4b"), "judge-cache.sqlite")
```

On the command line, `--cache judge-cache.sqlite` does the same.

A `FunctionJudge` is known to the cache by its name alone, so give each one you cache a name of its own. Two functions both called `function`, the default, share replies. Around a `SystemOne` client `CachedJudge` keeps its decisions, in the same entries `SystemOne(cache=...)` and `--cache` use, see [Decision models](decision-models.md).
