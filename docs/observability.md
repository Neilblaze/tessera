# Seeing what a run did

A score is only as good as the calls behind it. Tessera can tell you which calls it
made, what they cost, what went wrong along the way, and how a run was set up. All of
it is off until you ask, and asking leaves your result files as they were unless you
ask for that too.

## Logging

Tessera logs under the `tessera` logger and prints nothing on its own. On the command
line, `-v` shows retries, repair prompts and failures on stderr, and `-vv` or
`--debug` shows every judge call with its time and tokens as well.

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -v
```

```text
tessera.judge INFO: 429 from http://localhost:11434/api/chat, retry 1 of 2 in 0.6s
tessera.grader INFO: could not read an answer from the reply, asking qwen3:4b again (call 2)
tessera.grader WARNING: judge qwen3:4b failed, could not reach http://localhost:11434/api/chat
tessera.runner WARNING: sample 'q17' was not graded, ...
```

In your own code, set up logging the usual way and the messages show up with the rest.

```python
import logging

logging.basicConfig(level=logging.INFO)
```

| Logger | What it says |
| --- | --- |
| `tessera.judge` | each call at debug level, HTTP retries at info, and an API key held back from a host that isn't its provider's at warning |
| `tessera.grader` | repair prompts and fallbacks at info, criteria the judge failed on at warning |
| `tessera.cache` | hits and misses, at debug level |
| `tessera.runner` | samples that could not be graded, at warning |
| `tessera.agents` | traces read as an empty run, spans of several traces read as one, and steps left without a label, at warning |

Error text from HTTP judges has keys and bearer tokens blanked out before it gets here.

## Usage

`--usage` counts the judge calls each sample took, the tokens the server reported, the
time the calls took and how many replies came from the cache. Each result in `-o` gets
a `usage` field and the summary gets the totals.

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b --usage -o graded.jsonl
```

```json
"usage": {
  "calls": 1240,
  "errors": 3,
  "retries": 5,
  "repairs": 17,
  "cache_hits": 0,
  "prompt_tokens": 905112,
  "completion_tokens": 51870,
  "seconds": 1712.4,
  "samples": 200,
  "cache_hit_rate": 0.0,
  "sample_seconds_p50": 8.1,
  "sample_seconds_p95": 14.9,
  "models": {"qwen3:4b": {"calls": 1240, "prompt_tokens": 905112, "completion_tokens": 51870, "seconds": 1712.4}}
}
```

`calls` are requests a judge answered and `errors` the ones that failed after their
retries. `retries` are HTTP requests sent again after a rate limit or an outage, and
`repairs` are prompts that asked the judge again because its reply couldn't be read.
A reply from the cache costs no tokens or time and counts in `cache_hits`. `seconds`
adds up the time calls took, so calls made at the same time each count in full, and
the percentiles are of the judge time per sample. A server that doesn't report tokens
counts as zero.

From Python, pass `usage=True` to `evaluate` or `stream`, then read `report.usage()`.
For a single grade, count inside a block.

```python
from tessera.observe import track_usage

with track_usage() as usage:
    result = await grader.grade(rubric, response)
print(usage.calls, usage.prompt_tokens, usage.models)
```

## Manifests

Two runs are only worth comparing when they were graded the same way.
`--manifest` writes a record of how the run was made next to its results, as
`graded.jsonl.manifest.json`, or to the path you give it.

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -o graded.jsonl --manifest
```

It holds:

- tessera's version, Python's and the platform
- when the run started and finished, and how long it took
- the grader and its settings, with every juror or stage of a panel
- each judge's kind, model, scheme and host, the settings that change its answers,
  and cache hits and misses, and the wrappers around it
- the [plugins](plugins.md) the run used, with their versions, when it used any
- a fingerprint of the rubric, of tessera's prompt templates and of the input file
- the fence, when the run had one on, see
  [Text that tries to steer the judge](graders.md#text-that-tries-to-steer-the-judge).
  The prompts fingerprint then covers the text the fence adds as well
- the git branch and commit of the folder the run started in
- how many samples were graded, failed or incomplete, and the errors by kind
- the usage totals when the run counted them

It never holds API keys, headers, query strings or the text that was graded. The
rubric's fingerprint covers its criteria and section weights, not its name, so a
renamed rubric keeps it. `Rubric.fingerprint()` gives it in code, and
`tessera.manifest.build()` makes the whole record.

The prompts fingerprint only changes when a release changes a prompt, and the
changelog says so when one does. `tessera grade --resume` notes on stderr when it
differs from the run it picks up, and `tessera report` when the runs it compares
differ from the baseline.
