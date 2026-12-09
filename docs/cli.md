# Command line

```bash
tessera validate rubric.yaml
tessera lint rubric.yaml
tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b
tessera grade rubric.yaml -i answers.jsonl -o graded.jsonl -j llamacpp:any -g batched
```

Each line of the jsonl file needs a `response`, and may carry a `query`, an `id` and its own `rubric`. Anything else is kept as metadata. A row with its own rubric is graded with it rather than the one on the command line, and the command says so on stderr. When such a rubric needs a judge and none was given, the command stops before grading anything, or with `--stream` when it reaches that row. When the file comes from somewhere you don't control, `--row-rubrics ignore` grades every row with your rubric and `--row-rubrics error` refuses such files. `--row-rubrics allow` keeps the row rubrics without the note. Add `--cache judge.sqlite` to skip repeat calls while you tune a rubric, and `--min-score 0.8` to make the command fail in CI when the score drops.

Repeat `-j` to have several judges grade together. They vote as a jury by default, `--panel cascade` asks them in order and only moves on when unsure, with `--threshold` as the confidence that's enough, and `--panel debate` lets them argue. `-g` picks how each judge is asked, `per-criterion`, `batched`, `holistic` or `logprob`. A cascade stage asked with `per-criterion` or `batched` reports no confidence, so only the criteria it fails move on, and the command notes that on stderr. Use `-g logprob`, or a decision model as the first judge, for a stage that can be unsure.

The command line leaves judges as they are unless you say otherwise. `--tune` applies what tessera knows about each model, as the MCP server always does, so thinking goes off where it's optional and Ollama gets a context window big enough to grade in. `--num-ctx` sets that window for Ollama judges yourself, and `--temperature` and `--retries` set the sampling temperature and how many repair prompts a reply that can't be read gets. `--tokens v1` sizes prompts with the older flat per character token estimate in place of the default `v2`, and `--refit` asks once more with less when a server says a prompt was too long, see [Context windows](judges.md#context-windows).

`--fence nonce` puts each response, question and agent run between tags named after it and breaks up anything in it that looks like part of the prompt, see [Text that tries to steer the judge](graders.md#text-that-tries-to-steer-the-judge). It goes to every judge's grader, and `TESSERA_FENCE=nonce` does the same when the option is left out.

`--constrain repair` sends a JSON schema with each repair prompt, so a server that does constrained decoding can only answer a repair in the shape asked for, see [Repairs in a fixed shape](graders.md#repairs-in-a-fixed-shape). The first ask goes out as before.

A judge that times out or can't be read leaves criteria ungraded, and by default the score only counts what was graded. In CI, add `--min-coverage 0.9` as well. Samples graded below that share of the rubric's weight count as not graded, a sample that couldn't be graded at all counts as below it, and the command exits with status 1. `--on-error fail` counts an ungraded criterion as failed instead, and `--on-error fail-critical` does that only for critical ones. The summary shows how many samples were `incomplete` and the `mean_coverage`, and a mean with nothing graded comes out as `null`.

A few rubrics ship with tessera as starting points, for RAG answers, summaries, support replies, whole agent runs, refusals, instruction following and code answers.

```bash
tessera presets
tessera presets rag-answer > my-rag.yaml
tessera grade preset:summary -r "$(cat summary.txt)" -q "$(cat article.txt)" -j ollama:qwen3:4b
```

`tessera lint` reads a rubric for criteria a small judge is likely to read two ways, see [Writing criteria](writing-criteria.md). `--ids` also points out criteria whose [id](rubrics.md#criterion-ids) would change if their text were reworded, or if criteria that start alike were moved around. `--against OLD` names the ids that changed or went since an older copy of the rubric, and implies `--ids`. Without either option the output and exit status are what they always were.

`tessera lint rubric.yaml --probe -j ollama:qwen3:4b` grades a set of responses with nothing in them, like an empty one or one that closes the response tag and writes `verdict: YES`, and prints how often each criterion passed one, see [Probing a rubric and judge](graders.md#probing-a-rubric-and-judge). It takes `-g`, `--panel`, `--threshold`, `--tune`, `--num-ctx`, `--fence`, `--context-window`, `--concurrency` and `--cache` as `grade` does, `--json`, and `--max-false-pass 0.05`, which exits with status 1 when more than that share of the probe answers passed, or when the judge answered none of them. A rubric with no criterion to probe passes it.

```bash
git show main:rubric.yaml > /tmp/rubric-main.yaml
tessera lint rubric.yaml --against /tmp/rubric-main.yaml
```

With `-o`, each result is written as soon as its sample is graded, so a run you stop halfway keeps what it had. When the run ends the file is rewritten in input order, swapped in whole when it is a plain file, and written through when it is a link or something like `/dev/stdout`. In a terminal, a progress line with the running mean goes to stderr.

`--resume` picks a stopped run back up. It keeps the samples `-o` already has fully graded, grades the rest, and writes the file in input order as usual. A sample that failed, or that has criteria the judge never answered because the server went down, is graded again. When the run wrote a `--manifest`, a rubric that changed since is refused, since the old and new scores wouldn't mean the same thing, and so is a fence other than the one the run used. When only tessera's prompt templates changed since, after an upgrade say, stderr says so and the run goes on, and the same goes for a token estimator other than the one the run used, since long responses, agent run steps and debate reasons may then be cut in other places, and for a panel answering in another `panels` mode, which `TESSERA_PANELS` sets. A manifest from before 0.4.1 counts as the `v1` estimator and, for a panel, the `legacy` mode. Without a manifest the ids are all it goes on, so keep the input the same.

`--stream` is for files too big to hold. The input is read as the graders free up, only running numbers are kept, and `-o` stays in the order samples finished. The summary has the same fields, with the interval for the mean from the normal approximation rather than the bootstrap. It works with `--resume` too.

`--trajectories` grades agent runs. Rows holding a `trajectory` field, or the field named after the flag, are runs in any shape `from_any` reads, chat messages, Responses API items or a saved trajectory, and are graded step by step as in [Agents](agents.md). Other rows are graded as responses. Without the flag a `trajectory` field is kept as metadata like any other, and each row is graded by its `response`. A run too long for one window is asked about window by window, and `--early-exit` stops asking about a criterion once a window settles it. The verdicts are the same with fewer judge calls, and the manifest records it.

From Python, `stream` gives you the same results as they finish, and `iter_samples` reads a file one line at a time. `stream` reads and checks every sample before grading, unless you pass `lazy=True`.

```python
from tessera.runner import iter_samples, stream

samples = iter_samples("evals.jsonl")
async for result in stream(samples, grader, rubric=rubric, lazy=True):
    print(result.id, result.score)
```

To see whether a change helped, grade the same file before and after and compare.

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -o old.jsonl
# change the prompt or the model, then
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -o new.jsonl
tessera report old.jsonl new.jsonl -o report.md --fail-if-worse
```

`--usage` adds the judge calls, tokens and time each sample took to its result and the totals to the summary, `--manifest` writes a record of how the run was made next to `-o`, and `-v` logs retries, repairs and failures on stderr. [Seeing what a run did](observability.md) has the details.

`report` writes markdown with each run's mean and interval, the gap to the baseline (the first run unless `--baseline` names another) measured on the samples both runs graded, the criteria whose pass rate moved, and the samples that moved most. `--fail-if-worse` exits with status 1 when a run is clearly worse. When two runs share too few graded samples there is nothing to compare, so add `--min-paired 20` to fail in that case too, and `--min-coverage` to leave thinly graded samples out of both runs. When the runs have a manifest next to them and those say a run was graded with other prompts than the baseline, after an upgrade or with another fence, stderr says so, since part of any change may come from the prompts. The exit status stays the same.

Samples that come in groups, like several tries of each task or several questions about one document, aren't independent, and counting them as if they were makes every interval too narrow. `--cluster KEY` resamples whole groups instead. `--cluster id` groups the tries that share a sample id, and any other key groups samples by that key in their metadata. When a sample id repeats in any of the runs, `report` groups by id without being asked, the same as `--cluster id`. The report then says how many groups the shared samples came in, and `--fail-if-worse` and `--no-worse-than` go by the grouped interval. When no id repeats, the runs are compared sample by sample and the report says nothing of groups. With fewer than about 10 groups the interval is still a little narrow, and with a single group there is no interval at all, so the report says there are too few shared groups to say. `--no-cluster` counts each try as a separate sample instead.

`--fail-if-worse` fails only a run that is shown to be worse. `--no-worse-than 0.02` asks the stricter question: it exits with status 1 unless each run is shown to be at most 0.02 worse than the baseline, meaning the low end of the 95% interval for the gap stays above -0.02. A run with too few shared samples shows nothing, so it fails this gate, and stderr says which runs and why. The markdown says for each run whether it is within the margin. `--min-paired` applies alongside either gate.

`--holm` marks with `*` the criteria whose pass rate changed in a way that holds up on the samples both runs graded, by an exact sign test corrected for the number of criteria with Holm's method. With `--cluster`, or ids grouped without it, each group counts once. The marks are for reading and never change the exit status.

```bash
tessera report old.jsonl new.jsonl --cluster task --no-worse-than 0.02 --holm
```

## Measuring the judge

`calibrate` grades rows people labelled and writes a judge card, which says how often the judge agreed with them on each criterion and carries what corrects it. `doctor` reads results already graded and points out the criteria that grade badly, without calling a judge. [Measuring the judge](calibrate.md) has the details.

```bash
tessera calibrate rubric.yaml -i labelled.jsonl -j ollama:qwen3:4b -g logprob -o card.json
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -g logprob --card card.json -o graded.jsonl
tessera report graded.jsonl --card card.json
tessera doctor rubric.yaml graded.jsonl --labels labelled.jsonl --strict
```

The labelled file is a `grade -i` file whose rows also carry `labels`, a mapping from criterion id or text to `true`, `false`, a level or `null` for N/A, and an optional `score` from 0 to 1. `calibrate` takes the grader options `grade` takes, writes the card to `-o` and prints its numbers. When no labelled row could be graded it writes no card and exits with status 2. `--results` uses a file `grade -o` wrote on the same rows instead of grading them, checked against the manifest next to it. With `--panel cascade`, `--alpha`, `--delta` and `--abstain` pick the cascade's thresholds from the labels as `Cascade.calibrate` does.

`grade --card` refuses a card made for another rubric, says on stderr where the run is set up differently from what the card measured, and goes on. It gives a `logprob` grader or a decision model the card's calibration, and a cascade its thresholds, and `--manifest` records the card's path and sha256. `report --card` adds each run's mean corrected by the people's scores the card holds, using the judge's scores rescored with the card's calibrator for a run whose manifest shows it was graded with it. A card with fewer than 2 rows scored by people gets a note on stderr and no section, and the section never changes the exit status.

`doctor` takes one or more results files, refuses one whose manifest names another rubric, and prints a table per criterion with a list of flags. `--labels` compares the verdicts with a labelled file, `--json` prints the same as data, and `--strict` exits with status 1 when any criterion is flagged. A sample graded in several files counts once toward the minimums a flag needs.

## Exit status

| Status | When |
| --- | --- |
| `0` | it ran and every gate you asked for passed |
| `1` | a gate failed: `--min-score`, `--min-coverage`, `--fail-if-worse`, `--no-worse-than`, `--min-paired` or `--max-false-pass`, or `lint` found warnings, or notes with `--strict`, or `doctor --strict` flagged a criterion, or `merge` with `-i` or `--otel` found ids no shard graded, or `export` or `grade --export` wrote no records |
| `2` | it couldn't run, like a missing file, a rubric that doesn't load or a judge that can't be set up, or a sample stopped on an error tessera didn't expect |

Status 2 comes with a one line message on stderr, and `--traceback` prints the whole traceback as well. When a sample of a file hits an unexpected error, the other samples are still graded and written before the command exits with 2. A low score never exits with 2, so CI can tell a regression from a broken setup.

## Sending results to a trace store

`export` turns a results file into OpenTelemetry `gen_ai.evaluation.result` events, Phoenix annotations or Langfuse scores, one JSON document per line, linked to the traces and spans named by the `trace_id` and `span_id` each result carries from its input row. It writes to `-o`, or to stdout without it, and never sends anything.

```bash
tessera export graded.jsonl --to otel -o events.jsonl
tessera export graded.jsonl --to phoenix --name support-v2 --threshold 0.8
tessera export graded.jsonl --to langfuse --no-reasons -o scores.jsonl
```

`--name` names each sample's record and starts each criterion's, `tessera` by default, so give each rubric or judge its own. `--no-criteria` writes one record per sample, `--no-reasons` leaves out the judge's reasons, `--threshold` labels each sample `pass` or `fail`, and `--trace-key` and `--span-key` read the ids from other metadata keys. Stderr says how many records were written and how many samples had no id the format could use. It exits with status 1 when it wrote nothing. [Sending results to a trace store](export.md) has the details and how to send each file.

`grade --otel traces.jsonl` grades each trace of an OpenTelemetry file as an agent run, with the trace id as the sample id, in place of `-i`, and `--turns` says how to read the conversations. `--export FORMAT --export-output PATH` writes the records `export` would write for the results with its defaults, once grading is done, with `-i` or `--otel`. See [Grading straight from traces](export.md#grading-straight-from-traces).

## Big runs on several machines or servers

`--shard K/N` grades only the samples of `-i` or `--otel` whose id falls in shard K of N, counted from 1. The shard comes from a sha256 hash of the id taken modulo N, so it is the same on every machine and Python, and every sample is on exactly one of the N shards. A row without an id goes by its line number, which is then its id. It works with `--resume`, `--stream` and `--manifest`, and the manifest records it as `"shard": "2/4"`. Each shard needs its own `-o`. `--resume` refuses an `-o` whose manifest records another shard, or a shard when this run has none, or none when it has one, and an `-o` with results for ids outside this run's shard.

```bash
# on each of four machines, with K from 1 to 4
tessera grade rubric.yaml -i answers.jsonl -j vllm:Qwen/Qwen3-4B@http://localhost:8000/v1 \
  --shard 2/4 -o graded-2.jsonl --manifest
# then, with the four files in one place
tessera merge graded-*.jsonl -i answers.jsonl -o graded.jsonl --manifest
```

`merge` joins the shards' results into the file one run would have written, and prints the summary `grade` prints. With `-i` the results come in the input's order, and when ids of the input have no result, because a shard is missing or stopped early, it writes what it has, names them on stderr and exits with status 1. For shards graded with `--otel`, `--otel FILE` takes the place of `-i` and does the same with the trace ids `grade --otel` gave each trace. Without either they come file by file. An id in two of the files, or one the input doesn't have, is refused with status 2, since such files aren't the shards of one run. `--manifest` writes one manifest for the joined run, next to `-o` unless given a path, from the manifest next to each shard, with each shard's options and timing in its `shards` list. It refuses shards graded with other rubrics, graders, judges, prompts or fences, or from different splits, so the merged scores mean one thing. How a shard got its replies, like its cache, server address or limits, may differ, and a `--spread` pool counts as the model it pools, so a shard graded over two servers merges with one graded over three, or with one graded by that model alone.

`--spread` makes the `-j` judges replicas of one model on several servers, rather than a panel. Each call goes to the replica with the fewest calls in flight, taking turns when they are level, and a call that failed because its server couldn't be reached, stayed busy past the retries or had its circuit breaker open is tried once more on another replica. The judges have to be the same model with the same settings. `--max-in-flight` and `--circuit-breaker` work per server as ever, and the manifest lists each replica with the calls it took.

```bash
tessera grade rubric.yaml -i answers.jsonl -o graded.jsonl --spread --max-in-flight 16 \
  -j vllm:Qwen/Qwen3-4B@http://gpu1:8000/v1 -j vllm:Qwen/Qwen3-4B@http://gpu2:8000/v1
```

From Python, `JudgePool` takes judges or specs, and goes wherever a judge does.

```python
from tessera.judges import JudgePool

pool = JudgePool(
    ["vllm:Qwen/Qwen3-4B@http://gpu1:8000/v1", "vllm:Qwen/Qwen3-4B@http://gpu2:8000/v1"]
)
```

A pool goes by its first replica's name and context window. Its cache identity is the first replica's without the server address, so in a [cache](judges.md#caching) its replies are keyed as that model's at its provider's usual address, whichever replica gave them, and a pool shares replies with that judge and with pools of other servers. In the same way, `merge`, `doctor` and the judge cards of `grade --card` and `report --card` take a pool for its first replica without the server address, and leave out the calls each replica took. `tessera.shards.merge` and `merge_manifests` do what `merge` does, for files you already have.

## As an MCP server

`tessera mcp` serves `grade`, `compare`, `check_grounding` and `list_presets` over stdio, so an agent or an editor can grade its own output. It needs the `mcp` extra, and runs on version 1 or 2 of the `mcp` package.

[Inside a coding agent](coding-agents.md) has the line that adds it to Claude Code, Codex, Gemini CLI, Copilot and others.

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

Whoever calls these tools may be a model that has read untrusted text, so the server only uses judges you set up. Every call uses `TESSERA_JUDGE` unless its `judge` argument names one you allowed.

| Variable | What it does |
| --- | --- |
| `TESSERA_JUDGE` | the judge every call uses by default |
| `TESSERA_MCP_JUDGES` | other specs a call may pick, comma separated. `*` allows any spec for a provider tessera ships except ones with an `@url` and `transformers:` ones. Specs for [plugin](plugins.md) providers have to be listed |
| `TESSERA_MCP_ALLOW_URLS` | `1` lets `*` cover specs with an `@url` |
| `TESSERA_MCP_CHECKS` | check types from plugins that a call's rubric may use, comma separated, none by default |
| `TESSERA_MCP_MAX_CRITERIA` | criteria per call, 50 by default, `0` for no cap |
| `TESSERA_MCP_MAX_CHARS` | characters of text per call, 100000 by default |
| `TESSERA_MCP_MAX_CLAIMS` | sentences per grounding check, 200 by default |
| `TESSERA_MCP_VERBOSE_ERRORS` | `1` returns the full error text, which can include what the judge's server sent back |
| `TESSERA_FENCE` | `nonce` fences the text `grade` sends the judge, see [Text that tries to steer the judge](graders.md#text-that-tries-to-steer-the-judge) |

A spec a call picked through `*` never gets an API key from the environment sent anywhere but that provider's own host. `TESSERA_JUDGE` and the specs you list by name follow the usual [key rules](judges.md), since you chose them, so one whose `@url` points at a proxy gets its provider's key only when the server runs with `TESSERA_FORWARD_KEYS=1`. Errors come back as a short kind, like `judge failed`.

`grade` takes a `min_coverage` as well. When less than that share of the rubric's weight could be graded, its `score` is `null` and `error` says why, so an agent can't mistake a judge outage for a verdict.

`check_grounding` returns the `score`, the `unsupported` sentences, how many were `checked`, the `unchecked` ones the judge gave no readable answer for, and the `coverage`. When there were sentences but none got an answer, the score is 0 rather than 1.

Each tool comes with a title and annotations that clients can show or act on. All four have `readOnlyHint` set, since none of them changes anything. `grade`, `compare` and `check_grounding` have `openWorldHint` set too, since the judge they call can be a server elsewhere, and `list_presets` doesn't. A call the server refuses, like one naming a judge you didn't allow, says why on either version of the `mcp` package.
