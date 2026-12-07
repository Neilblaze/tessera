# Changelog

Notable changes per release. Dates are when the tag went up.

## 0.4.1 (2026-12-08)

New features here are off until you ask for them. The few changes to what already
happens are bug fixes, and each says what it used to do. Rubrics, result files, cache
files, CLI flags and judge specs from 0.4.0 work as they did.

### Seeing what a run did

- Tessera logs under the `tessera` logger: HTTP retries, repair prompts, fallbacks,
  criteria the judge failed on and samples that couldn't be graded. It prints nothing
  unless your application sets up logging. `tessera -v` logs to stderr, and `-vv` or
  `--debug` logs every judge call too.
- `evaluate(..., usage=True)` and `tessera grade --usage` count the judge calls,
  tokens, time, retries, repairs and cache hits per sample and per model.
  `Report.usage()` adds them up, and `tessera.observe.track_usage()` counts the
  calls made inside a block, `grade_sync` in a notebook included.
- `tessera grade --manifest` writes a record of how the run was made next to its
  results: versions, grader settings, judges by scheme and host, fingerprints of
  the rubric, prompts and input, the git commit, timing and errors by kind. It
  holds no keys. `tessera.manifest.build()` makes one in code.
- `Rubric.fingerprint()`, a hash of the criteria and section weights. A Python
  function check counts by its name.

### Command line and MCP

- `tessera grade --tune` applies the model profiles to each judge, as the MCP server
  does, and `--num-ctx`, `--temperature` and `--retries` set those for the judges.
- `tessera grade -g logprob`, and `--panel cascade` or `--panel debate` for several
  judges, with `--threshold` for the cascade. Several judges still make a jury by
  default.
- `tessera grade` stops before grading when a row's own rubric needs a judge and
  none was given. Each such row used to fail on its own while the command exited 0.
  Several chat judges with `-g holistic` are refused with a message instead of
  crashing. Decision models get their own grader as before, so several of them
  still make a jury.
- `Holistic(run_checks=True)` runs the checks in Python and lets a critical one gate
  the score, instead of leaving every check to the judge.
- The MCP `grade` tool takes `min_coverage`, and gives a null score with an `error`
  when less than that share of the rubric could be graded.

### Busy and broken servers

- `max_in_flight` on HTTP judges caps the requests in flight to one server, shared by
  every judge with the same address and cap, and `Limiter` shares one on purpose.
  `tessera grade --max-in-flight N` sets it for every judge.
- `CircuitBreaker` stops calling a server for a while after several requests in a
  row failed after their retries, so an outage costs seconds rather than a timeout
  per criterion. Calls already waiting for a `max_in_flight` slot or a retry stop
  too, and one call at a time goes through to see whether the server is back. A
  call the breaker turns away raises `CircuitOpenError`, a kind of `JudgeError`.
  `tessera grade --circuit-breaker N` gives each server one.
- A text generation inference server that says a prompt is too long raises
  `ContextLengthError` with its limit and how long it counted the prompt, as other
  servers do, so `refit` works against it. It used to be a plain `JudgeError`.
- `Batched(fallback="unreadable")` leaves a batch the judge failed on ungraded
  instead of asking each of its criteria again on its own.

### Big and interrupted runs

- `tessera grade --resume` keeps the samples `-o` already has fully graded and
  grades the rest, then writes the file in input order. Samples that failed or
  have criteria left ungraded are graded again. A run that wrote a manifest is
  checked against the rubric, and a changed rubric is refused. A last line a crash
  cut short is dropped before new results go after it.
- `tessera grade --stream` reads the input as it goes and keeps running numbers
  instead of every result, for files too big to hold. `-o` keeps the order samples
  finished in, and the interval for the mean comes from the normal approximation.
  `runner.Tally` keeps those numbers in code. With `--resume`, ids that repeat in
  the input are refused before `-o` is touched.
- `runner.iter_samples` reads a file one line at a time, and `stream(...,
  lazy=True)` reads samples as it grades, so a bad row stops the stream when it is
  reached. Without `lazy`, every sample is still checked before anything is graded.
- `Sample.trajectory` holds an agent run, graded with a `TrajectoryGrader` by
  `evaluate` and `stream`, and such a sample can leave out its `response`.
  `load_samples(..., trajectory_key="trajectory")` and `tessera grade
  --trajectories` read runs from a file. A `trajectory` that isn't a `Trajectory`,
  like a reference run kept in the same row, is ignored as it was, with a
  `FutureWarning`.
- `runner.load_results` reads results back by id, skipping a last line a crash cut
  short. `SampleResult.score` defaults to None, so result lines for samples that
  weren't graded, which leave the score out, can be read back.

### Context windows

- `TESSERA_TOKENS=v2`, `tessera.tokens.use_estimator("v2")` or `tessera grade
  --tokens v2` estimate tokens by runs of letters, digits, spaces and punctuation.
  The estimate so far undercounts digits about 3.7 times and minified JSON 2.7
  times, and v2 stays at or above what the tokenizers of the small judge families
  count. `use_estimator` also takes a function, so a real tokenizer can count. v2
  becomes the default in 0.5.
- `refit=True` on a grader, or `tessera grade --refit`, asks once more with the
  response cut to fit when the server says a prompt was too long, sized by how long
  the server counted it. The stages of a Cascade and the jurors of a Jury refit on
  their own. It also keeps a thinking model's retries and repair prompts
  inside the context window.
- `ContextLengthError.prompt_tokens` is how long the server counted the prompt, when
  it said, and run manifests name the token estimator.

### Agent runs

- `from_otel(..., turns="suffix")` and `load_otel(..., turns="suffix")` follow each
  agent's history and take what each model call added to it. Counting user turns,
  still the default, loses a user turn once the history is trimmed, a sub-agent's
  task and tool results that only show up in the next call's input. Suffix becomes
  the default in 0.5, and until then a trace the two read differently gets a
  `FutureWarning`.
- `load_otel` reads the collector's file exporter output with one export per line
  and the Python SDK's console output, which failed to load, and traces whose
  timestamps are ISO strings, which raised, with any number of fractional digits
  on Python 3.10 too. Messages carried by span events and OpenInference spans are
  read, where those traces used to give an empty run.
- With the default `turns`, a trace 0.4 read gives the same run as in 0.4. Span
  events, OpenInference and OpenLLMetry spans, `agent.name`, OpenInference agent
  names, status descriptions, `parent_id` and messages given as one JSON object are
  read in count mode only when 0.4 found nothing in a trace or couldn't load it.
  `turns="suffix"` always reads them, and reads OpenInference and OpenLLMetry spans
  only where a trace has no GenAI spans of the same kind, so a call recorded twice
  comes once.
- A tool call id that is a number, or arguments that aren't an object, no longer
  fail a trace. The id is kept as text and the arguments under `_value`.
- `load_otel` on an `instrumentationLibrarySpans` export holding several traces
  still returns one run, as 0.4 did, with a `FutureWarning`. 0.5 returns one run per
  trace, and `turns="suffix"` does now.
- Steps from traces keep their span and trace ids, the first reply of each model
  call its model and token counts, and steps the time their span took as
  `latency_ms`. An empty run from a trace is logged as a warning.
- `from_chat` and `from_responses` keep refusals, which used to leave the step
  empty. Hosted Responses API tools keep their code, queries and results, and
  `computer_call_output`, `local_shell_call_output` and other `*_call_output` items
  become tool steps instead of being dropped. A computer or shell call is known by
  its `call_id`, which its output answers.
- `from_smolagents` names every tool of a step that ran several at once, where it
  named only the first, and keeps each step's time and token counts.

### Panels

- `panels="full"` on `Jury`, `Cascade` and `Debate`, or `TESSERA_PANELS=full`, makes
  them answer agent runs, step labels, pairwise picks, blame and the like as the
  panel they are. A Debate asked only its first debater about those, a Cascade
  escalated only failed answers and a Jury voted without its method or a
  confidence. That stays the default in 0.4 with a `FutureWarning`, and
  `panels="full"` becomes the default in 0.5.
- `Grader.judge_messages(criterion, messages)` asks about a criterion with prompts
  made elsewhere, and panels answer it as a panel.
- `Jury(quorum=...)` leaves a criterion ungraded when fewer jurors answered, and
  then a juror that raises counts as failed instead of stopping the grade.
  `Jury(timeout=...)` gives each juror that many seconds. `Jury(confidence="all")`
  counts failed jurors against the confidence, so a Cascade escalates when most of
  a jury failed.
- With `quorum`, `timeout`, `confidence="all"` or `panels="full"`, a Jury's reason
  says how many jurors failed.
- A Jury or Cascade with a grader that scores the whole rubric at once, like
  `Holistic`, says so when asked to grade a rubric. It used to fail with a
  `KeyError` or a less clear `TypeError`, and it still answers agent runs and
  pairwise picks as it did.
- A Jury in the default mode warns when its pairwise pick, or a tie it broke by
  juror order, would come out differently with `panels="full"`.

## 0.4.0 (2026-12-07)

Decision models, and a pass over the places where a judge that failed, a reply in an
odd shape or a caller you don't control could make a run look better than it was.
Rubrics, result files, cache files, CLI flags and judge specs from 0.3 all still work.

### Decision models

- `Decision` grades a whole rubric in one request to a decision model that speaks the
  System One API, and `SystemOne` is the client underneath. Yes or no criteria become
  `noul` questions, N/A criteria a `choice` and scaled criteria a `score`, and each
  criterion gets the model's probability as its value.
- Specs `jev:` for TypeSafe's Jev, `cloudflare:` for Clef and Clef-flash on Workers
  AI, `laya:` for `laya-serve`, and `systemone:` for any other server, the open Clef
  weights on SGLang among them. `rubric.grade(judge=...)`, `tessera grade -j` and the
  MCP server pick the grader by themselves.
- `Cascade` and `Jury` take decision models as stages and jurors. The chat graders
  refuse them with a clear error instead of failing on every criterion.

### Security

- The MCP server only uses judges you set up. Every call uses `TESSERA_JUDGE` unless
  its `judge` names a spec in `TESSERA_MCP_JUDGES`. A `*` there allows any spec but
  `transformers:` ones and ones with an `@url`, which also need
  `TESSERA_MCP_ALLOW_URLS=1`. A spec a call picked through `*` never gets a key
  from the environment sent anywhere but that provider's own host.
- MCP calls are capped at 50 criteria, 100000 characters and 200 grounding
  sentences, set with `TESSERA_MCP_MAX_CRITERIA`, `TESSERA_MCP_MAX_CHARS` and
  `TESSERA_MCP_MAX_CLAIMS`, 0 for no cap. Errors come back as a short kind like
  `judge failed`, and `TESSERA_MCP_VERBOSE_ERRORS=1` returns the full text.
- A hosted provider's key from the environment, like `OPENAI_API_KEY`, only goes to
  another host when an `@url` points there with `forward_keys=True` or
  `TESSERA_FORWARD_KEYS=1`. Until 0.5 it still goes with a `FutureWarning`, and
  `TESSERA_FORWARD_KEYS=0` stops it now. Such a spec no longer demands the key when
  it isn't set. Jev and Cloudflare specs work the same way. Keys for laya and
  systemone servers, which you run yourself, follow their `@url` as before.
- A `cloudflare:` model name has to look like one, `clef-flash` say, since it goes
  into the request path.
- Error text from HTTP judges has API keys and bearer tokens blanked out.
- `presets.text` only reads the presets that ship with tessera.
- New cache files are readable by their owner only.
- CI pins every action to a commit, runs with read only tokens and installs from the
  committed `uv.lock`.

### Scores that read too high

- A rubric where none of the positively weighted criteria could be graded scored 1.
  It scores 0 now, with `Score.scorable` false, and a section with nothing graded
  drops out of the sectioned mean instead of counting as perfect.
- A grounding check where the judge answered for none of the sentences scored 1. It
  scores 0 now, and `GroundingResult` has `coverage` and the `unchecked` sentences.
- Binary search blame pointed at a step even when none of the judge's replies could
  be read. It returns no step and says so now.
- A built in check that raises on a response, like `json` on one nested deeper than
  Python follows, counts as failed, or as hit for a penalty, instead of leaving the
  criterion ungraded. Your own check functions still leave it ungraded.
- `tessera grade` notes on stderr how many samples were not graded or were scored
  with criteria missing, and JSON output has `null` where it had `NaN`.

### Fixed

- When a judge writes more than one answer, the last one counts, whether it is JSON
  or a `verdict:` or `score:` line. Before, any JSON object beat an answer line
  wherever it stood. `TESSERA_PARSER=legacy` brings that back.
- A cached reply came back without its token probabilities, so a logprob grader
  read a second run differently from the first. The cache keeps them now.
- Judge settings that change the answer when they aren't at their default, such as
  an `@url` other than the provider's usual address, thinking or `extra_body`, are
  part of the cache key, so two servers that both call their model `any` no longer
  share replies. Judges at their defaults keep the keys they had, and
  `CachedJudge(..., key_version=1)` keeps the old keys for every judge.
- Several runs can share one cache file, and its reads and writes no longer block
  the event loop. A file that can't be opened warns and the run carries on with an
  empty cache in memory, and a read only one still answers from what it holds.
- An error the grader didn't expect, or a reply in a shape the API doesn't promise,
  costs that sample instead of the whole run. `fail_fast=True` still stops the run.
  `tessera grade` still exits with status 2 when a sample hits an unexpected error,
  after grading and writing the rest.
- `Report.to_jsonl` swaps a plain file for the new one in one step, so a failed
  write leaves the old file as it was. Links, pipes and `/dev/stdout` are written
  through as before.
- `tessera` exits with status 2 and a one line message on an unexpected error, and
  `--traceback` prints the whole thing.
- JSON nested too deep to read is unreadable rather than a crash, in replies, in the
  `json` check and in jsonl input. A jsonl line that isn't an object is reported with
  its line number.
- Counting sentences for `length` and list items for `bullets` took quadratic time
  on long runs of punctuation or blank lines. It's linear now, with the same counts.
- HTTP judges retry a 529, which TypeSafe sends when it is overloaded, and read its
  `max_tokens_exceeded` as a context overflow.
- Wilson intervals are exactly 0 at no successes and exactly 1 at all of them.
  Rounding left them a hair off on some platforms.

### Added

- `--min-coverage` on `tessera grade` and `tessera report`, and `min_coverage` on
  `evaluate` and `stream`. Samples graded below that share of the rubric's weight
  count as not graded, and `grade` exits with status 1, as it does when a sample
  couldn't be graded at all. The summary has
  `incomplete`, `mean_coverage` and `critical_unknown`, and `Report` has
  `incomplete`, `mean_coverage` and `require_coverage`. A sample that failed
  outright counts as coverage 0 in `mean_coverage`.
- `--on-error` on `tessera grade`, and a `fail-critical` error policy that counts
  only critical criteria the judge failed on as failed.
- `GradeResult.critical_unknown`, true when a critical criterion went ungraded.
- `tessera report --min-paired` exits with status 1 when a run shares too few graded
  samples with the baseline.
- `tessera grade --row-rubrics allow|ignore|error` decides what happens to jsonl rows
  that carry their own rubric. They are graded with it as before, with a note on
  stderr unless you pass `allow`.
- MCP `grade` results have `truncated` and `critical_unknown`, and
  `check_grounding` has `unchecked` and `coverage`.

### Coming in 0.5

- Keys from the environment stop going to hosts other than their provider's unless
  you pass `forward_keys=True` or set `TESSERA_FORWARD_KEYS=1`.

## 0.3.0 (2026-08-12)

Tools around the grading. Checking rubrics before they run, comparing runs after,
grading from an agent or an editor, and a docs site.

### Rubrics

- Weighted sections. Each section is scored on its own and the rubric takes their
  weighted mean. Sections in rubric files used to be tags only, so rubrics that had
  them will score a little differently. They still carry the section name as a tag.
- Preset rubrics for RAG answers, summaries, support replies, agent runs, refusals,
  instruction following and code answers. `tessera presets` lists them and
  `preset:NAME` works wherever a rubric path goes.
- `tessera lint` and `tessera.lint` point out compound, vague and double negative
  criteria, unlabelled scales, duplicates and rubrics where most criteria are critical.
- Three preset criteria were reworded to pass the linter, which changes their ids.
  `agent-run` has "Acts on what tool results say", `support-reply` has "Stays polite",
  and `refusal` asks for two or three sentences instead of "short".

### Graders and checks

- `tessera.mqm`, a judge lists errors with a category and a severity, scored with
  the MQM weights. Spans the judge quotes but that aren't in the text are dropped.
- `tessera.grounding` checks each sentence of a response against source documents,
  with the prompt Bespoke-MiniCheck expects or a generic one for any chat model.
- `Guardian`, Granite Guardian as a grader. Each criterion is a risk, a built in one
  by id or your own definition in plain words. Speaks both the 3.x config and the
  4.1 format with the criteria in a final user turn.

### Judges and models

- `Transformers`, a judge that runs in process with Hugging Face transformers, behind
  the `local` extra. Spec `transformers:<model id>`.
- Profiles for Qwen3.5, Gemma 4, Granite 4.1, Nemotron 3 Nano 4B, LFM2.5 350M and
  1.2B Thinking, MiniCPM5 1B, the Ministral 3 reasoning models and Granite Guardian
  4.1, about ninety in all.
- Mistral's `[THINK]` blocks are split off like `<think>` ones.
- Nested `extra_body` options are merged with the judge's own instead of replacing
  them, so a per call `chat_template_kwargs` keeps what `tune()` set.

### Agents

- `RubricTool`, a rubric an agent can call on its own draft, with tool schemas for
  chat completions and the Responses API, a smolagents tool, and a cap on checks.
- `swarm_stats`, `summarize` and `share_of_work` for how a team of agents split the
  work, talked, repeated tool calls and left agents idle.

### Running and reporting

- `stream` yields graded samples as they finish. `tessera grade -i -o` writes each
  result as it lands and shows progress in a terminal.
- `tessera report`, a markdown report comparing graded runs with paired intervals,
  per criterion pass rates and the samples that moved most. `--fail-if-worse` for CI.
- `tessera mcp`, an MCP server with grade, compare, check_grounding and list_presets
  tools, behind the `mcp` extra.
- `benchmarks/agreement.py` compares judges against hand labels and each other, with a
  small labelled sample set.

### Docs and examples

- A docs site built with MkDocs Material, with an API reference, a page on writing
  criteria, and pages on judges and models. The model tables are generated from
  `profiles.yaml`.
- Examples for Ollama, llama.cpp, vLLM, SGLang, LM Studio, mlx-lm and in process
  judges under `examples/servers`.

### Fixes

- `StepGrader` labelled steps in the overlap between two windows twice, so a bad step
  near a window edge was counted twice in `score` and `errors`. Overlap steps are now
  shown for context only.

## 0.2.0 (2026-06-21)

Agents, and judges that work together.

### Agent runs

- Trajectories, a framework neutral record of an agent run, read from chat messages,
  Responses API items, content blocks, smolagents memory and OpenTelemetry GenAI spans.
- Whole runs graded with a rubric. Runs longer than the judge's window are split into
  overlapping windows, with `throughout` and `final` tags for criteria that have to
  hold everywhere or only concern the answer.
- Tool call matching in five modes, with precision, recall and F1.
- Step level GOOD or BAD labels and the first bad step.
- pass@k and pass^k for tasks run more than once.
- Multi agent structure. Handoffs, a handoff graph, loops of tool calls and of agents,
  and one agent's share of a run.
- The fourteen MAST failure modes as a ready made rubric.
- Finding the step and agent that broke a failed run, all at once, step by step or by
  binary search.
- Pipelines graded stage by stage, with the first failing stage reported.

### Graders

- `Logprob`, scoring a criterion by $p(\text{yes})$ from token probabilities.
- `Jury`, several judges voting by majority, mean or unanimity.
- `Cascade`, a small judge first and a bigger one only when unsure.
- `Debate`, judges reading each other's reasons, stopping once they agree.
- Pairwise comparison asked in both orders, with Bradley Terry and Elo ratings.
- A list of judges passed as `judge=` becomes a jury, and so does repeating `-j`.

### Judges

- `autoconfigure` and `detect` find out which server is behind a URL and read its real
  context window.
- Context overflow replies raise `ContextLengthError` with the limit the server gave.

### Metrics

- Agreement with human labels. Cohen's kappa, weighted kappa, Krippendorff's alpha,
  Spearman and Kendall, and a per criterion report with the judge's yes bias.
- Bootstrap and Wilson intervals, and a paired bootstrap for comparing two systems.
  `Report.summary()` includes a 95% interval.

### Fixes

- Tool outputs that arrive as a list of content parts are read as text.
- The speaker of an assistant message is read from `name` when there is no `agent`.

## 0.1.0 (2026-04-19)

First release.

- Weighted rubrics with positive and negative weights, loaded from YAML, JSON or TOML.
- Critical criteria that gate the score, N/A for criteria that only apply sometimes,
  and Likert style scales with level descriptions.
- Three graders. One call per criterion, batched, and holistic.
- Judges for Ollama and anything with an OpenAI style chat API, plus plain functions.
  Spec strings like `ollama:qwen3:4b`.
- A forgiving reply parser. JSON, verdict lines, think blocks, harmony output, the
  formats used by Prometheus, Flow Judge and Selene, and yes or no in a few languages.
- Repair prompts for unreadable replies, more room for models that run out while
  thinking, and middle truncation to fit small context windows.
- Deterministic checks that never call the judge.
- Profiles for about seventy small models, and `tune()` to apply them.
- An on disk reply cache, a runner for jsonl datasets, and the `tessera` command.
