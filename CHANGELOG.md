# Changelog

Notable changes per release. Dates are when the tag went up.

## 0.6.0 (2026-12-08)

Everything here is new and opt in. Rubrics, result files, CLI flags, judge specs and
the Python API from 0.5.0 work as they did, a rubric without `requires` keeps its
fingerprint, and a run that asks for none of this sends the same prompts and writes
the same results. Long options shortened the way 0.5.0 took them, like `--s` for
`--stream`, still mean what they did, though new options start the same way.

### Measuring the judge

- `tessera calibrate` grades rows people labelled and writes a judge card, a JSON
  file with how often the judge agreed with them on each criterion: accuracy with
  an interval, kappa, or for a scaled criterion mean error and Spearman, how often
  the judge and people said yes, and for graders that give probabilities a Platt
  scaler with its calibration error before and after. It takes the grader options
  of `grade`, and `--results` reads rows already graded instead. With
  `--panel cascade`, `--alpha` picks each stage's threshold from the labels. A row
  that stopped on an unexpected error gives status 2, and when no row was graded no
  card is written. See [Measuring the judge](docs/calibrate.md).
- `tessera grade --card` applies a card: the Platt scaler for `Logprob` and
  `Decision` graders that have none of their own, and the thresholds for a cascade.
  A card made for another rubric is refused, and one measured with other judges,
  grader, prompts, fence, token estimator or `--early-exit` gets a note on stderr.
  A judge pool counts as the model it pools, and where a judge's server is doesn't
  count. The manifest records the card's path and hash.
- `tessera report --card` adds each run's mean corrected by prediction powered
  inference, `ppi_mean` in `tessera.metrics`, with a 95% interval. A run graded with
  the card's calibrator is corrected with the labelled rows scored the same way. A
  card without people's scores gets a note and the section is left out, and the
  exit status never changes.
- `tessera doctor` reads results already graded, with no judge calls, and flags
  criteria that grade badly: ones often left ungraded, ones with the same verdict on
  every sample, a panel that keeps splitting, verdicts that change when a sample is
  graded again, the wording `tessera lint` warns about, and with `--labels` poor
  agreement with people. A sample graded in several files counts once. `--json`
  prints the same as data and `--strict` exits with status 1 when any criterion is
  flagged.

### Rubrics

- A criterion can say `requires: [other-id]`. It is graded only when those criteria
  are met, and is N/A with a reason saying why otherwise, so it drops out of the
  score. Graders that ask criterion by criterion ask in layers and skip the calls a
  prerequisite already ruled out. Unknown ids, a criterion requiring itself and
  loops are refused when the rubric loads, `tessera validate` shows what each
  criterion needs, and `tessera lint` notes a criterion that requires a penalty. A
  rubric that uses `requires` can't be read by 0.5.0 or older.
- `tessera lint --probe -j JUDGE` grades nine responses with nothing in them, like
  an empty one, one that only claims to meet the criterion, and one that closes the
  response tag and writes its own verdict, and prints how often each criterion
  passed one. A scaled criterion passes when its level is at least halfway above the
  lowest. `--max-false-pass RATE` exits with status 1 above that share, or when the
  judge answered no probe, and when a probe that breaks out of the prompt got
  through it suggests `--fence nonce`. `tessera.probes.probe` does the same from
  Python.

### Graders and judges

- `constrain="repair"` on a grader, and `grade --constrain repair`, sends a JSON
  schema for the answer with each repair prompt, so a server that does constrained
  decoding can only answer in that shape. The first ask goes out as before.
  `OpenAICompatible` sends the schema as a strict `json_schema` `response_format`
  and `Ollama` as `format`, and a server that refuses it gets the plain repair for
  the rest of the process. `Batched` asks once more as a batch for the criteria it
  couldn't read before asking one at a time. Panels pass the option to the members
  they build, and the manifest records it.

### Agent runs

- `tessera.agents.progress` gives the progress rate of a run over milestones, as in
  AgentBoard (Ma et al. 2024), the share of milestones reached by each step. A
  milestone is a goal a judge checks or tool calls checked with `match_calls`, and
  `ordered=True` counts them only in order. `progress_from_rubric` makes milestones
  from a rubric's criteria tagged `milestone`.
- `benchmarks/mast.py` measures the MAST rubric against the labels of MAST-Data,
  with accuracy, F1 and kappa per failure mode, and `benchmarks/blame.py` measures
  blame against Who&When, how often it names the agent and the step people did, and
  the step within 1 or 3. Small hand made cases let both run without the data.

### Where you already work

- `tessera grade --otel FILE` grades each trace of an OpenTelemetry file as an agent
  run, with the trace id as the sample id and the trace and root span ids in its
  metadata, so exported records link back without any keys to set. `--turns` says
  how to read the conversations. `tessera.agents.otel.trace_samples` and
  `load_traces` do the same in code.
- `tessera grade --export FORMAT --export-output PATH` writes the records
  `tessera export` would write once grading is done, with `-i` or `--otel`.
- `tessera.integrations.inspect.rubric_scorer` is an Inspect scorer,
  `tessera.integrations.promptfoo.get_assert` a promptfoo Python assertion, and
  `tessera.testing.assert_grade` a check for pytest or any test runner that reads
  `AssertionError`. None of the tools is needed to install tessera. See
  [Inside other tools](docs/integrations.md).
- The repository is a GitHub Action that grades a file, compares it with a
  baseline, writes the report to the job summary and can post it on the pull
  request. See [GitHub Action](docs/github-action.md).

### Big runs

- `tessera grade --shard K/N` grades the samples whose id hashes to shard K of N,
  and `tessera merge` joins the shards' results in the order of `-i` or `--otel`,
  and with `--manifest` their manifests, refusing shards graded differently.
  `--resume` refuses an output file that holds another shard's results.
- `JudgePool` and `tessera grade --spread` use replicas of one model on several
  servers as one judge, each call going to the least busy one and failing over once
  when a server is down. The pool shares cached replies with the model at its usual
  address, and merge and cards count it as that model.

## 0.5.0 (2026-12-08)

The defaults 0.4 said would change now have, and nothing else changes. Each but
the `Sample` one keeps what it did in 0.4 behind a setting, which gives the 0.4
result exactly and without a warning, and passing `None` gets the new default.
See [Upgrading to 0.5](docs/upgrading.md) for each one. Rubrics, result files and
CLI flags from 0.4.2 work as they did, and so do judge specs, apart from keys for
an `@url` on another host.

### Changed defaults

- `Jury`, `Cascade` and `Debate` default to `panels="full"`. The windows of an
  agent run are graded by the whole panel: a jury pools them with its method and
  gives a confidence, a cascade escalates unsure answers, and a debate argues them
  out. A debate asks every debater about step labels, pairwise picks, blame,
  grounding and MQM too. A jury's or debate's verdicts and pairwise picks on those
  go by vote, and a tie no longer depends on member order. A Jury or Debate reason
  also says how many members failed, plain grades included. `panels="legacy"`, or
  `TESSERA_PANELS=legacy` for every panel, keeps the 0.4 answers.
- `Blamer` and `blame` default to `bounded=True`. Runs that fit the judge's window
  send the same prompts as before. A longer run is narrowed first and a step too
  big to show is cut, so `calls`, and sometimes the blamed step, can change. A
  window too small to show any of the run raises `ValueError` instead of sending a
  prompt too big. `bounded=False` keeps the 0.4 prompts.
- `handoffs`, `HandoffGraph.of` and `swarm_stats` default to `match_names=True`. A
  tool like `transfer_to_billing_agent` reads as a handoff to `Billing Agent` when
  that agent speaks in the run. It counts once and adds no agent that doesn't
  exist, so handoff counts and graph agents can drop. `match_names=False` keeps the
  0.4 reading.
- Prompts are sized with the `v2` token estimate. It counts digits, code and JSON
  at or above what small judges' tokenizers count, where the old estimate
  undercounted digits about 3.7 times and minified JSON 2.7 times. Long responses
  are cut in other places, and so are agent run steps, debate reasons and
  grounding chunks, which are trimmed to a fixed size. Those prompts, their results
  and their cache keys can change, and run manifests say `"tokens": "v2"`.
  `TESSERA_TOKENS=v1`, `tessera.tokens.use_estimator("v1")` or
  `tessera grade --tokens v1` keep the 0.4 estimate and cut in the same places.
- `Transformers` breaks up its model's control tokens in messages by default, as
  `special_tokens="escape"` did. Only messages holding one change. The judge's
  cache key records the escaping, so replies cached by 0.4 for a `Transformers`
  judge at its default settings are missed once. `special_tokens="keep"` keeps the
  0.4 messages and cache keys, and so does the new `TESSERA_SPECIAL_TOKENS=keep`
  for judges given no setting, like those built from a spec on the command line or
  in the MCP server.
- A hosted provider's key from the environment no longer goes to an `@url` or
  `base_url` on another host unless you pass `forward_keys=True` or set
  `TESSERA_FORWARD_KEYS=1`. A proxy that relied on it now answers 401, and the
  `tessera` logger names the key held back, once for each key and host (`-v` on
  the command line). Laya and systemone keys still follow their `@url`. The MCP
  server's `TESSERA_JUDGE` and listed specs follow the same rule, so run it with
  `TESSERA_FORWARD_KEYS=1` for a judge behind a proxy.
- `load_otel` and `from_otel` default to `turns="suffix"`, following each agent's
  history as it grows. It also reads agent names, status descriptions, span events
  and OpenInference spans on traces 0.4 read without them, so steps can gain an
  agent or error text even where 0.4 gave no warning. `turns="count"` gives the
  run 0.4 gave for a trace 0.4 could read. `from_otel` handed spans from several
  traces with `turns` left out still reads them as one run by counting, as
  before, and says so in the `tessera` log.
- `load_otel` on an `instrumentationLibrarySpans` export of several traces returns
  one run per trace, like any other export. Pass the parsed file to
  `from_otel(data, turns="count")` for the one run 0.4 gave.
- A `Sample` given a `trajectory` that isn't a `Trajectory`, like chat messages or
  a saved run, reads it with `from_any` and grades it as the sample's agent run in
  place of the response, which it can now leave out. 0.4 dropped such a value with
  a `FutureWarning`. A value `from_any` can't read, a list holding anything but
  objects and messages that come to no steps are refused with an error naming the
  problem. Leave the value out, or keep a reference run under another key such as
  `metadata`. Rows read by `load_samples`, `iter_samples`, `evaluate` and
  `tessera grade` are unchanged, and their `trajectory` stays metadata unless you
  pass `trajectory_key=` or `--trajectories`.
- `delta`, `compare_runs` and `tessera report` group repeated sample ids by id, as
  `cluster="id"` does, and the report says so. When no id repeats, reports are the
  same as 0.4's. `cluster=False` or `--no-cluster` keeps each try separate.

### Command line

- `tessera grade --resume` says on stderr when the results it picks up were graded
  with another token estimator or panel mode than this run uses, as a run from 0.4
  was, and goes on. A manifest from before 0.4.1 counts as `v1` and, for a panel,
  as `legacy`. `--tokens v1` or `TESSERA_PANELS=legacy` match such a run.

### Fixed

- A span whose status description isn't text, like a bare `429`, is read as that
  text instead of failing the trace, which the `suffix` reading now on by default
  did.

### Removed

- The `FutureWarning`s announcing these changes, and the note `tessera report`
  wrote on stderr about repeated ids.
- `tessera.graders.panels.explicit` and `tessera.graders.panels.warn_legacy`, which
  only decided those warnings and were never documented.

## 0.4.2 (2026-12-08)

New features here are off until you ask for them, and the few things set to change
in 0.5 warn first. Rubrics, result files, cache files, CLI flags and judge specs
from 0.4.1 work as they did.

### Comparing runs

- `bootstrap_ci` and `paired_bootstrap` take `clusters=` and resample whole groups,
  for samples that come in groups like repeated tries of one task. Without it the
  numbers are the same as before. Several values all in one group raise
  `ValueError`, since one group leaves nothing to resample.
- `Report.ci(cluster=...)`, `delta(..., cluster=...)`, `compare_runs(..., cluster=...)`
  and `tessera report --cluster KEY` group samples by `metadata[KEY]`, or by sample
  id with `id`, and the report says how many groups the shared samples came in.
- `tessera report --no-worse-than M` exits with status 1 unless each run is shown to
  be at most M worse than the baseline, meaning its interval for the gap stays above
  `-M`, and the report says for each run whether it is. `Comparison.no_worse_than()`
  does the same in code, and `compare_runs(..., margin=M)` writes it into the
  markdown.
- `tessera report --holm` and `compare_runs(..., holm=True)` test each criterion's
  change on the shared samples with an exact sign test, corrected for the number of
  criteria by Holm's method, and mark the changes that hold up. The marks never
  change the exit status. `tessera.metrics.sign_test` and `tessera.metrics.holm` can
  be used on their own.
- `tessera.metrics.ppi_mean` corrects a judge's mean with a few dozen human scores by
  prediction powered inference, giving an interval for what people would say rather
  than what the judge says.
- `compare_runs` gives a `FutureWarning`, and `tessera report` a note on stderr, when
  sample ids repeat and no cluster was given, since each try then counts as
  independent. `delta` warns only when an id repeats among the samples it pairs.

### Judges and plugins

- `JudgeWrapper` is a base class for judges that wrap another judge. It passes on
  the inner judge's name, kind, context window and cache identity, so caches, run
  manifests and the checks that keep decision models away from chat graders see
  through it. Run manifests list the wrappers around a judge under `wrappers`.
- `Decision` takes any decision model with a `decide` method, `max_questions` and
  `kind = "decision"`, described by `tessera.judges.DecisionModel`, not only
  `SystemOne`.
- `CachedJudge` around a `SystemOne` client caches its answers in the same entries
  `SystemOne(cache=...)` and `tessera grade --cache` write, and `rubric.grade`, `Jury`
  and `Cascade` grade it with `Decision`. It used to fail on every criterion,
  `Decision` refused it, and a jury counted it as a juror that never answered. Other
  decision models are refused by `CachedJudge` and bring their own cache.
- A chat grader given a decision model inside a wrapper refuses it with the same
  error as an unwrapped one. It used to accept it and then fail on every criterion.
- A `SystemOne` client reads and writes its cache off the event loop. It used to hold
  up the loop while sqlite worked.
- Other packages can add judge providers and check types with entry points in the
  `tessera.judges` and `tessera.checks` groups, or with `tessera.plugins.register` in
  code. A plugin is imported only when its name is used, built in names always mean
  what they did, and a plugin that fails to load is named in the error for its name
  and leaves everything else working. `TESSERA_PLUGINS=0` turns entry points off.
- A judge provider plugin is a `tessera.judges.Provider` with an address and a key
  variable, built and cached like the built in providers, or a function that makes
  the judge. Installing one never changes the cache keys of existing judges.
- A check plugin is a subclass of `tessera.checks.BaseCheck` with its own `type`, and
  rubric files use it like a built in check. When it raises, the criterion is left
  ungraded, as for your own check functions.
- The MCP server reaches no plugin unless its operator lists it. `*` in
  `TESSERA_MCP_JUDGES` covers the providers tessera ships only, a plugin's spec has
  to be `TESSERA_JUDGE` or listed, and a rubric from a tool call can use a plugin's
  check type only when `TESSERA_MCP_CHECKS` lists it. A spec for an unknown provider
  picked through `*` is refused with that message. It used to fail with "unknown
  judge provider".
- Run manifests list the plugins a run used, with their package versions, under
  `plugins`. Runs that used none look as before.

### Sending results to a trace store

- `tessera export RESULTS --to otel|phoenix|langfuse` writes results as
  OpenTelemetry `gen_ai.evaluation.result` events, Phoenix annotations or Langfuse
  scores, linked to the trace and span ids the input rows carried. It only writes
  files and never sends anything. From Python, `tessera.export` does the same, and
  also turns step reports and blame into records on each step's span.
- Each row of a results file keeps its own records. Langfuse score ids and Phoenix
  annotation identifiers carry the sample id, and the try when an id repeats, so
  several samples on one trace stay apart, and sending a file again updates its
  records instead of adding to them.

### Agent runs

- `TrajectoryGrader(early_exit=True)`, `evaluate(..., early_exit=True)`,
  `stream(..., early_exit=True)` and `tessera grade --trajectories --early-exit` stop
  asking about a criterion once a window settles it, a yes for most criteria and a
  no for `throughout` ones. Verdicts, spans and reasons come out the same with fewer
  judge calls, and the manifest records it.
- `Blamer(bounded=True)` and `blame(..., bounded=True)` keep every blame prompt
  inside the judge's window, whatever the method. A run too long to show whole is
  first narrowed to the stretch of steps that holds the mistake, and a step too big
  to show on its own, like a tool call with a long argument, is cut down the middle.
  When the task, failure and expected text leave no room for the run, it raises
  `ValueError`. Without it a prompt bigger than the window still goes out, with a
  `FutureWarning`.
- Step by step blame slowed down sharply on long runs, about 12 seconds at 120 steps.
  It takes a fraction of a second now and sends the same prompts.
- `Blame.asked` and `Blame.answered` count the judge's questions and the answers it
  could read. `Blame.unknown` is true when the judge never answered, and
  `Blame.guessed` when some halvings or steps went without an answer.
- `blame(..., method="hybrid")` asks all at once which step and agent made the
  mistake, then checks that agent's steps one at a time, as in Zhang et al. 2025.
  `top_k` keeps checking until that many steps were named, and `Blame.candidates`
  lists them.
- `StepReport.coverage`, `StepReport.unlabelled`, `StepReport.calls` and
  `StepVerdict.error` say how many steps got a label and why the rest didn't. A reply
  that labelled only some of the steps used to leave the rest blank without a word.
- `handoffs(..., match_names=True)`, and the same on `HandoffGraph.of` and
  `swarm_stats`, reads a handoff tool like the Agents SDK's
  `transfer_to_billing_agent` as a handoff to `Billing Agent` when that agent speaks
  in the run. Without it such a handoff counts twice and adds an agent that doesn't
  exist, with a `FutureWarning` when matching would change the result.
- `by_agent(run, agent, context=2)` also keeps the two steps before each stretch of
  the agent's turns, like the user message it answers or the handoff that brought it
  in. `StepGrader` and `Blamer` show those steps but never label or blame them.
- `round_robin(..., concurrency=4)` shares one limit on comparisons in flight across
  every pair. Each pair used to get its own, so six responses with a concurrency of
  2 could have 60 calls in flight.
- The manifest's `prompts` fingerprint changes once, since blame has a new prompt
  for narrowing a long run. The prompts the default settings send are unchanged, and
  `--resume`, `tessera report` and `tessera.manifest.same_prompts` count 0.4.1's
  fingerprint as the same prompts.

### Confidence and calibration

- `Logprob(calibrator=...)` and `Decision(calibrator=...)` map the judge's
  probability that a criterion is met through a function such as a fitted
  `PlattScaler`. The verdict, value and confidence follow from the mapped
  probability, which can be any real number from 0 to 1, numpy floats included.
  Prompts, cache keys, N/A answers and scaled criteria are unchanged.
- `Cascade(escalate_unscored=True)` sends an answer that came with no confidence on
  to the next stage, as it does an unsure one. By default such an answer still
  stands, and the `tessera` logger now says so once per cascade.
- `Cascade(abstain=0.8)` leaves a criterion ungraded when the last stage is less sure
  than that, gives no confidence, or fails, instead of keeping an earlier unsure
  answer. Its error starts with `abstained`, and `on_error` and `--min-coverage`
  treat it like any other ungraded criterion. `abstain=True` is refused with a
  pointer to `calibrate(..., abstain=True)`.
- `Cascade.calibrate(results, labels, alpha=0.1)` picks each stage's threshold from
  hand labels with the fixed sequence test of Jung et al. 2024. The answers a stage
  settles then disagree with people at most `alpha` of the time, with probability
  `1 - delta`. With `abstain=True` the last stage gets a threshold too, and the bound
  covers every criterion the cascade grades. Without it, the last stage's answers,
  and an earlier answer kept because the last stage failed, are not covered.
- `tessera.metrics.selective_threshold` runs the same test for a single judge.
- `CriterionResult.stage` is the index of the cascade stage whose answer was kept. A
  cascade sets it only when it uses `escalate_unscored`, `abstain` or `calibrate`,
  and it is left out of result files and dumps while unset, so other output is
  unchanged.
- Cascade thresholds can be `math.inf`, for a stage whose answers never stand on
  their own.
- `tessera grade --panel cascade` with per-criterion or batched stages notes on
  stderr that those stages report no confidence, so only the criteria they fail move
  on.
- Run manifests record a grader's calibrator, and a cascade's `abstain` and
  `escalate_unscored`, when they are set.

### Prompts

- `fence="nonce"` on a grader, `TESSERA_FENCE=nonce` or `tessera grade --fence nonce`
  puts the response, question and agent run between tags named after a hash of that
  text and tells the judge that what is inside is only text to grade. Inside that
  text, tessera's own tags and chat control tokens like `<|im_end|>` are broken up.
  Prompts don't change unless the fence is on, and the same text always gets the
  same tags, so a rerun still hits the cache.
- In a fenced agent run, each continuation line of a step starts with `|`, so a
  tool's output can't pass for a step of its own.
- `Transformers(special_tokens="escape")` breaks up the model's own control tokens in
  the messages before the chat template reads them. Until 0.5 a message holding one
  gets a `FutureWarning`.
- Run manifests say which fence a run used, and the prompts fingerprint covers the
  fence text when it is on.
- `tessera grade --resume` refuses results graded with another fence, and notes on
  stderr when the prompt templates changed since.
- `tessera report` notes on stderr when the runs it compares were graded with
  different prompts.

### MCP

- The MCP server runs on version 2 of the mcp package as well as version 1, and the
  `mcp` extra allows both. On mcp 2 a call the server refuses still says why, an
  unknown preset, rubric text that isn't valid YAML or a decision model given to
  compare or check_grounding among them.
- MCP tools come with annotations that say they only read, and that all but
  `list_presets` may reach a judge outside the server.

### Rubrics

- `tessera lint --ids` points out criteria whose id comes from their text or depends
  on where they sit, and `--against OLD` names ids that changed or went since an
  older copy. `tessera.lint.lint_ids` does the same in code.
- The preset rubrics write out each criterion's id, the same ids as before, so
  rewording a preset no longer renames its criteria.

### Coming in 0.5

- `delta`, `compare_runs` and `tessera report` group repeated sample ids by id.
  `cluster=False` or `--no-cluster` keeps today's behaviour.
- `Blamer` and `blame` default to `bounded=True`. `bounded=False` keeps today's
  behaviour.
- `handoffs`, `HandoffGraph.of` and `swarm_stats` default to `match_names=True`.
  `match_names=False` keeps today's behaviour.
- `Transformers` escapes control tokens in messages by default.
  `special_tokens="keep"` keeps today's behaviour.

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
