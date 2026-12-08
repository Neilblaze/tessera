# Upgrading to 0.5

0.5 changes ten defaults that 0.4 said would change, and nothing else. Most of them warned in 0.4 when they would have changed a result, with a `FutureWarning` or a note on stderr. The token estimate was announced but never warned. Each change has a setting that keeps what 0.4 did, exactly and without a warning, and passing `None` for any of these settings now gets the new default.

Rubrics, result files, CLI flags and judge specs from 0.4 work as they did, and so do cache files, though a few replies are asked again: those for long responses, which are cut in other places, and those of a `Transformers` judge at its default settings.

## Keeping 0.4 for now

Three of the changes have an environment variable, so one line keeps them for a whole run.

```bash
export TESSERA_PANELS=legacy TESSERA_TOKENS=v1 TESSERA_FORWARD_KEYS=1
```

The others are set where you call them.

| What changed | Keeps 0.4 |
| --- | --- |
| Panels answer agent runs, pairwise picks and blame as a whole panel | `panels="legacy"` or `TESSERA_PANELS=legacy` |
| Blame keeps every prompt inside the judge's window | `bounded=False` |
| Handoff tools read as the agent they name | `match_names=False` |
| Prompts are sized with the `v2` token estimate | `TESSERA_TOKENS=v1`, `use_estimator("v1")` or `--tokens v1` |
| `Transformers` escapes its model's control tokens | `special_tokens="keep"` |
| Keys stay on their provider's host | `forward_keys=True` or `TESSERA_FORWARD_KEYS=1` |
| OTel traces are read per agent | `turns="count"` |
| An old OTel export of several traces gives one run per trace | `from_otel(data, turns="count")` on the parsed file |
| A `Sample`'s `trajectory` is read as its agent run | keep a reference run under another key |
| Reports group repeated sample ids by id | `cluster=False` or `--no-cluster` |

## Panels

`Jury`, `Cascade` and `Debate` answer agent runs, step labels, pairwise picks, blame, grounding and MQM as the whole panel. A jury pools the answers with its `method` and gives a confidence, a cascade escalates unsure answers as well as failed ones, and a debate asks every debater. A jury's pairwise pick goes by vote, and a tie no longer depends on the order of the jurors. The reason a jury or debate gives says how many of its members failed, on plain grades too.

Plain grades are otherwise the same. Agent run grades and pairwise results from a panel can change. `panels="legacy"` on the panel, or `TESSERA_PANELS=legacy` for every panel not given a mode, keeps the 0.4 answers. `tessera grade --resume` says so on stderr when the run it picks up was graded the other way.

## Blame

A blame prompt stays inside the judge's context window. Runs that fit the window send the same prompts as before. A longer run is narrowed down first to the stretch that holds the mistake, and a step too big to show on its own is cut down the middle. So `calls`, and sometimes the blamed step, can change on long runs. A window too small to show any of the run raises a `ValueError` instead of sending a prompt too big. `bounded=False` keeps the 0.4 prompts.

## Handoffs

The Agents SDK hands off to `Billing Agent` with a tool named `transfer_to_billing_agent`. `handoffs`, `HandoffGraph.of` and `swarm_stats` now read that as a handoff to `Billing Agent` when that agent speaks in the run. The handoff counts once and adds no agent that doesn't exist, so handoff counts and graph agents can drop. `match_names=False` keeps the 0.4 reading.

## Token estimate

Prompts are sized with the `v2` estimate, which counts digits, code and JSON at or above what small judges' tokenizers count. The old estimate undercounted digits about 3.7 times and minified JSON about 2.7 times. Responses that fit the window grade exactly as before. Long ones are cut in other places, so their prompts, and the cache keys for them, change. Run manifests say `"tokens": "v2"`.

`TESSERA_TOKENS=v1`, `tessera.tokens.use_estimator("v1")` or `tessera grade --tokens v1` keep the 0.4 estimate, and cut in the same places. `tessera grade --resume` says on stderr when the results it picks up were graded with another estimator, and goes on.

## In process judges

`Transformers` puts a space after the first character of its model's control tokens, like `<|im_end|>`, in every message before the chat template reads them. Only messages that hold one change. The judge says so in its cache key, so replies cached by 0.4 for a `Transformers` judge at its default settings are missed once and asked again. `special_tokens="keep"` keeps the 0.4 messages and cache keys.

## API keys

A hosted provider's key from the environment, like `OPENAI_API_KEY`, no longer goes to an `@url` or `base_url` on another host. A proxy that relied on it now answers 401, and the `tessera` logger says which key stayed behind, once per host. On the command line `-v` shows that line.

`forward_keys=True` on the judge, or `TESSERA_FORWARD_KEYS=1`, sends it as before, and so does passing `api_key` yourself. The MCP server's `TESSERA_JUDGE` and the specs it lists by name follow the same rule, so run it with `TESSERA_FORWARD_KEYS=1` for a judge behind a proxy. Keys for laya and systemone servers, which you run yourself, still follow their `@url`.

## OpenTelemetry traces

`load_otel` and `from_otel` follow each agent's history as it grows, `turns="suffix"`, which picks up a new user turn after a framework trims the history, a sub-agent's task, and tool results that only show up in the next call's input. `turns="count"` gives the run 0.4 gave for a trace 0.4 could read.

An export in the older `instrumentationLibrarySpans` shape holding several traces gives one run per trace, like any other export. To get the one run 0.4 gave, pass the parsed file to `from_otel(data, turns="count")`. `from_otel` handed spans from several traces still reads them as one run, as before.

## Samples with a trajectory

A `Sample` built with a `trajectory` that isn't a `Trajectory`, like chat messages or a saved run, reads it with `from_any` and grades it as the sample's agent run, in place of the response, which it can now leave out. 0.4 dropped such a value with a `FutureWarning`. A value `from_any` can't read is refused with an error that says why. To keep a reference run on a sample next to its response, put it under another key, in `metadata` say.

Rows read from files are unchanged. `load_samples`, `iter_samples`, `evaluate` given dicts and `tessera grade` keep a row's `trajectory` in its metadata unless you pass `trajectory_key=` or `--trajectories`.

## Repeated sample ids

Tries of a sample saved under the same id move together, so counting them as separate samples makes intervals too narrow. `compare_runs`, `delta` and `tessera report` group them by id when an id repeats, as `cluster="id"` does, and the report says so. When no id repeats, reports are exactly what 0.4 gave. `cluster=False`, or `--no-cluster`, keeps each try separate.
