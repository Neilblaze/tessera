# Upgrading to 0.5

0.5 changes ten defaults that 0.4 said would change, and nothing else. Most of them warned in 0.4 when they would have changed a result, with a `FutureWarning` or a note on stderr. The token estimate was announced but never warned. Each change but the one to `Sample` has a setting that keeps what 0.4 did, exactly and without a warning, and passing `None` for any of these settings gets the new default.

Rubrics, result files and CLI flags from 0.4 work as they did. So do judge specs, except that a hosted provider's spec whose `@url` points at another host no longer gets its key, see [API keys](#api-keys). Cache files work too, though some replies are asked again: those whose prompts the `v2` estimate cuts in other places, and those of a `Transformers` judge at its default settings.

## Keeping 0.4 for now

Four of the changes have an environment variable, so one line keeps them for a whole run, on the command line and in the MCP server too.

```bash
export TESSERA_PANELS=legacy TESSERA_TOKENS=v1 TESSERA_FORWARD_KEYS=1 TESSERA_SPECIAL_TOKENS=keep
```

The others are set where you call them.

| What changed | Keeps 0.4 |
| --- | --- |
| Panels grade agent runs as a whole panel and vote on pairwise picks | `panels="legacy"` or `TESSERA_PANELS=legacy` |
| Blame keeps every prompt inside the judge's window | `bounded=False` |
| Handoff tools read as the agent they name | `match_names=False` |
| Prompts are sized with the `v2` token estimate | `TESSERA_TOKENS=v1`, `use_estimator("v1")` or `--tokens v1` |
| `Transformers` escapes its model's control tokens | `special_tokens="keep"` or `TESSERA_SPECIAL_TOKENS=keep` |
| Keys stay on their provider's host | `forward_keys=True` or `TESSERA_FORWARD_KEYS=1` |
| OTel traces are read per agent | `turns="count"` |
| An old OTel export of several traces gives one run per trace | `from_otel(data, turns="count")` on the parsed file |
| A `Sample`'s `trajectory` is read as its agent run | no setting, leave the value out, which 0.4 dropped |
| Reports group repeated sample ids by id | `cluster=False` or `--no-cluster` |

## Panels

The windows of an agent run are graded by the whole panel. A jury pools them with its `method` and gives a confidence, a cascade escalates unsure answers as well as failed ones, and a debate argues them out where only its first debater answered before. A debate also asks every debater about step labels, pairwise picks, blame, grounding and MQM. A jury's or debate's verdicts and pairwise picks on those go by vote, and a tie no longer depends on the order of the members. Other answers, like step labels, MQM spans and the step blame names all at once, still come from the first member that answered. A cascade answers those other prompts as before. The reason a jury or debate gives says how many of its members failed, on plain grades too.

Plain grades are otherwise the same. Agent run grades, and pairwise picks, blame and grounding from a panel, can change. `panels="legacy"` on the panel, or `TESSERA_PANELS=legacy` for every panel not given a mode, keeps the 0.4 answers. `tessera grade --resume` says so on stderr when the run it picks up was graded the other way.

## Blame

A blame prompt stays inside the judge's context window. Runs that fit the window send the same prompts as before. A longer run is narrowed down first to the stretch that holds the mistake, and a step too big to show on its own is cut down the middle. So `calls`, and sometimes the blamed step, can change on long runs. A window too small to show any of the run raises a `ValueError` instead of sending a prompt too big. `bounded=False` keeps the 0.4 prompts.

## Handoffs

The Agents SDK hands off to `Billing Agent` with a tool named `transfer_to_billing_agent`. `handoffs`, `HandoffGraph.of` and `swarm_stats` now read that as a handoff to `Billing Agent` when that agent speaks in the run. The handoff counts once and adds no agent that doesn't exist, so handoff counts and graph agents can drop. `match_names=False` keeps the 0.4 reading.

## Token estimate

Prompts are sized with the `v2` estimate, which counts digits, code and JSON at or above what small judges' tokenizers count. The old estimate undercounted digits about 3.7 times and minified JSON about 2.7 times. Long responses are cut in other places, and so is what tessera trims to a fixed size whatever the window: each step of an agent run (`max_step_tokens`), the other debaters' reasons in a debate, and the chunks grounding splits a document into. Those prompts, their results and their cache keys can change. Everything else is sent as before. Run manifests say `"tokens": "v2"`.

`TESSERA_TOKENS=v1`, `tessera.tokens.use_estimator("v1")` or `tessera grade --tokens v1` keep the 0.4 estimate, and cut in the same places. `tessera grade --resume` says on stderr when the results it picks up were graded with another estimator, and goes on.

## In process judges

`Transformers` puts a space after the first character of its model's control tokens, like `<|im_end|>`, in every message before the chat template reads them. Only messages that hold one change. The judge says so in its cache key, so replies cached by 0.4 for a `Transformers` judge at its default settings are missed once and asked again. `special_tokens="keep"`, or `TESSERA_SPECIAL_TOKENS=keep` for every `transformers` judge not given a setting, like one from a spec on the command line, keeps the 0.4 messages and cache keys.

## API keys

A hosted provider's key from the environment, like `OPENAI_API_KEY`, no longer goes to an `@url` or `base_url` on another host. A proxy that relied on it now answers 401, and the `tessera` logger says which key stayed behind, once for each key and host. On the command line `-v` shows that line.

`forward_keys=True` on the judge, or `TESSERA_FORWARD_KEYS=1`, sends it as before, and so does passing `api_key` yourself. The MCP server's `TESSERA_JUDGE` and the specs it lists by name follow the same rule, so run it with `TESSERA_FORWARD_KEYS=1` for a judge behind a proxy. Keys for laya and systemone servers, which you run yourself, still follow their `@url`.

## OpenTelemetry traces

`load_otel` and `from_otel` follow each agent's history as it grows, `turns="suffix"`, which picks up a new user turn after a framework trims the history, a sub-agent's task, and tool results that only show up in the next call's input. It also reads what 0.4 skipped on a trace it could read: agent names from `agent.name` and OpenInference agent spans, a status description as the error text, the SDK's `parent_id`, span events, and OpenInference and OpenLLMetry spans. So steps can gain an agent or an error text, and runs can gain agents and handoffs, even on a trace that gave no `FutureWarning` in 0.4. `turns="count"` gives the run 0.4 gave for a trace 0.4 could read.

An export in the older `instrumentationLibrarySpans` shape holding several traces gives one run per trace, like any other export. To get the one run 0.4 gave, pass the parsed file to `from_otel(data, turns="count")`. `from_otel` handed spans from several traces with `turns` left out still reads them as one run by counting, as before, and now says so in the `tessera` log. `turns="count"` reads them without the log line, and `turns="suffix"` refuses them.

## Samples with a trajectory

A `Sample` built with a `trajectory` that isn't a `Trajectory`, like chat messages or a saved run, reads it with `from_any` and grades it as the sample's agent run, in place of the response, which it can now leave out. 0.4 dropped such a value with a `FutureWarning`. A value `from_any` can't read is refused with an error that says why, and so are a list holding anything but objects and messages that come to no steps. There is no setting for the 0.4 behaviour. Leave the value out to grade the response as 0.4 did, or, to keep a reference run on a sample next to its response, put it under another key, in `metadata` say.

Rows read from files are unchanged. `load_samples`, `iter_samples`, `evaluate` given dicts and `tessera grade` keep a row's `trajectory` in its metadata unless you pass `trajectory_key=` or `--trajectories`.

## Repeated sample ids

Tries of a sample saved under the same id move together, so counting them as separate samples makes intervals too narrow. `compare_runs`, `delta` and `tessera report` group them by id when an id repeats, as `cluster="id"` does, and the report says so. When no id repeats, reports are exactly what 0.4 gave. `cluster=False`, or `--no-cluster`, keeps each try separate.
