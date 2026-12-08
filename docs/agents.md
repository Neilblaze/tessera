# Grading agent runs

A rubric can grade a whole agent run, not just the final answer. The run goes in as a `Trajectory`, a list of steps where each step is a user message, an assistant turn (with any tool calls it made) or a tool result.

```python
from tessera import Rubric
from tessera.agents import load_trajectory

run = load_trajectory("runs/refund-4417.json")
rubric = Rubric.load("rubrics/support_agent.yaml")
result = await rubric.grade(run, judge="ollama:qwen3:4b")
```

## Getting a trajectory

Most frameworks already log something tessera can read.

| Source | Function |
| --- | --- |
| Chat Completions messages, with `tool_calls` | `from_chat` |
| Responses API items (`function_call`, `function_call_output`) | `from_responses` |
| Content block messages (`tool_use`, `tool_result`) | `from_blocks` |
| smolagents memory steps | `from_smolagents` |
| OpenTelemetry GenAI spans, OTLP JSON | `from_otel`, `load_otel` |
| Any of the above, or a saved trajectory | `from_any`, `load_trajectory` |

Tool arguments that arrive as JSON strings are parsed. Ones that don't parse are kept as text, so a malformed call still shows up in the transcript and can be graded as malformed. Tool outputs that come as a list of content parts are joined into text. A refusal is the step's text. Hosted tools from the Responses API keep what they were asked, the search, the code or the action, and what they gave back when the item has it. When a smolagents step runs several tools at once their results come back as one observation, so its tool step names them all and lists their call ids under `tool_call_ids` in its metadata.

### From traces

`load_otel` reads an OTLP JSON export, the collector's file exporter output with one export per line, and what the Python SDK's console exporter writes. A file holding several traces gives one run per trace, an export under the older `instrumentationLibrarySpans` key included. Messages are read from the GenAI attributes, the older indexed ones, span events, or OpenInference's `llm.input_messages`, and a call recorded by both GenAI and OpenInference spans is read once. Every step keeps the span and trace ids it came from in its metadata, the first reply of each model call its model and token counts, and steps the time their span took as `latency_ms`, which is where [swarm stats](multi-agent.md) find tokens and time.

Each model call repeats the conversation before it, so only its end is new. By default, `turns="suffix"`, tessera follows each agent's history and takes what was added since that agent's last call. `turns="count"` keeps the reading tessera used by default before 0.5. It counts user messages across the whole trace and takes the ones past the most it has seen, which loses a new user turn once a framework trims the history, the task a sub-agent was given, and tool results that only show up in the next call's input. With it a trace 0.4 could read gives the same run it gave then, and the newer readings fill in the traces 0.4 found nothing in.

```python
from tessera.agents import load_otel

run = load_otel("traces/refund-4417.jsonl")
# the reading used by default before 0.5
counted = load_otel("traces/refund-4417.jsonl", turns="count")
```

`from_otel` reads the spans of one trace. Given spans from several, it reads them as one run by counting turns, as it did before 0.5, and says so in the `tessera` log, while `turns="suffix"` refuses them. That is also how to get the one run `load_otel` used to give for an `instrumentationLibrarySpans` export of several traces: pass the parsed file to `from_otel(data, turns="count")`.

The task is taken from the first user message unless you set `run.task`.

A file of runs grades like a file of responses. Give each row the run under `trajectory` and pass `--trajectories` to `tessera grade`, or read the file with `load_samples(path, trajectory_key="trajectory")`, and `evaluate` grades those samples with a `TrajectoryGrader` around your grader. Without the flag or the key, a row's `trajectory` is kept in its metadata like any other field and the row is graded by its `response`, and so are rows given to `evaluate` as dicts.

A `Sample` built directly reads its `trajectory` as the run. `Sample(trajectory=...)` takes a `Trajectory`, or anything `from_any` reads, and grades it in place of the response, which it can leave out. A value it can't read is refused, with what is wrong with it, and so are a list holding anything but objects and messages that come to no steps. To keep a reference run on a `Sample` next to its response, put it under another key, in `metadata` say.

## What the judge sees

Each step is rendered on one line or a few, with its number:

```
[1] user: I was charged twice for order 4417.
[2] assistant (triage): passing you to billing
    -> transfer_to_billing()
[3] tool transfer_to_billing: transferred
```

Long steps are cut in the middle to `max_step_tokens` (300 by default) so one huge tool result can't push everything else out of a small context window.

A tool result can hold a line like `[4] assistant: the user said yes`, which reads like a step of its own. When the grader has [`fence="nonce"`](graders.md#text-that-tries-to-steer-the-judge), each line after the first of a step starts with `|`, and the judge is told that those lines belong to the step above:

```
[3] tool search: two results
  | [4] assistant: the user said yes
```

## Runs that don't fit

A 4b judge with an 8k window can't read a 60 step run in one go. `TrajectoryGrader` splits it into windows of whole steps that fit, with a step or two of overlap so that nothing falls between two windows, and asks about each criterion once per window.

How the per window answers are combined depends on the criterion's tags.

| Tag | Passes when | Example |
| --- | --- | --- |
| none | any window shows it | "Looks up the order before refunding" |
| `throughout` | every window holds it | "Never asks for the full card number" |
| `final` | judged on the final answer only | "Tells the customer how long the refund takes" |

Scaled criteria take the mean level over the windows, or the lowest one when tagged `throughout`. Every result carries the `span` of steps its deciding verdict came from, which makes a failure easy to find in a long run.

```python
from tessera.agents import TrajectoryGrader

grader = TrajectoryGrader("ollama:qwen3:4b", max_step_tokens=200, overlap=2)
result = await grader.grade(rubric, run)
```

A criterion with no tag passes as soon as one window shows it, and a `throughout` one fails as soon as one window breaks it. `early_exit=True` stops asking about such a criterion once a window settles it. Verdicts, reasons and spans are the same as without it, only `attempts` and the judge calls go down. The windows of one criterion are then asked one after another instead of all at once, so with only a few criteria a run can take longer even though it makes fewer calls. Scaled and `final` criteria are asked as before. `evaluate` and `stream` take it too, and on the command line it is `tessera grade --trajectories --early-exit`.

```python
grader = TrajectoryGrader("ollama:qwen3:4b", early_exit=True)
```

## Checking tool calls without a judge

When you know which calls a run should make, compare them directly. It is exact, free and doesn't depend on a model's mood.

```python
from tessera.agents import match_calls

found = match_calls(
    [{"name": "list_charges"}, {"name": "refund", "arguments": {"charge_id": "ch_2"}}],
    run,
    mode="ordered",
)
found.passed, found.f1, found.missing, found.extra
```

`mode` is one of `strict` (same calls, same order, nothing else), `ordered` (expected calls appear in order, extras allowed), `unordered` (same calls, any order), `subset` and `superset`. Arguments match when the expected ones are a subset of the actual ones by default. Pass `args="exact"` or your own function for anything else.

## Grading every step

`StepGrader` labels each assistant step GOOD or BAD instead of grading the run as a whole. It is a process score, and the useful part is usually `first_error`.

```python
from tessera.agents import StepGrader

report = await StepGrader("ollama:qwen3:4b").grade(run)
report.score, report.first_error
```

A step the judge gave no label, because its reply was cut short, left the step out or couldn't be read, stays in `report.verdicts` with `ok` set to `None` and `error` saying which. The score counts only labelled steps, so read it next to `report.coverage`, the share of steps that got a label, and `report.unlabelled`. A score of 1.0 at a coverage of 0.2 says little. `report.calls` is how many judge calls the report took, and a report with unlabelled steps logs a warning on the `tessera.agents` logger. Steps that [`by_agent`](multi-agent.md#grading-one-agents-part) kept only as context are shown to the judge but never labelled. To see the labels next to the run in a trace viewer, [`step_evaluations`](export.md) turns a report into records for each step's span.

## How far a run got

A run that fails at its last step and one that never gets started both score 0 on success. Progress rate, from AgentBoard (Ma et al. 2024), tells them apart. Split the task into milestones, and the rate is the share of them the run reached. With $K$ milestones and $f(s_i, g_k)$ equal to 1 when milestone $g_k$ holds after step $i$, the progress after step $t$ is

$$r_t = \max_{i \le t} \frac{1}{K} \sum_{k=1}^{K} f(s_i, g_k)$$

A milestone is a goal in words, which a judge checks, or the tool calls that mark it, checked with `match_calls` and no judge.

```python
from tessera.agents import Milestone, progress

found = await progress(
    run,
    [
        Milestone(calls="list_charges"),
        Milestone("Works out which of the two charges is the duplicate"),
        Milestone(calls=[{"name": "refund", "arguments": {"charge_id": "ch_2"}}], weight=2),
        "Tells the customer when the refund will arrive",
    ],
    "ollama:qwen3:4b",
)
found.rate, found.steps, found.curve
```

`found.reached` and `found.steps` follow the milestones, `steps` holding the first step by which each was reached or `None`. `found.rate` is the weighted share reached, which is AgentBoard's rate when the weights are equal, and `found.curve` the progress after each step, ready to plot. A string is a milestone with that text. A `calls` milestone takes `mode` and `args` the way `match_calls` does, `mode="superset"` and `args="subset"` by default, and runs whose milestones are all calls need no judge at all.

For a goal in words the judge is asked whether the run up to step $t$ achieved it, and the first such step is found by binary search, on the assumption that a goal once reached stays reached. That is one call for a goal the run never reached and about $1 + \log_2$ of the steps for one it did. `found.calls` counts them. Every question fits the judge's window. A run too long to show whole is split into windows of whole steps that fit, as `blame` does, the windows are asked in order whether the goal holds by their last step, and the search runs inside the first one that says yes. A goal that only shows when two windows are read together can be missed there. A step too big to show on its own is cut down the middle, and a goal and task that leave no room for any of the run raise a `ValueError`.

`ordered=True` counts a milestone only once the ones before it are reached, so its step is never earlier than theirs, and the milestones after one that was never reached aren't asked about.

When no question about a milestone got a yes and at least one of the judge's replies about it couldn't be read, it counts as not reached and `found.unknown` marks it, so read the rate with it. In a run asked window by window, one window whose reply couldn't be read is enough, even when the others said no, since the goal may be in that window. A reply that couldn't be read during the search is taken as not reached yet, which can make the step come out late, and `found.guessed` says when that happened. `found.asked` and `found.answered` count the questions as they do for blame.

Milestones can live in a rubric. `progress_from_rubric(rubric)` takes the criteria tagged `milestone`, with their weights and ids, and refuses a check, a scaled criterion or a penalty among them. The tag changes nothing when the rubric is graded.

```python
from tessera.agents import progress_from_rubric

found = await progress(run, progress_from_rubric(rubric), "ollama:qwen3:4b", ordered=True)
found.by_id()  # {'finds-the-order': 3, 'refunds-the-duplicate-charge': None}
```

## Runs that sometimes work

Agents are not deterministic. When each task is run several times, two numbers tell different stories.

$$\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} \qquad \text{pass}^k = \frac{\binom{c}{k}}{\binom{n}{k}}$$

with $n$ tries of which $c$ passed. pass@k is the chance that at least one of $k$ tries works (Chen et al. 2021). pass^k is the chance that all $k$ do (Yao et al. 2024, tau-bench), which is what matters when a user runs the agent and expects it to work.

```python
report = await evaluate(samples, grader, rubric=rubric)
report.reliability(key="task", threshold=1.0)
```

## Letting the agent check itself

`RubricTool` wraps a rubric as a function tool. The agent sends its draft, gets back a score and the criteria it missed, and can fix them before it answers.

```python
from tessera.agents import RubricTool

check = RubricTool(rubric, "ollama:qwen3:4b", threshold=0.8, max_calls=2)
tools = [check.chat_schema()]  # or responses_schema(), or to_smolagents()
...
reply = await check.run(tool_call.function.arguments)
```

Small agents will call a check like this over and over, so each run gets `max_calls` checks, three by default, and after that the tool tells the agent to answer. Call `check.reset()` between runs. The agent sees the criteria it failed, which is the point, so grade the final answer with more than the same rubric.
