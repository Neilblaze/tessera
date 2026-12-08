# Multi agent runs

Runs with several agents, handing work to each other in a swarm or a fixed pipeline, fail in ways a single agent doesn't. Two agents pass a customer back and forth. A planner drops a detail on the way to the worker. Nobody checks the result because everyone assumes someone else did. Tessera has a few tools for these, most of which need no judge at all.

Steps carry the name of the agent that took them in `step.agent`. The adapters fill it from an `agent` key on chat messages (or `name` on assistant messages, the way group chats log the speaker), from `gen_ai.agent.name` on spans, and from the `agent` argument when a whole log came from one agent.

## Who handed off to whom

```python
from tessera.agents import HandoffGraph, handoffs

graph = HandoffGraph.of(run)
graph.order  # ['triage', 'billing', 'refunds']
graph.bounces()  # times control went A to B and straight back
graph.unused(["triage", "billing", "refunds", "fraud"])
print(graph.to_mermaid())
```

A handoff is counted when a different agent speaks, or when a step calls a handoff tool. Tools named like `transfer_to_billing`, `handoff_to_x`, `delegate_to_x` and the generic `transfer_to_agent(agent_name=...)` are recognised. An explicit handoff followed by the target speaking counts once.

A tool name can't hold spaces, so the Agents SDK hands off to `Billing Agent` by calling `transfer_to_billing_agent`. `handoffs`, `HandoffGraph.of` and `swarm_stats` read such a target as the agent speaking in the run whose name, lowercased and with spaces and punctuation turned into `_`, is the same. When no agent or more than one matches, the target stays as it is. `match_names=False` keeps every target as the tool names it, as 0.4 did, so when `Billing Agent` then speaks the handoff counts twice and the graph gains an agent `billing_agent` that doesn't exist.

```python
graph = HandoffGraph.of(run, match_names=False)
```

## Loops

```python
from tessera.agents import find_loops

for loop in find_loops(run):
    print(loop.kind, loop.unit, loop.repeats, loop.start)
```

Two kinds are found. The same tool call with the same arguments repeated back to back, or a short cycle of them, and agents cycling through the same handoffs. Three repeats is the default bar. These are the most common failures of small agents and cost nothing to detect.

## Grading one agent's part

`by_agent(run, "billing")` cuts a run down to one agent's turns and the tool results those turns asked for. Grade it with a rubric written for that role.

Those turns can be hard to judge on their own, since the question they answer or the handoff that brought the agent in is left out. `by_agent(run, "billing", context=2)` also keeps up to two steps before each stretch of the agent's turns, system prompts aside. Those steps carry `context_only` in their metadata, and `StepGrader` and `blame` show them to the judge but never label or blame them. The default, `context=0`, cuts the run as before.

## MAST failure modes

MAST (Cemri et al. 2025) sorts what goes wrong in multi agent systems into fourteen failure modes under three headings: specification, inter agent misalignment and verification. `mast_rubric()` turns them into penalty criteria a small judge can check against a transcript, and `failure_modes()` reads back the codes that were found.

```python
from tessera.agents import failure_modes, mast_rubric

result = await mast_rubric().grade(run, judge="ollama:qwen3:4b")
failure_modes(result)  # ['FM-1.3', 'FM-3.2']
```

A clean run scores 1. The modes that only make sense with more than one agent allow N/A, so the same rubric works on single agent runs. Pass `categories=["verification"]` to keep one heading.

## Which step broke it

When a run failed, `blame` looks for the decisive mistake, the earliest step that would most likely have led to success had it gone right, and the agent that made it.
It follows the ways of asking from Zhang et al. 2025.

| Method | Calls | Needs |
| --- | --- | --- |
| `all_at_once` | 1 | the whole run in context |
| `step_by_step` | up to one per agent step | the run up to each step |
| `binary_search` | about $\log_2$ of the agent steps | half the remaining run at a time |
| `hybrid` | 1, then up to one per step of the agent it names | both of the first two |

`auto`, the default, picks all at once when the run fits and binary search when it doesn't, which is what makes this usable with a small judge on a long run. Telling it what should have happened helps a lot. When none of the judge's replies can be read, `step` and `agent` are `None` and the reason says so, rather than pointing at a guess.

```python
from tessera.agents import blame

found = await blame(run, "ollama:qwen3:4b", expected="refund ch_2, the later duplicate")
found.step, found.agent, found.reason
```

`found.asked` counts the questions put to the judge and `found.answered` the replies it could read. `found.unknown` is true when it could read none of them, and `found.guessed` when some went unanswered, like a halving binary search had to settle without a reply, so the step is less sure than it looks.

Every prompt stays inside the judge's window, for every method. When a run is too long to show whole, the judge is first asked which stretch of it, in windows that fit, holds the mistake, and the method then works inside that stretch. A step's tool calls and error are never shortened when a step is shown, so a step too big to show on its own, like a call that writes a whole file, is cut down the middle, its start and end kept. A window too small to show any of the run, because the task, failure and expected text fill it, raises a `ValueError`.

`bounded=False` sends the prompts 0.4 sent. Those can be bigger than the judge's window: all at once on a long run you asked it for, binary search's first halvings when the steps are long, and any method when one step is too big to show on its own or the failure and expected text take up most of the window.

```python
found = await blame(run, "ollama:qwen3:4b", method="binary_search", bounded=False)
```

`hybrid` asks all at once first, then asks about the named agent's steps one at a time as step by step does, and takes the first one the judge says yes to. When none gets a yes the all at once answer stands, and when it named no agent every agent step is walked. Zhang et al. found it the most accurate at the exact step, about 12% of their hand-crafted runs against 4% to 8% for the other three, at about nine times the tokens of all at once. Even then the exact step is a long shot for a small judge, so ask for a few. `top_k=3` keeps walking until three steps got a yes, for `step_by_step` and `hybrid`, and `found.candidates` lists them with `found.step` first. Hybrid adds the all at once step when the walk didn't pick it. `auto` never picks hybrid.

```python
found = await blame(run, "ollama:qwen3:4b", method="hybrid", top_k=3)
found.candidates  # (7, 12, 4)
```

To see the blamed step in a trace viewer, `blame_evaluation` in [tessera.export](export.md) turns a blame into a record on that step's span.

## Pipelines

A pipeline is a fixed chain where each stage feeds the next. Retrieve, summarise, answer. Grading only the end hides where things broke, so each stage gets its own rubric and threshold, and `first_failure` names the earliest stage below its bar.
Later stages usually fail because of it, not on their own.

```python
from tessera.agents import Stage, grade_pipeline

stages = [
    Stage("retrieve", Rubric(["Includes the refund policy"]), threshold=1.0),
    Stage("summarise", Rubric(["Mentions the 30 day window"]), weight=2),
    Stage("answer", Rubric.load("rubrics/answer.yaml")),
]
result = await grade_pipeline(stages, outputs, "ollama:qwen3:4b", task=question)
result.score, result.first_failure
```

`outputs` maps a stage name to its output text, an `(input, output)` pair, or a trajectory. For pipelines built out of agents, `stages_from_trajectory(run)` makes one stage per agent.

## How the team worked

`swarm_stats` counts things about the run itself, with no judge. Pass the roster so agents that never took a turn show up.

```python
from tessera.agents import swarm_stats, summarize

stats = swarm_stats(run, roster=["triage", "billing", "refunds", "fraud"])
stats.balance  # 1 when turns are spread evenly, 0 when one agent took them all
stats.chatter  # share of agent turns that called no tool, final answer left out
stats.duplicates  # tool calls another agent had already made with the same arguments
stats.unused  # ["fraud"]
stats.agents["billing"].tool_errors
```

Tokens and latency are added up when the steps carry `tokens` (or `input_tokens` and `output_tokens`) and `latency_ms` in their metadata. Over many runs, `summarize(all_stats)` gives the means and how often each agent sat idle, and `share_of_work(all_stats)` gives each agent's share of the tool calls. A swarm where one agent makes nine calls in ten is a single agent with extra steps.

## Checking against published labels

Two scripts in `benchmarks/` in the repo measure the MAST rubric and blame against the labels published with their papers. Each reads a local copy of the data and needs nothing beyond tessera, its docstring says where the data is and how it is laid out, and a few cases made up by hand in `benchmarks/data` let it run without the data.

`benchmarks/mast.py` grades the traces of MAST-Data with `mast_rubric()` and writes a markdown report with, for each failure mode and overall, the number of labels, how many say the mode is there, how many times the judge found it, accuracy, F1 and kappa. The labels of the full file come from an LLM annotator that was checked against people. The human labelled file has only a few traces labelled with the final fourteen modes, by three people each. `--download` fetches either file from Hugging Face, and `--limit` grades the first so many traces.

```bash
python benchmarks/mast.py -j ollama:qwen3:4b -d MAD_full_dataset.json --download --limit 100
```

`benchmarks/blame.py` runs each blame method on Who&When, the hand crafted and the algorithm generated runs apart, and reports how often it named the labelled agent, the labelled step, a step within 1 and within 3 of it, the mean judge calls and the share of runs left unknown. Like the paper's own scripts it puts the right answer in the prompt, and `--no-answer` leaves it out.

```bash
python benchmarks/blame.py -j ollama:qwen3:4b -d "Who&When" -o blame.md
```

## A worked example

`examples/agent_swarm.py` grades a three agent support run with a 4b judge. It prints the handoff order and any loops, checks the tool calls against what should have happened, grades the run with a rubric and with MAST, labels each step, and blames the step that went wrong. Everything before the judge is free.
