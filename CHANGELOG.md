# Changelog

Notable changes per release. Dates are when the tag went up.

## Unreleased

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

### Fixed

- HTTP judges retry a 529, which TypeSafe sends when it is overloaded, and read its
  `max_tokens_exceeded` as a context overflow.
- Wilson intervals are exactly 0 at no successes and exactly 1 at all of them.
  Rounding left them a hair off on some platforms.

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
