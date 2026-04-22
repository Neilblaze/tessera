# Changelog

Notable changes per release. Dates are when the tag went up.

## Unreleased

- Agent trajectories, a framework neutral record of an agent run.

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
