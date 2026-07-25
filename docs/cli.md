# Command line

```bash
tessera validate rubric.yaml
tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b
tessera grade rubric.yaml -i answers.jsonl -o graded.jsonl -j llamacpp:any -g batched
```

Each line of the jsonl file needs a `response`, and may carry a `query`, an `id` and
its own `rubric`. Anything else is kept as metadata. Add `--cache judge.sqlite` to skip
repeat calls while you tune a rubric, and `--min-score 0.8` to make the command fail in
CI when the score drops.

A few rubrics ship with tessera as starting points, for RAG answers, summaries,
support replies, whole agent runs, refusals, instruction following and code answers.

```bash
tessera presets
tessera presets rag-answer > my-rag.yaml
tessera grade preset:summary -r "$(cat summary.txt)" -q "$(cat article.txt)" -j ollama:qwen3:4b
```

To see whether a change helped, grade the same file before and after and compare.

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -o old.jsonl
## As an MCP server

`tessera mcp` serves `grade`, `compare`, `check_grounding` and `list_presets` over
stdio, so an agent or an editor can grade its own output. It needs the `mcp` extra.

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
