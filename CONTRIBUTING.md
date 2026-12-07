# Contributing

Thanks for taking a look. Bug reports, rubric files that break the loader, and replies
from small models that the parser gets wrong are all very welcome.

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).
Security problems go through [private reporting](SECURITY.md), not public issues.

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Neilblaze/tessera
cd tessera
uv sync
uv run pre-commit install
```

The docs site is built with MkDocs. To preview it while you edit,

```bash
uv sync --group docs
uv run mkdocs serve
```

## Before you open a pull request

```bash
uv run ruff check .
uv run ruff format .
uv run mypy
uv run pytest
```

The tests for the MCP server and the smolagents bridge skip unless those are installed.
To run them as well, `uv sync --extra mcp --group integrations`.

`tests/test_snapshots.py` pins what the graders, the scoring, the parsers and the CLI
produce today, against a scripted judge. When you change behaviour on purpose, it
fails and names the cases that moved. Regenerate the files and read the diff before
you commit it.

```bash
TESSERA_SNAPSHOT_UPDATE=1 uv run pytest tests/test_snapshots.py
git diff tests/snapshots
```

`uv.lock` is committed and CI installs with `--locked`. If you change a dependency in
`pyproject.toml`, run `uv lock` and commit the lock with it.

Tests never call a real model. Use `FunctionJudge` with a small fake, or
`httpx.MockTransport` when you are testing an HTTP client. Look at
`tests/test_graders.py` and `tests/test_ollama.py` for the pattern.

## Parser bugs

If a judge replied in a way tessera could not read, the most useful thing you can send
is the raw reply. Every `CriterionResult` keeps it in `.raw`. Add it as a case in
`tests/test_parsing.py` along with the verdict you expected, then fix the parser.

## Style

- Type hints on everything public.
- Short docstrings. Say what the thing does, skip the obvious.
- Comments explain why, not what.
- Keep prompts short. Every line costs context on a 4k window.

## Commits

Small commits with a plain message are easiest to review. No need for a prefix
convention.
