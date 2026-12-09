# Inside a coding agent

`tessera mcp` serves `grade`, `compare`, `check_grounding` and `list_presets` over MCP, so a coding agent can grade its own draft against your rubric and see which criteria it missed before you read it. Every agent starts the server the same way, so setting it up takes two steps: install tessera once, then tell the agent how to start it.

## Install once

```bash
uv tool install "tessera-evals[mcp] @ git+https://github.com/Neilblaze/tessera"
```

That puts `tessera` on your PATH in an environment of its own, where every agent can start it, and it starts in a second or two. `pipx install` takes the same argument. An agent can also start the server through `uvx --from` straight from GitHub, but then every start checks GitHub first, and the first one builds tessera, which can take longer than an agent waits for a server.

The judge comes from `TESSERA_JUDGE`. The lines below use `ollama:qwen3:4b`, so pull it first with `ollama pull qwen3:4b`, or put any spec from [Judges](judges.md) in its place. [The MCP server](cli.md#as-an-mcp-server) lists the other variables, like `TESSERA_MCP_JUDGES` for the judges a call may pick.

## Claude Code {#claude-code}

```bash
claude mcp add tessera -s user -e TESSERA_JUDGE=ollama:qwen3:4b -- tessera mcp
```

`-s user` adds it for every project. Leave it out to add it to the current project only, or use `-s project` to write it to the project's `.mcp.json` for everyone working on it.

## Codex {#codex}

```bash
codex mcp add tessera --env TESSERA_JUDGE=ollama:qwen3:4b -- tessera mcp
```

That writes it to `~/.codex/config.toml`, which the CLI, the app and the IDE extension share:

```toml
[mcp_servers.tessera]
command = "tessera"
args = ["mcp"]

[mcp_servers.tessera.env]
TESSERA_JUDGE = "ollama:qwen3:4b"
```

## Gemini CLI {#gemini-cli}

```bash
gemini mcp add -s user -e TESSERA_JUDGE=ollama:qwen3:4b tessera tessera mcp
```

The first `tessera` names the server and the rest is the command. Without `-s user` it goes into the project's `.gemini/settings.json`.

Gemini CLI keeps variables whose names look like secrets, like `OPENROUTER_API_KEY`, from the servers it starts. A hosted judge's key has to be named in the server's own `env`, and in single quotes it stays a reference that Gemini CLI fills in when it starts the server, rather than a key written into the file:

```bash
gemini mcp add -s user -e TESSERA_JUDGE=openrouter:qwen/qwen3-8b -e 'OPENROUTER_API_KEY=$OPENROUTER_API_KEY' tessera tessera mcp
```

## Antigravity {#antigravity}

```bash
agy mcp add --env TESSERA_JUDGE=ollama:qwen3:4b tessera -- tessera mcp
```

Flags go before the name. That writes it to `~/.gemini/config/mcp_config.json`, and `agy mcp list` shows it. For one workspace, put the entry from [any other client](#any-other-client) in its `.agents/mcp_config.json`.

## GitHub Copilot {#github-copilot}

For the CLI, this adds it to `~/.copilot/mcp-config.json`:

```bash
copilot mcp add tessera --env TESSERA_JUDGE=ollama:qwen3:4b -- tessera mcp
```

In VS Code, the button asks VS Code to add it and shows you the entry first.

[Install in VS Code](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%257B%2522name%2522%253A%2522tessera%2522%252C%2522type%2522%253A%2522stdio%2522%252C%2522command%2522%253A%2522tessera%2522%252C%2522args%2522%253A%255B%2522mcp%2522%255D%252C%2522env%2522%253A%257B%2522TESSERA_JUDGE%2522%253A%2522ollama%253Aqwen3%253A4b%2522%257D%257D){ .md-button }

The same from a terminal:

```bash
code --add-mcp '{"name":"tessera","type":"stdio","command":"tessera","args":["mcp"],"env":{"TESSERA_JUDGE":"ollama:qwen3:4b"}}'
```

## Grok Build {#grok-build}

Grok Build, which was Cursor until November 2026, adds it from a link.

[Add to Grok Build](cursor://anysphere.cursor-deeplink/mcp/install?name=tessera&config=eyJjb21tYW5kIjoidGVzc2VyYSIsImFyZ3MiOlsibWNwIl0sImVudiI6eyJURVNTRVJBX0pVREdFIjoib2xsYW1hOnF3ZW4zOjRiIn19){ .md-button }

Or put the entry from [any other client](#any-other-client) in `~/.cursor/mcp.json` for every project, or in a project's `.cursor/mcp.json` for that one.

## Zed {#zed}

Zed calls them context servers. In its `settings.json`:

```json
{
  "context_servers": {
    "tessera": {
      "command": "tessera",
      "args": ["mcp"],
      "env": {"TESSERA_JUDGE": "ollama:qwen3:4b"}
    }
  }
}
```

## Devin CLI {#devin-cli}

Put the entry from [any other client](#any-other-client) in `~/.config/devin/mcp_config.json` for every project, or in a project's `.devin/mcp_config.json` for that one.

## Any other client {#any-other-client}

Most clients take the same entry in their MCP config file:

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

If a client can't find `tessera`, give the full path that `which tessera` prints as the `command`. An app started from the Dock or a launcher doesn't always see the PATH your shell sets.

## Check that it works

Ask the agent to list tessera's presets. It should call `list_presets` and name them, `code-answer` and `support-reply` among them. Then ask it to grade something, like "grade your last answer with tessera against the code-answer preset, and fix what it missed". `grade` returns the score with each criterion's verdict and reason, so the agent can see what to fix.
