# Security policy

## Supported versions

Tessera is young. Fixes land on `main` and in the next release, older releases don't
get patches.

## Reporting a problem

Please don't open a public issue for a security problem. Use
[private vulnerability reporting](https://github.com/Neilblaze/tessera/security/advisories/new)
on GitHub instead. You should hear back within a week. If the report holds up, a fix
and an advisory go out together and you get credit unless you'd rather not.

## Things worth knowing

- Tessera sends the responses you grade, and the rubric, to whatever judge you point it
  at. A hosted judge means your data leaves the machine. A local server does not.
- API keys are read from environment variables. A hosted provider's key goes to that
  provider's host. A spec whose `@url` points elsewhere only gets the key with
  `forward_keys=True` or `TESSERA_FORWARD_KEYS=1`. Until 0.5 it still gets it, with a
  `FutureWarning`, and `TESSERA_FORWARD_KEYS=0` stops that now. Keys are blanked out
  of the error text tessera keeps.
- The reply cache (`--cache`, `CachedJudge`) is a plain sqlite file. It is keyed by a
  hash of the prompt and holds the judge's replies, including any reasoning, so it
  says a lot about the data you graded. Treat it like that data.
- `tessera mcp` takes requests from whatever model drives it, and that model may have
  read text written to steer it. The server only uses the judges you set up in
  `TESSERA_JUDGE` and `TESSERA_MCP_JUDGES`, never sends an env key to a host you didn't
  name yourself, caps the size of each call, and returns short error kinds rather than what a
  server sent back. The rubric argument can still name a rubric file on disk, so run
  the server as a user that can't read anything you wouldn't grade with. A rubric a
  call passes in can also carry `regex` checks, and Python's regex engine has no time
  limit, so a pathological pattern can stall the server until it is restarted. The settings
  are on the [command line page](docs/cli.md#as-an-mcp-server).
- Rubric files are parsed with `yaml.safe_load`, so loading one can't run code. Python
  check functions are only ever created from Python, never from a file.
- Plugins are installed code with the same trust as any package you install. A check
  type or judge provider a plugin offers runs when a rubric or a spec names it, rubric
  files and the `rubric` field of a jsonl row included. The MCP server reaches none
  unless its operator lists it in `TESSERA_MCP_JUDGES` or `TESSERA_MCP_CHECKS`, and
  `TESSERA_PLUGINS=0` turns entry point plugins off for hosts that should load none.
  See [plugins](docs/plugins.md).
- Text being graded can try to talk the judge into a verdict. Small judges are easier
  to fool than big ones. Don't use a tessera score as the only gate on anything that
  matters.
- Text being graded can also try to pass for part of the prompt, by closing its
  `</response>` tag or holding a chat control token like `<|im_end|>`. `fence="nonce"`,
  `TESSERA_FENCE=nonce` or `tessera grade --fence nonce` fences it in and breaks such
  tags and tokens up, and `Transformers(special_tokens="escape")` breaks up the model's
  own control tokens before its chat template reads them. Both make this harder, not
  impossible. See [the graders page](docs/graders.md#text-that-tries-to-steer-the-judge).
