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
- API keys are read from environment variables and are only ever sent to the base URL
  of the judge they belong to.
- The reply cache (`--cache`, `CachedJudge`) is a plain sqlite file holding prompts and
  replies. Treat it like the data you graded.
- Rubric files are parsed with `yaml.safe_load`, so loading one can't run code. Python
  check functions are only ever created from Python, never from a file.
- Text being graded can try to talk the judge into a verdict. Small judges are easier
  to fool than big ones. Don't use a tessera score as the only gate on anything that
  matters.
