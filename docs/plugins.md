# Plugins

Other packages can add judge providers and check types. Once such a package is installed, its names work wherever tessera takes a judge spec or reads a rubric, in Python and on the command line, and in the MCP server when its operator allows them.

## Offering one

A package offers plugins with entry points in its `pyproject.toml`, in the `tessera.judges` group for judge providers and the `tessera.checks` group for check types. The name on the left is what specs and rubric files use.

```toml
[project.entry-points."tessera.judges"]
acme = "acme_tessera:provider"

[project.entry-points."tessera.checks"]
wordlist = "acme_tessera:WordList"
```

Names are lower case letters, digits, `_`, `.` and `-`, starting with a letter.

## Judge providers

A provider is a `Provider` when it speaks the OpenAI chat format, with its address and the variable that holds its key.

```python
from tessera.judges import Provider

provider = Provider("https://api.acme.example/v1", "ACME_API_KEY")
```

Then `acme:model` and `acme:model@url` work like the hosted providers tessera ships. The key goes to the provider's own address, and to another host only with `forward_keys=True` or `TESSERA_FORWARD_KEYS=1`, see [Judges](judges.md#spec-strings). Cache keys work the same way too, so a judge at the provider's usual address keeps its key, and one at an `@url` somewhere else gets a key of its own.

For anything else the provider is a function that makes the judge. It gets the model, the `@url` or None, `forward_keys`, and whatever other options were passed to `from_spec`, and returns a chat judge, an object with a `name` and an async `complete`. A function that returns a decision model is refused, those go to [`Decision`](decision-models.md#other-decision-apis) in code.

```python
from tessera.judges import OpenAICompatible
from tessera.judges.keys import env_key

HOME = "https://api.acme.example/v1"


def provider(model, url, *, forward_keys=None, **options):
    base = url or HOME
    key = env_key("acme", "ACME_API_KEY", base, HOME, forward_keys)
    return OpenAICompatible(model, base_url=base, api_key=key, **options)
```

Such a function handles keys itself, so read them with `env_key` as above, which keeps a key from going to a host it doesn't belong to.

## Check types

A check type is a subclass of `tessera.checks.BaseCheck`. Its `type` is a `Literal` with the plugin's name as its default, its other fields are what a rubric file sets, and it has a `run` and a `describe` method.

```python
from typing import Literal

from tessera.checks import BaseCheck, Outcome


class WordList(BaseCheck):
    """Passes when the response uses one of ``words``."""

    type: Literal["wordlist"] = "wordlist"
    words: tuple[str, ...]

    def run(self, response: str) -> Outcome:
        found = [w for w in self.words if w in response.lower()]
        if found:
            return Outcome(1.0, f"found {', '.join(found)}")
        return Outcome(0.0, "uses none of the words")

    def describe(self) -> str:
        return f"Uses one of {', '.join(self.words)}"
```

A rubric file then uses it like a built in check.

```yaml
criteria:
  - requirement: Points to the returns page
    check: {type: wordlist, words: [return, refund]}
```

`run` sees the whole response and returns an `Outcome`, 1 for a pass and 0 for a miss. `describe` is the requirement text for a criterion that has none. Fields are checked as the rubric loads, and unknown ones are refused. When `run` raises, the criterion is left ungraded, as for a Python function check. Built in checks count as failed instead.

In Python a `BaseCheck` subclass works without being a plugin, `Criterion(check=WordList(words=("refund",)))`. It only needs offering as a plugin for rubric files, and to load a rubric saved from Python back in.

A rubric file that uses a plugin's check type only loads where that package is installed, with this version of tessera or a newer one. Elsewhere it fails with the same error as a misspelt type. `Rubric.fingerprint()` covers the check's fields but not the plugin's code, which is why run manifests record the plugin's version.

## In code

`tessera.plugins.register` does what an entry point does, for code that can't install a package.

```python
from tessera import plugins
from tessera.judges import Provider

plugins.register("tessera.judges", "acme", Provider("http://gpu:8000/v1"))
plugins.register("tessera.checks", "wordlist", WordList)
```

A name registered in code wins over entry points of the same name.

## How names are found

- The names tessera ships always mean what they did. They never come here and a plugin can't take them.
- Names registered in code come next, then entry points.
- Package metadata is read once, the first time a name tessera doesn't know comes up. A plugin is imported only when its name is used.
- A plugin that fails to import, isn't what its group expects, or has a name two packages both offer, is named in the error for that name with the reason, and logged once as a warning on the `tessera.plugins` logger. Everything else keeps working. Two packages offering one name are both refused rather than one picked by path order. Register the one you want in code.
- `TESSERA_PLUGINS=0` turns entry points off, for hosts where nothing should come in that way. Names registered in code still work.

A plugin is code you installed, and it runs with the same rights as tessera. Importing it runs it, the first time its name is used.

## Run manifests

A run that used a plugin lists it in its [manifest](observability.md#manifests) under `plugins`, with the package and version it came from. A run that used none has no `plugins` entry.

```json
"plugins": [
  {"group": "tessera.checks", "name": "wordlist", "distribution": "acme-tessera", "version": "1.2.0"}
]
```

## The MCP server

Whoever calls the server's tools may be a model that read untrusted text, so the server reaches no plugin unless its operator says so. `*` in `TESSERA_MCP_JUDGES` covers the providers tessera ships, and a plugin provider's spec has to be `TESSERA_JUDGE` or listed by name. A rubric a call passes in may use a plugin's check type only when `TESSERA_MCP_CHECKS` lists it, and an unlisted one is refused before the plugin is imported. See [the command line page](cli.md#as-an-mcp-server).
