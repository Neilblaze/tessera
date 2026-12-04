# Models

Tessera keeps notes on the small models people use as judges in [`profiles.yaml`](https://github.com/Neilblaze/tessera/blob/main/src/tessera/data/profiles.yaml). Each entry has the trained context, whether the model thinks before it answers and how to turn that off, the Ollama tag, and template quirks worth knowing.

## Using the profiles

Graders look the judge's model up on their own, to pick a context window and a reply budget. `tune` goes further and applies the profile to the judge.

```python
from tessera import Ollama
from tessera.profiles import find, tune

judge = tune(Ollama("qwen3:4b"))  # think=False, num_ctx=8192
find("Qwen/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M").key  # "qwen3-4b-instruct-2507"
```

`find` matches Hugging Face ids, Ollama tags and the usual names of quantised builds.
Unknown models are left alone, so a private fine tune works the same as before.

What `tune` changes depends on the backend.

| The profile says | Ollama | OpenAI style server | In process |
| --- | --- | --- | --- |
| thinking can be turned off with a template flag | `think=False` | `enable_thinking: false` in `chat_template_kwargs` | same, as a template kwarg |
| thinking is turned off with `/no_think` | `think=False` | `/no_think` after the system prompt | same |
| no system role in the template | | system prompt folded into the user turn | same |
| context | `num_ctx` set | `context_window` set | |

## Picking a judge

A few things hold across most of the models below.

- **Bigger is steadier, not always better.** A 4B model grading one plain criterion
  at a time is often close to an 8B one. Gaps show up on criteria that need world
  knowledge or careful reading of long responses.
- **Keep criteria simple before reaching for a bigger model.** Splitting "is
  accurate and concise" into two criteria helps a 2B judge more than doubling its
  size.
- **Use different families in a jury.** Two Qwen sizes share blind spots. Qwen,
  Gemma and Granite of similar size disagree in more useful ways.
- **Check the judge against people.** Label fifty responses yourself and measure
  agreement with the tools in [More than one judge](panels.md) before trusting a
  model on a new kind of task.
- **Quantised builds are fine for yes or no criteria.** Check scaled criteria again
  after moving to a 4 bit build, they drift more.

## Chat models

<!-- chat models -->

## Models trained to be judges

These take their own prompt formats. Tessera reads their replies, `[RESULT] 4`, `<score>3</score>` and `**Result:** 4`, but most work best with criteria written the way their model card shows. The Granite Guardian models have their own grader, `Guardian`.

<!-- judge models -->

## Adding a model

Copy a line from the same family in `profiles.yaml` and check each field against the model card and its `config.json`. The fields match `tessera.profiles.Profile`. Pull requests for new models are welcome.
