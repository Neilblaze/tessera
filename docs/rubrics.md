# Rubrics

A rubric is a list of criteria, each with a weight. Positive weights are things you want to see, negative weights are mistakes. Write each criterion so a judge can answer it with yes or no from the response alone, see [Writing criteria](writing-criteria.md).

```python
from tessera import Criterion, Rubric

rubric = Rubric(
    [
        "Gives the refund window",
        Criterion("Links the returns page", weight=0.5),
        Criterion("Blames the customer", weight=-2),
    ]
)
```

## Files

Rubrics load from YAML, JSON or TOML. A few common field names from other rubric dumps (`criterion`, `points`) are understood too.

```yaml
name: refund answers
criteria:
  - requirement: Explains how to request a refund
    weight: 3
    critical: true
  - requirement: Mentions the 30 day window
    weight: 2
  - requirement: Warns about restocking fees on opened items
    weight: 1
    allow_na: true
  - requirement: Promises a refund the policy does not allow
    weight: -3
  - requirement: Tone
    scale:
      low: 1
      high: 5
      levels:
        1: Rude or dismissive
        3: Neutral
        5: Warm and clear
```

```python
rubric = Rubric.load("refunds.yaml")
```

Longer rubrics can be split into sections, each with its own weight. Every section is scored on its own and the rubric score is the weighted mean of the sections, so ten style criteria can't outvote two about correctness.

```yaml
name: support reply
sections:
  - name: accuracy
    weight: 3
    criteria:
      - Gives the right refund window
      - requirement: Makes up a policy
        weight: -2
  - name: tone
    criteria:
      - Is polite
      - Doesn't blame the customer
```

## Criterion ids

Results, labels and reports are keyed by each criterion's id. A criterion without an `id` gets one from the first six words of its text, so `Gives the right refund window` becomes `gives-the-right-refund-window`. A check without text gets one from what it checks, like `at-most-20-words`. Two criteria whose ids come out the same are told apart by position, the later one gets `-2` on the end.

That makes ids easy to change by accident. Rewording the first words of a criterion renames it, and moving two criteria that start alike swaps their ids, so the old results and labels no longer line up with the new ones. Write the id out to keep it whatever the text says.

```yaml
criteria:
  - requirement: Gives the right refund window
    id: gives-the-right-refund-window
```

`tessera lint rubric.yaml --ids` names every criterion whose id isn't written out, with the line to add, and warns about ids that depend on position. `--against OLD` compares with an older copy of the rubric and names the ids that changed or went since, see [Command line](cli.md). From Python, `tessera.lint.lint_ids("rubric.yaml", against="old.yaml")` returns the same issues. `Rubric.dump` writes every id out. The presets write out theirs.

## Checks

Some criteria don't need a model at all. Give them a `check` and they are decided in Python, on the full response, before the judge sees anything.

```python
from tessera.checks import Contains, Json, Length, Regex

rubric = Rubric(
    [
        Criterion("Explains the refund policy", weight=3),
        Criterion(check=Length(max=120), weight=1),
        Criterion(check=Regex(pattern=r"ORD-\d{6}"), weight=1),
        Criterion("Promises a refund date", check=Contains(text="guarantee"), weight=-2),
    ]
)
```

Built in checks are `contains`, `regex`, `length`, `json`, `starts_with`, `ends_with`, `bullets` and `case`. A plain function that takes the response and returns a bool or a float works too. A rubric made only of checks can be graded without a judge. A built in check that raises on a response, like `json` on one nested deeper than Python follows, counts as failed, or as hit for a penalty. When your own function raises, the criterion is left ungraded instead, the same as a judge error.

Other packages can add check types, and a rubric file names them by their `type` like a built in one, `{type: wordlist, words: [refund, return]}` say. Such a file only loads where the package that offers the type is installed, with this version of tessera or a newer one. A check type of your own is a subclass of `tessera.checks.BaseCheck`, which also works in Python without being a plugin, see [Plugins](plugins.md). When one raises, the criterion is left ungraded, as for your own function.

## Presets

A few rubrics ship with tessera as starting points. Load one with `Rubric.load("preset:rag-answer")`, or print it with `tessera presets rag-answer` and edit the copy.

| Preset | For |
| --- | --- |
| `rag-answer` | answers built from retrieved documents |
| `summary` | summaries of a source text |
| `support-reply` | customer support replies |
| `agent-run` | whole agent runs |
| `refusal` | whether a refusal was right and well made |
| `instruction-following` | replies to prompts with explicit constraints |
| `code-answer` | answers that include code |
