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

## Criteria that need others

Some criteria only make sense once another holds. "Puts the steps in the right order" says little about a response that gives no steps. `requires` names the ids of criteria in the same rubric that must hold first, as a list or a single id.

```yaml
criteria:
  - requirement: Gives the steps to reset the router
    id: gives-steps
    weight: 2
  - requirement: Puts the steps in the right order
    requires: gives-steps
  - requirement: Says to wait 30 seconds before plugging it back in
    requires: [gives-steps]
    critical: true
```

A prerequisite holds when it is met. For a scaled criterion that is a level at or above the middle of its scale, the line that marks it met in results, and for a check a value of at least 0.5. When a prerequisite is not met, or is N/A itself, the criterion that needs it is N/A with a reason like `skipped, needs gives-steps, which was not met`, and drops out of the score like any N/A. A `critical` criterion skipped this way gates nothing, since it didn't apply. When the judge failed on a prerequisite, the criteria that need it are graded as usual. Chains work, and checks can need criteria and be needed by them.

The rubric refuses an id that isn't in it, a criterion that requires itself and criteria that require each other in a loop, and names them. `tessera validate` shows what each criterion needs. `tessera lint` notes a criterion that needs a penalty, since a penalty holds when the mistake is made.

`PerCriterion`, `Logprob`, the panels made of them and `TrajectoryGrader` ask in layers, first the criteria that need nothing and then those whose prerequisites are settled, so a skipped criterion costs no judge call. Each layer waits for the one before. `Decision` does the same when the rubric is split over several requests. `Batched`, and `Decision` when the rubric fits one request, ask everything as usual and apply the rule after. `Holistic(run_checks=True)` keeps what a failed check ruled out from the judge and lists it as N/A, and plain `Holistic`, which gives one score, ignores `requires`.

A rubric that uses `requires` needs tessera 0.6 or later, older versions refuse the key. A rubric without it dumps, fingerprints and grades as before.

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
