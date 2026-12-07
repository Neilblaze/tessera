# Writing criteria

A small judge reads one criterion and one response and says yes or no. Most of the noise in its answers comes from criteria it can read two ways. The rules below fix more of that than a bigger judge does.

## One thing per criterion

A criterion with "and" in it is two criteria. When the response does one half, the judge has to pick, and small judges pick differently from run to run.

| Instead of | Write |
| --- | --- |
| Is accurate and concise | Gets the refund window right |
| | Fits in three sentences |
| Cites sources and explains them | Links at least one source |
| | Says what each linked source supports |

Splitting also tells you which half failed.

## Something you could point at

Ask whether two people reading the response would agree. "Is helpful", "is high quality" and "sounds professional" fail that test. Say what helpful means for this task.

| Instead of | Write |
| --- | --- |
| Is helpful | Tells the user which form to fill in |
| Good tone | Doesn't blame the customer |
| Handles edge cases | Says what happens when the order already shipped |

## Mistakes get negative weights

Write a mistake as the thing that went wrong, and give it a negative weight. "Makes up a policy" with weight $-2$ is clearer to a judge than "Doesn't make up a policy" with weight $2$, because the judge only has to spot the mistake, not confirm its absence everywhere.

## Critical sparingly

`critical: true` sends the score to zero when the criterion is missed. Keep it for the things that make a response useless whatever else it does, like answering a different question or giving a dangerous instruction. A rubric where half the criteria are critical scores almost everything zero.

## Criteria that don't always apply

"Explains the restocking fee" only makes sense when the item was opened. Mark it `allow_na: true` and the judge can say it doesn't apply, and it drops out of the score instead of counting as missed.

## Scales need labelled levels

A 1 to 5 scale with no labels means a different thing to every judge. Label at least the ends and the middle.

```yaml
- requirement: How clearly the steps are ordered
  scale:
    low: 1
    high: 5
    levels:
      1: Steps are missing or out of order
      3: All steps are there, one or two out of order
      5: Every step in the order the user would do them
```

When a yes or no question would do, use one. Small judges are much steadier on them.

## Short and in the user's terms

Long criteria with background and caveats push the response out of the judge's attention. Put the background the judge needs in the query, and keep each requirement to one plain sentence.

## Check against people

Write the rubric, grade twenty responses you have labelled yourself, and look at the criteria where the judge disagrees with you. Those are almost always the ones to rewrite. [More than one judge](panels.md) has the agreement measures.

## Letting tessera check

`tessera lint` looks for the problems above with plain text rules. It is quick and it misses things, but it catches the common ones before you spend judge time.

```console
$ tessera lint rubric.yaml
warning compound is-accurate-and-concise: asks for two things at once, split it into two criteria
warning vague is-helpful: 'helpful' means different things to different judges, say what it looks like in the response
note size is-accurate-and-concise: how concise is concise? Give a number or use a length check
note size keeps-it-short: how short is short? Give a number or use a length check
2 warnings, 2 notes
```

It exits with status 1 when there are warnings, or notes too with `--strict`, so it can run in CI next to the tests. From Python, `tessera.lint.lint(rubric)` returns the same issues. `--ids` looks at criterion ids as well, see [Criterion ids](rubrics.md#criterion-ids).
