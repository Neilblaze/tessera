# GitHub Action

The repository is a GitHub Action as well. It installs tessera, grades a jsonl file against a rubric, writes a report to the job summary, and fails the job when a gate you set fails. It can compare the run with a baseline and post the report on the pull request.

```yaml
name: evals

on: pull_request

permissions:
  contents: read
  pull-requests: write

jobs:
  grade:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - uses: Neilblaze/tessera@<commit> # pin a commit, as with any action
        with:
          rubric: rubrics/support.yaml
          input: evals/support.jsonl
          judge: openrouter:qwen/qwen3-8b
          baseline: evals/baseline.jsonl
          margin: "0.02"
          comment: "true"
        env:
          OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
```

The judge has to be one the runner can reach. A hosted provider gets its key from the environment as on your machine, see [Judges](judges.md), and a local server needs starting in an earlier step.

## Inputs

| Input | What it does |
| --- | --- |
| `rubric` | the rubric file, or `preset:NAME`. Required |
| `input` | the jsonl file to grade, as `tessera grade -i` takes it. Required |
| `judge` | judge specs, one per line. Several vote as a jury unless `args` says otherwise. Leave it out for a rubric of checks |
| `output` | where the results go, `tessera-results.jsonl` by default, with its manifest next to it |
| `baseline` | a results file from an earlier run of the same input to compare with |
| `margin` | how much worse than the baseline the run may be, `0.02` by default |
| `min-score` | fail when the mean score is below this |
| `args` | more `tessera grade` arguments, split on whitespace, like `--grader batched --cache judge.sqlite` |
| `python-version` | the Python tessera is installed into, `3.12` by default |
| `comment` | `true` to post the report on the pull request, `false` by default |

## What it does

1. Sets up Python with `actions/setup-python`, pinned to a commit like every action this repository uses.
2. Installs tessera from the action's own checkout, so the version is the one you pinned.
3. Runs `tessera grade` with `--manifest`, and `--min-score` when given.
4. Runs `tessera report`, against the baseline with `--no-worse-than MARGIN` when there is one, so the run has to be shown to be at most that much worse.
5. Adds the report to the job summary.
6. With `comment: true` on a pull request, posts the report as a comment with `gh pr comment --edit-last`, so a later push edits the comment instead of adding another, and makes a new one when there is none to edit. The job needs `pull-requests: write`.
7. Fails the job when `--min-score`, or a gate given in `args`, failed, or the run isn't shown to be within the margin. The report and the comment are written first, so you can see why.

A run that can't grade at all, like one with a rubric that doesn't load, fails at once with status 2.

## Outputs

| Output | What it holds |
| --- | --- |
| `score` | the mean score of the run, empty when no sample could be graded |
| `report` | the path of the markdown report |

Give the step an `id` to read them in later steps, `${{ steps.tessera.outputs.score }}` say.

## Safe with any input

Every input reaches the action's scripts through an environment variable and is passed to tessera as one argument, never written into the script itself. A rubric path or a judge spec holding shell syntax is only ever a strange path or spec. `args` is split on whitespace only, with no quotes, globs or variables expanded, so an argument can't hold a space.
