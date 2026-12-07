# More than one judge

One small judge is noisy. Several of them, used well, are often better than one bigger judge and still cheaper to run. Each of the graders below takes other graders, or judges and spec strings, and all of them work on agent runs as well as plain responses.

## Jury

Every juror grades on its own and the verdicts are pooled per criterion. Jurors from different model families don't share the same blind spots, which is the point (Verga et al. 2024).

```python
from tessera import Jury

jury = Jury(["ollama:qwen3:4b", "ollama:gemma3:4b", "ollama:granite3.3:2b"])
result = await rubric.grade(answer, grader=jury)
```

Passing a list as `judge=` does the same, and so does repeating `-j` on the command line.

| Method | Binary criteria | Scaled criteria |
| --- | --- | --- |
| `majority` | most votes, a tie counts as unmet | median level |
| `mean` | weighted mean of the values | mean level |
| `unanimous` | met only if everyone says so | lowest level |

`confidence` on each result is the share of jurors that agreed with the outcome.
Jurors that failed are left out of the vote, and with any of the options below, or `panels="full"`, the reason says how many failed. Each juror trims the response to its own context window. A grader that scores the whole rubric at once, like `Holistic`, has nothing to vote on, so a jury with one refuses to grade a rubric.

A vote between the one juror that answered isn't much of a vote. Three settings make a jury stricter about that.

```python
jury = Jury(jurors, quorum=2, timeout=30, confidence="all")
```

`quorum` is how many jurors have to answer a criterion for it to be graded. Below it the criterion is left ungraded, so `--min-coverage` and `on_error` treat it like any other failure. With a quorum, a juror that raises an exception counts as failed instead of stopping the grade. `timeout` is how many seconds each juror gets for its part of a call, after which it counts as failed. `confidence="all"` measures agreement against every juror rather than only those that answered, so one yes out of three jurors with two failing has confidence 1/3, not 1, and a cascade escalates it.

## Cascade

Most criteria are easy. A cascade asks the cheapest grader first and only passes a criterion on when the answer came back unsure (Jung et al. 2024).

```python
from tessera import Cascade, Logprob
from tessera.judges import from_spec
from tessera.profiles import tune

small = tune(from_spec("vllm:Qwen/Qwen3-1.7B"))
cascade = Cascade([Logprob(small), "ollama:qwen3:8b"], threshold=0.8)
```

`tune` turns thinking off, which the logprob grader needs since it reads the very first token of the reply.

Unsure means a confidence below the threshold, so the early stages should be ones that report a confidence. `Logprob` does, from $p(\text{yes})$, and so does a jury, where a split vote is low confidence. So does `Decision`, which makes a [decision model](decision-models.md) a cheap first stage. A stage without a confidence only escalates the criteria it failed on. `cascade.decided` counts how many criteria each stage settled, which tells you whether the big judge is earning its keep.

## Debate

Debaters grade alone first. In each later round they read what the others said, with reasons, and may change their answer. The last round is pooled like a jury.

```python
from tessera import Debate

debate = Debate(["ollama:qwen3:4b", "ollama:gemma3:4b", "ollama:phi4-mini"], rounds=3)
```

Debate stops as soon as everyone agrees, which on most rubrics is after the first round for most criteria, so the extra cost lands where the judges actually split.
The others' reasons are cut short to keep prompts small.

## Agent runs and other prompts

Grading an agent run, labelling steps, pairwise comparisons, blame, grounding and MQM all build their own prompts instead of asking about a criterion against a response. Up to 0.4.0 a panel answered those with less than the whole panel. A debate asked only its first debater, a cascade escalated only the answers that failed, and a jury voted without its method or a confidence.

```python
from tessera.agents import TrajectoryGrader

jury = Jury(jurors, panels="full")
result = await TrajectoryGrader(jury).grade(rubric, run)
```

With `panels="full"` the windows of an agent run are graded by the whole panel, the same way a plain response is. A jury pools them with its method and reports a confidence, a cascade escalates unsure answers, and a debate argues each one out. Other prompts, like pairwise picks and blame, go to every juror or debater and are put to a vote, and a tie between jurors comes out the same whatever order they are in. `TESSERA_PANELS=full` turns this on for every panel.

A cascade stage escalates an agent run window only when it reports a confidence for it. A jury in full mode does, while a `Logprob` stage reads token probabilities only for a plain response, so in front of agent runs put a jury first, or expect only failed answers to move on.

The old way is still the default in 0.4, with a `FutureWarning` the first time a panel answers that way, and `panels="full"` becomes the default in 0.5. Pass `panels="legacy"` to keep the old answers without the warning.

## Pairwise and ratings

To compare two systems, ask which of two responses is better instead of scoring each. Every question is asked in both orders, and an answer that flips with the order is a tie. Small judges have strong position bias and this is the cheapest fix.

```python
from tessera import compare
from tessera.metrics import bradley_terry, matches_from
from tessera.pairwise import round_robin

result = await compare(a, b, "ollama:qwen3:4b", rubric=rubric)

matches = []
for prompt, outputs in runs.items():
    matches += matches_from(await round_robin(outputs, "ollama:qwen3:4b", query=prompt))
bradley_terry(matches).ranking()
```

Bradley Terry fits a strength per system so that

$$P(i \text{ beats } j) = \frac{p_i}{p_i + p_j}$$

and reports it on the Elo scale. It doesn't depend on the order of the matches, unlike Elo, which is also there.

`round_robin` compares every pair at once, and each pair gets its own limit of the grader's `concurrency` criteria in flight, so six responses with a concurrency of 2 can have 60 calls going at the same time. `concurrency=4` shares one limit across every pair instead, at most four criterion comparisons at a time, which is up to eight calls since each is asked in both orders. The results are the same. To cap the requests one server sees from everything in the process, give the judge a `max_in_flight`, see [Busy and broken servers](judges.md#busy-and-broken-servers).

```python
await round_robin(outputs, "ollama:qwen3:4b", query=prompt, concurrency=4)
```

## Is the judge any good

Grade a few dozen samples by hand and compare before trusting a judge with a rubric.

```python
from tessera.metrics import agreement_by_criterion

found = agreement_by_criterion(results, human_labels)
found["all"].kappa, found["all"].bias
```

Accuracy alone flatters a judge that says yes to everything when most answers are good. Cohen's kappa corrects for chance, and `bias` above 0 means the judge says yes more often than people do, the usual failing of small judges. For scores there are `spearman`, `kendall_tau` and `weighted_kappa`, and `krippendorff_alpha` handles any number of raters with missing labels.

To compare several judges on the same labels, `benchmarks/agreement.py` in the repo grades a labelled jsonl file with each judge and writes a markdown report with accuracy and its interval, kappa, how often each judge says yes, per criterion numbers, calibration when the grader reads token probabilities, and how much the judges agree with each other.

```bash
python benchmarks/agreement.py -j ollama:qwen3:4b -j ollama:gemma3:4b -j ollama:granite4:tiny-h
```

Each line of the file needs a `response`, an optional `query`, and `labels` mapping criterion text to whether a person said it was met. A small hand labelled set of support replies comes with it, enough to see the script run.

## Can the confidence be trusted

A cascade only works if a confidence of 0.8 means right four times in five. Small judges are usually overconfident, their token probabilities bunch up near 0 and 1. Check with the same hand labels.

```python
from tessera.metrics import PlattScaler, expected_calibration_error, probabilities

probs, labels = probabilities(results, human_labels)
expected_calibration_error(probs, labels)
scaler = PlattScaler.fit(probs, labels)
```

Platt scaling fits two numbers, a stretch and a shift on the logit, and fixes most of the overconfidence from a few dozen examples. Pick cascade thresholds on the scaled values.

## How sure is the score

`Report.summary()` includes a 95% bootstrap interval for the mean. When comparing two models graded on the same samples, use `paired_bootstrap`, which keeps each sample's difficulty and gives a much tighter answer than two separate intervals.

```python
from tessera.metrics import paired_bootstrap

found = paired_bootstrap(new.scored, old.scored)
found.difference, found.significant
```

`delta` and `compare_runs` in `tessera.runs` do the pairing for you, lining samples up by id, and `tessera report` writes the same comparison as markdown.

### Samples that come in groups

The bootstrap treats every sample as independent. Often they aren't: an agent tried five times on each task, or ten questions asked about one document. Samples in a group move together, so counting them separately makes the interval too narrow, and the paired gap comes out "significant" when the run just did better on a few tasks and worse on others. With 20 tasks of 5 tries each, the plain interval for the mean covered the true value about 57% of the time instead of 95%.

Pass `cluster` to resample whole groups. `"id"` groups the samples that share an id, which is how repeated tries are saved, and any other key groups by that key in each sample's metadata.

```python
from tessera.runs import compare_runs, delta

old.ci(cluster="id")
found = delta(old, new, cluster="task")
found.comparison.difference, found.clusters
compare_runs({"old": old, "new": new}, cluster="task")
```

`bootstrap_ci` and `paired_bootstrap` take `clusters=`, one group per value. The estimate is the same either way, only the interval changes, and groups of one sample give exactly the interval you'd get without them. With fewer than about 10 groups the grouped interval still runs a little narrow, so treat it as rough.

When ids repeat and no `cluster` was given, `delta` and `compare_runs` give a `FutureWarning`, because from 0.5 they group by id. `cluster=False` keeps each try separate, as now, without the warning.

### No worse than

"No clear difference" doesn't mean "no worse". To check that a change, a smaller judge or a cheaper prompt say, costs at most 0.02, ask whether the interval for the gap stays above -0.02.

```python
found = delta(old, new, cluster="task").comparison
found.no_worse_than(0.02)
```

That is a one sided test at 2.5% with the usual 95% interval. `compare_runs(..., margin=0.02)` says for each run whether it is within the margin, may be outside it, or is clearly outside it, and `tessera report --no-worse-than 0.02` fails CI unless every run is shown to be within it. A small eval set often can't show it, which is the honest answer.

### Which criteria moved

The criteria table flags any pass rate that moved by 0.05 or more, and with twenty criteria some of those moves are noise. `compare_runs(..., holm=True)`, or `tessera report --holm`, marks with `*` the changes that hold up. For each criterion it takes the samples both runs graded it on, leaving out N/A and errors, counts the samples where it went from not ok to ok and those where it went the other way, and runs an exact sign test, McNemar's test for yes or no outcomes. Holm's method then corrects the p-values for the number of criteria, and a change is marked when its corrected p-value is below 0.05. With `cluster`, each group's mean change counts once.

The marks use only the shared samples, while the rates in the table come from all of each run's samples, so a mark and the change shown beside it can disagree when the runs graded different samples. The marks never change the exit status. `sign_test` and `holm` are in `tessera.metrics` for use on their own.

```python
from tessera.metrics import holm, sign_test

# changes holds 1, 0 or -1 for each shared sample, per criterion
pvalues = [sign_test(changes) for changes in by_criterion.values()]
holm(pvalues)
```

### What people would say

Every interval above is for what the judge says. When people scored a random few dozen of the graded samples, `ppi_mean` gives an interval for what people would say over the whole set. It is prediction powered inference in its PPI++ form ([Angelopoulos, Duchi and Zrnic 2023](https://arxiv.org/abs/2311.01453)): the judge's mean over the samples people didn't score, corrected by how far the judge was off on the ones they did. The correction is weighted by how closely the judge follows people, so a judge that doesn't falls back to the human scores alone. With a judge that said yes too often, 30 human scores out of 1000 gave an interval about 20% narrower than the 30 scores alone, and still covered the true rate about as often, while an interval from the judge alone never did.

```python
from tessera.metrics import ppi_mean

# human maps a sample id to the score a person gave it, on the same 0 to 1 scale
graded = {s.id: s.score for s in report.samples if s.score is not None}
labelled = [sid for sid in human if sid in graded]
found = ppi_mean(
    [graded[sid] for sid in labelled],
    [human[sid] for sid in labelled],
    [score for sid, score in graded.items() if sid not in human],
)
```

A criterion's pass rate works the same way, from labels like the ones for [agreement](#is-the-judge-any-good), a sample id mapped to `{criterion id: met}`.

```python
from tessera import Verdict

cid = "cites-a-source"
said = {
    s.id: float(r.verdict is Verdict.MET)
    for s in report.samples
    if s.result is not None
    for r in s.result.criteria
    if r.id == cid and r.verdict in (Verdict.MET, Verdict.UNMET)
}
people = {sid: float(marks[cid]) for sid, marks in labels.items() if sid in said and cid in marks}
ppi_mean(
    [said[sid] for sid in people],
    list(people.values()),
    [v for sid, v in said.items() if sid not in people],
)
```

The samples people score have to be picked at random from the graded set. Picking the hard ones, or the ones the judge got wrong, breaks the correction. The interval uses a normal approximation, which runs a little narrow with about 30 scores, and it isn't clipped to 0 to 1.
