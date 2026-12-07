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
