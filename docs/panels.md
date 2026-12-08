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
Jurors that failed are left out of the vote, and the reason says how many failed. Each juror trims the response to its own context window. A grader that scores the whole rubric at once, like `Holistic`, has nothing to vote on, so a jury with one refuses to grade a rubric.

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

### Answers with no confidence

An answer that comes with no confidence stands where it was given. That is why a plain chat judge in front only passes on what it failed, on agent runs as well as plain responses. `Logprob` gives no confidence on scaled criteria, or when the server sends no token probabilities, so a stage can go quiet without you noticing. The `tessera` logger warns once per cascade the first time such an answer stands before the last stage, and `tessera grade --panel cascade` says so on stderr when its early stages are plain chat judges.

`escalate_unscored=True` sends those answers on, like unsure ones. It isn't the default, because a stage that never reports a confidence would then pass every criterion on.

```python
cascade = Cascade([Logprob(small), "ollama:qwen3:8b"], threshold=0.8, escalate_unscored=True)
```

A threshold of `math.inf` makes every answer of a stage move on.

### Abstaining

The last stage always has the final say, and when it fails the most confident earlier answer is kept, even one that was below its own threshold. `abstain` asks the last stage to be sure as well. When it is less sure than that, gives no confidence, or fails, the criterion is left ungraded and no earlier answer takes its place.

```python
cascade = Cascade([Logprob(small), Logprob(big)], threshold=0.8, abstain=0.8)
```

An abstained criterion has the verdict `error`, and its error starts with `abstained`, like `abstained, stage 2 said met with confidence 0.62, below 0.8`. It keeps the last stage's confidence and the calls it took. `on_error`, coverage and `--min-coverage` treat it like any other ungraded criterion, so with `on_error="fail-critical"` a critical one it abstains on gates the score. `decided` doesn't count it.

### Which stage answered

With `escalate_unscored` or `abstain` set, each result's `stage` is the stage whose answer was kept, counted from 0 like `decided` and the thresholds. Checks never go through a stage and have none. Without either option `stage` is left unset, so result files read as they did before it existed. `decided` adds up over every grade the cascade makes, while `stage` gives the counts for one run.

```python
from collections import Counter

Counter(
    r.stage for s in report.samples if s.result for r in s.result.criteria if r.stage is not None
)
```

## Debate

Debaters grade alone first. In each later round they read what the others said, with reasons, and may change their answer. The last round is pooled like a jury.

```python
from tessera import Debate

debate = Debate(["ollama:qwen3:4b", "ollama:gemma3:4b", "ollama:phi4-mini"], rounds=3)
```

Debate stops as soon as everyone agrees, which on most rubrics is after the first round for most criteria, so the extra cost lands where the judges actually split.
The others' reasons are cut short to keep prompts small.

## Agent runs and other prompts

Grading an agent run, labelling steps, pairwise comparisons, blame, grounding and MQM all build their own prompts instead of asking about a criterion against a response. A jury and a debate ask every member about those, and agent runs are graded by the whole panel.

```python
from tessera.agents import TrajectoryGrader

jury = Jury(jurors)
result = await TrajectoryGrader(jury).grade(rubric, run)
```

The windows of an agent run are graded by the whole panel, the same way a plain response is. A jury pools them with its method and reports a confidence, a cascade escalates unsure answers, and a debate argues each one out. Other prompts go to every juror or debater. Verdicts, like a grounding claim or one of blame's step by step questions, and pairwise picks are put to a vote, and a tie comes out the same whatever order the members are in. Scores take the weighted median. Other answers, like step labels, MQM spans and the step blame names all at once or by binary search, come from the first member that answered. A cascade asks its stages about those other prompts in turn, and moves on only when an answer fails, since they carry no confidence.

A cascade stage escalates an agent run window only when it reports a confidence for it. A jury does, while a `Logprob` stage reads token probabilities only for a plain response, so in front of agent runs put a jury first, or expect only failed answers to move on.

`panels="legacy"` keeps the answers 0.4 gave, from less than the whole panel. A debate asks only its first debater, a cascade escalates only the answers that failed, and a jury votes without its method or a confidence, takes its first juror's pairwise pick and breaks a tie by juror order. The reason a legacy jury or debate gives doesn't say how many members failed, unless a jury has one of the options above. `TESSERA_PANELS=legacy` does the same for every panel not given a mode, and `panels="full"` on a panel wins over it.

```python
jury = Jury(jurors, panels="legacy")
```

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

Platt scaling fits two numbers, a stretch and a shift on the logit, and fixes most of the overconfidence from a few dozen examples. Pass the fitted scaler to the stage that reads probabilities, and each answer is scaled as it comes in.

```python
small = Logprob(tune(from_spec("vllm:Qwen/Qwen3-1.7B")), calibrator=scaler)
```

`Decision(model, calibrator=scaler)` does the same for a decision model. The verdict, value and confidence then all come from the scaled probability, so scores change too, and an answer near one half can flip between met and unmet. Prompts and cache entries stay the same, and N/A answers and scaled criteria are left alone. Thresholds on raw confidences can't do this. The confidence is $\max(p, 1 - p)$, the same for $p = 0.1$ and $p = 0.9$, while the shift moves those two differently.

### Thresholds with a guarantee

A threshold picked by hand says nothing about how often the answers that stand are wrong. `Cascade.calibrate` picks each stage's threshold from hand labels with the fixed sequence test of Jung et al. 2024 ([Trust or Escalate](https://arxiv.org/abs/2407.18370)). Grade the labelled samples with each stage on its own, then hand it the grades.

```python
from tessera.runner import evaluate

cascade = Cascade([small, "ollama:qwen3:8b"])
graded = []
for stage in cascade.stages:
    report = await evaluate(samples, stage, rubric=rubric)
    graded.append({s.id: s.result for s in report.samples if s.result is not None})
found = cascade.calibrate(graded, labels, alpha=0.1, abstain=True)
found.thresholds, found.abstain
```

`labels` maps a sample id to `{criterion id: met}`, with None where people said N/A. Only yes or no criteria count. Scaled ones, and ones no stage spent a judge call on, like checks, are skipped. A criterion one stage failed on without a call, like a jury whose jurors all timed out, still counts when a later stage answered it. The stages are tested in order, each on the labelled criteria the stages before it would have passed on. Going down from 0.95 in steps of 0.05, a stage's threshold is the last point where its answers at or above it are still shown, by an exact binomial bound, to be wrong at most `alpha` of the time. With `abstain=True` the last stage is tested too and its threshold becomes `abstain`.

What you get: if the labelled criteria are independent draws like the ones the cascade will grade, then with probability at least `1 - delta`, 0.9 by default, the answers the cascade lets stand disagree with people at most `alpha` of the time. With `abstain=True` that covers every criterion it grades. Without it, only the answers settled before the last stage are covered, and not even all of those: when the last stage fails, the most confident earlier answer is kept, though it was below its own stage's threshold. Its `stage` still names that earlier stage and `decided` counts it there, so it looks like an answer the bound covers. `abstain=True` leaves such a criterion ungraded instead.

`calibrate` changes the cascade in place. It sets the thresholds, `abstain`, and `escalate_unscored=True`, since the bound counts an answer with no confidence as one that moves on. Keep the numbers and rebuild the cascade later without the labels.

```python
cascade = Cascade(stages, threshold=found.thresholds, abstain=found.abstain, escalate_unscored=True)
```

A stage needs at least this many labelled answers at or above its threshold, by how many of them were wrong, at `delta=0.1`.

| Wrong | `alpha=0.1` | `alpha=0.2` |
| --- | --- | --- |
| 0 | 22 | 11 |
| 1 | 38 | 18 |
| 2 | 52 | 25 |
| 3 | 65 | 32 |

`delta` is split evenly over the stages tested, so a two stage cascade with `abstain=True` tests each at 0.05 and needs 29 answers with none wrong at `alpha=0.1`. No threshold is a normal result on a small label set. Such a stage gets `math.inf`, passes everything on, and the `tessera` logger warns. `selective_threshold` in `tessera.metrics` runs the same test for one judge.

The bound rests on a few things.

- The labelled criteria have to be drawn the way the graded ones are. Labelling the hard ones, or the ones a judge got wrong, breaks it.
- It treats labelled criteria as independent, and the criteria of one response are not. Leave some slack in `alpha`, or label one criterion per response when it matters.
- Choose `alpha`, `delta` and the grid before looking at the labels. Trying several and keeping the best voids it.
- Splitting `delta` over the stages is a union bound. It is exact for the first stage. A later stage is tested on the criteria that reached it, which depends on thresholds picked from the same labels, and like the paper tessera treats those as a fresh sample. In simulations where the hard criteria were hard for both stages, the bound still held.
- Points of the grid that no answer reaches are skipped rather than counted as failures, which the paper doesn't do. It can only make the bound a little optimistic, and only when the top of the grid is barely reached.
- Calibrate again when the rubric, the prompts or a model changes. A `Batched` stage sees a different prompt when it judges a few criteria inside the cascade than when it grades the whole rubric, so stages that ask about one criterion at a time calibrate best.
- The thresholds are fitted on plain responses. The windows of an agent run escalate the same way, but the bound doesn't carry over to them.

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

Pass `cluster` to resample whole groups. `"id"` groups the samples that share an id, which is how repeated tries are saved, and any other key groups by that key in each sample's metadata. `delta` and `compare_runs` group repeated ids by id without being asked.

```python
from tessera.runs import compare_runs, delta

old.ci(cluster="id")
found = delta(old, new, cluster="task")
found.comparison.difference, found.clusters
compare_runs({"old": old, "new": new}, cluster="task")
```

`bootstrap_ci` and `paired_bootstrap` take `clusters=`, one group per value. The estimate is the same either way, only the interval changes, and groups of one sample give exactly the interval you'd get without them. Several samples all in one group raise a `ValueError`, here and in `Report.ci`, since one group leaves nothing to resample. `delta` and `compare_runs` leave that interval out instead. With fewer than about 10 groups the grouped interval still runs a little narrow, so treat it as rough.

When no `cluster` is given and an id repeats in any run, `compare_runs` and `tessera report` group by id, the same as `cluster="id"`, and say so. When no id repeats, the runs are compared sample by sample, which gives the numbers grouping by id would, and the report says nothing of groups. `delta` groups by id when an id repeats among the samples it pairs up, since the nth try pairs with the nth and grouping by id changes nothing otherwise, and then sets `clusters`. `cluster=False` keeps each try separate.

### No worse than

"No clear difference" doesn't mean "no worse". To check that a change, a smaller judge or a cheaper prompt say, costs at most 0.02, ask whether the interval for the gap stays above -0.02.

```python
found = delta(old, new, cluster="task").comparison
found.no_worse_than(0.02)
```

That is a one sided test at 2.5% with the usual 95% interval. `compare_runs(..., margin=0.02)` says for each run whether it is within the margin, may be outside it, or is clearly outside it, and `tessera report --no-worse-than 0.02` fails CI unless every run is shown to be within it. A small eval set often can't show it, which is the honest answer.

### Which criteria moved

The criteria table flags any pass rate that moved by 0.05 or more, and with twenty criteria some of those moves are noise. `compare_runs(..., holm=True)`, or `tessera report --holm`, marks with `*` the changes that hold up. For each criterion it takes the samples both runs graded it on, leaving out N/A and errors, counts the samples where it went from not ok to ok and those where it went the other way, and runs an exact sign test, McNemar's test for yes or no outcomes. Holm's method then corrects the p-values for the number of criteria, and a change is marked when its corrected p-value is below 0.05. With `cluster`, or ids grouped without it, each group's mean change counts once.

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
