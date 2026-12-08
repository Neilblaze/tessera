# Measuring the judge

A small judge gets some criteria right nearly every time and others barely better than a coin. Which ones, and which way it leans, only people can tell you. Label a few dozen responses by hand, and `tessera calibrate` measures how often the judge agrees with you on each criterion. It writes what it found to a judge card, a JSON file you keep next to the rubric. `tessera grade --card` then corrects the judge with it, and `tessera report --card` corrects a run's mean.

`tessera doctor` is the other half. It reads results you already graded, with no judge calls, and points out the criteria that grade badly.

## Labelling rows

Take 50 to 100 responses from what you grade, picked at random, not the hard ones or the ones the judge got wrong. Each line of the labelled file is a row like `tessera grade -i` takes, with an `id`, a `response`, an optional `query` and any metadata, plus what a person said about it.

```json
{"id": "r01", "query": "Can I return shoes?", "response": "Yes, within 30 days.", "labels": {"gives-the-30-day-window": true, "Blames the customer": false, "tone": 4}, "score": 0.9}
```

- `labels` maps a criterion to the person's answer. Name the criterion by its id or by its requirement text, the way `benchmarks/agreement.py` reads it. The answer is `true` or `false`, a level for a scaled criterion, like `4` on a scale of 1 to 5, or `null` where the criterion didn't apply. Leave out the criteria nobody labelled.
- `score`, when a row has one, is the person's overall score for the response, from 0 to 1. Correcting a run's mean needs it.

A row needs `labels` naming at least one criterion, a `score` or both, and an id of its own, so a row with empty `labels` and no `score` is refused. A label naming a criterion the rubric doesn't have is refused, so a typo can't quietly drop labels. Label before you look at the judge's verdicts, and give the criteria ids of their own so rewording one doesn't orphan its labels, see `tessera lint --ids`.

## Making a card

```bash
tessera calibrate rubric.yaml -i labelled.jsonl -j ollama:qwen3:4b -g logprob -o card.json
```

`calibrate` takes the options `grade` takes for the grader, `-j`, `-g`, `--panel`, `--threshold`, `--tune`, `--fence`, `--tokens`, `--cache`, `--context-window` and the rest, so the card measures what `grade` will run. It grades the labelled rows, writes the card to `-o` and prints its numbers as markdown. With `--early-exit` the card records it with the grader, as a manifest does, so `grade --card` and `report --card` compare it too. When no labelled row could be graded, no card is written and the exit status is 2. A row that stopped on an error tessera didn't expect gives status 2 with the line `grade` prints, and the card is still written from the rows that were graded. It takes no `--spread`, so it measures one replica of a model, and a card made that way matches a `grade --spread` run of the same model, since a pool is compared as the model it pools, whichever servers it ran on.

When the rows are already graded, `--results` reads them from a file `grade -o` wrote instead of grading again. Every labelled row needs a result there, and results for other ids are left out. A manifest next to the results has to name the same rubric, and it says what graded them. Without one, the card takes that from `-j` and `-g` when you give them, and otherwise leaves it out.

```bash
tessera grade rubric.yaml -i labelled.jsonl -j ollama:qwen3:4b -o graded.jsonl --manifest
tessera calibrate rubric.yaml -i labelled.jsonl --results graded.jsonl -o card.json
```

With `--panel cascade`, `--alpha` also picks each stage's threshold from the labels with `Cascade.calibrate`, as in [Thresholds with a guarantee](panels.md#thresholds-with-a-guarantee). Each stage grades the rows on its own first, then the cascade with the thresholds it found grades them for the card, so `--cache` saves the repeated calls. `--delta` and `--abstain` work as they do there.

```bash
tessera calibrate rubric.yaml -i labelled.jsonl -o card.json -g logprob \
  -j vllm:Qwen/Qwen3-1.7B -j ollama:qwen3:8b --panel cascade --alpha 0.1 --abstain --cache judge.sqlite
```

From Python, `calibrate` grades and builds the card, and `make_card` builds one from results you already have.

```python
from tessera.cards import JudgeCard, calibrate, make_card

card = await calibrate(rubric, "labelled.jsonl", grader)
card.save("card.json")

card = make_card(rubric, results, labels, scores=scores, grader=grader)
card.agreement("gives-the-30-day-window").kappa
```

## What the numbers mean

Every number comes with `n`, the count behind it, and a number that too few labels back is `null` rather than a guess.

| Key | What it is |
| --- | --- |
| `samples` | labelled rows that were graded |
| `n` | rows where both the judge and the person said yes or no, or gave a level |
| `accuracy` | how often they agreed, for a scaled criterion how often the levels were within half a level |
| `accuracy_ci` | the 95% Wilson interval for that |
| `kappa` | Cohen's kappa, agreement beyond chance, from 10 rows on. 1 is perfect, 0 is no better than chance. `null` when both always said the same thing |
| `mae`, `spearman` | for a scaled criterion in place of kappa, the mean distance in levels and the rank correlation, Spearman from 10 rows on |
| `judge_yes`, `human_yes` | how often each said met. A judge well above people says yes too easily, the usual failing of small judges |
| `na` | rows left out because the judge or the person said N/A |
| `errors` | rows the judge gave no usable answer for, failed, abstained or not graded at all |
| `calibration` | Platt scaling, when the grader gives probabilities, from 20 rows with both answers among them |
| `overall` | every yes or no criterion pooled, checks left out, with the calibration `grade --card` uses |
| `cascade` | the thresholds, `abstain`, `alpha` and `delta` from `--alpha`, and `n`, the answers the test ran on. `"inf"` is a stage that found no threshold |
| `scores` | each row's judge score paired with the person's, for rows that had a `score` |
| `calibrated_scores` | the same pairs with the judge's answers put through the card's calibrator first, as `grade --card` scores them, `null` without a calibration |

Raw accuracy flatters a judge on a criterion most responses meet, which is why kappa sits next to it. The card also records the grader and judges as a manifest describes them, the prompts fingerprint, the fence and the token estimator.

`calibration` holds the stretch `a` and shift `b` that map the judge's probability $p$ to $\sigma(a \cdot \text{logit}(p) + b)$, fitted on all the rows, and the expected calibration error over ten equal bins and the Brier score before and after. The after numbers score each answer with a scaler fitted on the other four fifths of the rows, so they show what the scaling does on answers it wasn't fitted on, and can come out worse than before when there is little to fix. Graders that give hard verdicts, a sampled YES or NO, have nothing to calibrate, and calibration stays `null` for them.

## Using a card

```bash
tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b -g logprob --card card.json -o graded.jsonl
```

`--card` refuses a card made for another rubric, the way `--resume` refuses a run graded with one. When the judges, the grader, the prompt templates, the fence or the token estimator differ from what the card measured, stderr says so and the run goes on. How fast the run goes, its concurrency, cache and limits, doesn't count. Then it applies what the card holds.

- A `Logprob` or `Decision` grader gets the card's pooled Platt scaler as its `calibrator`, so verdicts, values and confidences come from the scaled probability, see [Can the confidence be trusted](panels.md#can-the-confidence-be-trusted).
- A cascade gets the card's thresholds and `abstain`, with `escalate_unscored=True`, as `Cascade.calibrate` leaves it. A card for a cascade with another number of stages, or a grader that isn't a cascade, leaves them out and says so.
- With `--manifest`, the manifest records the card's path and sha256 under `card`, and the grader's calibrator and thresholds as usual.

Without `--card` nothing of this happens, and results, manifests and output are what they always were.

`tessera report --card` adds a section with each run's mean corrected by the card's scores, by prediction powered inference (`ppi_mean` in `tessera.metrics`). The judge's mean over the run is moved by how far it was off on the labelled rows, weighted by how closely it followed people there, with a 95% interval.

```bash
tessera report old.jsonl new.jsonl --card card.json
```

The correction assumes the labelled rows were drawn like the samples of each run, from the same kind of responses, and that people scored on the judge's 0 to 1 scale. When they weren't, the corrected mean is no better than the judge's, and can be worse. A run whose manifest names another rubric is refused, and one graded with another judge or grader gets a note on stderr. A run whose manifest shows the card's calibrator, as `grade --card` records it, is corrected with `calibrated_scores`, so both sides of the correction come from the same scores, and a run without a manifest is corrected with `scores`, with a note on stderr that nothing says how it was graded. A card with fewer than 2 rows scored by people can't correct a mean, so the report leaves the section out and says so on stderr. The section never changes the exit status.

In Python, `JudgeCard.load` reads a card, `apply` gives a grader its calibrator and thresholds, `differences` lists what a grader or a run's manifest does differently, and `corrected_mean` takes a run's scores.

```python
card = JudgeCard.load("card.json")
card.check_rubric(rubric)
grader = Logprob(judge)
card.apply(grader)
card.corrected_mean(report.scored)
```

## The limits

- On 50 labelled rows the accuracy interval is 17 to 27 points wide, wider the closer accuracy is to one half. Read `n` and the interval before the number, and label more where a criterion matters.
- The labelled rows have to be drawn the way the graded responses are. A card made on easy responses says little about hard ones.
- The numbers are measured on the same rows the calibration and thresholds were fitted on, apart from the calibration's after numbers. A cascade's thresholds have their own guarantee, with its own conditions.
- A card measures one judge with one grader, prompts, fence and token estimator on one rubric. Change any of them and calibrate again, which is what the notes on stderr are for.
- Checks are listed with their own agreement, but no judge answered them, so they stay out of the pooled numbers and the calibration. A grader that scores the rubric as a whole, like `-g holistic`, gives no verdict per criterion, so its criteria count as `errors` and only `scores` carries over.
- Criteria of one response aren't independent, which the pooled numbers ignore.

## Finding criteria that grade badly

```bash
tessera doctor rubric.yaml graded.jsonl
tessera doctor rubric.yaml run1.jsonl run2.jsonl --labels labelled.jsonl --strict
```

`doctor` reads one or more result files graded with the rubric and makes no judge calls. A file whose manifest names another rubric is refused. It prints a markdown table with a row per criterion and a list of flags, each with its reason, like "jury split on 35% of 40 samples". `--json` gives the same as data, and `--strict` exits with status 1 when any criterion is flagged. Without it the exit status is 0.

For each criterion it measures

- `n`, the results for it over every file, and the share that came out met, N/A, ungraded and truncated;
- for a jury or debate, as its manifest says, `split`, the share of answers where the members didn't all agree, a confidence below 1;
- for other graders that give a confidence, `unsure`, the share of answers with a confidence below 0.6;
- with several files that hold the same sample ids, `unstable`, the share of those samples whose verdict, or level, differed from one file to another, and Krippendorff's alpha over the files;
- with `--labels`, accuracy and kappa against people, read from the same labelled file `calibrate` takes;
- the notes `tessera lint` has for its text.

A criterion is flagged when

| Flag | When |
| --- | --- |
| `errors` | it was left ungraded on at least 10% of its samples |
| `split` | a jury or debate split on at least 30% of the samples it answered |
| `unstable` | its verdict changed on at least 15% of the samples graded more than once |
| `kappa` | its kappa against people is below 0.4 on at least 20 labelled samples |
| `same` | it got the same verdict, or the same level, on every one of at least 10 samples, so it never tells responses apart |
| `lint` | `tessera lint` warns about it, notes are listed but not flagged |

The thresholds sit at the top of `tessera.doctor`. Samples are lined up across files by id, and the nth try of an id with the nth. A sample is an id and its try, and one graded in several files counts once toward the minimums and in the counts the flags give. `kappa` compares each labelled sample once, with the first result its id got in the order the files are given. `same` needs every answer to a sample to agree. The `errors` and `split` rates are shares of every answer over the files, and their flags say "20 answers from 10 samples" when a sample was graded more than once. Two files graded from different inputs aren't compared, when their manifests say so, and when the manifests show different graders or judges, the output notes that `unstable` then shows how they disagree more than how steady one judge is. To measure a judge's own noise, grade the same file twice with the same settings, without a cache.

```python
from tessera.doctor import diagnose

found = diagnose(rubric, ["run1.jsonl", "run2.jsonl"], labels="labelled.jsonl")
for flag in found.flags:
    print(flag)
```
