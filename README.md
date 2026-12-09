<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-inverse.svg">
  <img src="docs/assets/logo.svg" alt="tessera logo" width="120">
</picture>

# tessera

**Weighted rubric grading for model outputs and agent runs, with small local models doing the judging.**


[![python](https://img.shields.io/badge/python-%3E%3D3.10-3776ab)](https://github.com/Neilblaze/tessera/blob/main/pyproject.toml)
[![license](https://img.shields.io/badge/license-Apache%202.0-4c1)](https://github.com/Neilblaze/tessera/blob/main/LICENSE)

[Docs](https://github.com/Neilblaze/tessera/blob/main/docs/index.md) ·
[Scoring](https://github.com/Neilblaze/tessera/blob/main/docs/scoring.md) ·
[Graders](https://github.com/Neilblaze/tessera/blob/main/docs/graders.md) ·
[Agent runs](https://github.com/Neilblaze/tessera/blob/main/docs/agents.md) ·
[Changelog](https://github.com/Neilblaze/tessera/blob/main/CHANGELOG.md)

</div>

Most [LLM-as-a-judge](https://arxiv.org/abs/2306.05685) setups assume a large hosted model. Tessera
goes the other way. It expects a 1B to 9B model running on your own machine through
[Ollama](https://ollama.com), [llama.cpp](https://github.com/ggml-org/llama.cpp),
[vLLM](https://github.com/vllm-project/vllm) or plain
[transformers](https://huggingface.co/docs/transformers), and every prompt it sends is
built to fit that. Bigger and hosted models work too, through any OpenAI style
endpoint.

It grades plain answers, whole agent runs, and runs where several agents hand work to
each other.

> [!NOTE]
> Early days. The API may still change before 1.0.

![breaker](https://user-images.githubusercontent.com/48355572/209539106-8e1cbfc6-2f3d-4afd-b96a-890d967dd9ab.png)

## Install

Not on PyPI yet, so it installs from GitHub.

```bash
pip install "tessera-evals @ git+https://github.com/Neilblaze/tessera"
```

Extras are `local`, for judges that run inside Python with transformers, and `mcp`,
for the [MCP](https://modelcontextprotocol.io) server.

> [!WARNING]
> The distribution is `tessera-evals` and the import name is `tessera`. The plain
> `tessera` on PyPI is an unrelated Graphite dashboard that installs a `tessera`
> package of its own, so the two can't share an environment.

<br/>

## A first rubric

```python
import asyncio

from tessera import Criterion, Ollama, Rubric

rubric = Rubric(
    [
        Criterion("Says that Paris is the capital of France", weight=3),
        Criterion("Answers in one or two sentences", weight=1),
        Criterion("Makes up a population figure", weight=-2),
    ]
)


async def main() -> None:
    result = await rubric.grade(
        "Paris is the capital of France.",
        judge=Ollama("qwen3:4b", think=False),
        query="What is the capital of France?",
    )
    print(result.score)
    for r in result.criteria:
        print(r.verdict.value, r.requirement)


asyncio.run(main())
```

Not in async code? `rubric.grade_sync(...)` takes the same arguments, and works in a
notebook too. Rubrics also load from YAML, JSON or TOML, and a spec string like
`"ollama:qwen3:4b"` works anywhere a judge does.

## How a response is scored

Each criterion is asked about on its own, as a yes or no question, which is what a
small judge does best. It comes back as a value $v_i$ between 0 and 1 with a weight
$w_i$. Positive weights are things you want to see and negative weights are
mistakes. Over the criteria that were graded,

```math
\hat{s} =
\begin{cases}
\dfrac{\sum_i w_i v_i}{\sum_{w_i > 0} w_i} & \text{if any weight is positive} \\[2.5ex]
1 + \dfrac{\sum_i w_i v_i}{\sum_{w_i < 0} \lvert w_i \rvert} & \text{if there are only penalties}
\end{cases}
```

and critical criteria multiply in on top,

```math
s = \mathrm{clip}_{[0,\,1]}\big(\hat{s}\big) \prod_{i \in \mathcal{C}^{+}} v_i \prod_{i \in \mathcal{C}^{-}} \big(1 - v_i\big)
```

where $\mathcal{C}^{+}$ holds the critical criteria and $\mathcal{C}^{-}$ the critical
mistakes, so missing one of the first or making one of the second sends the score to
zero. Where $v_i$ comes from depends on how the criterion was answered.

| Answer | $v_i$ |
| --- | --- |
| a sampled YES or NO | 1 or 0 |
| token probabilities, with `Logprob` | $p(\text{yes}) / (p(\text{yes}) + p(\text{no}))$ |
| a decision model, with `Decision` | its probability that the criterion holds |
| a jury or a debate | pooled from the jurors, see below |
| a level $\ell$ on a scale from $a$ to $b$ | $(\ell - a) / (b - a)$ |
| a `check` in plain Python | 1 or 0, or anything in $[0, 1]$ from a function of your own |

Criteria that allow N/A and don't apply drop out of both sums. A criterion the judge
never answered is left out too by default, and lowers `coverage` instead of the
score.

```math
\text{coverage} = \frac{\sum_{i \in \text{graded}} \lvert w_i \rvert}{\sum_{i \in \text{applicable}} \lvert w_i \rvert}
```

If none of the criteria worth points were graded, the score is 0. For runs,
`--min-coverage` in the CLI or `min_coverage` in `evaluate` turns away samples that
were graded too thinly, and `on_error="fail-critical"` lets an unanswered critical
criterion gate the score.

Rubrics with sections score each section $k$ on its own, critical criteria gating
only their own section, and take the weighted mean over the sections that had
anything to grade, so ten style criteria can't outvote two about correctness.

```math
s = \frac{\sum_k W_k \, s_k}{\sum_k W_k}
```

## What is in it

| Part | What it does |
| --- | --- |
| **Rubrics** | YAML, JSON or TOML files with weighted sections, criteria checked in plain Python (length, regex, JSON and so on), criteria that only apply once others hold, presets for common tasks, and a linter for criteria a small judge is likely to read two ways, with probes that try to talk the judge into a pass. |
| **Graders** | One criterion at a time, a few at a time, from token probabilities, as a [jury](https://arxiv.org/abs/2404.18796), as a [cascade](https://arxiv.org/abs/2407.18370) that escalates only when unsure, or as a [debate](https://arxiv.org/abs/2308.07201). The chat graders retry replies they can't read, with a JSON schema for the repair if you ask, and all of them trim long responses to fit the judge's context. |
| **Judges** | Ollama, llama.cpp, vLLM, SGLang, LM Studio, mlx-lm, Jan, hosted OpenAI style APIs and in process transformers, plus [Granite Guardian](https://github.com/ibm-granite/granite-guardian) with your own criteria. Notes on about ninety small models, so thinking gets switched off and context windows are set right without you looking it up. |
| **Decision models** | Jev, Clef and Laya grade a whole rubric in one request and put a probability on every criterion. |
| **Agent runs** | Trajectories from chat messages, the [Responses API](https://developers.openai.com/api/reference/resources/responses), [smolagents](https://github.com/huggingface/smolagents) or [OpenTelemetry](https://opentelemetry.io/docs/concepts/signals/traces/) spans. Rubrics over the whole run, step by step labels, tool call matching, [progress rate](https://arxiv.org/abs/2401.13178) over milestones, and pass@k with pass^k for agents run more than once. |
| **Multi agent runs** | Handoff graphs, loops, the fourteen [MAST](https://arxiv.org/abs/2503.13657) failure modes, [blame](https://arxiv.org/abs/2505.00212) for the step that broke a run, pipelines graded stage by stage, numbers on how a team of agents split the work, and scripts that check MAST and blame against their published labels. |
| **Text quality** | [MQM](https://www.themqm.org/) style error spans with severities, and a sentence by sentence check that a response is backed by its source documents. |
| **Comparisons** | Two responses compared with the order swapped, [Bradley Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) and [Elo](https://en.wikipedia.org/wiki/Elo_rating_system) ratings, and reports that compare whole runs with paired intervals. |
| **Where you already work** | Grading OpenTelemetry traces straight from the file, an [Inspect](https://inspect.aisi.org.uk/) scorer, a [promptfoo](https://www.promptfoo.dev/) assertion, a pytest helper and a GitHub Action, plus runs split over machines and merged, and replicas of one judge sharing the calls. |
| **Checking the judge** | Agreement with people through [kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa), [weighted kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa#Weighted_kappa) and [Krippendorff's alpha](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha), calibration with [Platt scaling](https://en.wikipedia.org/wiki/Platt_scaling), and a benchmark script. |

<br/>

### Graders

| Grader | Judge calls | When to use it |
| --- | --- | --- |
| `PerCriterion` | one per criterion | the default, most stable on small judges |
| `Batched` | one per few criteria | long rubrics on a slow machine |
| `Holistic` | one per response | a quick overall score, no breakdown |
| `Logprob` | one per criterion | servers that return token probabilities |
| `Jury` | one per criterion per juror | a few small judges from different families that vote |
| `Cascade` | small first, bigger only when unsure | most criteria are easy, save the big judge for the rest |
| `Debate` | one per criterion per debater per round | judges that split, and one of them can say why |
| `Decision` | one per response, up to 64 criteria each | decision models like Jev, Clef and Laya |

### Judges

Anywhere a judge goes, a spec string works too. The part before the first colon
picks the backend and the rest is the model.

| Where it runs | Backends | For example |
| --- | --- | --- |
| Ollama | `ollama` | `ollama:qwen3:4b` |
| llama.cpp | `llamacpp` | `llamacpp:any` |
| other local servers | `vllm`, `sglang`, `lmstudio`, `localai`, `mlx`, `jan` | `vllm:Qwen/Qwen3-4B` |
| inside Python, with the `local` extra | `transformers` | `transformers:Qwen/Qwen3-1.7B` |
| hosted OpenAI style APIs | `openai`, `openrouter`, `groq`, `together`, `hf` | `openrouter:qwen/qwen3-8b` |
| decision models | `jev`, `cloudflare`, `laya`, `systemone` | `jev:jev-latest`, `laya:auto` |

An `@url` on the end points at a server somewhere other than the default port, as in
`vllm:Qwen/Qwen3-4B@http://gpu-box:8000/v1`.

<br/>

## Command line

```bash
tessera lint rubric.yaml
tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b
tessera grade rubric.yaml -i answers.jsonl -o new.jsonl -j llamacpp:any
tessera grade rubric.yaml -i answers.jsonl -j laya:auto --cache decisions.sqlite
tessera report old.jsonl new.jsonl -o report.md --fail-if-worse
tessera calibrate rubric.yaml -i labelled.jsonl -j ollama:qwen3:4b -o card.json
tessera doctor rubric.yaml new.jsonl --labels labelled.jsonl
tessera presets
tessera export new.jsonl --to otel -o events.jsonl
tessera mcp
```

Repeat `-j` to have several judges vote. `tessera mcp` serves grading as tools over
MCP, so an agent can check its own drafts. `tessera export` writes results as
OpenTelemetry events, Phoenix annotations or Langfuse scores on the traces they came
from. The
[command line page](https://github.com/Neilblaze/tessera/blob/main/docs/cli.md) has
the rest.

<br/>

## The math

What the code computes, with the defaults it uses.

### Soft verdicts

`Logprob` reads the alternatives $T$ the server reports at the first position of the
reply that holds an answer, skipping whitespace and markdown before it, and adds up
every spelling of each label, so " Yes", "YES" and "yes" all count towards yes.

```math
P(\lambda) = \sum_{t \in T,\ \mathrm{label}(t) = \lambda} e^{\log p(t)}
\qquad
v = \frac{P(\text{yes})}{P(\text{yes}) + P(\text{no})}
\qquad
c = \max(v,\ 1 - v)
```

A criterion that allows N/A comes back N/A when $P(\text{na}) \gt P(\text{yes}) + P(\text{no})$.
Decision models get N/A criteria as a choice between yes, no and n/a, and read the
answer the same way. On a scale from $a$ to $b$ they give a probability $p_k$ for
each level $a + k$, and the criterion lands on the expected level, with the most
likely level's probability as its confidence.

```math
\ell = a + \sum_{k=0}^{b-a} k \, p_k
\qquad
c = \max_k \, p_k
```

### Juries and cascades

Juror $j$ has weight $\omega_j$, 1 unless you set `weights`, and jurors that failed
are left out. A criterion is N/A when jurors holding more than half the weight say
so. Among the rest, with $\Omega$ their total weight and $Y$ the ones that said yes,

```math
v =
\begin{cases}
\dfrac{1}{2} + \dfrac{1}{2} \, \mathrm{sgn}\Big(2 \sum_{j \in Y} \omega_j - \Omega\Big) & \texttt{majority} \\[2.5ex]
\dfrac{1}{\Omega} \sum_j \omega_j \, v_j & \texttt{mean} \\[2.5ex]
\min_j \, v_j & \texttt{unanimous}
\end{cases}
\qquad
c = \frac{1}{\Omega} \sum_{j \text{ agrees}} \omega_j
```

The criterion is met when $v \gt 1/2$, so a split jury doesn't pass it. Scaled criteria
take the weighted median level (the lower one on a tie), the weighted mean, or the
lowest.

A cascade with stages $1$ to $K$ and thresholds $\tau_k$ settles criterion $i$ at the
first stage sure enough of it,

```math
k^{*}(i) = \min\Big(\big\{\, k < K \;:\; c_{ik} \ge \tau_k \,\big\} \cup \{K\}\Big)
```

where a stage that reports no confidence counts as sure unless it failed, or unless
`escalate_unscored` is set. If the last stage fails, the most confident earlier answer
stands. With `abstain` set to $\tau_K$ the last stage has to be sure too, and a
criterion it is not sure of, or fails on, is left ungraded,

```math
\text{criterion } i \text{ is graded} \iff k^{*}(i) \lt K \ \text{ or } \ c_{iK} \ge \tau_K
```

`Cascade.calibrate` picks the thresholds from hand labels with the fixed sequence test
of [Jung et al. 2024](https://arxiv.org/abs/2407.18370). For one stage, take the $n(\lambda)$ labelled answers with
confidence at least $\lambda$, of which $k(\lambda)$ were wrong. The
[Clopper Pearson](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Clopper%E2%80%93Pearson_interval)
upper bound on their error rate at level $1 - \delta$ is

```math
\hat{r}(\lambda) = \max \Big\{\, r \;:\; \sum_{j=0}^{k(\lambda)} \binom{n(\lambda)}{j} \, r^{j} (1 - r)^{n(\lambda) - j} \ge \delta \,\Big\}
```

The grid $\lambda_1 \gt \lambda_2 \gt \dots$, 0.95 down to 0 in steps of 0.05, is
walked from the top, skipping points no answer reaches, and the threshold is the last
point before the first one whose bound is above $\alpha$,

```math
\hat{\lambda} = \lambda_{j^{*}}
\qquad
j^{*} = \max \big\{\, j \;:\; \hat{r}(\lambda_{l}) \le \alpha \ \text{ for every tested } l \le j \,\big\}
```

or none, $\hat{\lambda} = \infty$, when the first point tested fails. Each stage is
tested on the labelled criteria the stages before it passed on, at $\delta / m$ for
$m$ stages tested, the first $K - 1$ or all $K$ with `abstain`. When the labels are
independent draws like the graded criteria, with probability at least $1 - \delta$

```math
P\big(\text{wrong} \mid \text{stage } k \text{ settles it}\big) \le \alpha \quad \text{for every tested stage } k
```

so the criteria the cascade grades are wrong at most $\alpha$ of the time, all of them
with `abstain` and those settled before the last stage without it.

### Pairwise preference and ratings

`compare` asks about every criterion in both orders. With $\sigma_c$ equal to $+1$
when the first response wins, $-1$ when the second does and $0$ for a tie, where an
answer that flips with the order counts as a tie,

```math
\pi = \frac{\sum_c \lvert w_c \rvert \, \sigma_c}{\sum_c \lvert w_c \rvert} \in [-1,\, 1]
```

and the first response wins when $\pi$ is above `margin`, 0 by default.

[Bradley Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) is fitted with
[Hunter's MM algorithm](https://doi.org/10.1214/aos/1079120141). $W_i$ is the points system $i$
won, a tie counting half, $n_{ij}$ the games between $i$ and $j$, and $\alpha$ the
`prior`, that many tied games against an average system of strength 1, which keeps a
system that won or lost every game at a finite rating. Each sweep sets

```math
p_i \leftarrow \frac{W_i + \alpha / 2}{\displaystyle \sum_{j \ne i} \frac{n_{ij}}{p_i + p_j} + \frac{\alpha}{p_i + 1}}
```

and rescales so the geometric mean is 1, until no $\log p_i$ moves by more than
$10^{-8}$ or after 500 sweeps. Ratings come out on the [Elo](https://en.wikipedia.org/wiki/Elo_rating_system) scale, where 400
points is 10 to 1 odds.

```math
R_i = 1000 + 400 \log_{10} p_i
\qquad
P(i \text{ beats } j) = \frac{p_i}{p_i + p_j} = \frac{1}{1 + 10^{(R_j - R_i)/400}}
```

Elo is there too, with $K = 16$ and $o$ the outcome for $a$, 1 for a win and $1/2$
for a tie. It depends on the order of the games, and `shuffles` replays them in that
many random orders and averages the ratings.

```math
\begin{gathered}
E_a = \frac{1}{1 + 10^{(R_b - R_a)/400}}
\\[2ex]
R_a \leftarrow R_a + K (o - E_a)
\qquad
R_b \leftarrow R_b - K (o - E_a)
\end{gathered}
```

### Agreement with people

[Cohen's kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa), with $p_o$ the share of labels two raters agree on and $n_{\lambda}^{A}$
and $n_{\lambda}^{B}$ how often each gave label $\lambda$,

```math
\kappa = \frac{p_o - p_e}{1 - p_e}
\qquad
p_e = \frac{1}{n^2} \sum_{\lambda} n_{\lambda}^{A} \, n_{\lambda}^{B}
```

[Weighted kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa#Weighted_kappa) is for ordered labels like levels 1 to 5. $O$ is the observed table
over $m$ labels, with row and column totals $r_i$ and $c_j$, and
$E_{ij} = r_i c_j / n$ the table those totals would give by chance. $q$ is 2 by
default and 1 with `weights="linear"`.

```math
\kappa_w = 1 - \frac{\sum_{i,j} \delta_{ij} \, O_{ij}}{\sum_{i,j} \delta_{ij} \, E_{ij}}
\qquad
\delta_{ij} = \left(\frac{\lvert i - j \rvert}{m - 1}\right)^{q}
```

[Krippendorff's alpha](https://en.wikipedia.org/wiki/Krippendorff%27s_alpha) takes any number of raters and missing ratings. A unit rated
$m_u$ times adds $1 / (m_u - 1)$ to the coincidence $o_{ck}$ for every ordered pair
of its ratings with values $c$ and $k$. With $n_c = \sum_k o_{ck}$ and
$n = \sum_c n_c$,

```math
\begin{gathered}
\alpha = 1 - (n - 1) \, \frac{\sum_{c,k} o_{ck} \, \delta^2_{ck}}{\sum_{c,k} n_c \, n_k \, \delta^2_{ck}}
\\[2ex]
\delta^2_{ck} =
\begin{cases}
1 & \text{nominal} \\[1ex]
(c - k)^2 & \text{interval} \\[1ex]
\Big(\sum_{g=c}^{k} n_g - \dfrac{n_c + n_k}{2}\Big)^2 & \text{ordinal}
\end{cases}
\end{gathered}
```

for $c \ne k$, and $\delta^2_{cc} = 0$. The ordinal sum runs over the values from $c$
to $k$ in order. Scores get
[Pearson](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient),
[Spearman](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient) and
[Kendall's tau b](https://en.wikipedia.org/wiki/Kendall_rank_correlation_coefficient#Tau-b), with $C$ and $D$
the concordant and discordant pairs, and $T_x$ and $T_y$ the pairs tied only in the
first list and only in the second,

```math
\tau_b = \frac{C - D}{\sqrt{(C + D + T_x)(C + D + T_y)}}
```

### Calibration

Take $p_i$ as the judge's probability that a criterion is met and $y_i$ as what
people said, cut into ten bins of equal width, with $n_b$ pairs in bin $b$ and
$\bar{p}_b$ and $\bar{y}_b$ their means. ECE can use bins of equal counts instead,
with `strategy="quantile"`.

```math
\begin{gathered}
\text{ECE} = \sum_{b} \frac{n_b}{N} \big\lvert \bar{y}_b - \bar{p}_b \big\rvert
\qquad
\text{MCE} = \max_b \big\lvert \bar{y}_b - \bar{p}_b \big\rvert
\\[2ex]
\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2
\end{gathered}
```

`PlattScaler` maps a probability through a stretch $a$ and a shift $b$ on the logit,

```math
\tilde{p} = \sigma\big(a \, \mathrm{logit}(p) + b\big)
```

fitted by [Newton's method](https://en.wikipedia.org/wiki/Newton%27s_method_in_optimization) on the log loss. It
uses [Platt's smoothed targets](https://en.wikipedia.org/wiki/Platt_scaling#Algorithm), with
$N_{+}$ and $N_{-}$ the counts of positive and negative labels, so a small and
cleanly separated set can't send $a$ off to infinity.

```math
\min_{a,\,b} \; -\sum_i \Big[ t_i \log \tilde{p}_i + (1 - t_i) \log (1 - \tilde{p}_i) \Big]
\qquad
t_i =
\begin{cases}
\dfrac{N_{+} + 1}{N_{+} + 2} & y_i = 1 \\[2ex]
\dfrac{1}{N_{-} + 2} & y_i = 0
\end{cases}
```

An $a$ below 1 pulls overconfident probabilities back towards the middle, and $b$
corrects a lean towards yes or no.

> [!TIP]
> Small judges are usually overconfident, with probabilities bunched up near 0 and 1.
> Fit a `PlattScaler` on a few dozen hand labels and pass the scaler to the stage as
> `calibrator=`, then let `Cascade.calibrate` pick the thresholds from the same labels.

### How sure a score is

Pass rates get the
[Wilson score interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval), which behaves near 0 and 1 where the usual
one doesn't. Its lower end is exactly 0 when nothing passed and its upper end exactly
1 when everything did. $\gamma$ is the level, 0.95 by default.

```math
\frac{\hat{p} + \dfrac{z^2}{2n} \pm z \sqrt{\dfrac{\hat{p}(1 - \hat{p})}{n} + \dfrac{z^2}{4n^2}}}{1 + \dfrac{z^2}{n}}
\qquad
z = \Phi^{-1}\Big(1 - \frac{1 - \gamma}{2}\Big)
```

Means get a
[percentile bootstrap](https://en.wikipedia.org/wiki/Bootstrapping_%28statistics%29#Methods_for_bootstrap_confidence_intervals)
over $B = 2000$ resamples, seeded so a report
doesn't change between runs. Two systems graded on the same samples, $x_i$ and $y_i$
on sample $i$, are compared on the differences $d_i = x_i - y_i$, resampled as pairs,
which keeps each sample's difficulty and gives a much tighter answer than two
separate intervals. $d^{(r)}$ is resample $r$ of the differences.

```math
\bar{d} = \frac{1}{n} \sum_{i=1}^{n} d_i
\qquad
p_{\text{better}} = \frac{1}{B} \sum_{r=1}^{B} \mathbf{1}\Big[\sum_{i=1}^{n} d^{(r)}_i > 0\Big]
```

The difference is significant when its interval leaves out 0.

When samples come in groups, like several tries of each task, tries of one task move
together and resampling them one by one makes the interval too narrow. With
`cluster`, each resample draws whole groups instead, as many as there are, with
replacement, and takes the mean over every sample in the groups drawn. Reports
comparing runs group the tries of a repeated sample id this way without being
asked. Of the $G$ groups, resample $r$ draws $g^{(r)}_1$ to $g^{(r)}_G$.

```math
\bar{x}^{(r)} = \frac{\sum_{j=1}^{G} \sum_{i \in g^{(r)}_j} x_i}{\sum_{j=1}^{G} \lvert g^{(r)}_j \rvert}
```

A run is shown to be at most $\delta$ worse than the baseline when the low end $L$ of
the interval for the gap stays above the margin, $L \gt -\delta$. With the 95%
interval that is a one sided test at 2.5%.

Changes in a criterion are tested with an exact
[sign test](https://en.wikipedia.org/wiki/Sign_test) on the samples both runs graded:
it went from not ok to ok on $u$ of them and back on $v$, with $m = u + v$. With
groups, each group's mean change counts once. The p-values of the $k$ criteria are
then corrected by [Holm's method](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method),
where $p_{(1)}$ is the smallest, and a change is marked when its corrected value is
below 0.05.

```math
p = \min\Big(1,\ 2^{1-m} \sum_{i=0}^{\min(u,\,v)} \binom{m}{i}\Big)
\qquad
\tilde{p}_{(j)} = \min\Big(1,\ \max_{i \le j}\, (k - i + 1)\, p_{(i)}\Big)
```

`ppi_mean` gives an interval for what people would say rather than what the judge
says, by [PPI++](https://arxiv.org/abs/2311.01453), which
[Boyeau et al.](https://arxiv.org/abs/2403.07008) applied to evals. People scored $n$
random samples where the judge gave $f$ and people gave $y$, and the judge alone scored
$N$ more, $\tilde{f}$. The weight $\lambda$ grows with how closely the judge follows
people, using the judge's variance over all $n + N$ samples, and the interval is
$\hat{\theta} \pm z \hat{\sigma}$.

```math
\hat{\theta} = \frac{1}{n} \sum_{i=1}^{n} \big(y_i - \lambda f_i\big) + \frac{\lambda}{N} \sum_{j=1}^{N} \tilde{f}_j
\qquad
\lambda = \min\Big(1,\ \max\Big(0,\ \frac{\widehat{\mathrm{Cov}}(f, y)}{(1 + n/N) \, \widehat{\mathrm{Var}}(f)}\Big)\Big)
```

```math
\hat{\sigma}^2 = \frac{\lambda^2 \, \widehat{\mathrm{Var}}(\tilde{f})}{N} + \frac{\widehat{\mathrm{Var}}(y - \lambda f)}{n}
```

### Agent runs

For a task tried $n$ times with $c$ successes, the unbiased estimates of the chance
that at least one of $k$ tries passes ([Chen et al. 2021](https://arxiv.org/abs/2107.03374)) and that all
$k$ do ([Yao et al. 2024](https://arxiv.org/abs/2406.12045)), averaged over the tasks with at least $k$ tries,

```math
\text{pass@}k = 1 - \frac{\dbinom{n - c}{k}}{\dbinom{n}{k}}
\qquad
\text{pass}^{k} = \frac{\dbinom{c}{k}}{\dbinom{n}{k}}
```

`swarm_stats` measures how evenly $m$ agents split $T$ turns, $t_a$ each, as a
[normalised entropy](https://en.wikipedia.org/wiki/Entropy_%28information_theory%29#Efficiency_%28normalized_entropy%29). It is 1 for an even split and 0 when one agent took every turn.
Agents on the roster that never spoke count, with $t_a = 0$.

```math
\text{balance} = -\frac{1}{\ln m} \sum_{a \,:\, t_a > 0} \frac{t_a}{T} \ln \frac{t_a}{T}
```

### MQM error spans

`tessera.mqm` has the judge list each error with a category and a severity, drops
errors that quote words the text doesn't contain, and scores with the [MQM weights](https://arxiv.org/abs/2104.14478),
so one minor error in a hundred words costs a point.

```math
\begin{gathered}
Q = \max\left(0,\ 1 - \frac{\sum_e w_{\mathrm{sev}(e)}}{\max(1,\ \text{words})}\right)
\\[2ex]
w_{\text{minor}} = 1
\quad
w_{\text{major}} = 5
\quad
w_{\text{critical}} = 25
\end{gathered}
```

Scripts written without spaces count words by character.

<br/>

## Contributing

Bug reports with the judge's raw reply are the most useful kind, there is an issue
template for them. See
[CONTRIBUTING.md](https://github.com/Neilblaze/tessera/blob/main/CONTRIBUTING.md) for
setup.

## License

Apache 2.0, see [LICENSE](https://github.com/Neilblaze/tessera/blob/main/LICENSE).
