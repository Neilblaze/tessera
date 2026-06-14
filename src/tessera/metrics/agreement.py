"""How well a judge agrees with people.

Before trusting a small judge on a rubric, grade a few dozen samples by hand and
compare. Raw accuracy flatters a judge that says yes to everything when most
answers are good, so the chance corrected numbers matter more.

Cohen's kappa for two raters on labels, weighted kappa when the labels are ordered,
Krippendorff's alpha for any number of raters with gaps, and rank correlations for
scores.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from tessera.results import GradeResult, Verdict

Level = Literal["nominal", "ordinal", "interval"]


def _pairs(a: Sequence[Hashable], b: Sequence[Hashable]) -> None:
    if len(a) != len(b):
        raise ValueError(f"got {len(a)} and {len(b)} labels, they should line up")
    if not a:
        raise ValueError("no labels to compare")


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement between two raters beyond what chance would give.

    1 is perfect, 0 is chance. NaN when both raters used one and the same label
    throughout, where chance agreement is already perfect.
    """
    _pairs(a, b)
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / (n * n)
    if expected == 1.0:
        return math.nan
    return (observed - expected) / (1.0 - expected)


def weighted_kappa(
    a: Sequence[float],
    b: Sequence[float],
    *,
    weights: Literal["linear", "quadratic"] = "quadratic",
    labels: Sequence[float] | None = None,
) -> float:
    """Cohen's kappa where near misses count for something, for ordered labels like 1 to 5."""
    _pairs(a, b)
    levels = sorted(set(labels) if labels is not None else set(a) | set(b))
    if len(levels) < 2:
        return math.nan
    index = {v: i for i, v in enumerate(levels)}
    k, n = len(levels), len(a)
    power = 1 if weights == "linear" else 2
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        observed[index[x]][index[y]] += 1
    rows = [sum(r) for r in observed]
    cols = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    disagree_obs = disagree_exp = 0.0
    for i in range(k):
        for j in range(k):
            w = (abs(i - j) / (k - 1)) ** power
            disagree_obs += w * observed[i][j]
            disagree_exp += w * rows[i] * cols[j] / n
    if disagree_exp == 0:
        return math.nan
    return 1.0 - disagree_obs / disagree_exp


def krippendorff_alpha(
    units: Sequence[Sequence[float | str | None]], *, level: Level = "nominal"
) -> float:
    """Krippendorff's alpha over any number of raters, with ``None`` for a missing rating.

    Each unit is the list of ratings one item got. Units with fewer than two
    ratings tell nothing about agreement and are skipped.
    """
    coincidences: dict[tuple[float | str, float | str], float] = defaultdict(float)
    for unit in units:
        values = [v for v in unit if v is not None]
        m = len(values)
        if m < 2:
            continue
        for i, x in enumerate(values):
            for j, y in enumerate(values):
                if i != j:
                    coincidences[(x, y)] += 1.0 / (m - 1)
    totals: dict[float | str, float] = defaultdict(float)
    for (x, _), count in coincidences.items():
        totals[x] += count
    n = sum(totals.values())
    if n <= 1 or len(totals) < 2:
        return math.nan
    values = sorted(totals, key=lambda v: (isinstance(v, str), v))

    def delta(x: float | str, y: float | str) -> float:
        if x == y:
            return 0.0
        if level == "nominal":
            return 1.0
        if level == "interval":
            return (float(x) - float(y)) ** 2
        lo, hi = sorted((values.index(x), values.index(y)))
        between = sum(totals[values[g]] for g in range(lo, hi + 1))
        return (between - (totals[x] + totals[y]) / 2) ** 2

    observed = sum(count * delta(x, y) for (x, y), count in coincidences.items()) / n
    expected = sum(totals[x] * totals[y] * delta(x, y) for x in values for y in values) / (
        n * (n - 1)
    )
    if expected == 0:
        return math.nan
    return 1.0 - observed / expected


def _ranks(values: Sequence[float]) -> list[float]:
    """Ranks starting at 1, ties get the mean of the ranks they span."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    _pairs(a, b)
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return math.nan
    return cov / math.sqrt(va * vb)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    _pairs(a, b)
    return pearson(_ranks(a), _ranks(b))


def kendall_tau(a: Sequence[float], b: Sequence[float]) -> float:
    """Kendall's tau b, which handles ties in either list."""
    _pairs(a, b)
    concordant = discordant = ties_a = ties_b = 0
    n = len(a)
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                ties_a += 1
            elif db == 0:
                ties_b += 1
            elif (da > 0) == (db > 0):
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_a) * (concordant + discordant + ties_b))
    if denominator == 0:
        return math.nan
    return (concordant - discordant) / denominator


@dataclass(frozen=True)
class Agreement:
    """Judge against people on yes or no labels.

    ``sensitivity`` is how often the judge says yes when people did, ``specificity``
    how often it says no when people did. ``bias`` above 0 means the judge says yes
    more often than people, the usual failing of small judges.
    """

    n: int
    accuracy: float
    kappa: float
    sensitivity: float
    specificity: float
    judge_yes: float
    human_yes: float

    @property
    def bias(self) -> float:
        return self.judge_yes - self.human_yes

    def to_dict(self) -> dict[str, float]:
        return {**asdict(self), "bias": self.bias}


def binary_agreement(judge: Sequence[bool], human: Sequence[bool]) -> Agreement:
    _pairs(judge, human)
    n = len(judge)
    tp = sum(j and h for j, h in zip(judge, human, strict=True))
    tn = sum(not j and not h for j, h in zip(judge, human, strict=True))
    pos = sum(human)
    neg = n - pos
    return Agreement(
        n=n,
        accuracy=(tp + tn) / n,
        kappa=cohen_kappa(list(judge), list(human)),
        sensitivity=tp / pos if pos else math.nan,
        specificity=tn / neg if neg else math.nan,
        judge_yes=sum(judge) / n,
        human_yes=pos / n,
    )


def agreement_by_criterion(
    results: Mapping[str, GradeResult],
    labels: Mapping[str, Mapping[str, bool]],
) -> dict[str, Agreement]:
    """Per criterion agreement, plus ``"all"`` pooled over every criterion.

    ``results`` maps a sample id to its grade and ``labels`` maps the same id to
    ``{criterion id: met}`` as people judged it. Pairs where the judge said N/A or
    failed are left out, so check ``n`` before reading too much into a number.
    """
    pairs: dict[str, tuple[list[bool], list[bool]]] = defaultdict(lambda: ([], []))
    for sample, human in labels.items():
        if sample not in results:
            continue
        by_id = {r.id: r for r in results[sample].criteria}
        for criterion, met in human.items():
            found = by_id.get(criterion)
            if found is None or found.verdict not in (Verdict.MET, Verdict.UNMET):
                continue
            for key in (criterion, "all"):
                pairs[key][0].append(found.verdict is Verdict.MET)
                pairs[key][1].append(bool(met))
    return {key: binary_agreement(j, h) for key, (j, h) in pairs.items()}


def score_agreement(judge: Sequence[float], human: Sequence[float]) -> dict[str, float]:
    """Correlations and mean absolute error between judge and human scores."""
    _pairs(judge, human)
    mae = sum(abs(j - h) for j, h in zip(judge, human, strict=True)) / len(judge)
    return {
        "n": float(len(judge)),
        "pearson": pearson(judge, human),
        "spearman": spearman(judge, human),
        "kendall": kendall_tau(judge, human),
        "mae": mae,
    }
