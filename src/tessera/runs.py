"""Compare graded runs and write the result as markdown.

Typical use is a pull request comment. Grade the eval set with the old prompt and
the new one, save both with ``Report.to_jsonl``, then

    tessera report old.jsonl new.jsonl -o report.md

Samples are lined up by id, so the gap between runs is measured on the same
samples with a paired bootstrap. Samples that only one run has are counted and
left out of the paired numbers.

When samples come in groups, like several questions on one document, pass
``cluster`` so the intervals resample whole groups. Repeated tries of a sample,
saved under the same id, are grouped by id unless ``cluster=False``.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tessera.metrics.intervals import Comparison, Interval, paired_bootstrap, sign_test
from tessera.metrics.intervals import holm as holm_adjusted
from tessera.results import Verdict
from tessera.runner import Report, SampleResult, _groups_of

# a criterion rate has to move this much to get flagged
NOTABLE = 0.05
# a criterion change is marked when its holm adjusted p-value is below this
SIGNIFICANT = 0.05


def load_report(path: str | Path) -> Report:
    """Read a run written by :meth:`Report.to_jsonl` back in."""
    samples = []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                samples.append(SampleResult.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path} line {n} is not a graded sample, {exc}") from exc
    return Report(samples=samples)


def _keyed(report: Report) -> dict[tuple[str, int], SampleResult]:
    # the same id twice is a repeated try, so the nth try lines up with the nth try
    seen: Counter[str] = Counter()
    out = {}
    for sample in report.samples:
        out[(sample.id, seen[sample.id])] = sample
        seen[sample.id] += 1
    return out


@dataclass
class Delta:
    """One run against the baseline on the samples both graded."""

    name: str
    paired: int
    only_here: int
    only_baseline: int
    better: int
    worse: int
    comparison: Comparison | None
    moved: list[tuple[str, float, float]]
    # how many groups the shared samples came in, when they were grouped
    clusters: int | None = None


def _repeats(report: Report) -> bool:
    ids = [s.id for s in report.samples]
    return len(set(ids)) < len(ids)


def _cluster_key(runs: Iterable[Report], cluster: str | Literal[False] | None) -> str | None:
    """What a comparison of ``runs`` groups samples by, None for nothing.

    Left out, that is the id when an id repeats in any run. When none does, the runs
    are compared sample by sample, as with ``cluster=False``, which gives the numbers
    grouping by id would, and a report that says nothing of groups.
    """
    if cluster is None:
        return "id" if any(_repeats(r) for r in runs) else None
    return cluster if isinstance(cluster, str) else None


def delta(
    baseline: Report,
    run: Report,
    name: str = "run",
    *,
    movers: int = 5,
    seed: int | None = 0,
    cluster: str | Literal[False] | None = None,
) -> Delta:
    """One run against the baseline on the samples both graded.

    ``cluster`` resamples whole groups of shared samples for the interval, ``"id"``
    for repeated tries of a sample and any other key for ``metadata[key]``, read
    from the baseline. The estimate stays the same. Left out, the shared samples
    are grouped by id when an id repeats among them, and ``clusters`` says how many
    groups there were. ``cluster=False`` keeps each try separate.
    """
    base, here = _keyed(baseline), _keyed(run)
    pairs: list[tuple[tuple[str, int], float, float]] = []
    for k, old in base.items():
        new = here.get(k)
        if new is not None and old.score is not None and new.score is not None:
            pairs.append((k, old.score, new.score))
    if cluster is None:
        # the nth try pairs with the nth, so grouping by id only changes the numbers
        # when an id repeats among the pairs
        ids = [k[0] for k, _, _ in pairs]
        cluster = "id" if len(set(ids)) < len(ids) else False
    a = [new for _, _, new in pairs]
    b = [old for _, old, _ in pairs]
    groups = None
    if isinstance(cluster, str):
        groups = _groups_of((base[k] for k, _, _ in pairs), cluster)
    if groups is None:
        comparison = paired_bootstrap(a, b, seed=seed) if len(pairs) > 1 else None
    else:
        # one group says no more than one sample does
        many = len(set(groups)) > 1
        comparison = paired_bootstrap(a, b, seed=seed, clusters=groups) if many else None
    moved = sorted(
        ((k[0], old, new) for k, old, new in pairs if old != new),
        key=lambda m: (abs(m[2] - m[1]), m[0]),
        reverse=True,
    )
    return Delta(
        name=name,
        paired=len(pairs),
        only_here=sum(1 for k in here if k not in base),
        only_baseline=sum(1 for k in base if k not in here),
        better=sum(1 for x, y in zip(a, b, strict=True) if x > y),
        worse=sum(1 for x, y in zip(a, b, strict=True) if x < y),
        comparison=comparison,
        moved=moved[:movers],
        clusters=len(set(groups)) if groups is not None else None,
    )


def _num(value: float | None, digits: int = 3) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def _signed(value: float) -> str:
    return f"{value:+.3f}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], right: int = 1) -> list[str]:
    align = ["---"] * right + ["---:"] * (len(header) - right)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


def _verdict(d: Delta) -> str:
    c = d.comparison
    if c is None:
        if d.clusters is not None and d.paired > 1:
            return "too few shared groups to say"
        return "too few shared samples to say"
    gap = c.difference
    span = f"{_signed(gap.estimate)} (95% CI {_signed(gap.low)} to {_signed(gap.high)})"
    if not c.significant:
        return f"{span}, no clear difference"
    return f"{span}, {'better' if gap.estimate > 0 else 'worse'}"


def _margin(c: Comparison, margin: float, baseline: str) -> str:
    gap = f"{margin:.3f} worse than {baseline}"
    if c.no_worse_than(margin):
        return f", at most {gap}"
    if c.difference.high < -margin:
        return f", more than {gap}"
    return f", may be more than {gap}"


def _interval(report: Report, cluster: str | None) -> Interval | None:
    if cluster is None:
        return report.ci() if len(report.scored) > 1 else None
    graded = [s for s in report.samples if s.score is not None]
    # a single group has nothing to resample
    return report.ci(cluster=cluster) if len(set(_groups_of(graded, cluster))) > 1 else None


def _graded_ok(sample: SampleResult) -> dict[str, bool]:
    if sample.result is None:
        return {}
    skip = (Verdict.NA, Verdict.ERROR)
    return {r.id: r.ok for r in sample.result.criteria if r.verdict not in skip}


def _held_up(
    baseline: Report, run: Report, criteria: Sequence[str], cluster: str | None
) -> set[str]:
    """Criteria whose change holds up on the shared samples, by sign test and Holm."""
    base, here = _keyed(baseline), _keyed(run)
    shared = [(base[k], here[k]) for k in base if k in here]
    shared = [
        (old, new) for old, new in shared if old.result is not None and new.result is not None
    ]
    groups: list[Hashable] = list(range(len(shared)))
    if cluster is not None:
        groups = list(_groups_of((old for old, _ in shared), cluster))
    oks = [(_graded_ok(old), _graded_ok(new)) for old, new in shared]
    tested, pvalues = [], []
    for cid in criteria:
        changes: dict[Hashable, list[float]] = {}
        for group, (old, new) in zip(groups, oks, strict=True):
            if cid in old and cid in new:
                changes.setdefault(group, []).append(float(new[cid]) - float(old[cid]))
        if changes:
            tested.append(cid)
            # each group's mean change is one vote
            pvalues.append(sign_test([statistics.fmean(c) for c in changes.values()]))
    adjusted = holm_adjusted(pvalues)
    return {cid for cid, p in zip(tested, adjusted, strict=True) if p < SIGNIFICANT}


def compare_runs(
    runs: Mapping[str, Report],
    *,
    baseline: str | None = None,
    title: str = "Eval report",
    movers: int = 5,
    cluster: str | Literal[False] | None = None,
    margin: float | None = None,
    holm: bool = False,
) -> str:
    """Markdown comparing runs, each against the baseline, the first run by default.

    ``cluster`` resamples whole groups of samples in every interval, ``"id"`` for
    repeated tries of a sample and any other key for ``metadata[key]``, and says how
    many groups the shared samples came in. Left out, it is ``"id"`` when an id
    repeats in any run, and when no id repeats the runs are compared sample by
    sample. ``cluster=False`` keeps each try separate.

    ``margin`` says for each run whether it is shown to be at most that much worse
    than the baseline. ``holm`` marks the criteria whose change holds up on the
    shared samples, by an exact sign test corrected for the number of criteria with
    Holm's method.
    """
    key = _cluster_key(runs.values(), cluster)
    text, _ = _compare(
        runs, baseline=baseline, title=title, movers=movers, cluster=key, margin=margin, holm=holm
    )
    return text


def _compare(
    runs: Mapping[str, Report],
    *,
    baseline: str | None,
    title: str,
    movers: int = 5,
    cluster: str | None = None,
    margin: float | None = None,
    holm: bool = False,
) -> tuple[str, list[Delta]]:
    """The markdown and the deltas behind it, so an exit code can't disagree with it."""
    if not runs:
        raise ValueError("no runs to compare")
    if margin is not None and not margin >= 0:
        raise ValueError(f"margin is how much worse is acceptable, 0 or more, got {margin}")
    names = list(runs)
    baseline = baseline or names[0]
    if baseline not in runs:
        raise ValueError(f"no run called {baseline!r}, have {names}")
    base = runs[baseline]
    out = [f"# {title}", ""]

    rows = []
    for name, report in runs.items():
        interval = _interval(report, cluster)
        rows.append(
            [
                f"**{name}**" if name == baseline else name,
                str(len(report.samples)),
                str(len(report.failed)),
                _num(report.mean),
                f"{_num(interval.low)} to {_num(interval.high)}" if interval else "",
            ]
        )
    out += _table(["run", "samples", "not graded", "mean", "95% CI"], rows)
    if cluster is not None:
        out += ["", f"Intervals resample whole groups of samples by `{cluster}`."]

    others = [n for n in names if n != baseline]
    grouping: str | Literal[False] = cluster if cluster is not None else False
    deltas = [delta(base, runs[n], n, movers=movers, cluster=grouping) for n in others]
    if deltas:
        out += ["", f"## Against {baseline}", ""]
        for d in deltas:
            line = f"- **{d.name}** {_verdict(d)}"
            if margin is not None and d.comparison is not None:
                line += _margin(d.comparison, margin, baseline)
            line += f". Better on {d.better}, worse on {d.worse} of {d.paired} shared samples"
            if d.clusters is not None:
                line += f" in {d.clusters} group{'' if d.clusters == 1 else 's'}"
            line += "."
            missing = []
            if d.only_here:
                missing.append(f"{d.only_here} only in {d.name}")
            if d.only_baseline:
                missing.append(f"{d.only_baseline} only in {baseline}")
            if missing:
                line += f" Left out {', '.join(missing)}."
            out.append(line)

    rates = {name: report.criterion_rates() for name, report in runs.items()}
    criteria = list(dict.fromkeys(cid for r in rates.values() for cid in r))
    if criteria:
        out += ["", "## Criteria", "", "Share of samples where the criterion came out ok.", ""]
        marked = {n: _held_up(base, runs[n], criteria, cluster) for n in others} if holm else {}
        rows = []
        for cid in criteria:
            row = [cid]
            old = rates[baseline].get(cid)
            for name in names:
                rate = rates[name].get(cid)
                text = _num(rate, 2)
                if name != baseline and rate is not None and old is not None:
                    if abs(rate - old) >= NOTABLE:
                        text += f" ({rate - old:+.2f})"
                if cid in marked.get(name, ()):
                    text += " *"
                row.append(text)
            rows.append(row)
        out += _table(["criterion", *names], rows)
        if marked:
            counted = f", counting each group by `{cluster}` once" if cluster is not None else ""
            out += [
                "",
                f"A * marks a change from {baseline} that holds up on the samples both runs "
                f"graded{counted}, by an exact sign test with Holm's correction over the "
                "criteria at 0.05. The rates come from all of each run's samples, so a mark "
                "and the change shown can disagree.",
            ]

    shown = [d for d in deltas if d.moved]
    if shown:
        out += ["", "## Samples that moved most", ""]
        for d in shown:
            if len(shown) > 1:
                out += [f"### {d.name}", ""]
            rows = [[sid, _num(old), _num(new), _signed(new - old)] for sid, old, new in d.moved]
            out += _table(["sample", baseline, d.name, "change"], rows)
            out.append("")
    return "\n".join(out).rstrip() + "\n", deltas
