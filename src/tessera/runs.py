"""Compare graded runs and write the result as markdown.

Typical use is a pull request comment. Grade the eval set with the old prompt and
the new one, save both with ``Report.to_jsonl``, then

    tessera report old.jsonl new.jsonl -o report.md

Samples are lined up by id, so the gap between runs is measured on the same
samples with a paired bootstrap. Samples that only one run has are counted and
left out of the paired numbers.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tessera.metrics.intervals import Comparison, paired_bootstrap
from tessera.runner import Report, SampleResult

# a criterion rate has to move this much to get flagged
NOTABLE = 0.05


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


def delta(
    baseline: Report, run: Report, name: str = "run", *, movers: int = 5, seed: int | None = 0
) -> Delta:
    base, here = _keyed(baseline), _keyed(run)
    pairs: list[tuple[tuple[str, int], float, float]] = []
    for k, old in base.items():
        new = here.get(k)
        if new is not None and old.score is not None and new.score is not None:
            pairs.append((k, old.score, new.score))
    a = [new for _, _, new in pairs]
    b = [old for _, old, _ in pairs]
    comparison = paired_bootstrap(a, b, seed=seed) if len(pairs) > 1 else None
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
        return "too few shared samples to say"
    gap = c.difference
    span = f"{_signed(gap.estimate)} (95% CI {_signed(gap.low)} to {_signed(gap.high)})"
    if not c.significant:
        return f"{span}, no clear difference"
    return f"{span}, {'better' if gap.estimate > 0 else 'worse'}"


def compare_runs(
    runs: Mapping[str, Report],
    *,
    baseline: str | None = None,
    title: str = "Eval report",
    movers: int = 5,
) -> str:
    """Markdown comparing runs, each against the baseline, the first run by default."""
    if not runs:
        raise ValueError("no runs to compare")
    names = list(runs)
    baseline = baseline or names[0]
    if baseline not in runs:
        raise ValueError(f"no run called {baseline!r}, have {names}")
    base = runs[baseline]
    out = [f"# {title}", ""]

    rows = []
    for name, report in runs.items():
        interval = report.ci() if len(report.scored) > 1 else None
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

    others = [n for n in names if n != baseline]
    deltas = [delta(base, runs[n], n, movers=movers) for n in others]
    if deltas:
        out += ["", f"## Against {baseline}", ""]
        for d in deltas:
            line = f"- **{d.name}** {_verdict(d)}. Better on {d.better}, worse on {d.worse}"
            line += f" of {d.paired} shared samples."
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
                row.append(text)
            rows.append(row)
        out += _table(["criterion", *names], rows)

    shown = [d for d in deltas if d.moved]
    if shown:
        out += ["", "## Samples that moved most", ""]
        for d in shown:
            if len(shown) > 1:
                out += [f"### {d.name}", ""]
            rows = [[sid, _num(old), _num(new), _signed(new - old)] for sid, old, new in d.moved]
            out += _table(["sample", baseline, d.name, "change"], rows)
            out.append("")
    return "\n".join(out).rstrip() + "\n"
