"""The rubric doctor, which criteria of a rubric grade badly, read from graded results.

It makes no judge calls. It reads results already graded with a rubric and looks,
criterion by criterion, for the signs of one that a judge can't grade well: often
left ungraded, the same verdict on every sample, a panel that keeps splitting,
verdicts that change when the same sample is graded again, poor agreement with
people where there are labels, and the wording ``tessera lint`` warns about.

Every threshold a flag uses is set at the top of this module.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tessera import manifest
from tessera.cards import BinaryAgreement, _compared, agreements
from tessera.errors import TesseraError
from tessera.labels import Label, Labelled, load_labelled, resolve_labels
from tessera.lint import lint
from tessera.metrics.agreement import krippendorff_alpha
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.runner import Report
from tessera.runs import load_report

# a criterion is flagged when it is left ungraded on at least this share of samples
ERROR_RATE = 0.10
# when a jury or debate disagreed on at least this share of the samples it answered
PANEL_SPLIT = 0.30
# when its verdict changed on at least this share of the samples graded more than once
UNSTABLE = 0.15
# when its kappa against people is below this, on at least KAPPA_N labelled samples
LOW_KAPPA = 0.4
KAPPA_N = 20
# when it got the same verdict on every one of at least this many samples
SAME_N = 10
# an answer below this confidence counts as unsure, measured but never flagged
UNSURE = 0.6

# graders whose confidence is the share of members that agreed
PANELS = {"Jury": "jury", "Debate": "debate"}

# one sample, the input it came from when inputs differ, its id and its try
Unit = tuple[str | None, str, int]


@dataclass(frozen=True)
class Flag:
    """One reason to look at a criterion again. ``criterion`` is None for the rubric."""

    criterion: str | None
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.criterion}: {self.message}" if self.criterion else self.message


@dataclass
class Health:
    """What the results say about one criterion.

    ``n`` counts its results over every file, and the rates are shares of ``n``.
    ``split`` is the share of a panel's answers where the members did not all agree,
    out of ``split_n``, and ``unsure`` the share of other answers with a confidence
    below 0.6, out of ``unsure_n``. ``unstable`` is the share of the ``shared``
    samples graded in more than one file whose verdict differed, and ``alpha`` is
    Krippendorff's alpha over those files. ``accuracy`` and ``kappa`` compare with
    people's labels on ``labelled`` samples, each compared once, with the first result
    its id got in the order the files were given. A number is None when nothing
    measured it.
    """

    id: str
    requirement: str
    n: int
    met: float | None
    na: float | None
    errors: float | None
    truncated: float | None
    split: float | None = None
    split_n: int = 0
    unsure: float | None = None
    unsure_n: int = 0
    unstable: float | None = None
    shared: int = 0
    alpha: float | None = None
    labelled: int = 0
    accuracy: float | None = None
    kappa: float | None = None
    lint: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RunInfo:
    name: str
    samples: int
    grader: str | None


@dataclass
class Diagnosis:
    """What :func:`diagnose` found, one :class:`Health` per criterion and the flags."""

    fingerprint: str
    runs: list[RunInfo]
    criteria: list[Health]
    flags: list[Flag]
    notes: list[str]
    panel: str | None = None
    labels: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rubric": self.fingerprint,
            "runs": [asdict(r) for r in self.runs],
            "criteria": [asdict(h) for h in self.criteria],
            "flags": [asdict(f) for f in self.flags],
            "notes": list(self.notes),
        }

    def markdown(self) -> str:
        return _markdown(self)


@dataclass
class _Run:
    name: str
    report: Report
    grader: str | None
    input: str | None
    # the grader as the manifest describes it, to tell whether files were graded alike
    described: Any = None


def _load(
    runs: Sequence[str | Path | Report] | Mapping[str, str | Path | Report], rubric: Rubric
) -> list[_Run]:
    if isinstance(runs, Mapping):
        items = list(runs.items())
    else:
        items = [
            (f"run {n}" if isinstance(r, Report) else Path(r).stem, r)
            for n, r in enumerate(runs, 1)
        ]
    if not items:
        raise ValueError("no results to look at")
    out = []
    for name, given in items:
        if isinstance(given, Report):
            out.append(_Run(name, given, None, None))
            continue
        path = Path(given)
        report = load_report(path)
        kept = manifest.sidecar(path)
        found = manifest.read(kept) if kept.is_file() else {}
        rubric_info = found.get("rubric")
        before = rubric_info.get("fingerprint") if isinstance(rubric_info, dict) else None
        if before and before != rubric.fingerprint():
            raise TesseraError(
                f"{path} was graded with another rubric, says {kept}, so its verdicts don't "
                "say anything about this one"
            )
        grader = found.get("grader")
        kind = grader.get("type") if isinstance(grader, dict) else None
        source = found.get("input")
        sha = source.get("sha256") if isinstance(source, dict) else None
        out.append(
            _Run(
                name,
                report,
                kind if isinstance(kind, str) else None,
                sha if isinstance(sha, str) else None,
                _compared(grader) if isinstance(grader, dict) else None,
            )
        )
    return out


def _read_labels(
    labels: Labelled | Mapping[str, Mapping[str, Any]] | str | Path | None, rubric: Rubric
) -> dict[str, dict[str, Label]] | None:
    if labels is None:
        return None
    if isinstance(labels, (str, Path)):
        labels = load_labelled(labels, rubric)
    if isinstance(labels, Labelled):
        return labels.labels
    return resolve_labels(labels, rubric)


def _said(result: CriterionResult) -> str | float | None:
    """The verdict to compare across files, a level for a scaled criterion."""
    if result.verdict is Verdict.ERROR:
        return None
    if result.level is not None:
        return result.level
    return str(result.verdict.value)


def _share(count: int, total: int) -> float | None:
    return count / total if total else None


def _pct(value: float) -> str:
    return f"{value:.0%}"


def diagnose(
    rubric: Rubric,
    runs: Sequence[str | Path | Report] | Mapping[str, str | Path | Report],
    labels: Labelled | Mapping[str, Mapping[str, Any]] | str | Path | None = None,
) -> Diagnosis:
    """Look over results graded with ``rubric`` for criteria that grade badly.

    ``runs`` are result files written by ``tessera grade -o``, or reports, in a
    mapping when they should have names. A file whose manifest names another rubric is
    refused. Its manifest also says whether a jury or debate graded it, which a
    report passed in can't, so a report counts as graded without a panel.
    ``labels`` are people's labels, a labelled file or a mapping of sample id to
    ``{criterion: answer}``.

    Samples are lined up across files by id, the nth try of an id with the nth, and
    when the manifests show the files were graded from different inputs, only files
    with the same input are compared.
    """
    loaded = _load(runs, rubric)
    read = _read_labels(labels, rubric)
    notes: list[str] = []
    known = {c.id for c in rubric.criteria}
    stray = sorted(
        {
            r.id
            for run in loaded
            for s in run.report.samples
            if s.result is not None
            for r in s.result.criteria
            if r.id not in known
        }
    )
    if stray:
        notes.append(
            f"{len(stray)} criterion ids in the results are not in the rubric, like "
            f"{stray[0]!r}, and are left out. Were they graded with another version of it?"
        )
    inputs = {run.input for run in loaded if run.input is not None}
    if len(inputs) > 1:
        notes.append(
            f"the results come from {len(inputs)} different input files, say their "
            "manifests, so only results of the same input are compared for unstable"
        )
    described = [run.described for run in loaded if run.described is not None]
    if len(described) > 1 and any(d != described[0] for d in described):
        notes.append(
            "the files were graded with different graders or judges, say their manifests, "
            "so unstable shows how they disagree more than how steady one judge is"
        )
    kinds = {PANELS[run.grader] for run in loaded if run.grader in PANELS}
    panel = (next(iter(kinds)) if len(kinds) == 1 else "panel") if kinds else None

    # per run, per sample row, criterion id to result
    rows: list[list[tuple[str, dict[str, CriterionResult]]]] = []
    for run in loaded:
        rows.append(
            [
                (s.id, {r.id: r for r in s.result.criteria})
                for s in run.report.samples
                if s.result is not None
            ]
        )
    by_input = len(inputs) > 1
    # the sample behind each answer, its id and try, within its input when inputs differ
    units: list[list[Unit]] = []
    for run, samples in zip(loaded, rows, strict=True):
        tries: dict[str, int] = {}
        keys: list[Unit] = []
        for sample, _ in samples:
            done = tries.get(sample, 0)
            tries[sample] = done + 1
            keys.append((run.input if by_input else None, sample, done))
        units.append(keys)
    labelled: dict[str, Any] = {}
    if read is not None:
        # people labelled each sample once, so it is compared once, with the first result
        # its id got in the order the files were given
        first: dict[str, GradeResult | None] = {}
        for run in loaded:
            for s in run.report.samples:
                if first.get(s.id) is None:
                    first[s.id] = s.result
        labelled, _ = agreements(rubric, list(first.items()), read)

    issues = lint(rubric)
    criteria: list[Health] = []
    flags: list[Flag] = []
    for c in rubric.criteria:
        found = [
            (run, unit, by_id[c.id])
            for run, samples, keys in zip(loaded, rows, units, strict=True)
            for (_, by_id), unit in zip(samples, keys, strict=True)
            if c.id in by_id
        ]
        n = len(found)
        verdicts = [r.verdict for _, _, r in found]
        health = Health(
            id=c.id,
            requirement=c.requirement,
            n=n,
            met=_share(verdicts.count(Verdict.MET), n),
            na=_share(verdicts.count(Verdict.NA), n),
            errors=_share(verdicts.count(Verdict.ERROR), n),
            truncated=_share(sum(r.truncated for _, _, r in found), n),
        )
        answered = [(unit, r) for _, unit, r in found if r.verdict is not Verdict.ERROR]
        sure = [
            (run.grader in PANELS, unit, r.confidence)
            for run, unit, r in found
            if r.verdict is not Verdict.ERROR and r.confidence is not None
        ]
        split = [conf for on, _, conf in sure if on]
        alone = [conf for on, _, conf in sure if not on]
        split_samples = len({unit for on, unit, _ in sure if on})
        if split:
            health.split_n = len(split)
            health.split = sum(conf < 1.0 - 1e-9 for conf in split) / len(split)
        if alone:
            health.unsure_n = len(alone)
            health.unsure = sum(conf < UNSURE for conf in alone) / len(alone)
        _stability(health, loaded, rows, c.id, c.scale is not None, by_input)
        entry = labelled.get(c.id)
        if entry is not None:
            health.labelled = entry.n
            health.accuracy = entry.accuracy
            if isinstance(entry, BinaryAgreement):
                health.kappa = entry.kappa
        own = [i for i in issues if i.criterion == c.id]
        health.lint = [f"{i.level} {i.code}, {i.message}" for i in own]
        criteria.append(health)

        def flag(kind: str, message: str, cid: str = c.id) -> None:
            flags.append(Flag(cid, kind, message))

        if health.errors is not None and health.errors >= ERROR_RATE:
            counted = _answers(n, len({unit for _, unit, _ in found}))
            flag("errors", f"ungraded on {_pct(health.errors)} of {counted}")
        if health.split is not None and health.split >= PANEL_SPLIT:
            counted = _answers(health.split_n, split_samples)
            flag("split", f"{panel} split on {_pct(health.split)} of {counted}")
        if health.unstable is not None and health.unstable >= UNSTABLE:
            flag(
                "unstable",
                f"came out differently on {_pct(health.unstable)} of {health.shared} samples "
                "graded more than once",
            )
        if health.kappa is not None and health.labelled >= KAPPA_N and health.kappa < LOW_KAPPA:
            flag(
                "kappa",
                f"kappa {health.kappa:.2f} against people on {health.labelled} labelled samples",
            )
        same = _same(c.scale is not None, answered)
        if same:
            flag("same", same)
        for issue in own:
            if issue.level == "warning":
                flag("lint", f"lint {issue.code}, {issue.message}")
    for issue in issues:
        if issue.criterion is None and issue.level == "warning":
            flags.append(Flag(None, "lint", f"lint {issue.code}, {issue.message}"))
    return Diagnosis(
        fingerprint=rubric.fingerprint(),
        runs=[RunInfo(r.name, len(r.report.samples), r.grader) for r in loaded],
        criteria=criteria,
        flags=flags,
        notes=notes,
        panel=panel,
        labels=read is not None,
    )


def _answers(count: int, samples: int) -> str:
    """``count`` answers, called samples when no sample was graded more than once."""
    if count == samples:
        return f"{count} samples"
    return f"{count} answers from {samples} samples"


def _same(scaled: bool, answered: Sequence[tuple[Unit, CriterionResult]]) -> str:
    """Why the criterion never tells samples apart, or an empty string.

    A sample graded in several files counts once, and every answer has to agree.
    """
    if scaled:
        levels = [(unit, r.level) for unit, r in answered if r.level is not None]
        count = len({unit for unit, _ in levels})
        seen = {level for _, level in levels}
        if count >= SAME_N and len(seen) == 1:
            return f"level {seen.pop():g} on all {count} samples that got one"
        return ""
    said = [(unit, r.verdict) for unit, r in answered if r.verdict in (Verdict.MET, Verdict.UNMET)]
    count = len({unit for unit, _ in said})
    if count < SAME_N:
        return ""
    verdicts = {verdict for _, verdict in said}
    if verdicts == {Verdict.MET}:
        return f"met on all {count} samples that got a verdict"
    if verdicts == {Verdict.UNMET}:
        return f"met on none of the {count} samples that got a verdict"
    return ""


def _stability(
    health: Health,
    runs: Sequence[_Run],
    rows: Sequence[Sequence[tuple[str, dict[str, CriterionResult]]]],
    cid: str,
    scaled: bool,
    by_input: bool,
) -> None:
    """Fill in how often the same sample came out differently in another file.

    With ``by_input`` only files graded from the same input are lined up.
    """
    if len(runs) < 2:
        return
    units: dict[tuple[str | None, str, int], list[str | float | None]] = {}
    for index, (run, samples) in enumerate(zip(runs, rows, strict=True)):
        tries: dict[str, int] = {}
        for sample, by_id in samples:
            n = tries.get(sample, 0)
            tries[sample] = n + 1
            result = by_id.get(cid)
            if result is None:
                continue
            group = run.input if by_input else None
            unit = units.setdefault((group, sample, n), [None] * len(runs))
            unit[index] = _said(result)
    shared = [[v for v in u if v is not None] for u in units.values()]
    shared = [u for u in shared if len(u) > 1]
    if not shared:
        return
    health.shared = len(shared)
    health.unstable = sum(len(set(u)) > 1 for u in shared) / len(shared)
    alpha = krippendorff_alpha(list(units.values()), level="ordinal" if scaled else "nominal")
    health.alpha = alpha if math.isfinite(alpha) else None


def _num(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def _markdown(d: Diagnosis) -> str:
    total = sum(r.samples for r in d.runs)
    files = "file" if len(d.runs) == 1 else "files"
    out = [
        "# Rubric doctor",
        "",
        f"{len(d.runs)} result {files} with {total} samples, read without calling a judge.",
        "",
    ]
    split = d.panel is not None
    unsure = any(h.unsure_n for h in d.criteria)
    unstable = any(h.shared for h in d.criteria)
    header = ["criterion", "n", "met", "n/a", "ungraded", "truncated"]
    if split:
        header.append(f"{d.panel} split")
    if unsure:
        header.append("unsure")
    if unstable:
        header += ["unstable", "alpha"]
    if d.labels:
        header += ["labelled", "accuracy", "kappa"]
    out += [_row(header), _row(["---"] + ["---:"] * (len(header) - 1))]
    for h in d.criteria:
        cells = [h.id, str(h.n), _num(h.met), _num(h.na), _num(h.errors), _num(h.truncated)]
        if split:
            cells.append(_num(h.split))
        if unsure:
            cells.append(_num(h.unsure))
        if unstable:
            cells += [_num(h.unstable), _num(h.alpha)]
        if d.labels:
            cells += [str(h.labelled), _num(h.accuracy), _num(h.kappa)]
        out.append(_row(cells))
    out += ["", "## Flags", ""]
    if d.flags:
        out += [
            f"- `{f.criterion}` {f.message}" if f.criterion else f"- {f.message}" for f in d.flags
        ]
    else:
        out.append("Nothing flagged.")
    if d.notes:
        out += ["", "## Notes", "", *(f"- {n}" for n in d.notes)]
    return "\n".join(out) + "\n"
