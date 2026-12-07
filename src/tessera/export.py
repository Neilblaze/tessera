"""Results as OpenTelemetry events, Phoenix annotations and Langfuse scores.

Graded runs usually started out as traces. This turns results back into what the
three common trace stores take, so a score can sit on the trace or span it came
from:

    otel        ``gen_ai.evaluation.result`` events as OTLP/JSON logs
    phoenix     span and trace annotations for Phoenix's REST API
    langfuse    numeric scores for Langfuse's REST API

Everything here builds plain JSON. Nothing is sent anywhere and nothing extra
needs to be installed, so posting the records is up to you, or a collector.
``tessera export`` writes them to a file.

Records link to a trace and a span by ids read from the result's metadata, the
``trace_id`` and ``span_id`` columns of the input row, or the step metadata
:func:`~tessera.agents.from_otel` keeps. Ids are read as hex, with or without
``0x``, or as base64, and anything else counts as no id at all.

The events follow version 0.1.0 of the OpenTelemetry GenAI conventions, which are
still in development, and use only the attributes that version defines, plus
``tessera.*`` ones.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from tessera.agents.trajectory import Step, Trajectory
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.runner import Report, SampleResult, _write_lines

if TYPE_CHECKING:
    from tessera.agents.blame import Blame
    from tessera.agents.steps import StepReport, StepVerdict

# the genai conventions release these events follow
GENAI_CONVENTIONS = "0.1.0"
EVENT_NAME = "gen_ai.evaluation.result"
# metadata keys tried in order for the ids, the last ones as phoenix names its columns
TRACE_KEYS = ("trace_id", "traceId", "context.trace_id")
SPAN_KEYS = ("span_id", "spanId", "context.span_id")

Attribute: TypeAlias = str | int | float | bool
_HEX = re.compile(r"[0-9a-f]+")


def trace_id(value: Any) -> str | None:
    """``value`` as a trace id of 32 lowercase hex digits, None when it isn't one."""
    return _hex_id(value, 16)


def span_id(value: Any) -> str | None:
    """``value`` as a span id of 16 lowercase hex digits, None when it isn't one."""
    return _hex_id(value, 8)


def _hex_id(value: Any, size: int) -> str | None:
    # hex as the otlp spec and the trace stores want it, 0x as the python sdk prints
    # it, or base64 as a protobuf json dump has it. no guessing and no padding
    if not isinstance(value, str):
        return None
    text = value.strip()
    found = (text[2:] if text[:2].lower() == "0x" else text).lower()
    if len(found) != size * 2 or not _HEX.fullmatch(found):
        try:
            raw = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            return None
        if len(raw) != size:
            return None
        found = raw.hex()
    # an all zero id is the spec's way of saying there is none
    return found if found.strip("0") else None


@dataclass(frozen=True)
class Link:
    """The trace, and maybe the span in it, a record belongs to.

    Ids are kept as lowercase hex, 32 digits for a trace and 16 for a span. Any
    other value given is read as in :func:`trace_id` and :func:`span_id`, and one
    that can't be read becomes None.
    """

    trace_id: str | None = None
    span_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace_id", trace_id(self.trace_id))
        object.__setattr__(self, "span_id", span_id(self.span_id))


def _lookup(data: Mapping[str, Any], key: str) -> Any:
    if key in data:
        return data[key]
    # context.trace_id is a column name, or a key inside a context mapping
    head, dot, rest = key.partition(".")
    inner = data.get(head) if dot else None
    return _lookup(inner, rest) if isinstance(inner, Mapping) else None


def _first(data: Mapping[str, Any] | None, keys: Sequence[str]) -> Any:
    for key in keys:
        found = _lookup(data or {}, key)
        if found not in (None, ""):
            return found
    return None


def link_of(
    source: Trajectory | Step | Mapping[str, Any],
    *,
    trace_keys: Sequence[str] = TRACE_KEYS,
    span_keys: Sequence[str] = SPAN_KEYS,
) -> Link:
    """Where records about ``source`` attach.

    A step links to the span and trace in its metadata, a mapping like a result's
    metadata to the first of ``trace_keys`` and ``span_keys`` it holds, and a run
    to the trace in its metadata, or the one trace its steps came from. A run has
    no span of its own, so it links to the trace.
    """
    if isinstance(source, Trajectory):
        found = trace_id(_first(source.metadata, trace_keys))
        if found is None:
            ids = {trace_id(_first(s.metadata, trace_keys)) for s in source.steps} - {None}
            found = next(iter(ids)) if len(ids) == 1 else None
        return Link(found)
    meta = source.metadata if isinstance(source, Step) else source
    return Link(_first(meta, trace_keys), _first(meta, span_keys))


@dataclass(frozen=True)
class Evaluation:
    """One result, ready to render as an event, an annotation or a score.

    ``value`` is a share between 0 and 1, and ``label`` a word for it, ``pass`` or
    ``fail`` for a criterion. ``error`` is set instead of a value when there was
    nothing to record, ``judge_error``, ``check_error`` or ``not_graded``.
    ``annotator`` is ``CODE`` for checks run in Python and ``LLM`` otherwise.

    A sample's records carry its id as ``tessera.sample_id``, and ``tessera.try``
    when the id repeats, counting its tries from 1. Langfuse score ids and Phoenix
    identifiers are made from the id, and the try from the second on, so every row
    of a results file keeps its own and the first try reads as a single one would.
    """

    name: str
    value: float | None = None
    label: str | None = None
    explanation: str | None = None
    # judge_error, check_error or not_graded
    error: str | None = None
    link: Link = Link()
    annotator: Literal["LLM", "CODE"] = "LLM"
    attributes: dict[str, Attribute] = field(default_factory=dict)


def evaluations(
    results: Report | SampleResult | GradeResult | Iterable[SampleResult],
    *,
    link: Link | None = None,
    name: str = "tessera",
    criteria: bool = True,
    threshold: float | None = None,
    reasons: bool = True,
    trace_keys: Sequence[str] = TRACE_KEYS,
    span_keys: Sequence[str] = SPAN_KEYS,
    try_number: int | None = None,
) -> list[Evaluation]:
    """Records for graded samples, one per sample and one per criterion.

    A sample's record is called ``name`` and holds its score, with a ``pass`` or
    ``fail`` label when ``threshold`` is given. A sample that wasn't graded gets an
    ``error`` of ``not_graded`` and no value. With ``criteria`` every criterion
    gets a record called ``name.<criterion id>`` with the value tessera gave it and
    a ``pass`` or ``fail`` label from whether it helped the response, so a penalty
    that was found reads 1 and ``fail``. ``na`` marks a criterion that didn't
    apply, and one the judge failed on has an ``error`` and no value.

    Records link to the ids in each sample's metadata, or to ``link`` when given,
    which a :class:`~tessera.GradeResult` needs since it carries none.
    ``reasons=False`` leaves out the judge's reasons and error texts, which can
    quote the graded text.

    Given several samples, the tries of an id that repeats are numbered as in
    :func:`try_numbers`. ``try_number`` gives that number for a single sample
    taken from such a file.
    """
    if isinstance(results, GradeResult):
        return _records(results, None, link or Link(), name, criteria, threshold, reasons)
    if isinstance(results, SampleResult):
        samples: list[SampleResult] = [results]
        tries = [try_number]
    else:
        samples = list(results.samples if isinstance(results, Report) else results)
        tries = try_numbers(samples)
    out: list[Evaluation] = []
    for sample, n in zip(samples, tries, strict=True):
        found = link or link_of(sample.metadata, trace_keys=trace_keys, span_keys=span_keys)
        out += _records(sample.result, sample, found, name, criteria, threshold, reasons, n)
    return out


def try_numbers(samples: Iterable[SampleResult]) -> list[int | None]:
    """Which try of its id each sample is, from 1, and None for an id seen once.

    A results file can hold the same id more than once, each line another try at
    the same sample, and their records are told apart by this number.
    """
    samples = list(samples)
    total = Counter(s.id for s in samples)
    seen: Counter[str] = Counter()
    out: list[int | None] = []
    for sample in samples:
        seen[sample.id] += 1
        out.append(seen[sample.id] if total[sample.id] > 1 else None)
    return out


def _records(
    result: GradeResult | None,
    sample: SampleResult | None,
    link: Link,
    name: str,
    criteria: bool,
    threshold: float | None,
    reasons: bool,
    try_number: int | None = None,
) -> list[Evaluation]:
    ident: dict[str, Attribute] = {"tessera.sample_id": sample.id} if sample else {}
    if sample and try_number is not None:
        ident["tessera.try"] = try_number
    score = sample.score if sample is not None else result.score if result else None
    error = sample.error if sample is not None else None
    attributes = dict(ident)
    if result is not None:
        attributes.update(
            {
                "tessera.coverage": result.coverage,
                "tessera.gated": result.gated,
                "tessera.critical_unknown": result.critical_unknown,
                "tessera.truncated": result.truncated,
            }
        )
    if score is None:
        first = Evaluation(
            name,
            error="not_graded",
            explanation=error if reasons else None,
            link=link,
            attributes=attributes,
        )
    else:
        label = None if threshold is None else "pass" if score >= threshold else "fail"
        first = Evaluation(name, value=score, label=label, link=link, attributes=attributes)
    out = [first]
    if criteria and result is not None:
        out += [_criterion(r, link, name, reasons, ident) for r in result.criteria]
    return out


def _criterion(
    r: CriterionResult, link: Link, name: str, reasons: bool, ident: dict[str, Attribute]
) -> Evaluation:
    attributes: dict[str, Attribute] = {
        **ident,
        "tessera.criterion.verdict": r.verdict.value,
        "tessera.criterion.weight": r.weight,
        "tessera.criterion.critical": r.critical,
        "tessera.criterion.requirement": r.requirement,
    }
    if r.span is not None:
        attributes["tessera.steps"] = f"{r.span[0]}-{r.span[1]}"
    annotator: Literal["LLM", "CODE"] = "CODE" if r.attempts == 0 else "LLM"
    if r.verdict is Verdict.ERROR:
        text = r.error or ""
        kind = "check_error" if text.startswith("check raised") else "judge_error"
        # a judge that failed before any call, like a jury whose jurors all raised,
        # made no attempt either, so the kind of error says who it was
        return Evaluation(
            f"{name}.{r.id}",
            error=kind,
            explanation=text if reasons and text else None,
            link=link,
            annotator="CODE" if kind == "check_error" else "LLM",
            attributes=attributes,
        )
    label = "na" if r.verdict is Verdict.NA else "pass" if r.ok else "fail"
    return Evaluation(
        f"{name}.{r.id}",
        value=r.value,
        label=label,
        explanation=r.reason if reasons and r.reason else None,
        link=link,
        annotator=annotator,
        attributes=attributes,
    )


def _step_link(step: Step, trajectory: Trajectory) -> Link:
    found = link_of(step)
    if found.trace_id is None and found.span_id is not None:
        # a step that kept its span but not its trace sits in the run's trace
        return Link(link_of(trajectory).trace_id, found.span_id)
    return found


def step_evaluations(
    report: StepReport,
    trajectory: Trajectory,
    *,
    name: str = "tessera.step",
    reasons: bool = True,
) -> list[Evaluation]:
    """One record per span for the step labels of ``report``.

    One model call can give several steps from the same span, so the steps are
    put together by the span they came from. ``value`` is the share of labelled
    steps that were good, and ``label`` is ``bad`` when any of them was, ``good``
    otherwise. A span none of whose steps got a label has an ``error`` instead.
    """
    groups: dict[Link, list[StepVerdict]] = {}
    for verdict in report.verdicts:
        step = trajectory.steps[verdict.step - 1]
        groups.setdefault(_step_link(step, trajectory), []).append(verdict)
    out: list[Evaluation] = []
    for link, verdicts in groups.items():
        labelled = [v for v in verdicts if v.ok is not None]
        agents = {v.agent for v in verdicts}
        attributes: dict[str, Attribute] = {
            "tessera.steps": ",".join(str(v.step) for v in verdicts)
        }
        if len(agents) == 1 and None not in agents:
            attributes["tessera.agent"] = str(next(iter(agents)))
        if len(labelled) < len(verdicts):
            attributes["tessera.unlabelled"] = len(verdicts) - len(labelled)
        if not labelled:
            why = "; ".join(dict.fromkeys(v.error for v in verdicts if v.error))
            out.append(
                Evaluation(
                    name,
                    error="judge_error",
                    explanation=why if reasons and why else None,
                    link=link,
                    attributes=attributes,
                )
            )
            continue
        bad = [v for v in labelled if v.ok is False]
        why = "; ".join(v.reason for v in bad if v.reason)
        out.append(
            Evaluation(
                name,
                value=(len(labelled) - len(bad)) / len(labelled),
                label="bad" if bad else "good",
                explanation=why if reasons and why else None,
                link=link,
                attributes=attributes,
            )
        )
    return out


def blame_evaluation(
    blame: Blame,
    trajectory: Trajectory,
    *,
    name: str = "tessera.blame",
    reasons: bool = True,
) -> Evaluation | None:
    """A record on the span of the step ``blame`` names, None when it names none."""
    if blame.step is None:
        return None
    attributes: dict[str, Attribute] = {
        "tessera.blame.method": blame.method,
        "tessera.step": blame.step,
        "tessera.blame.guessed": blame.guessed,
    }
    if blame.agent:
        attributes["tessera.agent"] = blame.agent
    if blame.candidates:
        attributes["tessera.blame.candidates"] = ",".join(str(s) for s in blame.candidates)
    return Evaluation(
        name,
        value=1.0,
        label="decisive_mistake",
        explanation=blame.reason if reasons and blame.reason else None,
        link=_step_link(trajectory.steps[blame.step - 1], trajectory),
        attributes=attributes,
    )


def _any_value(value: Attribute) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        # otlp json writes 64 bit integers as strings
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _attribute_list(found: Mapping[str, Attribute]) -> list[dict[str, Any]]:
    return [
        {"key": key, "value": _any_value(value)}
        for key, value in found.items()
        # json has no way to write nan or infinity
        if not (isinstance(value, float) and not math.isfinite(value))
    ]


def to_otel(
    evals: Iterable[Evaluation],
    *,
    service_name: str = "tessera",
    time_unix_nano: int | None = None,
) -> dict[str, Any]:
    """One OTLP/JSON ``ExportLogsServiceRequest`` with an event per record.

    Each event is a log record named ``gen_ai.evaluation.result``, with the trace
    and span ids it links to. One without a span sits on its trace, and one
    without a trace is still valid but attached to nothing. Post it to a
    collector's ``/v1/logs`` or feed a file of them to its ``otlpjsonfile``
    receiver. ``time_unix_nano`` is the event time, now when not given.
    """
    from tessera import __version__

    when = str(time.time_ns() if time_unix_nano is None else time_unix_nano)
    records = []
    for ev in evals:
        found: dict[str, Attribute] = {"gen_ai.evaluation.name": ev.name}
        if ev.value is not None:
            found["gen_ai.evaluation.score.value"] = float(ev.value)
        if ev.label is not None:
            found["gen_ai.evaluation.score.label"] = ev.label
        if ev.explanation is not None:
            found["gen_ai.evaluation.explanation"] = ev.explanation
        if ev.error is not None:
            found["error.type"] = ev.error
        found.update(ev.attributes)
        record: dict[str, Any] = {"timeUnixNano": when, "eventName": EVENT_NAME}
        if ev.link.trace_id is not None:
            record["traceId"] = ev.link.trace_id
            if ev.link.span_id is not None:
                record["spanId"] = ev.link.span_id
        record["attributes"] = _attribute_list(found)
        records.append(record)
    resource = {"attributes": _attribute_list({"service.name": service_name})}
    scope = {"name": "tessera", "version": __version__}
    return {
        "resourceLogs": [
            {"resource": resource, "scopeLogs": [{"scope": scope, "logRecords": records}]}
        ]
    }


def _row(ev: Evaluation) -> tuple[str, int | None] | None:
    """The sample id a record came from, and its try when past the first, if any."""
    found = ev.attributes.get("tessera.sample_id")
    if found is None:
        return None
    n = ev.attributes.get("tessera.try")
    if isinstance(n, int) and not isinstance(n, bool) and n > 1:
        return str(found), n
    return str(found), None


def to_phoenix(evals: Iterable[Evaluation], *, identifier: str = "") -> list[dict[str, Any]]:
    """Phoenix span annotations, or trace annotations for records with no span.

    Post the ones with a ``span_id`` to ``/v1/span_annotations`` and the ones with
    a ``trace_id`` to ``/v1/trace_annotations``, each wrapped as ``{"data": [...]}``.
    Records with neither id are left out. Phoenix keeps one annotation per name,
    span and ``identifier``, so sending again replaces what was there.

    A sample's record is identified by its sample id, with ``#2``, ``#3`` and so
    on added for later tries of an id that repeats, so samples sharing a span or
    a trace keep their own annotations. ``identifier`` goes in front, followed by
    a ``:`` when there is a sample id too. Other records, step labels and blame,
    get ``identifier`` alone.
    """
    out: list[dict[str, Any]] = []
    for ev in evals:
        item: dict[str, Any] = {"name": ev.name, "annotator_kind": ev.annotator}
        if ev.link.span_id is not None:
            item["span_id"] = ev.link.span_id
        elif ev.link.trace_id is not None:
            item["trace_id"] = ev.link.trace_id
        else:
            continue
        metadata: dict[str, Any] = dict(ev.attributes)
        if ev.error is not None:
            metadata["error.type"] = ev.error
            item["result"] = {
                "label": "error",
                "score": None,
                "explanation": ev.explanation or ev.error,
            }
        else:
            item["result"] = {"label": ev.label, "score": ev.value, "explanation": ev.explanation}
        item["metadata"] = metadata
        row = _row(ev)
        if row is None:
            item["identifier"] = identifier
        else:
            own = row[0] if row[1] is None else f"{row[0]}#{row[1]}"
            item["identifier"] = f"{identifier}:{own}" if identifier else own
        out.append(item)
    return out


def to_langfuse(
    evals: Iterable[Evaluation],
    *,
    environment: str | None = None,
    timestamp: str | None = None,
) -> list[dict[str, Any]]:
    """Langfuse numeric scores, for records with a value and a trace.

    Records with no value, like N/A criteria, errors and samples that weren't
    graded, are left out, and so are records with no trace id. Each score's ``id``
    comes from its trace, span and name, and the sample id and try of a sample's
    record, so sending the same records again, with the same ``timestamp``,
    updates the scores rather than adding new ones, while samples on the same
    trace, and the tries of a repeated id, each keep their own.
    """
    out: list[dict[str, Any]] = []
    for ev in evals:
        if ev.value is None or ev.link.trace_id is None:
            continue
        key = f"{ev.link.trace_id}|{ev.link.span_id or ''}|{ev.name}"
        row = _row(ev)
        if row is not None:
            # json, so no sample id can pass for another and no key for an old one
            key = json.dumps([ev.link.trace_id, ev.link.span_id, ev.name, *row])
        item: dict[str, Any] = {
            "id": "tessera-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:32],
            "traceId": ev.link.trace_id,
        }
        if ev.link.span_id is not None:
            item["observationId"] = ev.link.span_id
        item.update({"name": ev.name, "value": float(ev.value), "dataType": "NUMERIC"})
        if ev.explanation is not None:
            item["comment"] = ev.explanation
        metadata: dict[str, Any] = dict(ev.attributes)
        if ev.label is not None:
            metadata["label"] = ev.label
        item["metadata"] = metadata
        if environment is not None:
            item["environment"] = environment
        if timestamp is not None:
            item["timestamp"] = timestamp
        out.append(item)
    return out


def dumps(record: Mapping[str, Any]) -> str:
    """``record`` as one line of compact JSON."""
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Write one record per line, replacing a plain file whole. Returns the count.

    A link, a device like ``/dev/stdout`` or a pipe is written through instead,
    as :meth:`~tessera.runner.Report.to_jsonl` does.
    """
    lines = [dumps(r) + "\n" for r in records]
    _write_lines(path, lines)
    return len(lines)
