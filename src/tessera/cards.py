"""Judge cards, how well a judge agrees with people on a rubric, kept in a file.

A card is made from a few dozen rows that people labelled. It says, criterion by
criterion, how often the judge agreed with them, and carries what corrects the
judge: a Platt scaler for graders that give probabilities, a cascade's thresholds,
and pairs of judge and human scores to correct a run's mean with.

``tessera calibrate`` makes one, ``tessera grade --card`` applies it and
``tessera report --card`` corrects a run's mean with it. Numbers that too few rows
back are left out as null, and every number comes with the count behind it.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Discriminator, Tag, field_serializer, field_validator

from tessera import manifest, requires, tokens
from tessera.errors import TesseraError
from tessera.graders.base import Grader, assemble, calibrated
from tessera.graders.cascade import Cascade, CascadeCalibration
from tessera.graders.decision import Decision
from tessera.graders.logprob import Logprob
from tessera.labels import Label, Labelled, load_labelled, resolve_labels
from tessera.metrics.agreement import cohen_kappa, spearman
from tessera.metrics.calibration import PlattScaler, brier, expected_calibration_error
from tessera.metrics.intervals import Interval, ppi_mean, wilson
from tessera.results import CriterionResult, GradeResult, Verdict
from tessera.rubric import Rubric
from tessera.runner import Report, SampleResult, evaluate
from tessera.scoring import ERROR_POLICIES, ErrorPolicy

FORMAT = 1
# below this many labelled answers a number says more about luck than about the
# judge, so the card leaves it null
MIN_KAPPA = 10
MIN_SPEARMAN = 10
MIN_CALIBRATION = 20
# the calibrated numbers score each answer with a scaler fitted on the other folds
FOLDS = 5
# how the card writes math.inf, which json can't hold
INF = "inf"
# settings that change how fast a run goes, not what it grades
_PACE = frozenset({"cache", "concurrency", "max_in_flight", "circuit_breaker"})


class Calibration(BaseModel):
    """Platt scaling fitted on the judge's probabilities against people's labels.

    ``a`` and ``b`` are fitted on all ``n`` answers. The ``before`` numbers score the
    judge's own probabilities, and the ``after`` ones score each answer with a scaler
    fitted on the other four fifths of the answers, so they show what the scaling
    does on answers it wasn't fitted on.
    """

    n: int
    a: float
    b: float
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float


class BinaryAgreement(BaseModel):
    """How a yes or no criterion's verdicts compare with people's labels.

    ``n`` counts the rows where both said yes or no. ``na`` counts the rows left out
    because the judge or the person said N/A, and ``errors`` those the judge gave no
    usable answer for. ``judge_yes`` and ``human_yes`` are how often each said met.
    """

    requirement: str
    n: int
    accuracy: float | None
    accuracy_ci: tuple[float, float] | None
    kappa: float | None
    judge_yes: float | None
    human_yes: float | None
    na: int
    errors: int
    calibration: Calibration | None = None


class ScaledAgreement(BaseModel):
    """How a scaled criterion's levels compare with people's.

    ``accuracy`` is how often the judge's level was within half a level of the
    person's, ``mae`` the mean distance in levels and ``spearman`` the rank
    correlation. ``judge_yes`` and ``human_yes`` read a level at or above the middle
    of the scale as met, as tessera's verdicts do.
    """

    requirement: str
    n: int
    accuracy: float | None
    accuracy_ci: tuple[float, float] | None
    mae: float | None
    spearman: float | None
    judge_yes: float | None
    human_yes: float | None
    na: int
    errors: int
    calibration: None = None


def _kind(value: Any) -> str:
    if isinstance(value, Mapping):
        return "scaled" if "mae" in value else "binary"
    return "scaled" if isinstance(value, ScaledAgreement) else "binary"


CriterionAgreement = Annotated[
    Annotated[BinaryAgreement, Tag("binary")] | Annotated[ScaledAgreement, Tag("scaled")],
    Discriminator(_kind),
]


class Overall(BaseModel):
    """Every yes or no criterion the judge answered, pooled. Checks are left out."""

    n: int
    accuracy: float | None
    accuracy_ci: tuple[float, float] | None
    kappa: float | None
    judge_yes: float | None
    human_yes: float | None
    calibration: Calibration | None = None


def _inf(value: Any) -> Any:
    return math.inf if value == INF else value


class CascadeSettings(BaseModel):
    """What :meth:`~tessera.Cascade.calibrate` chose on the card's rows.

    ``n`` is how many labelled yes or no answers the test ran on. A threshold or an
    ``abstain`` of ``"inf"`` is one the stage found none for, so all its answers move
    on, or with ``abstain`` none of the last stage's answers stand.
    """

    n: int
    thresholds: list[float]
    abstain: float | None
    alpha: float
    delta: float

    @field_validator("thresholds", mode="before")
    @classmethod
    def _read_thresholds(cls, value: Any) -> Any:
        return [_inf(v) for v in value] if isinstance(value, list) else value

    @field_validator("abstain", mode="before")
    @classmethod
    def _read_abstain(cls, value: Any) -> Any:
        return _inf(value)

    @field_serializer("thresholds")
    def _write_thresholds(self, value: list[float]) -> list[float | str]:
        return [INF if v == math.inf else v for v in value]

    @field_serializer("abstain")
    def _write_abstain(self, value: float | None) -> float | str | None:
        return INF if value == math.inf else value


class RubricInfo(BaseModel):
    fingerprint: str
    criteria: int
    source: str | None = None


class JudgeCard(BaseModel):
    """How well a judge, with its grader and prompts, agrees with people on a rubric.

    ``grader`` and ``judges`` describe what was measured as a manifest does, and are
    null when the card was made from results with nothing to say how they were
    graded. ``criteria`` holds a :class:`BinaryAgreement` or :class:`ScaledAgreement`
    per labelled criterion, and ``overall`` pools the yes or no ones. ``scores``
    pairs the judge's score with the person's for each row that had one.
    ``calibrated_scores`` holds the same pairs with the judge's answers put through
    the card's calibrator first, as a grader given it by :meth:`apply` scores them,
    and is null when the card has no calibrator.
    """

    format: int = FORMAT
    tessera: str
    created: str
    rubric: RubricInfo
    grader: dict[str, Any] | None = None
    judges: list[dict[str, Any]] | None = None
    prompts: str | None = None
    fence: str | None = None
    tokens: str | None = None
    samples: int
    criteria: dict[str, CriterionAgreement]
    overall: Overall
    cascade: CascadeSettings | None = None
    scores: list[tuple[float, float]] | None = None
    calibrated_scores: list[tuple[float, float]] | None = None

    @classmethod
    def load(cls, path: str | Path) -> JudgeCard:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not a judge card, {exc}") from exc
        if not isinstance(data, dict) or "criteria" not in data or "rubric" not in data:
            raise ValueError(f"{path} is not a judge card")
        found = data.get("format")
        if found != FORMAT:
            raise ValueError(
                f"{path} is a judge card of format {found!r}, and this tessera reads format "
                f"{FORMAT}"
            )
        return cls.model_validate(data)

    def save(self, path: str | Path) -> None:
        text = json.dumps(self.model_dump(mode="json"), indent=2)
        Path(path).write_text(text + "\n", encoding="utf-8")

    def calibrator(self) -> PlattScaler | None:
        """The Platt scaler fitted on every yes or no answer, None when there is none."""
        found = self.overall.calibration
        return None if found is None else PlattScaler(found.a, found.b)

    def cascade_settings(self) -> dict[str, Any] | None:
        """``threshold``, ``abstain`` and ``escalate_unscored`` for a :class:`~tessera.Cascade`.

        ``Cascade(stages, **card.cascade_settings())`` rebuilds the cascade the card
        measured. None when the card holds no thresholds.
        """
        if self.cascade is None:
            return None
        return {
            "threshold": tuple(self.cascade.thresholds),
            "abstain": self.cascade.abstain,
            "escalate_unscored": True,
        }

    def corrected_mean(
        self, scores: Sequence[float], level: float = 0.95, *, calibrated: bool = False
    ) -> Interval:
        """The mean people would give the samples behind ``scores``, from the judge's.

        ``scores`` are the judge's scores on a run. The card's pairs of judge and human
        scores correct their mean with :func:`~tessera.metrics.ppi_mean`. That holds
        only when the card's rows were drawn like the run's samples. With
        ``calibrated``, the run was graded with the card's calibrator, and the pairs in
        :attr:`calibrated_scores` correct it, so both sides come from the same scores.
        """
        if not self.scores:
            raise ValueError(
                "the card holds no scores from people, give the labelled rows a score from "
                "0 to 1 and calibrate again"
            )
        pairs = self.scores
        if calibrated:
            if not self.calibrated_scores:
                raise ValueError(
                    "the card holds no scores rescored with its calibrator, calibrate again"
                )
            pairs = self.calibrated_scores
        judge = [j for j, _ in pairs]
        human = [h for _, h in pairs]
        return ppi_mean(judge, human, list(scores), level=level)

    def agreement(self, criterion_id: str) -> BinaryAgreement | ScaledAgreement:
        """The numbers for one criterion, by id."""
        try:
            return self.criteria[criterion_id]
        except KeyError:
            raise KeyError(f"the card has no labels for criterion {criterion_id!r}") from None

    def check_rubric(self, rubric: Rubric, *, name: str = "the card") -> None:
        """Raise when ``rubric`` isn't the one the card was made for."""
        if rubric.fingerprint() != self.rubric.fingerprint:
            raise TesseraError(
                f"{name} was made for another rubric, so its numbers don't carry over. "
                "Calibrate again with this rubric, or leave the card out"
            )

    def apply(self, grader: Grader, *, name: str = "the card") -> list[str]:
        """Give ``grader`` what the card corrects it with, in place.

        A :class:`~tessera.Logprob` or :class:`~tessera.Decision` grader with no
        calibrator gets :meth:`calibrator`. A :class:`~tessera.Cascade` gets the
        card's thresholds and ``abstain`` with ``escalate_unscored=True``. Returns
        notes on what couldn't be applied.
        """
        notes: list[str] = []
        scaler = self.calibrator()
        if scaler is not None and isinstance(grader, (Logprob, Decision)):
            if grader.calibrator is None:
                grader.calibrator = scaler
        settings = self.cascade
        if settings is None:
            return notes
        if not isinstance(grader, Cascade):
            notes.append(
                f"{name} holds thresholds for a cascade, and this grader is "
                f"{type(grader).__name__}, so they are left out"
            )
        elif len(settings.thresholds) != len(grader.stages) - 1:
            notes.append(
                f"{name} holds thresholds for a cascade of {len(settings.thresholds) + 1} "
                f"stages, and this one has {len(grader.stages)}, so they are left out"
            )
        else:
            grader.thresholds = list(settings.thresholds)
            grader.abstain = settings.abstain
            grader.escalate_unscored = True
        return notes

    def differences(
        self,
        setup: Grader | Mapping[str, Any],
        *,
        name: str = "the card",
        run: str = "this run",
        early_exit: bool = False,
    ) -> list[str]:
        """Where ``setup`` differs from what the card measured, as plain notes.

        ``setup`` is a grader, or a run's manifest. The judges, the grader, the fence,
        the prompt templates and the token estimator are compared. How fast a run goes,
        its concurrency, cache and limits, isn't. A calibrator the card gave is not a
        difference either. ``early_exit`` says a grader will grade agent runs with
        ``early_exit=True``, which a manifest records and a grader can't say.
        """
        now = _setup_of(setup, early_exit)
        own = self.calibrator()
        notes: list[str] = []
        hold = ", so the card's numbers may not hold for it"
        if self.judges is not None and now["judges"] is not None:
            if _compared(self.judges) != _compared(now["judges"]):
                was, used = _names(self.judges), _names(now["judges"])
                if was == used:
                    notes.append(
                        f"{name} measured {_judge_word(self.judges)} {was} with other settings "
                        f"than {run} uses{hold}"
                    )
                else:
                    notes.append(
                        f"{name} measured {_judge_word(self.judges)} {was} and {run} uses "
                        f"{used}{hold}"
                    )
        if self.grader is not None and now["grader"] is not None:
            current = now["grader"]
            if own is not None and current.get("calibrator") == {
                "type": "PlattScaler",
                "a": own.a,
                "b": own.b,
            }:
                current = {k: v for k, v in current.items() if k != "calibrator"}
            if _compared(self.grader, judge=True) != _compared(current, judge=True):
                was_type, now_type = self.grader.get("type"), current.get("type")
                if was_type == now_type:
                    notes.append(
                        f"{name} measured the {was_type} grader with other settings than "
                        f"{run} uses{hold}"
                    )
                else:
                    notes.append(
                        f"{name} measured the {was_type} grader and {run} uses {now_type}{hold}"
                    )
        fenced = True
        if self.fence is not None and now["fence"] is not None and self.fence != now["fence"]:
            fenced = False
            notes.append(f"{name} measured fence {self.fence} and {run} uses {now['fence']}{hold}")
        if fenced and self.prompts is not None and now["prompts"] is not None:
            if not manifest.same_prompts(self.prompts, now["prompts"]):
                notes.append(
                    f"{name} was measured with other prompt templates than {run} uses, from "
                    f"another tessera say{hold}"
                )
        if self.tokens is not None and now["tokens"] is not None and self.tokens != now["tokens"]:
            notes.append(
                f"{name} measured the {self.tokens} token estimator and {run} uses "
                f"{now['tokens']}, so long responses may be cut in other places"
            )
        return notes

    def markdown(self) -> str:
        """The card's numbers as markdown, for a quick read."""
        return _markdown(self)


# describing what was measured


def _plain(value: Any, drop: frozenset[str] = frozenset({"cache"})) -> Any:
    """``value`` as json would give it back, with the keys in ``drop`` left out."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _plain(v, drop) for k, v in value.items() if k not in drop}
    if isinstance(value, (list, tuple)):
        return [_plain(v, drop) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _compared(value: Any, *, judge: bool = False) -> Any:
    # a pool counts as the model it pools, and a judge's server address says where its
    # replies came from, not who gave them, as merge sees it
    drop = _PACE | {"endpoint"}
    return _plain(manifest.as_replica(value), drop | {"judge"} if judge else drop)


def _leaves(grader: Grader) -> list[Grader]:
    """The graders at the bottom of a panel, each asking one judge."""
    for name in ("jurors", "stages", "debaters"):
        members = getattr(grader, name, None)
        if members is not None:
            return [leaf for member in members for leaf in _leaves(member)]
    return [grader]


def _judges_in(described: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The judges in a grader as a manifest describes it."""
    members = described.get("members")
    if isinstance(members, list):
        return [j for m in members if isinstance(m, Mapping) for j in _judges_in(m)]
    judge = described.get("judge")
    return [dict(judge)] if isinstance(judge, Mapping) else []


def describe(grader: Grader, *, early_exit: bool = False) -> dict[str, Any]:
    """The grader, judges, prompts, fence and token estimator, as a card records them.

    ``early_exit`` records that agent runs are graded with ``early_exit=True``, as a
    manifest does.
    """
    described = _plain(manifest.describe_grader(grader))
    if early_exit:
        described["early_exit"] = True
    return {
        "grader": described,
        "judges": [_plain(manifest.describe_judge(g.judge)) for g in _leaves(grader)],
        "prompts": manifest.prompts_fingerprint(fence=grader.fence),
        "fence": grader.fence,
        "tokens": tokens.estimator_name(),
    }


def from_manifest(found: Mapping[str, Any]) -> dict[str, Any]:
    """What :func:`describe` gives, read from a run's manifest."""
    grader = found.get("grader")
    described = _plain(grader) if isinstance(grader, Mapping) else None
    prompts = found.get("prompts")
    # a manifest says fence only when one was on, and before 0.4.1 every run used v1
    fence, used = found.get("fence", "plain"), found.get("tokens", "v1")
    return {
        "grader": described,
        "judges": _judges_in(described) if described is not None else None,
        "prompts": prompts if isinstance(prompts, str) else None,
        "fence": fence if isinstance(fence, str) else None,
        "tokens": used if isinstance(used, str) else None,
    }


def _setup_of(setup: Grader | Mapping[str, Any], early_exit: bool = False) -> dict[str, Any]:
    if isinstance(setup, Grader):
        return describe(setup, early_exit=early_exit)
    return from_manifest(setup)


def _names(judges: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join(str(j.get("model") or j.get("name") or j.get("type")) for j in judges)


def _judge_word(judges: Sequence[Any]) -> str:
    return "judge" if len(judges) == 1 else "judges"


# the numbers


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


@dataclass
class _Tally:
    """What the labelled rows of one criterion came to."""

    judge: list[bool] = field(default_factory=list)
    human: list[bool] = field(default_factory=list)
    probs: list[float] = field(default_factory=list)
    truth: list[bool] = field(default_factory=list)
    levels: list[tuple[float, float]] = field(default_factory=list)
    na: int = 0
    errors: int = 0


def _tally(
    rubric: Rubric,
    graded: Iterable[tuple[str, GradeResult | None]],
    labels: Mapping[str, Mapping[str, Label]],
) -> dict[str, _Tally]:
    """Line each labelled criterion up with the judge's answer, over every graded sample."""
    criteria = {c.id: c for c in rubric.criteria}
    out: dict[str, _Tally] = {}
    for sample, result in graded:
        marks = labels.get(sample)
        if not marks:
            continue
        found = {r.id: r for r in result.criteria} if result is not None else {}
        for cid, label in marks.items():
            criterion = criteria.get(cid)
            if criterion is None:
                continue
            tally = out.setdefault(cid, _Tally())
            answer = found.get(cid)
            if answer is None or answer.verdict is Verdict.ERROR:
                tally.errors += 1
            elif label is None or answer.verdict is Verdict.NA:
                tally.na += 1
            elif criterion.scale is not None:
                if answer.level is None or isinstance(label, bool):
                    tally.errors += 1
                else:
                    tally.levels.append((answer.level, float(label)))
            else:
                met = answer.verdict is Verdict.MET
                tally.judge.append(met)
                tally.human.append(bool(label))
                # checks aren't the judge, and a level is no probability
                if criterion.check is None and answer.value is not None and answer.level is None:
                    tally.probs.append(answer.value)
                    tally.truth.append(bool(label))
    # keep the rubric's order
    return {c.id: out[c.id] for c in rubric.criteria if c.id in out}


def _soft(tallies: Iterable[_Tally]) -> bool:
    """True when the judge gave probabilities, not only hard verdicts."""
    return any(0.0 < p < 1.0 for t in tallies for p in t.probs)


def _rate(
    judge: Sequence[bool], human: Sequence[bool]
) -> tuple[float | None, tuple[float, float] | None, float | None, float | None, float | None]:
    """Accuracy, its Wilson interval, kappa, and how often each side said yes."""
    n = len(judge)
    if not n:
        return None, None, None, None, None
    right = sum(j == h for j, h in zip(judge, human, strict=True))
    ci = wilson(right, n)
    kappa = _finite(cohen_kappa(list(judge), list(human))) if n >= MIN_KAPPA else None
    return right / n, (ci.low, ci.high), kappa, sum(judge) / n, sum(human) / n


def _calibration(probs: Sequence[float], truth: Sequence[bool]) -> Calibration | None:
    n = len(probs)
    if n < MIN_CALIBRATION or all(truth) or not any(truth):
        return None
    scaler = PlattScaler.fit(probs, truth)
    held = [0.0] * n
    for fold in range(FOLDS):
        train = [i for i in range(n) if i % FOLDS != fold]
        fitted = PlattScaler.fit([probs[i] for i in train], [truth[i] for i in train])
        for i in range(fold, n, FOLDS):
            held[i] = fitted(probs[i])
    return Calibration(
        n=n,
        a=scaler.a,
        b=scaler.b,
        ece_before=expected_calibration_error(probs, truth),
        ece_after=expected_calibration_error(held, truth),
        brier_before=brier(probs, truth),
        brier_after=brier(held, truth),
    )


def _binary(requirement: str, t: _Tally, calibrate: bool) -> BinaryAgreement:
    accuracy, ci, kappa, judge_yes, human_yes = _rate(t.judge, t.human)
    return BinaryAgreement(
        requirement=requirement,
        n=len(t.judge),
        accuracy=accuracy,
        accuracy_ci=ci,
        kappa=kappa,
        judge_yes=judge_yes,
        human_yes=human_yes,
        na=t.na,
        errors=t.errors,
        calibration=_calibration(t.probs, t.truth) if calibrate else None,
    )


def _scaled(requirement: str, low: int, high: int, t: _Tally) -> ScaledAgreement:
    n = len(t.levels)
    middle = (low + high) / 2
    accuracy = ci = mae = rank = judge_yes = human_yes = None
    if n:
        close = sum(abs(j - h) < 0.5 for j, h in t.levels)
        found = wilson(close, n)
        accuracy, ci = close / n, (found.low, found.high)
        mae = statistics.fmean(abs(j - h) for j, h in t.levels)
        judge_yes = sum(j >= middle for j, _ in t.levels) / n
        human_yes = sum(h >= middle for _, h in t.levels) / n
        if n >= MIN_SPEARMAN:
            rank = _finite(spearman([j for j, _ in t.levels], [h for _, h in t.levels]))
    return ScaledAgreement(
        requirement=requirement,
        n=n,
        accuracy=accuracy,
        accuracy_ci=ci,
        mae=mae,
        spearman=rank,
        judge_yes=judge_yes,
        human_yes=human_yes,
        na=t.na,
        errors=t.errors,
    )


def agreements(
    rubric: Rubric,
    graded: Iterable[tuple[str, GradeResult | None]],
    labels: Mapping[str, Mapping[str, Label]],
) -> tuple[dict[str, BinaryAgreement | ScaledAgreement], Overall]:
    """Per criterion and pooled agreement of ``graded`` with ``labels``.

    ``graded`` pairs a sample id with its grade, None for a sample that wasn't
    graded, and may name a sample more than once, as several runs of it would.
    ``labels`` holds labels already read against ``rubric``, by sample id.
    """
    tallies = _tally(rubric, graded, labels)
    calibrate = _soft(tallies.values())
    criteria = {c.id: c for c in rubric.criteria}
    out: dict[str, BinaryAgreement | ScaledAgreement] = {}
    pooled = _Tally()
    for cid, t in tallies.items():
        criterion = criteria[cid]
        if criterion.scale is not None:
            out[cid] = _scaled(criterion.requirement, criterion.scale.low, criterion.scale.high, t)
            continue
        out[cid] = _binary(criterion.requirement, t, calibrate and criterion.check is None)
        if criterion.check is None:
            pooled.judge += t.judge
            pooled.human += t.human
            pooled.probs += t.probs
            pooled.truth += t.truth
    accuracy, ci, kappa, judge_yes, human_yes = _rate(pooled.judge, pooled.human)
    overall = Overall(
        n=len(pooled.judge),
        accuracy=accuracy,
        accuracy_ci=ci,
        kappa=kappa,
        judge_yes=judge_yes,
        human_yes=human_yes,
        calibration=_calibration(pooled.probs, pooled.truth) if calibrate else None,
    )
    return out, overall


def _results(
    results: Mapping[str, SampleResult | GradeResult | None] | Report,
) -> dict[str, tuple[GradeResult | None, float | None]]:
    """Each sample's grade and score, by id."""
    if isinstance(results, Report):
        items: Iterable[tuple[str, SampleResult | GradeResult | None]] = [
            (s.id, s) for s in results.samples
        ]
        ids = [s.id for s in results.samples]
        if len(set(ids)) < len(ids):
            raise ValueError("ids repeat in the results, a card needs one result per labelled row")
    else:
        items = results.items()
    out: dict[str, tuple[GradeResult | None, float | None]] = {}
    for sample, found in items:
        if isinstance(found, SampleResult):
            out[str(sample)] = (found.result, found.score)
        elif isinstance(found, GradeResult):
            out[str(sample)] = (found, found.score)
        elif found is None:
            out[str(sample)] = (None, None)
        else:
            raise TypeError(f"the result for {sample!r} is a {type(found).__name__}")
    return out


def _rescored(
    rubric: Rubric, result: GradeResult, scaler: PlattScaler, on_error: ErrorPolicy
) -> float:
    """The score ``result`` would have had from a grader with ``scaler`` as its calibrator.

    Logprob and Decision map each answer they read from the judge's probabilities,
    the ones with a confidence, and score the rubric as every grader does. Checks,
    levels and verdicts read from text stay as they are.
    """
    criteria = {c.id: c for c in rubric.criteria}
    found: list[CriterionResult] = []
    for r in result.criteria:
        criterion = criteria.get(r.id)
        if criterion is not None and criterion.check is None and r.confidence is not None:
            r = calibrated(r, scaler)
        found.append(r)
    if requires.used(rubric):
        found = requires.apply(rubric, found)
    return assemble(found, on_error=on_error, sections=rubric.sections).score


def make_card(
    rubric: Rubric,
    results: Mapping[str, SampleResult | GradeResult | None] | Report,
    labels: Mapping[str, Mapping[str, Any]],
    *,
    scores: Mapping[str, float] | None = None,
    grader: Grader | None = None,
    cascade: CascadeCalibration | None = None,
    source: str | None = None,
    on_error: ErrorPolicy | None = None,
) -> JudgeCard:
    """A card from results already graded.

    ``results`` maps a sample id to its result, or is a :class:`~tessera.runner.Report`
    with one result per id. ``labels`` maps a sample id to ``{criterion: answer}``,
    the criterion named by id or text as in a labelled file. ``scores`` maps a sample
    id to the person's overall score from 0 to 1. ``grader`` is what graded the
    results, ``cascade`` what :meth:`~tessera.Cascade.calibrate` found for it, and
    ``source`` where the rubric came from. ``on_error`` is how the results scored a
    criterion left ungraded, the grader's own by default and ``"exclude"`` without
    one, and the card's ``calibrated_scores`` are scored the same way.

    A labelled sample with no result counts in each criterion's ``errors``. Without a
    grader, the card can't say what it measured, and :meth:`JudgeCard.differences`
    finds nothing to compare.
    """
    from tessera import __version__

    found = _results(results)
    read = resolve_labels(labels, rubric)
    human = {str(k): float(v) for k, v in (scores or {}).items()}
    for sample, value in human.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"sample {sample!r} has a score of {value}, scores go from 0 to 1")
    labelled = list(dict.fromkeys([*read, *human]))
    graded = [(s, found.get(s, (None, None))[0]) for s in labelled]
    criteria, overall = agreements(rubric, graded, read)
    pairs = [
        (score, human[s]) for s in human if (score := found.get(s, (None, None))[1]) is not None
    ]
    rescored: list[tuple[float, float]] = []
    fitted = overall.calibration
    if fitted is not None:
        scaler = PlattScaler(fitted.a, fitted.b)
        policy = on_error or getattr(grader, "on_error", None) or "exclude"
        if policy not in ERROR_POLICIES:
            raise ValueError(f"on_error should be one of {', '.join(ERROR_POLICIES)}")
        for s, value in human.items():
            result, score = found.get(s, (None, None))
            # the same rows as the plain pairs
            if result is not None and score is not None:
                rescored.append((_rescored(rubric, result, scaler, policy), value))
    settings = None
    if cascade is not None:
        settings = CascadeSettings(
            n=cascade.stages[0].total if cascade.stages else 0,
            thresholds=list(cascade.thresholds),
            abstain=cascade.abstain,
            alpha=cascade.alpha,
            delta=cascade.delta,
        )
    setup: dict[str, Any] = describe(grader) if grader is not None else {}
    return JudgeCard(
        tessera=__version__,
        created=manifest.now(),
        rubric=RubricInfo(
            fingerprint=rubric.fingerprint(), criteria=len(rubric.criteria), source=source
        ),
        grader=setup.get("grader"),
        judges=setup.get("judges"),
        prompts=setup.get("prompts"),
        fence=setup.get("fence"),
        tokens=setup.get("tokens"),
        samples=sum(1 for s in labelled if found.get(s, (None, None))[0] is not None),
        criteria=criteria,
        overall=overall,
        cascade=settings,
        scores=pairs or None,
        calibrated_scores=rescored or None,
    )


async def calibrate(
    rubric: Rubric,
    samples: Labelled | str | Path,
    grader: Grader,
    *,
    alpha: float | None = None,
    delta: float = 0.1,
    abstain: bool = False,
    parallel: int = 4,
    trajectory_key: str | None = None,
    early_exit: bool = False,
    source: str | None = None,
) -> JudgeCard:
    """Grade labelled rows with ``grader`` and make a card from them.

    ``samples`` is a labelled file, or what :func:`~tessera.labels.load_labelled` read
    from one. With ``alpha``, ``grader`` has to be a :class:`~tessera.Cascade`. Each
    stage then grades the rows on its own first, :meth:`~tessera.Cascade.calibrate`
    picks the thresholds with ``delta`` and ``abstain``, and the cascade it leaves
    grades the rows for the card. The cascade is changed in place. With
    ``early_exit`` the card records it with the grader, as a manifest does.
    """
    card, _ = await _calibrate(
        rubric,
        samples,
        grader,
        alpha=alpha,
        delta=delta,
        abstain=abstain,
        parallel=parallel,
        trajectory_key=trajectory_key,
        early_exit=early_exit,
        source=source,
    )
    return card


async def _calibrate(
    rubric: Rubric,
    samples: Labelled | str | Path,
    grader: Grader,
    *,
    alpha: float | None,
    delta: float,
    abstain: bool,
    parallel: int,
    trajectory_key: str | None,
    early_exit: bool,
    source: str | None,
) -> tuple[JudgeCard, Report]:
    """:func:`calibrate`, with the report of the grading the card was made from."""
    labelled = samples if isinstance(samples, Labelled) else load_labelled(samples, rubric)
    items = labelled.samples(trajectory_key)
    found: CascadeCalibration | None = None
    if alpha is not None:
        if not isinstance(grader, Cascade):
            raise ValueError("alpha picks a cascade's thresholds, so the grader has to be one")
        count = len(grader.stages) if abstain else len(grader.stages) - 1
        graded: list[dict[str, GradeResult]] = []
        for stage in grader.stages[:count]:
            report = await evaluate(
                items, stage, rubric=rubric, parallel=parallel, early_exit=early_exit
            )
            graded.append({s.id: s.result for s in report.samples if s.result is not None})
        # a sample a stage couldn't grade at all has nothing to test
        everywhere = set.intersection(*(set(g) for g in graded))
        scaled = {c.id for c in rubric.criteria if c.scale is not None}
        marks = {
            sample: {
                cid: None if label is None else bool(label)
                for cid, label in given.items()
                if cid not in scaled
            }
            for sample, given in labelled.labels.items()
            if sample in everywhere
        }
        found = grader.calibrate(graded, marks, alpha=alpha, delta=delta, abstain=abstain)
    report = await evaluate(items, grader, rubric=rubric, parallel=parallel, early_exit=early_exit)
    card = make_card(
        rubric,
        report,
        labelled.labels,
        scores=labelled.scores,
        grader=grader,
        cascade=found,
        source=source,
    )
    if early_exit and card.grader is not None:
        card = card.model_copy(update={"grader": {**card.grader, "early_exit": True}})
    return card, report


# markdown


def _num(value: float | None, digits: int = 2) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _span(ci: tuple[float, float] | None) -> str:
    return "" if ci is None else f"{ci[0]:.2f} to {ci[1]:.2f}"


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return [_row(header), _row(align), *(_row(r) for r in rows)]


def _markdown(card: JudgeCard) -> str:
    out = ["# Judge card", ""]
    source = f", rubric {card.rubric.source}" if card.rubric.source else ""
    out.append(
        f"{card.samples} labelled samples graded{source}. A number is left out where too "
        "few labels back it."
    )
    binary = {k: v for k, v in card.criteria.items() if isinstance(v, BinaryAgreement)}
    scaled = {k: v for k, v in card.criteria.items() if isinstance(v, ScaledAgreement)}
    if binary:
        header = [
            "criterion",
            "n",
            "accuracy",
            "95% CI",
            "kappa",
            "says yes",
            "people say yes",
            "n/a",
            "ungraded",
        ]
        rows = [
            [
                cid,
                str(a.n),
                _num(a.accuracy),
                _span(a.accuracy_ci),
                _num(a.kappa),
                _num(a.judge_yes),
                _num(a.human_yes),
                str(a.na),
                str(a.errors),
            ]
            for cid, a in binary.items()
        ]
        o = card.overall
        rows.append(
            [
                "all",
                str(o.n),
                _num(o.accuracy),
                _span(o.accuracy_ci),
                _num(o.kappa),
                _num(o.judge_yes),
                _num(o.human_yes),
                "",
                "",
            ]
        )
        out += ["", *_table(header, rows)]
    if scaled:
        header = ["scaled criterion", "n", "same level", "95% CI", "MAE", "Spearman", "n/a"]
        rows = [
            [
                cid,
                str(a.n),
                _num(a.accuracy),
                _span(a.accuracy_ci),
                _num(a.mae),
                _num(a.spearman),
                str(a.na),
            ]
            for cid, a in scaled.items()
        ]
        out += ["", *_table(header, rows)]
    fitted = [(cid, a.calibration) for cid, a in binary.items() if a.calibration is not None]
    if card.overall.calibration is not None:
        fitted.append(("all", card.overall.calibration))
    if fitted:
        header = [
            "calibration",
            "n",
            "a",
            "b",
            "ECE before",
            "ECE after",
            "Brier before",
            "Brier after",
        ]
        rows = [
            [
                cid,
                str(c.n),
                _num(c.a),
                _num(c.b),
                _num(c.ece_before, 3),
                _num(c.ece_after, 3),
                _num(c.brier_before, 3),
                _num(c.brier_after, 3),
            ]
            for cid, c in fitted
        ]
        out += ["", *_table(header, rows)]
    if card.cascade is not None:
        c = card.cascade
        shown = ", ".join("none" if t == math.inf else f"{t:g}" for t in c.thresholds)
        line = f"Cascade thresholds {shown} at alpha {c.alpha:g} and delta {c.delta:g}"
        if c.abstain is not None:
            line += ", abstain " + ("on everything" if c.abstain == math.inf else f"{c.abstain:g}")
        out += ["", f"{line}, tested on {c.n} labelled answers."]
    if card.scores:
        out += ["", f"{len(card.scores)} samples scored by people, for correcting a run's mean."]
    return "\n".join(out) + "\n"


def corrected_section(
    card: JudgeCard,
    runs: Mapping[str, Report],
    *,
    name: str = "the card",
    level: float = 0.95,
    calibrated: Iterable[str] = (),
) -> str:
    """A markdown section with each run's mean corrected by the card's scores.

    ``calibrated`` names the runs graded with the card's calibrator, which the pairs
    in :attr:`JudgeCard.calibrated_scores` correct.
    """
    chosen = set(calibrated)
    rescored = [run for run in runs if run in chosen]
    if not card.scores or len(card.scores) < 2:
        raise ValueError(
            f"{name} holds fewer than 2 samples scored by people, so it can't correct a mean. "
            "Give the labelled rows a score from 0 to 1 and calibrate again"
        )
    rows = []
    for run, report in runs.items():
        scored = report.scored
        if len(scored) < 2:
            rows.append([run, str(len(scored)), _num(report.mean if scored else None, 3), "", ""])
            continue
        found = card.corrected_mean(scored, level, calibrated=run in chosen)
        rows.append(
            [
                run,
                str(len(scored)),
                _num(report.mean, 3),
                _num(found.estimate, 3),
                f"{found.low:.3f} to {found.high:.3f}",
            ]
        )
    header = ["run", "graded", "judge mean", "corrected mean", f"{level:.0%} CI"]
    text = [
        "## Corrected by people's scores",
        "",
        f"{name} holds {len(card.scores)} samples that people scored next to the judge. "
        "Each run's mean is moved by how far the judge was off on those, by prediction "
        "powered inference. This assumes the labelled samples were drawn like the samples "
        "of each run and scored on the same 0 to 1 scale. When they weren't, the corrected "
        "mean is no better than the judge's.",
    ]
    if rescored:
        text[-1] += (
            f" For {', '.join(rescored)}, graded with the card's calibrator, the judge's "
            "scores on those samples are rescored with it first, so both sides of the "
            "correction come from the same scores."
        )
    text += ["", *_table(header, rows)]
    return "\n".join(text) + "\n"
