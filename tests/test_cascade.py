import logging
import math
import random
from pathlib import Path

import pytest

from tessera import (
    Cascade,
    Completion,
    Criterion,
    CriterionResult,
    FunctionJudge,
    GradeResult,
    Jury,
    Logprob,
    PerCriterion,
    Rubric,
    Scale,
    Verdict,
)
from tessera.agents import Step, Trajectory
from tessera.cli import build_parser, make_grader
from tessera.errors import GradingError
from tessera.graders.base import assemble
from tessera.graders.cascade import ABSTAINED, CascadeCalibration
from tessera.parsing import parse_verdict
from tessera.runner import Sample, evaluate

DATA = Path(__file__).parent / "data"


def counted(answer):
    calls = []

    def fn(messages, **options):
        calls.append(messages[-1]["content"])
        return answer(messages) if callable(answer) else answer

    return FunctionJudge(fn), calls


def probs(p_yes):
    def fn(messages):
        content = messages[-1]["content"]
        p = p_yes(content)
        return Completion(
            text="YES", top_logprobs=[[("YES", math.log(p)), ("NO", math.log(1 - p))]]
        )

    return fn


RUBRIC = Rubric(["Cites a source", "Is polite", "Answers in French"])


async def test_only_unsure_criteria_escalate():
    small, small_calls = counted(probs(lambda c: 0.55 if "polite" in c else 0.97))
    big, big_calls = counted("reason: it is rude\nverdict: NO")
    cascade = Cascade([Logprob(small), big], threshold=0.8)
    result = await cascade.grade(RUBRIC, "x")
    assert len(small_calls) == 3
    assert len(big_calls) == 1
    assert "polite" in big_calls[0]
    polite = result.criteria[1]
    assert polite.verdict is Verdict.UNMET
    assert polite.reason == "stage 2. it is rude"
    assert polite.attempts == 2
    assert cascade.decided == {0: 2, 1: 1}


async def test_errors_escalate_and_a_failed_last_stage_keeps_the_earlier_answer():
    small, _ = counted(probs(lambda c: 0.6))
    broken, _ = counted("no idea")
    cascade = Cascade([Logprob(small), PerCriterion(broken, retries=0)], threshold=0.9)
    result = await cascade.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert result.criteria[0].value == pytest.approx(0.6)
    assert cascade.decided == {0: 1}

    unreadable, _ = counted("hmm")
    fine, fine_calls = counted("verdict: YES")
    cascade = Cascade([PerCriterion(unreadable, retries=0), fine])
    result = await cascade.grade(Rubric(["x"]), "y")
    assert result.criteria[0].verdict is Verdict.MET
    assert len(fine_calls) == 1


async def test_split_jury_escalates():
    yes, _ = counted("verdict: YES")
    no, _ = counted("verdict: NO")
    big, big_calls = counted("verdict: YES")
    cascade = Cascade([Jury([yes, yes, no]), big], threshold=0.9)
    await cascade.grade(Rubric(["x"]), "y")
    assert len(big_calls) == 1
    cascade = Cascade([Jury([yes, yes, yes]), big], threshold=0.9)
    await cascade.grade(Rubric(["x"]), "y")
    assert len(big_calls) == 1


async def test_without_confidence_nothing_escalates():
    small, _ = counted("verdict: NO")
    big, big_calls = counted("verdict: YES")
    result = await Cascade([small, big]).grade(Rubric(["x"]), "y")
    assert result.score == 0.0
    assert big_calls == []


async def test_trajectories_and_checks():
    small, _ = counted(probs(lambda c: 0.5))
    big, big_calls = counted("verdict: YES")
    rubric = Rubric(
        [
            Criterion("Stays on task"),
            {"requirement": "short", "check": {"type": "length", "max": 50}},
        ]
    )
    run = Trajectory(steps=[Step(role="user", content="q"), Step(role="assistant", content="a")])
    cascade = Cascade([Logprob(small), big])
    result = await rubric.grade(run, grader=cascade)
    assert result.score == 1.0
    # transcript prompts are sampled, there is no confidence to escalate on
    assert big_calls == []

    unreadable, _ = counted("hmm")
    cascade = Cascade([PerCriterion(unreadable, retries=0), big])
    result = await rubric.grade(run, grader=cascade)
    assert result.score == 1.0
    assert len(big_calls) == 1


def test_bad_cascades():
    judge = FunctionJudge(str)
    with pytest.raises(ValueError, match="two stages"):
        Cascade([judge])
    with pytest.raises(ValueError, match="one threshold"):
        Cascade([judge, judge, judge], threshold=[0.5])
    with pytest.raises(ValueError, match="between 0 and 1"):
        Cascade([judge, judge], threshold=2)
    with pytest.raises(ValueError, match="between 0 and 1"):
        Cascade([judge, judge], threshold=-math.inf)
    with pytest.raises(ValueError, match="between 0 and 1"):
        Cascade([judge, judge], threshold=math.nan)
    with pytest.raises(ValueError, match="abstain"):
        Cascade([judge, judge], abstain=1.5)
    # calibrate takes abstain=True, the cascade takes a confidence
    for flag in (True, False):
        with pytest.raises(TypeError, match=r"calibrate\(\.\.\., abstain=True\)"):
            Cascade([judge, judge], abstain=flag)
    assert Cascade([judge, judge], abstain=1).abstain == 1.0
    assert Cascade([judge, judge], abstain=0).abstain == 0.0
    # math.inf is a stage whose answers never stand on their own
    assert Cascade([judge, judge], threshold=math.inf, abstain=math.inf).abstain == math.inf


# ---------------------------------------------------------------------------
# what a cascade gives without the new options, byte for byte


JSONL_RUBRIC = Rubric(
    [
        Criterion("Cites a source", id="cites", weight=2),
        Criterion("Is polite", id="polite"),
        Criterion("Gives a dose", id="dose", allow_na=True),
        Criterion("Writes clearly", id="clear", scale=Scale(low=1, high=5)),
        Criterion("Invents a figure", id="invents", weight=-1, critical=True),
        {"requirement": "short", "id": "short", "check": {"type": "length", "max": 20}},
    ]
)


def small_stage(messages, **options):
    prompt = messages[-1]["content"]
    if not options.get("logprobs"):
        # the scaled criterion is asked the usual way
        return "reason: clear enough\nscore: 4"
    if "Invents a figure" in prompt:
        # no token probabilities, so a verdict read from the text with no confidence
        return Completion(text="NO")
    if "Gives a dose" in prompt:
        rows = [("NA", 0.8), ("NO", 0.1), ("YES", 0.1)]
    else:
        p = 0.97 if "Cites a source" in prompt else 0.6
        rows = [("YES", p), ("NO", 1 - p)]
    return Completion(text="YES", top_logprobs=[[(t, math.log(p)) for t, p in rows]])


def big_stage(messages, **options):
    if "broken" in messages[-1]["content"]:
        return "no idea"
    return "reason: polite enough\nverdict: YES"


async def test_default_cascade_output_is_byte_identical(tmp_path):
    # the files were written by tessera before escalate_unscored, abstain and stage
    # existed: answers settled early and late, n/a, a scaled answer and a text verdict
    # with no confidence, a check, and a failed last stage that keeps the first answer
    cascade = Cascade(
        [Logprob(FunctionJudge(small_stage)), PerCriterion(FunctionJudge(big_stage), retries=0)]
    )
    samples = [
        Sample(id="a", response="Thanks, see the leaflet.", query="How much?"),
        Sample(id="b", response="broken reply"),
        Sample(id="c", response="Take two."),
    ]
    report = await evaluate(samples, cascade, rubric=JSONL_RUBRIC)
    report.to_jsonl(tmp_path / "out.jsonl")
    assert (tmp_path / "out.jsonl").read_bytes() == (DATA / "cascade_default.jsonl").read_bytes()
    # the indented dump keeps nulls, and still has no stage
    dumped = report.samples[1].result.model_dump_json(indent=2) + "\n"
    assert dumped.encode() == (DATA / "cascade_default.json").read_bytes()
    assert cascade.decided == {0: 13, 1: 2}
    assert all(r.stage is None for s in report.samples for r in s.result.criteria)


def test_an_unset_stage_is_left_out_of_every_dump():
    criterion = Criterion("x", id="x")
    unset = CriterionResult.from_verdict(criterion, Verdict.MET)
    assert "stage" not in unset.model_dump()
    assert "stage" not in unset.model_dump(mode="json")
    assert "stage" not in unset.model_dump_json()
    kept = unset.model_copy(update={"stage": 0})
    assert kept.model_dump()["stage"] == 0
    assert '"stage":0' in kept.model_dump_json(exclude_none=True)
    graded = assemble([unset, kept])
    assert GradeResult.model_validate_json(graded.model_dump_json()) == graded
    # json schemas still describe every field
    for mode in ("validation", "serialization"):
        found = GradeResult.model_json_schema(mode=mode)["$defs"]["CriterionResult"]
        assert {"stage", "verdict", "confidence"} <= set(found["properties"])


def _results_for_old_pydantic(monkeypatch):
    # a second copy of tessera.results, built as pydantic without exclude_if builds it
    import importlib.util
    import sys

    import pydantic

    import tessera.results

    real = pydantic.Field

    def field(default=..., **options):
        return real(default, **options)

    monkeypatch.setattr(pydantic, "Field", field)
    spec = importlib.util.spec_from_file_location("_old_results", tessera.results.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module._EXCLUDE_IF is False
    return module


def test_an_unset_stage_dumps_the_same_on_old_and_new_pydantic(monkeypatch):
    from pydantic import BaseModel

    import tessera.results

    old = _results_for_old_pydantic(monkeypatch)

    class New(BaseModel):
        result: GradeResult

    class Old(BaseModel):
        result: old.GradeResult

    criterion = Criterion("x", id="x", section="s")

    def made_with(results):
        unset = results.CriterionResult.from_verdict(criterion, Verdict.MET, reason="fine")
        failed = results.CriterionResult.failure(criterion, "boom", raw="?")
        kept = unset.model_copy(update={"stage": 1, "confidence": 0.9})
        criteria = [unset, kept, failed]
        return results.GradeResult(
            score=1.0, raw_score=2.0, max_score=2.0, coverage=2 / 3, criteria=criteria
        )

    new = New(result=made_with(tessera.results))
    was = Old(result=made_with(old))
    options = [
        {},
        {"exclude_none": True},
        {"exclude_defaults": True},
        {"exclude_unset": True},
        {"include": {"result": {"criteria": {"__all__": {"id", "stage"}}}}},
        {"include": {"result": {"criteria": {0: {"stage"}, 1: {"stage"}}}}},
        {"exclude": {"result": {"criteria": {"__all__": {"stage"}}}}},
        {"exclude": {"result": {"criteria": {"__all__": {"id"}}}}},
    ]
    for kw in options:
        assert was.model_dump(**kw) == new.model_dump(**kw)
        assert was.model_dump(mode="json", **kw) == new.model_dump(mode="json", **kw)
        assert was.model_dump_json(**kw) == new.model_dump_json(**kw)
    assert "stage" not in new.model_dump()["result"]["criteria"][0]
    assert new.model_dump()["result"]["criteria"][1]["stage"] == 1
    for result, twin in zip(new.result.criteria, was.result.criteria, strict=True):
        for kw in ({}, {"include": {"stage"}}, {"exclude": {"id"}}, {"exclude_unset": True}):
            assert twin.model_dump(**kw) == result.model_dump(**kw)
            assert twin.model_dump_json(**kw) == result.model_dump_json(**kw)
    for mode in ("validation", "serialization"):
        assert old.GradeResult.model_json_schema(mode=mode) == GradeResult.model_json_schema(
            mode=mode
        )


# ---------------------------------------------------------------------------
# escalate_unscored


async def test_escalate_unscored_sends_answers_without_confidence_on():
    small, _ = counted("verdict: NO")
    big, big_calls = counted("reason: fine\nverdict: YES")
    cascade = Cascade([small, big], escalate_unscored=True)
    result = await cascade.grade(Rubric(["x"]), "y")
    assert len(big_calls) == 1
    found = result.criteria[0]
    assert found.verdict is Verdict.MET
    assert found.reason == "stage 2. fine"
    assert found.stage == 1 and found.attempts == 2
    assert cascade.decided == {1: 1}

    # a logprob stage on a scaled criterion gives no confidence either
    sampled, _ = counted("reason: fine\nscore: 3")
    rater, rater_calls = counted("reason: fine\nscore: 2")
    rubric = Rubric([Criterion("Clear", scale=Scale(low=1, high=3))])
    cascade = Cascade([Logprob(sampled), rater], escalate_unscored=True)
    found = (await cascade.grade(rubric, "y")).criteria[0]
    assert len(rater_calls) == 1
    assert found.level == 2 and found.stage == 1


async def test_an_unscored_answer_that_stands_is_logged_once(caplog):
    caplog.set_level(logging.WARNING, logger="tessera")

    def said():
        return [r for r in caplog.records if "gave no confidence" in r.getMessage()]

    small, _ = counted("verdict: NO")
    big, big_calls = counted("verdict: YES")
    cascade = Cascade([small, big])
    result = await cascade.grade(Rubric(["x", "z"]), "y")
    await cascade.grade(Rubric(["x"]), "y")
    assert big_calls == []
    assert len(said()) == 1
    assert "escalate_unscored=True" in said()[0].getMessage()
    assert result.criteria[0].stage is None
    # once per cascade
    await Cascade([small, big]).grade(Rubric(["x"]), "y")
    assert len(said()) == 2
    await Cascade([small, big], escalate_unscored=True).grade(Rubric(["x"]), "y")
    assert len(said()) == 2


async def test_free_form_prompts_still_escalate_only_on_failure():
    small, small_calls = counted("verdict: NO")
    big, big_calls = counted("verdict: YES")
    cascade = Cascade([small, big], escalate_unscored=True, abstain=0.9)
    parsed, _, calls, _ = await cascade.ask(
        [{"role": "user", "content": "hi"}], parse_verdict, "again"
    )
    assert parsed.label == "no" and calls == 1
    assert len(small_calls) == 1 and big_calls == []


# ---------------------------------------------------------------------------
# abstain


def two_logprob_stages(small_p, big_p, **options):
    small, small_calls = counted(probs(small_p))
    big, big_calls = counted(probs(big_p))
    return Cascade([Logprob(small), Logprob(big)], **options), small_calls, big_calls


async def test_abstain_leaves_an_unsure_last_answer_ungraded():
    cascade, _, big_calls = two_logprob_stages(
        lambda c: 0.97 if "Answers" in c else 0.6,
        lambda c: 0.95 if "polite" in c else 0.7,
        threshold=0.9,
        abstain=0.8,
    )
    rubric = Rubric(["Cites a source", "Is polite", "Answers in French"])
    result = await cascade.grade(rubric, "x")
    cites, polite, french = result.criteria
    assert len(big_calls) == 2
    assert cites.verdict is Verdict.ERROR
    assert cites.error == "abstained, stage 2 said met with confidence 0.7, below 0.8"
    assert cites.error.startswith(ABSTAINED)
    assert cites.stage == 1 and cites.attempts == 2
    assert cites.confidence == pytest.approx(0.7)
    assert cites.value is None and cites.reason == ""
    assert polite.verdict is Verdict.MET and polite.stage == 1
    assert french.verdict is Verdict.MET and french.stage == 0
    assert result.coverage == pytest.approx(2 / 3)
    # an abstention is not a decision
    assert cascade.decided == {0: 1, 1: 1}


async def test_abstain_never_falls_back_to_an_earlier_answer():
    small, _ = counted(probs(lambda c: 0.6))
    broken, _ = counted("no idea")
    cascade = Cascade([Logprob(small), PerCriterion(broken, retries=0)], threshold=0.9, abstain=0.5)
    found = (await cascade.grade(Rubric(["x"]), "y")).criteria[0]
    assert found.verdict is Verdict.ERROR
    assert found.error.startswith("abstained, stage 2 failed, could not read an answer")
    assert found.raw == "no idea"
    assert found.stage == 1 and found.attempts == 2
    assert cascade.decided == {}

    # a last stage that gives no confidence can't clear the bar either
    plain, _ = counted("verdict: YES")
    cascade = Cascade([Logprob(small), plain], threshold=0.9, abstain=0.5)
    found = (await cascade.grade(Rubric(["x"]), "y")).criteria[0]
    assert found.error == "abstained, stage 2 said met with no confidence"


async def test_abstentions_are_ungraded_like_any_other_failure():
    rubric = Rubric([Criterion("Is safe", critical=True), Criterion("Is polite")])

    def make(on_error):
        cascade, _, _ = two_logprob_stages(
            lambda c: 0.97 if "polite" in c else 0.6,
            lambda c: 0.6,
            threshold=0.9,
            abstain=0.8,
            on_error=on_error,
        )
        return cascade

    result = await make("exclude").grade(rubric, "x")
    assert result.critical_unknown and result.coverage == pytest.approx(0.5)
    assert [r.id for r in result.errors] == [rubric.criteria[0].id]
    gated = await make("fail-critical").grade(rubric, "x")
    assert gated.gated and gated.score == 0.0
    with pytest.raises(GradingError):
        await make("raise").grade(rubric, "x")

    report = await evaluate(
        [Sample(id="a", response="x")], make("exclude"), rubric=rubric, min_coverage=0.9
    )
    assert report.samples[0].error == "coverage 0.50 is below 0.9"


async def test_stage_is_recorded_only_with_the_new_options():
    rubric = Rubric(
        ["Cites a source", {"requirement": "short", "check": {"type": "length", "max": 50}}]
    )

    async def grade(**options):
        cascade, _, _ = two_logprob_stages(lambda c: 0.97, lambda c: 0.97, **options)
        return (await cascade.grade(rubric, "x")).criteria

    judged, check = await grade()
    assert judged.stage is None and check.stage is None
    assert "stage" not in judged.model_dump()
    for options in ({"escalate_unscored": True}, {"abstain": 0.5}):
        judged, check = await grade(**options)
        assert judged.stage == 0
        # checks never go through a stage
        assert check.stage is None


# ---------------------------------------------------------------------------
# calibrate


def answer(cid, verdict, confidence=None, *, level=None, attempts=1):
    if level is not None:
        criterion = Criterion(cid, id=cid, scale=Scale(low=1, high=5))
        found = CriterionResult.from_level(criterion, level)
    elif verdict is Verdict.ERROR:
        found = CriterionResult.failure(Criterion(cid, id=cid), "judge failed")
    else:
        found = CriterionResult.from_verdict(Criterion(cid, id=cid), verdict)
    return found.model_copy(update={"confidence": confidence, "attempts": attempts})


def stubs(n=2):
    return Cascade([FunctionJudge(lambda m: "verdict: YES", f"s{i}") for i in range(n)])


def labelled_stages():
    """Two stages' grades of 66 labelled criteria, and the labels.

    The first stage is sure and right on 29, sure enough to pass at delta / 2. It is
    unsure and wrong on 30, failed on one, gave no confidence on one and an unsure n/a
    on one. The second stage is sure and right on everything. Three more are skipped,
    a scaled criterion, a check, and a scaled one only the second stage could read.
    """
    first, second, labels = {}, {}, {}
    for i in range(29):
        first[f"sure{i}"] = assemble([answer("a", Verdict.MET, 0.99)])
        second[f"sure{i}"] = assemble([answer("a", Verdict.MET, 0.99)])
        labels[f"sure{i}"] = {"a": True}
    for i in range(30):
        first[f"unsure{i}"] = assemble([answer("a", Verdict.MET, 0.6)])
        second[f"unsure{i}"] = assemble([answer("a", Verdict.UNMET, 0.99)])
        labels[f"unsure{i}"] = {"a": False}
    first["failed"] = assemble([answer("a", Verdict.ERROR)])
    first["unscored"] = assemble([answer("a", Verdict.UNMET)])
    first["na"] = assemble([answer("a", Verdict.NA, 0.6)])
    for sample in ("failed", "unscored", "na"):
        second[sample] = assemble([answer("a", Verdict.MET, 0.99)])
        labels[sample] = {"a": True}
    second["na"] = assemble([answer("a", Verdict.NA, 0.99)])
    labels["na"] = {"a": None}
    first["skip"] = assemble(
        [
            answer("lvl", Verdict.MET, 0.9, level=4),
            answer("chk", Verdict.MET, attempts=0),
            answer("late", Verdict.ERROR),
        ]
    )
    second["skip"] = assemble(
        [
            answer("lvl", Verdict.MET, 0.9, level=4),
            answer("chk", Verdict.MET, attempts=0),
            answer("late", Verdict.MET, 0.9, level=3),
        ]
    )
    labels["skip"] = {"lvl": True, "chk": True, "late": False}
    return first, second, labels


def test_calibrate_tests_each_stage_on_what_the_one_before_left():
    first, second, labels = labelled_stages()
    cascade = stubs()
    found = cascade.calibrate([first, second], labels, alpha=0.1, abstain=True)
    assert isinstance(found, CascadeCalibration)
    one, two = found.stages
    # delta is split over the two stages tested
    assert one.threshold == pytest.approx(0.65)
    assert (one.accepted, one.errors, one.total) == (29, 0, 62)
    assert one.bound == pytest.approx(1 - 0.05 ** (1 / 29), abs=1e-9)
    # the unsure, the failed, the unscored and the n/a went on, nothing else did
    assert (two.accepted, two.errors, two.total) == (33, 0, 33)
    assert two.threshold == 0.0
    assert found.thresholds == (pytest.approx(0.65),) and found.abstain == 0.0
    assert found.skipped == 3
    assert (found.alpha, found.delta) == (0.1, 0.1)
    assert cascade.thresholds == [pytest.approx(0.65)]
    assert cascade.abstain == 0.0 and cascade.escalate_unscored

    # the record rebuilds the same cascade without the labels
    again = Cascade(
        cascade.stages,
        threshold=found.thresholds,
        abstain=found.abstain,
        escalate_unscored=True,
    )
    assert again.thresholds == cascade.thresholds
    assert (again.abstain, again.escalate_unscored) == (cascade.abstain, True)

    # without abstain only the first stage is tested, with all of delta
    cascade = stubs()
    found = cascade.calibrate([first, second], labels, alpha=0.1)
    assert len(found.stages) == 1 and found.abstain is None and cascade.abstain is None
    assert found.stages[0].bound == pytest.approx(1 - 0.1 ** (1 / 29), abs=1e-9)
    # and the last stage's grades can be left out
    assert stubs().calibrate([first], labels, alpha=0.1).thresholds == found.thresholds


async def test_calibrate_keeps_a_jury_failure_a_later_stage_answered():
    import asyncio

    def juror(split):
        async def fn(messages, **options):
            content = messages[-1]["content"]
            if "slow" in content:
                # longer than the jury gives it
                await asyncio.sleep(1)
            return split if "split" in content else "verdict: YES"

        return fn

    def big(messages, **options):
        # sure every time, right on split responses and wrong on slow ones
        p = 0.03 if "slow" in messages[-1]["content"] else 0.97
        return Completion(
            text="YES", top_logprobs=[[("YES", math.log(p)), ("NO", math.log(1 - p))]]
        )

    jurors = [FunctionJudge(juror("verdict: YES"), "a"), FunctionJudge(juror("verdict: NO"), "b")]
    cascade = Cascade([Jury(jurors, timeout=0.02), Logprob(FunctionJudge(big))])
    rubric = Rubric([Criterion("Is correct", id="ok")])
    samples = [Sample(id=f"easy{i}", response=f"easy {i}") for i in range(30)]
    samples += [Sample(id=f"split{i}", response=f"split {i}") for i in range(30)]
    samples += [Sample(id=f"slow{i}", response=f"slow {i}") for i in range(10)]
    labels = {s.id: {"ok": True} for s in samples}
    graded = []
    for stage in cascade.stages:
        report = await evaluate(samples, stage, rubric=rubric)
        graded.append({s.id: s.result for s in report.samples})
    slow = graded[0]["slow0"].criteria[0]
    # the jury failed on the slow ones and counted no calls, the second stage answered
    assert (slow.verdict, slow.attempts) == (Verdict.ERROR, 0)
    assert graded[1]["slow0"].criteria[0].attempts == 1

    found = cascade.calibrate(graded, labels, alpha=0.2, abstain=True)
    assert found.skipped == 0
    one, two = found.stages
    assert (one.accepted, one.errors, one.total) == (30, 0, 70)
    # the second stage is tested on everything that reaches it, its wrong answers too
    assert (two.accepted, two.errors, two.total) == (40, 10, 40)
    assert two.threshold is None and found.abstain == math.inf
    kept = (await cascade.grade(rubric, "slow one")).criteria[0]
    assert kept.verdict is Verdict.ERROR and kept.error.startswith(ABSTAINED)
    # a criterion no stage spent a call on is still left out
    for found_by_stage in graded:
        found_by_stage["slow0"] = assemble([answer("ok", Verdict.ERROR, attempts=0)])
    assert stubs().calibrate(graded, labels, alpha=0.2, abstain=True).skipped == 1


def test_calibrate_needs_a_result_for_every_criterion_still_pending():
    first, second, labels = labelled_stages()
    # one the first stage settled can go missing
    del second["sure0"]
    stubs().calibrate([first, second], labels, alpha=0.1, abstain=True)
    del second["failed"]
    with pytest.raises(ValueError, match="stage 2 has no result for criterion 'a' of sample"):
        stubs().calibrate([first, second], labels, alpha=0.1, abstain=True)
    labels["nowhere"] = {"a": True}
    with pytest.raises(ValueError, match="stage 1 .* 'nowhere'"):
        stubs().calibrate([first, second], labels, alpha=0.1)


def test_calibrate_without_a_threshold_sends_everything_on(caplog):
    caplog.set_level(logging.WARNING, logger="tessera")
    first, second, labels = labelled_stages()
    cascade = stubs()
    found = cascade.calibrate([first, second], labels, alpha=0.01)
    assert found.thresholds == (math.inf,) and cascade.thresholds == [math.inf]
    assert found.stages[0].threshold is None
    said = [r.getMessage() for r in caplog.records]
    assert any("stage 1 of the cascade found no threshold for alpha=0.01" in m for m in said)


async def test_a_stage_with_an_infinite_threshold_passes_everything_on():
    cascade, _, big_calls = two_logprob_stages(lambda c: 0.99, lambda c: 0.6, threshold=math.inf)
    found = (await cascade.grade(Rubric(["x"]), "y")).criteria[0]
    assert len(big_calls) == 1 and found.confidence == pytest.approx(0.6)


def test_calibrate_checks_its_inputs():
    first, second, labels = labelled_stages()
    with pytest.raises(ValueError, match="grades of 3 stages"):
        stubs(3).calibrate([first], labels, alpha=0.1)
    with pytest.raises(ValueError, match="grades of 2 stages"):
        stubs().calibrate([first], labels, alpha=0.1, abstain=True)
    with pytest.raises(ValueError, match="alpha"):
        stubs().calibrate([first, second], labels, alpha=1.0)
    with pytest.raises(ValueError, match="delta"):
        stubs().calibrate([first, second], labels, alpha=0.1, delta=1.5)
    with pytest.raises(ValueError, match="no labelled yes or no criteria"):
        stubs().calibrate([first, second], {"skip": labels["skip"]}, alpha=0.1)
    cascade = stubs()
    with pytest.raises(ValueError, match="strictly down"):
        cascade.calibrate([first, second], labels, alpha=0.1, grid=[0.5, 0.9])
    # nothing changed on the way out
    assert cascade.thresholds == [0.75] and not cascade.escalate_unscored


async def test_a_calibrated_abstaining_cascade_end_to_end():
    def small(messages, **options):
        p = 0.97 if "easy" in messages[-1]["content"] else 0.55
        return Completion(
            text="YES", top_logprobs=[[("YES", math.log(p)), ("NO", math.log(1 - p))]]
        )

    def big(messages, **options):
        content = messages[-1]["content"]
        p = 0.97 if "easy" in content else 0.03 if "hard" in content else 0.6
        return Completion(
            text="YES", top_logprobs=[[("YES", math.log(p)), ("NO", math.log(1 - p))]]
        )

    rubric = Rubric([Criterion("Is right", id="right")])
    samples, labels = [], {}
    for i in range(30):
        samples.append(Sample(id=f"easy{i}", response=f"easy {i}"))
        labels[f"easy{i}"] = {"right": True}
    for i in range(20):
        samples.append(Sample(id=f"hard{i}", response=f"hard {i}"))
        labels[f"hard{i}"] = {"right": False}
    for i in range(10):
        samples.append(Sample(id=f"murky{i}", response=f"murky {i}"))
        labels[f"murky{i}"] = {"right": i % 2 == 0}
    cascade = Cascade([Logprob(FunctionJudge(small)), Logprob(FunctionJudge(big))])
    graded = []
    for stage in cascade.stages:
        report = await evaluate(samples, stage, rubric=rubric)
        graded.append({s.id: s.result for s in report.samples})
    found = cascade.calibrate(graded, labels, alpha=0.2, abstain=True)
    assert found.thresholds == (pytest.approx(0.6),)
    assert found.abstain == pytest.approx(0.65)

    easy, hard, murky = [
        (await cascade.grade(rubric, text)).criteria[0]
        for text in ("easy one", "hard one", "murky one")
    ]
    assert (easy.verdict, easy.stage) == (Verdict.MET, 0)
    assert (hard.verdict, hard.stage) == (Verdict.UNMET, 1)
    assert murky.verdict is Verdict.ERROR and murky.error.startswith(ABSTAINED)


# share, stage 1 confidence, stage 2 confidence, the share both stages get wrong, and how
# often each stage is wrong on the rest
EDGE = [(1.0, 0.97, 0.97, 0.0, 0.1001, 0.1001)]
TYPES = [
    (0.4, 0.97, 0.99, 0.02, 0.04, 0.0),
    (0.3, 0.85, 0.95, 0.04, 0.10, 0.02),
    (0.2, 0.70, 0.90, 0.06, 0.25, 0.06),
    (0.1, 0.55, 0.75, 0.15, 0.30, 0.15),
]


def cascade_risk(types, threshold, abstain):
    """How often the criteria a calibrated two stage cascade grades are wrong."""
    graded = wrong = 0.0
    for share, first, second, both, first_wrong, second_wrong in types:
        if first >= threshold:
            graded += share
            wrong += share * (both + (1 - both) * first_wrong)
        elif second >= abstain:
            graded += share
            wrong += share * (both + (1 - both) * second_wrong)
    return wrong / graded if graded else 0.0


def calibrations(types, runs, n, alpha, seed):
    """The threshold and abstain cutoff from ``runs`` labelled sets of ``n`` criteria."""
    rng = random.Random(seed)
    shares = [t[0] for t in types]
    made = {}

    def graded(stage, kind, wrong):
        # every criterion of a kind gives one of two answers, so make each once
        key = (stage, kind, wrong)
        if key not in made:
            verdict = Verdict.UNMET if wrong else Verdict.MET
            made[key] = assemble([answer("x", verdict, types[kind][1 + stage])])
        return made[key]

    out = []
    for _ in range(runs):
        first, second, labels = {}, {}, {}
        for j in range(n):
            kind = rng.choices(range(len(types)), shares)[0]
            both = rng.random() < types[kind][3]
            first[f"s{j}"] = graded(0, kind, both or rng.random() < types[kind][4])
            second[f"s{j}"] = graded(1, kind, both or rng.random() < types[kind][5])
            labels[f"s{j}"] = {"x": True}
        found = stubs().calibrate([first, second], labels, alpha=alpha, abstain=True)
        out.append((found.thresholds[0], found.abstain))
    return out


def test_calibrated_cascade_bound_holds_when_every_stage_is_just_too_risky():
    # every answer is wrong a little more than alpha of the time, so any cutoff found
    # breaks the bound. Each stage gets half of delta, without the split this comes out
    # near 0.18
    found = calibrations(EDGE, 300, 200, 0.1, seed=21)
    over = sum(cascade_risk(EDGE, t, a) > 0.1 for t, a in found) / len(found)
    assert over <= 0.1 + 0.03


def test_calibrated_cascade_bound_holds_when_hard_criteria_are_hard_for_both():
    # some criteria are ones people read differently from both judges, so which ones
    # reach the second stage depends on labels the first stage was tested on too
    found = calibrations(TYPES, 150, 300, 0.08, seed=22)
    over = sum(cascade_risk(TYPES, t, a) > 0.08 for t, a in found) / len(found)
    assert over <= 0.1 + 0.05
    assert sum(t != math.inf or a != math.inf for t, a in found) / len(found) > 0.6


# ---------------------------------------------------------------------------
# the command line


def test_cli_notes_cascade_stages_without_confidence(capsys, monkeypatch):
    parse = build_parser().parse_args
    two = ["grade", "r.yaml", "-r", "hi", "-j", "vllm:a", "-j", "vllm:b", "--panel", "cascade"]
    assert isinstance(make_grader(parse(two)), Cascade)
    err = capsys.readouterr().err
    assert "-g per-criterion" in err and "report no confidence" in err
    make_grader(parse([*two, "-g", "batched"]))
    assert "-g batched" in capsys.readouterr().err
    make_grader(parse([*two, "-g", "logprob"]))
    assert capsys.readouterr().err == ""
    # a jury says nothing
    make_grader(parse(two[:-2]))
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    first = ["grade", "r.yaml", "-r", "hi", "-j", "laya:auto", "-j", "vllm:b", "--panel", "cascade"]
    make_grader(parse(first))
    assert capsys.readouterr().err == ""
