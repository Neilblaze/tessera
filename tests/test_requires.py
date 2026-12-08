import io
import json
import math
import re

import httpx
import pytest
import yaml

from tessera import (
    Batched,
    Cascade,
    Completion,
    Criterion,
    CriterionResult,
    Debate,
    Decision,
    FunctionJudge,
    Holistic,
    Jury,
    Logprob,
    PerCriterion,
    Rubric,
    Scale,
    SystemOne,
    Verdict,
)
from tessera.agents import Step, Trajectory
from tessera.agents.grading import TrajectoryGrader
from tessera.checks import Contains, Length
from tessera.cli import main
from tessera.errors import JudgeError
from tessera.graders.base import Grader, grade_checks
from tessera.lint import lint
from tessera.requires import SKIPPED, in_layers, order


def criterion_of(messages):
    found = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", messages[-1]["content"], re.S)
    return found.group(1)


def judge(answers, default="YES"):
    """Answers each criterion by its text, and keeps the criteria it was asked about."""
    asked = []

    def fn(messages):
        text = criterion_of(messages)
        asked.append(text)
        answer = answers.get(text, default)
        if isinstance(answer, Exception):
            raise answer
        if answer.startswith("score"):
            return f"reason: rated\n{answer}"
        return f"reason: looked\nverdict: {answer}"

    return FunctionJudge(fn), asked


STEPS = Rubric(
    [
        Criterion("Gives the steps", id="steps", weight=2),
        Criterion("Puts the steps in order", id="order", requires="steps"),
        Criterion("Numbers the steps", id="numbers", requires=["order"]),
        Criterion("Is polite", id="polite"),
    ]
)


# ---------------------------------------------------------------------------
# the key


def test_a_single_id_reads_as_a_list_and_repeats_count_once():
    assert Criterion("x", requires="a").requires == ("a",)
    assert Criterion("x", requires=None).requires == ()
    assert Criterion("x", requires=["a", "b", "a"]).requires == ("a", "b")
    with pytest.raises(ValueError, match="requires holds an empty id"):
        Criterion("x", requires=["a", " "])


def test_an_unknown_id_is_refused_by_name():
    with pytest.raises(ValueError, match="criterion 'order' requires 'stpes', which is not in"):
        Rubric(
            [Criterion("Gives the steps", id="steps"), Criterion("x", id="order", requires="stpes")]
        )


def test_a_criterion_that_requires_itself_is_refused():
    with pytest.raises(ValueError, match="criterion 'a' requires itself"):
        Rubric([Criterion("x", id="a", requires="a")])


def test_a_loop_is_refused_with_its_steps():
    with pytest.raises(
        ValueError, match="criteria 'a' and 'b' require each other in a loop, a needs b, b needs a"
    ):
        Rubric([Criterion("x", id="a", requires="b"), Criterion("y", id="b", requires="a")])
    with pytest.raises(ValueError, match="criteria 'a', 'b' and 'c' require each other in a loop"):
        Rubric(
            [
                Criterion("x", id="a", requires="b"),
                Criterion("y", id="b", requires="c"),
                Criterion("z", id="c", requires="a"),
                Criterion("w", id="d", requires="a"),
            ]
        )


def test_requires_can_name_an_id_made_from_the_text():
    rubric = Rubric(["Gives the steps", Criterion("In order", requires="gives-the-steps")])
    assert rubric.criteria[1].requires == ("gives-the-steps",)


def test_requires_loads_from_files_and_dumps_back(tmp_path):
    path = tmp_path / "steps.yaml"
    path.write_text(
        "criteria:\n"
        "  - requirement: Gives the steps\n"
        "    id: steps\n"
        "  - requirement: Puts the steps in order\n"
        "    requires: steps\n"
        "  - check: {type: length, max: 50}\n"
        "    requires: [steps, puts-the-steps-in-order]\n"
    )
    rubric = Rubric.load(path)
    assert rubric.criteria[1].requires == ("steps",)
    assert rubric.criteria[2].requires == ("steps", "puts-the-steps-in-order")
    dumped = rubric.to_dict()
    assert "requires" not in dumped["criteria"][0]
    assert dumped["criteria"][1]["requires"] == ["steps"]
    assert Rubric.from_dict(dumped).fingerprint() == rubric.fingerprint()
    saved = tmp_path / "saved.yaml"
    rubric.dump(saved)
    assert Rubric.load(saved).fingerprint() == rubric.fingerprint()
    assert "requires: steps" in saved.read_text() or "- steps" in saved.read_text()


def test_an_empty_requires_stays_out_of_every_dump_and_fingerprint():
    # the same rubric fingerprinted by tessera 0.5.0
    rubric = Rubric(
        [
            Criterion("Gives the steps", id="steps", weight=2, critical=True),
            Criterion("Puts them in order", allow_na=True),
            Criterion("Invents a step", weight=-1),
            Criterion("Tone", scale=Scale(low=1, high=5)),
            Criterion(check=Length(max=50)),
        ],
        name="pinned",
    )
    assert (
        rubric.fingerprint() == "a6cbd18ea998ed6af771f91c2650837063a8023b6669119941c8422412d2ba38"
    )
    for c in rubric.criteria:
        assert "requires" not in c.model_dump()
        assert "requires" not in c.model_dump(mode="json")
        assert "requires" not in json.loads(c.model_dump_json())
    assert "requires" not in json.dumps(rubric.to_dict())
    assert "requires" not in rubric.model_dump_json()
    assert rubric.criteria[1].model_dump_json() == (
        '{"requirement":"Puts them in order","weight":1.0,"id":"puts-them-in-order","tags":[],'
        '"scale":null,"critical":false,"allow_na":true,"check":null,"section":null}'
    )
    needing = Rubric(
        [
            *rubric.criteria[:1],
            rubric.criteria[1].model_copy(update={"requires": ("steps",)}),
            *rubric.criteria[2:],
        ],
        name="pinned",
    )
    assert needing.fingerprint() != rubric.fingerprint()
    assert needing.criteria[1].model_dump()["requires"] == ("steps",)


def _criterion_for_old_pydantic(monkeypatch):
    # a second copy of tessera.criterion, built as pydantic without exclude_if builds it
    import importlib.util
    import sys

    import pydantic

    import tessera.criterion

    real = pydantic.Field

    def field(default=..., **options):
        return real(default, **options)

    monkeypatch.setattr(pydantic, "Field", field)
    spec = importlib.util.spec_from_file_location("_old_criterion", tessera.criterion.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module._EXCLUDE_IF is False
    return module


def test_requires_dumps_the_same_on_old_and_new_pydantic(monkeypatch):
    old = _criterion_for_old_pydantic(monkeypatch)
    for data in (
        {"requirement": "x", "id": "x"},
        {"requirement": "x", "id": "x", "requires": ["a"]},
        {"requirement": "x", "id": "x", "requires": "a", "section": "s", "weight": -1},
    ):
        new, was = Criterion(**data), old.Criterion(**data)
        for kw in (
            {},
            {"mode": "json"},
            {"exclude_defaults": True},
            {"exclude_none": True},
            {"exclude": {"id"}},
            {"include": {"id", "requires"}},
        ):
            assert was.model_dump(**kw) == new.model_dump(**kw)
        assert was.model_dump_json() == new.model_dump_json()
        assert ("requires" in new.model_dump()) is bool(data.get("requires"))
    for mode in ("validation", "serialization"):
        assert old.Criterion.model_json_schema(mode=mode) == Criterion.model_json_schema(mode=mode)


# ---------------------------------------------------------------------------
# grading


async def test_an_unmet_prerequisite_skips_the_chain_without_asking():
    fn, asked = judge({"Gives the steps": "NO"})
    result = await PerCriterion(fn).grade(STEPS, "no steps here")
    assert asked == ["Gives the steps", "Is polite"]
    steps, ordered, numbers, polite = result.criteria
    assert steps.verdict is Verdict.UNMET
    assert ordered.verdict is Verdict.NA and numbers.verdict is Verdict.NA
    assert ordered.reason == "skipped, needs steps, which was not met"
    assert numbers.reason == "skipped, needs order, which did not apply"
    assert ordered.attempts == 0 and ordered.value is None
    assert polite.verdict is Verdict.MET
    # the skipped ones drop out, polite counts against the steps
    assert result.score == pytest.approx(1 / 3)
    assert result.coverage == 1.0


async def test_a_met_prerequisite_lets_the_chain_be_asked_in_order():
    order_seen = []

    def fn(messages):
        order_seen.append(criterion_of(messages))
        return "verdict: YES"

    result = await PerCriterion(FunctionJudge(fn), concurrency=8).grade(STEPS, "1. a 2. b")
    assert all(r.verdict is Verdict.MET for r in result.criteria)
    assert set(order_seen[:2]) == {"Gives the steps", "Is polite"}
    assert order_seen[2:] == ["Puts the steps in order", "Numbers the steps"]
    assert [r.id for r in result.criteria] == ["steps", "order", "numbers", "polite"]


async def test_a_failed_prerequisite_leaves_the_rest_graded():
    fn, asked = judge({"Gives the steps": JudgeError("server down")})
    result = await PerCriterion(fn, retries=0).grade(STEPS, "x")
    assert result.criteria[0].verdict is Verdict.ERROR
    assert [r.verdict for r in result.criteria[1:]] == [Verdict.MET] * 3
    assert len(asked) == 4

    # an unreadable reply is a failure too
    garbled, asked = judge({"Gives the steps": "maybe"})
    result = await PerCriterion(garbled, retries=0).grade(STEPS, "x")
    assert result.criteria[0].verdict is Verdict.ERROR
    assert result.criteria[1].verdict is Verdict.MET


async def test_a_prerequisite_that_did_not_apply_skips_what_needs_it():
    rubric = Rubric(
        [
            Criterion("Gives a dose", id="dose", allow_na=True),
            Criterion("The dose is safe", id="safe", requires="dose"),
        ]
    )
    fn, asked = judge({"Gives a dose": "NA"})
    result = await PerCriterion(fn).grade(rubric, "x")
    assert asked == ["Gives a dose"]
    assert result.criteria[1].reason == f"{SKIPPED}dose, which did not apply"


async def test_a_skipped_critical_criterion_gates_nothing():
    rubric = Rubric(
        [
            Criterion("Gives the steps", id="steps", weight=2),
            Criterion("Warns about the power", requires="steps", critical=True),
            Criterion("Is polite"),
        ]
    )
    fn, _ = judge({"Gives the steps": "NO"})
    result = await PerCriterion(fn).grade(rubric, "x")
    assert not result.gated
    assert result.score == pytest.approx(1 / 3)

    # met and then missed, it gates as always
    fn, _ = judge({"Warns about the power": "NO"})
    result = await PerCriterion(fn).grade(rubric, "x")
    assert result.gated and result.score == 0


async def test_checks_can_be_prerequisites_and_need_criteria():
    rubric = Rubric(
        [
            Criterion("Answers in JSON", check=Contains(text="{"), id="json"),
            Criterion("The JSON has a name field", requires="json"),
            Criterion("Gives the steps", id="steps"),
            Criterion(check=Length(max=3), id="short", requires="steps"),
        ]
    )
    fn, asked = judge({"Gives the steps": "NO"})
    result = await PerCriterion(fn).grade(rubric, "plain text, no braces")
    assert asked == ["Gives the steps"]
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.UNMET,
        Verdict.NA,
    ]
    assert result.criteria[3].reason == "skipped, needs steps, which was not met"

    # without a judge the rule holds for checks alone
    only_checks = Rubric(
        [
            Criterion(check=Contains(text="{"), id="json"),
            Criterion(check=Length(max=3), requires="json"),
        ]
    )
    found = grade_checks(only_checks, "no braces")
    assert found.criteria[1].verdict is Verdict.NA
    found = await only_checks.grade("{ a }")
    assert [r.verdict for r in found.criteria] == [Verdict.MET, Verdict.MET]


async def test_a_scaled_prerequisite_holds_from_the_middle_of_its_scale():
    rubric = Rubric(
        [
            Criterion("Clear", id="clear", scale=Scale(low=1, high=5)),
            Criterion("Uses headings", requires="clear"),
        ]
    )
    fn, asked = judge({"Clear": "score: 3"})
    result = await PerCriterion(fn).grade(rubric, "x")
    assert result.criteria[1].verdict is Verdict.MET
    fn, asked = judge({"Clear": "score: 2"})
    result = await PerCriterion(fn).grade(rubric, "x")
    assert asked == ["Clear"]
    assert result.criteria[1].verdict is Verdict.NA


async def test_a_rubric_without_requires_takes_the_old_path(monkeypatch):
    async def boom(*args, **kwargs):
        raise AssertionError("took the requires path")

    monkeypatch.setattr(Grader, "_grade_with_requires", boom)
    fn, asked = judge({})
    result = await PerCriterion(fn).grade(Rubric(["a", "b"]), "x")
    assert len(asked) == 2 and result.score == 1.0


def test_order_puts_prerequisites_first():
    ids = [c.id for c in order(STEPS.criteria[::-1])]
    assert ids.index("steps") < ids.index("order") < ids.index("numbers")


async def test_in_layers_asks_a_layer_at_a_time():
    layers = []

    async def ask(criteria):
        layers.append([c.id for c in criteria])
        # the steps are met, the order isn't
        return [
            CriterionResult.from_verdict(c, Verdict.UNMET if c.id == "order" else Verdict.MET)
            for c in criteria
        ]

    results = await in_layers(STEPS, {}, ask)
    assert layers == [["steps", "polite"], ["order"]]
    assert [r.verdict for r in results] == [Verdict.MET, Verdict.UNMET, Verdict.NA, Verdict.MET]


# ---------------------------------------------------------------------------
# fewer judge calls in the graders that ask one criterion at a time


def lp(*pairs):
    return [[(token, math.log(p)) for token, p in pairs]]


async def test_logprob_asks_in_layers():
    asked = []

    def fn(messages, **options):
        text = criterion_of(messages)
        asked.append(text)
        top = (
            lp(("NO", 0.9), ("YES", 0.1))
            if text == "Gives the steps"
            else lp(("YES", 0.9), ("NO", 0.1))
        )
        return Completion(text="NO", top_logprobs=top)

    result = await Logprob(FunctionJudge(fn)).grade(STEPS, "x")
    assert sorted(asked) == ["Gives the steps", "Is polite"]
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]


async def test_a_jury_asks_in_layers_on_the_pooled_verdict():
    first, first_asked = judge({"Gives the steps": "NO"})
    second, second_asked = judge({"Gives the steps": "NO"})
    result = await Jury([first, second]).grade(STEPS, "x")
    assert sorted(first_asked) == sorted(second_asked) == ["Gives the steps", "Is polite"]
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]

    # one juror says met but the pooled verdict is what counts
    first, first_asked = judge({"Gives the steps": "YES"})
    second, _ = judge({"Gives the steps": "NO"})
    third, _ = judge({"Gives the steps": "NO"})
    result = await Jury([first, second, third]).grade(STEPS, "x")
    assert result.criteria[1].verdict is Verdict.NA
    assert "Puts the steps in order" not in first_asked


async def test_a_cascade_asks_in_layers():
    small, small_asked = judge({"Gives the steps": "NO"})
    big, big_asked = judge({"Gives the steps": "NO"})
    # every answer moves on, so both stages see the first layer and nothing else
    result = await Cascade([small, big], escalate_unscored=True).grade(STEPS, "x")
    assert sorted(small_asked) == sorted(big_asked) == ["Gives the steps", "Is polite"]
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]

    # a stage that fails on a criterion passes it on, and the next decides the layer
    small, small_asked = judge({"Gives the steps": JudgeError("down")})
    big, big_asked = judge({"Gives the steps": "NO"})
    result = await Cascade([PerCriterion(small, retries=0), big]).grade(STEPS, "x")
    assert big_asked == ["Gives the steps"]
    assert "Puts the steps in order" not in small_asked
    assert result.criteria[1].verdict is Verdict.NA


async def test_a_debate_asks_in_layers():
    first, first_asked = judge({"Gives the steps": "NO"})
    second, second_asked = judge({"Gives the steps": "NO"})
    result = await Debate([first, second]).grade(STEPS, "x")
    for asked in (first_asked, second_asked):
        assert set(asked) == {"Gives the steps", "Is polite"}
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]


def decision_server(no):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        answers = {}
        for qid, question in body["questions"].items():
            said_no = any(text in question["instructions"] for text in no)
            answers[qid] = {"type": "noul", "noul": 0.1 if said_no else 0.9}
        reply = {"model": "jev-latest", "answers": answers, "usage": {"input_tokens": 1}}
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(handler), calls


async def test_decision_asks_in_layers_only_when_the_rubric_is_split():
    transport, calls = decision_server(["Gives the steps"])
    model = SystemOne("jev-latest", api_key="key", transport=transport, max_questions=1)
    result = await Decision(model).grade(STEPS, "x")
    # steps and polite in the first layer, nothing after
    assert len(calls) == 2
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]

    transport, calls = decision_server(["Gives the steps"])
    model = SystemOne("jev-latest", api_key="key", transport=transport)
    result = await Decision(model).grade(STEPS, "x")
    # it fits one request, so all four are asked and the rule applied after
    assert [len(body["questions"]) for body in calls] == [4]
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]
    assert result.criteria[1].reason == "skipped, needs steps, which was not met"


async def test_a_trajectory_grader_asks_in_layers():
    run = Trajectory(
        steps=[
            Step(role="user", content="Book a flight to Lisbon."),
            Step(role="assistant", content="Booked TP1234."),
        ]
    )
    rubric = Rubric(
        [
            Criterion("Asks before booking", id="asks"),
            Criterion("Asks about the budget", requires="asks"),
            Criterion("Confirms the booking", tags=("final",), requires="asks"),
            Criterion("Books a flight"),
        ]
    )
    fn, asked = judge({"Asks before booking": "NO"})
    result = await TrajectoryGrader(PerCriterion(fn)).grade(rubric, run)
    assert sorted(asked) == ["Asks before booking", "Books a flight"]
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]


# ---------------------------------------------------------------------------
# graders that grade everything first


async def test_batched_applies_the_rule_after_its_batches():
    calls = []

    def fn(messages):
        content = messages[-1]["content"]
        calls.append(content)
        lines = re.findall(r"^(C\d+)\. (.*)$", content, re.M)
        return "\n".join(
            f"{label}: {'NO' if 'Gives the steps' in text else 'YES'} | ok" for label, text in lines
        )

    result = await Batched(FunctionJudge(fn), max_criteria=8).grade(STEPS, "x")
    assert len(calls) == 1
    assert [r.verdict for r in result.criteria] == [
        Verdict.UNMET,
        Verdict.NA,
        Verdict.NA,
        Verdict.MET,
    ]
    assert result.criteria[2].reason == "skipped, needs order, which did not apply"


async def test_holistic_with_checks_leaves_out_what_a_check_ruled_out():
    rubric = Rubric(
        [
            Criterion("Answers in JSON", check=Contains(text="{"), id="json"),
            Criterion("The JSON has a name field", requires="json"),
            Criterion("Is polite", weight=2),
        ]
    )
    seen = []

    def fn(messages):
        seen.append(messages[-1]["content"])
        return "reason: fine\nscore: 10"

    result = await Holistic(FunctionJudge(fn), run_checks=True).grade(rubric, "no braces")
    assert "Is polite" in seen[0] and "name field" not in seen[0]
    assert [r.verdict for r in result.criteria] == [Verdict.UNMET, Verdict.NA]
    # json failed, polite was all the judge read, weight 2 of 3
    assert result.score == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# tooling


def test_validate_shows_requires(tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(STEPS.to_dict()))
    out = io.StringIO()
    assert main(["validate", str(path)], out=out) == 0
    lines = {line.split()[1]: line for line in out.getvalue().splitlines() if line.startswith("  ")}
    assert lines["order"].endswith("[needs steps]")
    assert lines["numbers"].endswith("[needs order]")
    assert "needs" not in lines["steps"] and "needs" not in lines["polite"]


def test_lint_notes_a_criterion_that_needs_a_penalty():
    rubric = Rubric(
        [
            Criterion("Makes up a step", id="invents", weight=-1),
            Criterion("Says where the made up step came from", requires="invents"),
        ]
    )
    found = [i for i in lint(rubric) if i.code == "requires-penalty"]
    assert len(found) == 1
    assert found[0].level == "note"
    assert "needs invents, a penalty" in found[0].message
    assert not any(i.code == "requires-penalty" for i in lint(STEPS))


def cutting_server():
    # says it cut the state to fit, on every reply
    def handler(request):
        body = json.loads(request.content)
        answers = {qid: {"type": "noul", "noul": 0.9} for qid in body["questions"]}
        usage = {"input_tokens": 1, "truncated": True}
        return httpx.Response(200, json={"model": "jev-latest", "answers": answers, "usage": usage})

    return httpx.MockTransport(handler)


async def test_a_jury_of_decision_models_keeps_the_server_cut_with_requires():
    def juror():
        return Decision(SystemOne("jev-latest", api_key="key", transport=cutting_server()))

    plain = Rubric([Criterion("Gives the steps", id="steps"), Criterion("In order", id="order")])
    needs = Rubric(
        [
            Criterion("Gives the steps", id="steps"),
            Criterion("In order", id="order", requires="steps"),
        ]
    )
    for rubric in (plain, needs):
        alone = await juror().grade(rubric, "x")
        pooled = await Jury([juror(), juror()]).grade(rubric, "x")
        nested = await Jury([Jury([juror(), juror()]), juror()]).grade(rubric, "x")
        for result in (alone, pooled, nested):
            assert result.truncated
            assert all(r.truncated and r.verdict is Verdict.MET for r in result.criteria)


async def test_a_decision_model_that_cut_nothing_says_so_with_requires():
    transport, _ = decision_server([])
    model = SystemOne("jev-latest", api_key="key", transport=transport)
    result = await Jury([Decision(model), Decision(model)]).grade(STEPS, "x")
    assert not result.truncated
    assert not any(r.truncated for r in result.criteria)


# the repr tessera 0.5.0 gave, before requires existed
REPR_050 = (
    "Criterion(requirement='x', weight=1.0, id='x', tags=(), scale=None, critical=False, "
    "allow_na=False, check=None, section=None)"
)


def test_an_empty_requires_stays_out_of_the_repr():
    assert repr(Criterion("x")) == REPR_050
    assert "requires" not in str(Criterion("x"))
    assert "requires" not in repr(Rubric([Criterion("x"), Criterion("y")]))
    needing = Criterion("y", requires="x")
    assert repr(needing) == REPR_050.replace("'x'", "'y'")[:-1] + ", requires=('x',))"
    assert "requires=('x',)" in str(needing)


def test_the_repr_is_the_same_on_old_and_new_pydantic(monkeypatch):
    old = _criterion_for_old_pydantic(monkeypatch)
    assert repr(old.Criterion("x")) == REPR_050
    for data in ({"requirement": "x"}, {"requirement": "y", "requires": ["x", "z"]}):
        assert repr(old.Criterion(**data)) == repr(Criterion(**data))
        assert str(old.Criterion(**data)) == str(Criterion(**data))
