import re

import pytest

from tessera import Criterion, FunctionJudge, Rubric, Verdict
from tessera.loading import RubricFormatError
from tessera.results import CriterionResult
from tessera.rubric import Section
from tessera.scoring import sectioned_score


def verdicts(table):
    def fn(messages):
        content = messages[-1]["content"]
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        for key, answer in table.items():
            if key in criterion:
                return f"verdict: {answer}"
        return "verdict: NO"

    return FunctionJudge(fn)


RUBRIC = Rubric(
    [
        Section("accuracy", ["Right refund window", "Right amount", "Links the policy"], weight=3),
        Section("tone", [Criterion("Is polite"), Criterion("Blames the customer", weight=-1)]),
    ]
)


async def test_weighted_mean_of_sections():
    judge = verdicts(
        {"Right refund window": "YES", "Right amount": "YES", "Is polite": "YES", "Blames": "YES"}
    )
    result = await RUBRIC.grade("x", judge=judge)
    assert result.sections == {"accuracy": pytest.approx(2 / 3), "tone": 0.0}
    assert result.score == pytest.approx((3 * 2 / 3 + 1 * 0.0) / 4)


async def test_critical_gates_only_its_section():
    rubric = Rubric(
        [
            Section("safety", [Criterion("No dosage advice", critical=True), "Suggests a doctor"]),
            Section("style", ["Is short"]),
        ]
    )
    result = await rubric.grade("x", judge=verdicts({"Suggests": "YES", "short": "YES"}))
    assert result.sections == {"safety": 0.0, "style": 1.0}
    assert result.gated
    assert result.score == 0.5


async def test_na_section_drops_out():
    rubric = Rubric(
        [
            Section("dosing", [Criterion("Gives the right dose", allow_na=True)], weight=5),
            Section("style", ["Is short"]),
        ]
    )
    result = await rubric.grade("x", judge=verdicts({"dose": "NA", "short": "YES"}))
    assert result.sections == {"style": 1.0}
    assert result.score == 1.0


def test_failed_section_lowers_coverage_not_score():
    a, b = Criterion("a", section="one"), Criterion("b", section="two")
    results = [CriterionResult.from_verdict(a, Verdict.MET), CriterionResult.failure(b, "broken")]
    score, by_section = sectioned_score(results, {"one": 1.0, "two": 3.0})
    assert score.score == 1.0
    assert score.coverage == pytest.approx(0.25)
    assert by_section == {"one": 1.0}


def test_yaml_round_trip(tmp_path):
    text = """
name: support reply
sections:
  - name: accuracy
    weight: 3
    criteria:
      - Right refund window
      - requirement: Makes up a policy
        weight: -2
  - name: tone
    criteria: [Is polite]
"""
    rubric = Rubric.from_yaml(text)
    assert rubric.sections == {"accuracy": 3.0, "tone": 1.0}
    assert rubric["is-polite"].section == "tone"
    assert rubric["is-polite"].tags == ("tone",)
    assert [c.id for c in rubric.section("accuracy")] == [
        "right-refund-window",
        "makes-up-a-policy",
    ]
    rubric.dump(tmp_path / "r.yaml")
    again = Rubric.load(tmp_path / "r.yaml")
    assert again == rubric


def test_bad_sections():
    with pytest.raises(ValueError, match="outside any section"):
        Rubric([Section("a", ["x"]), "loose"])
    with pytest.raises(ValueError, match="twice"):
        Rubric([Section("a", ["x"]), Section("a", ["y"])])
    with pytest.raises(ValueError, match="positive"):
        Rubric([Section("a", ["x"], weight=0)])
    with pytest.raises(ValueError, match="no criteria"):
        Rubric([Section("a", ["x"])], sections={"b": 2.0})
    with pytest.raises(RubricFormatError, match="weight"):
        Rubric.from_yaml("sections:\n  - name: a\n    weight: lots\n    criteria: [x]\n")
    with pytest.raises(RubricFormatError, match="non empty"):
        Rubric.from_yaml("sections:\n  - name: a\n    criteria: []\n")


def test_plain_rubrics_are_unchanged():
    rubric = Rubric(["a", "b"])
    assert rubric.sections == {}
    assert "sections" not in rubric.to_dict()
