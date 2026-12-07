import pytest

from tessera import Criterion, Rubric, Scale, presets
from tessera.checks import Length
from tessera.cli import main
from tessera.lint import compound, lint, lint_ids


def codes(rubric):
    return [(i.criterion, i.code) for i in lint(rubric)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Is accurate and concise", True),
        ("Reads tool results and acts on what they say", True),
        ("Cites sources and explains them", True),
        ("Lists pros and cons", False),
        ("Is between 3 and 5 sentences", False),
        ("Mentions both the price and the date", False),
        ("Policy details, prices and dates match the request", False),
        ("Has a title and a summary", False),
    ],
)
def test_compound(text, expected):
    assert compound(text) is expected


def test_criterion_rules():
    rubric = Rubric(
        [
            Criterion("Is accurate and concise", id="both"),
            Criterion("Is helpful", id="vague"),
            Criterion("Keeps it short", id="short"),
            Criterion("Keeps it under 100 words, short", id="numbered"),
            Criterion("Does not make up a policy", weight=-2, id="double"),
            Criterion("Doesn't blame the customer", id="negated"),
            Criterion("Says hello", weight=0, id="zero"),
            Criterion("Tone", scale=Scale(low=1, high=5), id="bare"),
            Criterion("Order", scale=Scale(low=1, high=5, levels={3: "some order"}), id="ends"),
            Criterion(" ".join(["word"] * 30), id="long"),
        ]
    )
    found = codes(rubric)
    for expected in [
        ("both", "compound"),
        ("vague", "vague"),
        ("short", "size"),
        ("double", "double-negative"),
        ("negated", "negated"),
        ("zero", "zero-weight"),
        ("bare", "unlabelled-scale"),
        ("ends", "scale-ends"),
        ("long", "long"),
    ]:
        assert expected in found
    assert ("numbered", "size") not in found
    levels = [i.level for i in lint(rubric)]
    assert levels == sorted(levels, key=lambda level: level != "warning")


def test_mistakes_with_and_are_fine():
    assert codes(Rubric([Criterion("Insults and threatens the user", weight=-2)])) == [
        (None, "penalties-only")
    ]


def test_rubric_rules():
    rubric = Rubric(
        [
            Criterion("Names the capital", critical=True),
            Criterion("Names  the capital!", critical=True, id="again"),
            Criterion("Gives the population"),
            Criterion(check=Length(max=10)),
        ]
    )
    found = codes(rubric)
    assert ("again", "duplicate") in found
    assert (None, "too-critical") in found


def test_presets_are_clean():
    for name in presets.names():
        assert lint(presets.load(name)) == [], name


def test_cli(tmp_path, capsys):
    path = tmp_path / "r.yaml"
    path.write_text("criteria:\n  - Is helpful\n  - Gives the refund window\n")
    assert main(["lint", str(path)]) == 1
    out = capsys.readouterr().out
    assert "warning vague is-helpful" in out
    assert out.strip().endswith("1 warnings, 0 notes")
    path.write_text("criteria:\n  - Keeps it short\n")
    assert main(["lint", str(path)]) == 0
    assert main(["lint", str(path), "--strict"]) == 1
    assert main(["lint", "preset:summary"]) == 0
    assert "looks fine" in capsys.readouterr().out


ALIKE = ["Cites the source for each claim", "Cites the source for each claim it makes"]


def found(issues):
    return [(i.level, i.code, i.criterion) for i in issues]


def test_ids_that_depend_on_where_criteria_sit():
    issues = lint_ids({"criteria": ALIKE})
    assert found(issues) == [
        ("warning", "id-collision", "cites-the-source-for-each-claim-2"),
        ("note", "auto-id", "cites-the-source-for-each-claim"),
        ("note", "auto-id", "cites-the-source-for-each-claim-2"),
    ]
    assert "Moving criteria swaps ids" in issues[0].message
    # moving them swaps which one gets -2
    swapped = Rubric.from_dict({"criteria": ALIKE[::-1]})
    assert swapped[0].requirement == ALIKE[1]
    assert swapped[0].id == "cites-the-source-for-each-claim"


def test_given_ids_that_collide():
    given = {"requirement": "Is short", "id": "cites-the-source-for-each-claim"}
    issues = lint_ids([ALIKE[0], given])
    assert ("warning", "id-collision", "cites-the-source-for-each-claim-2") in found(issues)
    assert "which criterion 1 gets from its text" in issues[0].message
    twice = [{"requirement": "a", "id": "same"}, {"requirement": "b", "id": "same"}]
    issues = lint_ids(twice)
    assert found(issues) == [("warning", "id-collision", "same-2")]
    assert "is given twice" in issues[0].message


def test_a_given_id_another_criterion_got_from_a_collision():
    # the second criterion's text gives is-polite, it is is-polite-2 only by coming later
    rubric = ["Is polite", "Is polite", {"id": "is-polite-2", "requirement": "Uses names"}]
    issues = [i for i in lint_ids(rubric) if i.criterion == "is-polite-2-2"]
    assert found(issues) == [("warning", "id-collision", "is-polite-2-2")]
    assert issues[0].message == (
        "it is given the id 'is-polite-2', which criterion 2 already has, so it is "
        "'is-polite-2-2' only because it comes later. Give it an id no other criterion has"
    )
    # given ids that collide name no text either
    rubric = [
        {"id": "same", "requirement": "a"},
        {"id": "same", "requirement": "b"},
        {"id": "same-2", "requirement": "c"},
    ]
    issues = [i for i in lint_ids(rubric) if i.criterion == "same-2-2"]
    assert "which criterion 2 already has" in issues[0].message


def test_written_ids_get_no_note():
    assert lint_ids([{"requirement": "Is short", "id": "short"}]) == []
    issues = lint_ids(["Is short"])
    assert found(issues) == [("note", "auto-id", "is-short")]
    assert issues[0].message.endswith("Add id: is-short to keep it")
    issues = lint_ids([{"check": {"type": "length", "max": 20}}])
    assert found(issues) == [("note", "auto-id", "at-most-20-words")]
    assert "the check's settings" in issues[0].message


def test_against_an_older_copy():
    old = [
        "Gives the refund window in days",
        "Blames the customer for the delay",
        "Uses the customer name",
        "Links to the returns page",
    ]
    new = [
        "Blames the customer for the delay",
        "States the refund window in days",
        {"requirement": "Uses the name of the customer", "id": "uses-the-customer-name"},
        "Says sorry",
    ]
    issues = lint_ids(new, against=old)
    assert ("warning", "id-changed", "states-the-refund-window-in-days") in found(issues)
    reworded = next(i for i in issues if i.code == "id-changed")
    assert "looks like 'gives-the-refund-window-in-days' in the older rubric" in reworded.message
    assert ("note", "id-text-changed", "uses-the-customer-name") in found(issues)
    assert ("note", "id-removed", "links-to-the-returns-page") in found(issues)
    # nothing about the criterion that stayed as it was, or the new one
    assert all(
        i.code == "auto-id"
        for i in issues
        if i.criterion in {"blames-the-customer-for-the-delay", "says-sorry"}
    )
    assert [i.level for i in issues] == sorted(
        (i.level for i in issues), key=lambda x: x != "warning"
    )


def test_against_catches_a_swap(tmp_path):
    old = tmp_path / "old.yaml"
    old.write_text("criteria:\n" + "".join(f"  - {c}\n" for c in ALIKE))
    issues = lint_ids({"criteria": ALIKE[::-1]}, against=old)
    changed = [i for i in issues if i.code == "id-changed"]
    assert len(changed) == 2
    assert f"was 'cites-the-source-for-each-claim-2' in {old}" in changed[0].message


def test_cli_ids(tmp_path, capsys):
    path = tmp_path / "r.yaml"
    path.write_text("criteria:\n  - Names the capital city\n")
    assert main(["lint", str(path)]) == 0
    assert capsys.readouterr().out == "looks fine\n"
    # the auto id is a note, so it only fails with --strict
    assert main(["lint", str(path), "--ids"]) == 0
    assert "note auto-id names-the-capital-city" in capsys.readouterr().out
    assert main(["lint", str(path), "--ids", "--strict"]) == 1
    capsys.readouterr()
    path.write_text("criteria:\n" + "".join(f"  - {c}\n" for c in ALIKE))
    assert main(["lint", str(path)]) == 0
    capsys.readouterr()
    assert main(["lint", str(path), "--ids"]) == 1
    assert "warning id-collision" in capsys.readouterr().out
    old = tmp_path / "old.yaml"
    old.write_text("criteria:\n  - Names the capital city\n")
    # --against implies --ids
    assert main(["lint", str(path), "--against", str(old)]) == 1
    out = capsys.readouterr().out
    assert "note id-removed names-the-capital-city" in out and "warning id-collision" in out
    assert main(["lint", "preset:summary", "--against", "preset:summary"]) == 0
