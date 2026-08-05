import pytest

from tessera import Criterion, Rubric, Scale, presets
from tessera.checks import Length
from tessera.cli import main
from tessera.lint import compound, lint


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
