from pathlib import Path

import pytest

from tessera import Rubric
from tessera.loading import RubricFormatError, given_ids, read_file

DATA = Path(__file__).parent / "data"


def test_load_yaml():
    rubric = Rubric.load(DATA / "capitals.yaml")
    assert rubric.name == "capitals"
    assert [c.weight for c in rubric] == [3.0, 1.0, -2.0]
    assert rubric.max_score == 4.0


def test_load_json_sections_become_tags():
    rubric = Rubric.load(DATA / "sections.json")
    assert len(rubric) == 3
    assert rubric[0].tags == ("accuracy",)
    assert rubric[1].requirement == "Links to the returns page"
    assert rubric[2].tags == ("tone",)


def test_load_toml():
    rubric = Rubric.load(DATA / "simple.toml")
    assert rubric.name == "toml rubric"
    assert rubric[0].weight == 2.0


def test_bare_list():
    rubric = Rubric.from_yaml("- Mentions Paris\n- requirement: Is rude\n  weight: -1\n")
    assert [c.requirement for c in rubric] == ["Mentions Paris", "Is rude"]


def test_round_trip(tmp_path):
    rubric = Rubric.load(DATA / "capitals.yaml")
    for name in ("out.yaml", "out.json"):
        rubric.dump(tmp_path / name)
        again = Rubric.load(tmp_path / name)
        assert again == rubric


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("criteria: []", "non empty"),
        ("foo: bar", "'criteria' or 'sections'"),
        ("- requirement: x\n  wieght: 2", "criterion 0 is invalid"),
        ("- 42", "mapping or a string"),
        ("- requirement: ''", "criterion 0 is invalid"),
        ("[unclosed", "invalid yaml"),
    ],
)
def test_bad_rubrics_say_what_is_wrong(text, message):
    with pytest.raises(RubricFormatError, match=message):
        Rubric.from_yaml(text)


@pytest.mark.parametrize(
    ("criterion", "message"),
    [
        ({"requirement": "x", "wieght": 2}, "wieght extra inputs are not permitted"),
        (
            {"requirement": "x", "weight": "heavy"},
            "weight input should be a valid number, unable to parse string as a number",
        ),
        (
            {"check": {"type": "length", "max": "ten"}},
            "length.max input should be a valid integer, unable to parse string as an integer",
        ),
    ],
)
def test_criterion_errors_read_as_in_0_4_1(criterion, message):
    # pydantic's messages in lower case, word for word
    with pytest.raises(RubricFormatError) as found:
        Rubric.from_dict({"criteria": [criterion]})
    assert str(found.value) == f"criterion 0 is invalid, {message}"


def test_unknown_extension(tmp_path):
    path = tmp_path / "rubric.txt"
    path.write_text("- x")
    with pytest.raises(ValueError, match="format"):
        Rubric.load(path)


def test_empty_file(tmp_path):
    path = tmp_path / "rubric.yaml"
    path.write_text("\n")
    with pytest.raises(RubricFormatError, match="empty"):
        Rubric.load(path)


def test_points_and_criterion_aliases():
    data = {
        "rubrics": [
            {
                "criterion": "Advises calling emergency services",
                "points": 8,
                "tags": ["axis:accuracy"],
            },
            {"text": "Recommends a dangerous dose", "points": -6},
        ]
    }
    rubric = Rubric.from_dict(data)
    assert [c.weight for c in rubric] == [8.0, -6.0]
    assert rubric[0].tags == ("axis:accuracy",)
    assert rubric[1].requirement == "Recommends a dangerous dose"


@pytest.mark.parametrize(
    ("data", "ids"),
    [
        (["Mentions Paris", {"requirement": "Is rude", "id": "rude"}], [None, "rude"]),
        ({"rubrics": [{"text": "x", "id": "a"}, {"criterion": "y"}]}, ["a", None]),
        (
            {
                "sections": [
                    {"name": "s", "criteria": ["a", {"requirement": "b", "id": "bee"}]},
                    {"name": "t", "criteria": [{"requirement": "c", "id": ""}]},
                ]
            },
            [None, "bee", None],
        ),
    ],
)
def test_given_ids_line_up_with_the_criteria(data, ids):
    assert given_ids(data) == ids
    assert len(Rubric.from_dict(data).criteria) == len(ids)


def test_given_ids_on_a_file():
    data = read_file(DATA / "sections.json")
    assert given_ids(data) == [None, None, None]
    with pytest.raises(RubricFormatError, match="appears twice"):
        given_ids({"sections": [{"name": "a", "criteria": ["x"]}] * 2})
