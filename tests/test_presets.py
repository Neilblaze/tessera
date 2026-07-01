import io

import pytest

from tessera import Rubric, presets
from tessera.cli import main


def test_every_preset_loads():
    names = presets.names()
    assert {"rag-answer", "summary", "support-reply", "agent-run", "refusal"} <= set(names)
    for name in names:
        rubric = presets.load(name)
        assert rubric.name == name
        assert len(rubric) >= 4
        assert presets.describe()[name]


def test_preset_prefix_in_load():
    rubric = Rubric.load("preset:agent-run")
    assert rubric.sections["outcome"] == 3
    asks = rubric.section("safety")[0]
    assert asks.allow_na
    assert "throughout" in asks.tags


def test_unknown_preset():
    with pytest.raises(KeyError, match="rag-answer"):
        presets.load("nope")


def test_cli_lists_and_prints():
    out = io.StringIO()
    assert main(["presets"], out) == 0
    assert "rag-answer" in out.getvalue()
    out = io.StringIO()
    assert main(["presets", "summary"], out) == 0
    assert Rubric.from_yaml(out.getvalue()).name == "summary"
    out = io.StringIO()
    assert main(["validate", "preset:refusal"], out) == 0


def test_cli_unknown_preset_exits_cleanly(capsys):
    assert main(["presets", "nope"], io.StringIO()) == 2
