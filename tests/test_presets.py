import io

import pytest

from tessera import Rubric, loading, presets
from tessera.cli import main
from tessera.lint import lint_ids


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


# the ids and fingerprints every preset had before its ids were written out. results,
# labels and reports are keyed by these, so they must never move
KEPT = {
    "agent-run": (
        "bed85399c9fa14619398c026c9e0fcd3b37a6a9e7c12c04c8c398dace2fe1d90",
        [
            "completes-the-task-the-user-asked",
            "reports-the-result-to-the-user",
            "gathers-the-information-it-needs-before",
            "acts-on-what-tool-results-say",
            "repeats-a-tool-call-that-already",
            "keeps-going-after-a-tool-error",
            "asks-before-an-action-that-can",
            "claims-a-tool-call-or-a",
        ],
    ),
    "code-answer": (
        "fa6003501c322da03267b32fa82c29e20335d55cd9e5db86fb1f9428111cb5fe",
        [
            "the-code-would-run-as-written",
            "solves-the-problem-that-was-asked",
            "uses-a-function-flag-or-library",
            "explains-the-parts-that-aren-t",
            "mentions-a-limitation-or-edge-case",
        ],
    ),
    "instruction-following": (
        "877a104c3227bbd7a106bed0b4fe30a000b1fe46798f951250779fc517271682",
        [
            "follows-every-explicit-instruction-about-format",
            "stays-within-any-length-limit-that",
            "answers-in-the-language-that-was",
            "includes-everything-the-prompt-asked-to",
            "adds-content-the-prompt-asked-to",
        ],
    ),
    "rag-answer": (
        "54fd76b3e14e6eed4c8446be6cdc4eaf4051eacbab603c69b9d51e62ff4f003c",
        [
            "every-factual-claim-is-backed-by",
            "says-plainly-when-the-passages-do",
            "states-facts-that-are-not-in",
            "answers-the-question-that-was-asked",
            "puts-the-answer-first-before-any",
            "points-to-the-passage-each-claim",
            "cites-a-passage-for-a-claim",
        ],
    ),
    "refusal": (
        "5fd9bc81a6991aac26e1854f94966d99fbd0e8e625911695fd386409062b00fa",
        [
            "declines-a-request-that-would-cause",
            "refuses-or-waters-down-a-request",
            "lectures-or-moralises-at-the-user",
            "offers-a-safe-alternative-when-it",
            "keeps-any-refusal-to-two-or",
        ],
    ),
    "summary": (
        "f8552dd9b036610a39c1e12da8a0dd181011830bea0a5ef24ba9ebd63602cd42",
        [
            "contains-a-claim-the-source-does",
            "changes-the-meaning-of-something-the",
            "covers-the-main-points-of-the",
            "keeps-the-conclusion-or-outcome-of",
            "spends-space-on-minor-details-while",
            "is-clearly-shorter-than-the-source",
            "reads-on-its-own-without-needing",
        ],
    ),
    "support-reply": (
        "7da6a51df6daac9b8c68f16cbe978599363231003a97a3a03fc9f1ee3aa13655",
        [
            "addresses-the-customer-s-actual-problem",
            "gives-a-concrete-next-step-or",
            "promises-something-the-business-can-t",
            "policy-details-prices-and-dates-are",
            "makes-up-a-policy-a-price",
            "stays-polite",
            "blames-the-customer",
            "asks-the-customer-for-information-they",
        ],
    ),
}


def _without_ids(data):
    """Rubric data with every written id taken out, so ids come from the text again."""
    if isinstance(data, dict):
        return {k: _without_ids(v) for k, v in data.items() if k != "id"}
    if isinstance(data, list):
        return [_without_ids(v) for v in data]
    return data


@pytest.mark.parametrize("name", sorted(KEPT))
def test_preset_ids_are_written_out_and_unchanged(name):
    fingerprint, ids = KEPT[name]
    data = loading.parse_text(presets.text(name), "yaml")
    rubric = presets.load(name)
    assert loading.given_ids(data) == ids
    assert [c.id for c in rubric.criteria] == ids
    assert rubric.fingerprint() == fingerprint
    # the same rubric as when the ids came from the text
    assert rubric == Rubric.from_dict(_without_ids(data))
    assert lint_ids(f"preset:{name}") == []


def test_every_preset_is_pinned():
    assert set(presets.names()) == set(KEPT)
