import hashlib
import importlib.metadata
import json
import logging
import sys
import textwrap
import warnings
from typing import Literal

import pytest
from pydantic import BaseModel, Field, ValidationError

from tessera import (
    Criterion,
    FunctionJudge,
    OpenAICompatible,
    PerCriterion,
    Rubric,
    Verdict,
    manifest,
    plugins,
    presets,
)
from tessera.cache import Cache, CachedJudge
from tessera.checks import BaseCheck, Check, Contains, Length, Outcome
from tessera.cli import build_parser, make_grader
from tessera.graders.base import grade_checks
from tessera.judges import Ollama, Provider, decision_model, from_spec
from tessera.judges.spec import PROVIDERS
from tessera.loading import RubricFormatError
from tessera.server import grade, load_rubric, pick_judge

ENV = (
    "TESSERA_PLUGINS",
    "TESSERA_JUDGE",
    "TESSERA_MCP_JUDGES",
    "TESSERA_MCP_CHECKS",
    "TESSERA_MCP_ALLOW_URLS",
    "TESSERA_FORWARD_KEYS",
    "ACME_KEY",
)

JUDGES_MODULE = """
from tessera.judges import FunctionJudge, Provider

provider = Provider("https://api.acme.test/v1", "ACME_KEY")
local = Provider("http://localhost:9999/v1")
asked = []


def factory(model, url, *, forward_keys=None, **options):
    asked.append((model, url, forward_keys, options))
    return FunctionJudge(lambda messages: "reason: fine\\nverdict: YES", name=f"acme/{model}")


def decision(model, url, **options):
    from tessera.judges import SystemOne

    return SystemOne(model, api_key="k")


def nothing(model, url, **options):
    return object()


number = 42
"""

CHECKS_MODULE = """
from typing import Literal

from tessera.checks import BaseCheck, Contains, Outcome


class WordList(BaseCheck):
    type: Literal["wordlist"] = "wordlist"
    words: tuple[str, ...]

    def run(self, response):
        found = [w for w in self.words if w in response.lower()]
        return Outcome(1.0 if found else 0.0, f"found {found}")

    def describe(self):
        return "Uses one of " + ", ".join(self.words)


class Explodes(BaseCheck):
    type: Literal["explodes"] = "explodes"

    def run(self, response):
        raise RuntimeError("boom")

    def describe(self):
        return "Explodes"


class Mislabelled(BaseCheck):
    type: Literal["other"] = "other"


class Shadow(Contains):
    pass
"""


class Site:
    """A folder on sys.path where tests install packages by writing their metadata."""

    def __init__(self, root):
        self.root = root
        self.modules = []

    def install(self, dist, version="1.0", *, entry_points, modules=None):
        info = self.root / f"{dist.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n", encoding="utf-8"
        )
        lines = []
        for group, items in entry_points.items():
            lines.append(f"[{group}]")
            lines += [f"{name} = {value}" for name, value in items.items()]
        (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for name, source in (modules or {}).items():
            (self.root / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
            self.modules.append(name)
        plugins.refresh()


@pytest.fixture
def site(tmp_path, monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    registered = dict(plugins._registered)
    plugins.refresh()
    found = Site(tmp_path)
    yield found
    plugins._registered.clear()
    plugins._registered.update(registered)
    for name in found.modules:
        sys.modules.pop(name, None)
    plugins.refresh()


def acme_judges(site, **entries):
    site.install(
        "acme-judges",
        "1.2",
        entry_points={plugins.JUDGES: entries},
        modules={"acme_judges": JUDGES_MODULE},
    )


def acme_checks(site, **entries):
    site.install(
        "acme-checks",
        "0.1",
        entry_points={plugins.CHECKS: entries},
        modules={"acme_checks": CHECKS_MODULE},
    )


def built_in_message(provider):
    # the error 0.4.1 gave for a provider it didn't know
    names = ", ".join(sorted(["ollama", "transformers", *PROVIDERS]))
    return f"unknown judge provider {provider!r}, try one of {names}"


# what built in checks did in 0.4.1, so plugin support can't change them

EVERY_CHECK = {
    "criteria": [
        {"check": {"type": "contains", "text": ["a", "b"], "mode": "all"}},
        {"check": {"type": "regex", "pattern": "ORD-\\d+", "ignore_case": True}},
        {"check": {"type": "length", "unit": "words", "max": 100}, "weight": 2},
        {"check": {"type": "json", "keys": ["id"]}},
        {"check": {"type": "starts_with", "text": "Hi"}},
        {"check": {"type": "ends_with", "text": "Bye", "case_sensitive": True}},
        {"check": {"type": "bullets", "min": 2}},
        {"requirement": "Shouts", "check": {"type": "case", "case": "upper"}, "weight": -1},
    ]
}

EVERY_CHECK_DUMPED = [
    {
        "requirement": "Contains all of 'a', 'b'",
        "id": "contains-all-of-a-b",
        "check": {"type": "contains", "text": ["a", "b"], "mode": "all"},
    },
    {
        "requirement": "Matches /ORD-\\d+/",
        "id": "matches-ord-d",
        "check": {"type": "regex", "pattern": "ORD-\\d+", "ignore_case": True},
    },
    {
        "requirement": "At most 100 words",
        "weight": 2.0,
        "id": "at-most-100-words",
        "check": {"type": "length", "max": 100},
    },
    {
        "requirement": "Is a JSON object with keys id",
        "id": "is-a-json-object-with-keys",
        "check": {"type": "json", "keys": ["id"]},
    },
    {
        "requirement": "Starts with 'Hi'",
        "id": "starts-with-hi",
        "check": {"type": "starts_with", "text": "Hi"},
    },
    {
        "requirement": "Ends with 'Bye'",
        "id": "ends-with-bye",
        "check": {"type": "ends_with", "text": "Bye", "case_sensitive": True},
    },
    {
        "requirement": "Has between 2 and any number of list items",
        "id": "has-between-2-and-any-number",
        "check": {"type": "bullets", "min": 2},
    },
    {
        "requirement": "Shouts",
        "weight": -1.0,
        "id": "shouts",
        "check": {"type": "case", "case": "upper"},
    },
]

PRESET_FINGERPRINTS = {
    "agent-run": "bed85399c9fa14619398c026c9e0fcd3b37a6a9e7c12c04c8c398dace2fe1d90",
    "code-answer": "fa6003501c322da03267b32fa82c29e20335d55cd9e5db86fb1f9428111cb5fe",
    "instruction-following": "877a104c3227bbd7a106bed0b4fe30a000b1fe46798f951250779fc517271682",
    "rag-answer": "54fd76b3e14e6eed4c8446be6cdc4eaf4051eacbab603c69b9d51e62ff4f003c",
    "refusal": "5fd9bc81a6991aac26e1854f94966d99fbd0e8e625911695fd386409062b00fa",
    "summary": "f8552dd9b036610a39c1e12da8a0dd181011830bea0a5ef24ba9ebd63602cd42",
    "support-reply": "7da6a51df6daac9b8c68f16cbe978599363231003a97a3a03fc9f1ee3aa13655",
}

EXPECTED_TAGS = (
    "'contains', 'regex', 'length', 'json', 'starts_with', 'ends_with', 'bullets', 'case', "
    "'function'"
)


def test_built_in_checks_load_and_dump_as_in_0_4_1():
    rubric = Rubric.from_dict(EVERY_CHECK)
    assert rubric.to_dict() == {"criteria": EVERY_CHECK_DUMPED}
    assert rubric.fingerprint() == (
        "a95ea7cdb200dd5795ff47b862da2eaa4ecc490e5ff6a8047f07e73449a3ccf5"
    )
    assert Rubric.from_dict(rubric.to_dict()).fingerprint() == rubric.fingerprint()
    assert rubric.model_dump(mode="json")["criteria"][0]["check"] == {
        "type": "contains",
        "text": ["a", "b"],
        "mode": "all",
        "case_sensitive": False,
    }


def test_preset_fingerprints_are_the_ones_0_4_1_gave():
    assert {name: presets.load(name).fingerprint() for name in presets.names()} == (
        PRESET_FINGERPRINTS
    )


def test_a_typo_in_a_check_type_reads_as_in_0_4_1():
    with pytest.raises(RubricFormatError) as found:
        Rubric.from_dict({"criteria": [{"check": {"type": "contain", "text": "x"}}]})
    assert str(found.value) == (
        "criterion 0 is invalid, value input tag 'contain' found using 'type' does not "
        f"match any of the expected tags: {EXPECTED_TAGS}"
    )
    with pytest.raises(ValidationError) as raised:
        Criterion(check={"type": "contain", "text": "x"})
    errors = raised.value.errors()
    assert [e["type"] for e in errors] == ["union_tag_invalid"]
    assert str(raised.value).splitlines()[1] == (
        f"  Input tag 'contain' found using 'type' does not match any of the expected tags: "
        f"{EXPECTED_TAGS} [type=union_tag_invalid, input_value={{'type': 'contain', "
        "'text': 'x'}, input_type=dict]"
    )


class OldCriterion(BaseModel):
    # the check field as 0.4.1 declared it
    check: Check | None = None


def test_the_criterion_schema_is_the_one_0_4_1_had():
    for mode in ("validation", "serialization"):
        old = OldCriterion.model_json_schema(mode=mode)
        new = Criterion.model_json_schema(mode=mode)
        assert new["properties"]["check"] == old["properties"]["check"]
        assert {k: v for k, v in new["$defs"].items() if k != "Scale"} == old["$defs"]


# sha256 of each preset's model_dump_json and to_dict, as 0.4.1 gave them
PRESET_DUMPS = {
    "agent-run": "39f52f529751ba79e7b921402cc427cf8d3d9134af6257c5108a691263fc4046",
    "code-answer": "baf936a4c2a4da0e391dfd583c80d0c2fdead93143bc96667e5892b31a2bfcbf",
    "instruction-following": "581c8a39a93d632d6d91f5b9d20373de10149cb6660f639cd7668f166968f5c1",
    "rag-answer": "aafff771026ac460abb09d0d50c7b58a20b12539fa8a63e3fd344b2a11d3b261",
    "refusal": "abe109ff572577e40f7dd59c94a3bfbaefb464205a2c9f85abe84ee8382ee974",
    "summary": "a62c790aaacc4c5ca5a02bae51a6893bd77b8f966ba1298fb6b89830c04b354c",
    "support-reply": "a728cdc871ccfd53134d7cebf9d5a25e1056289c2ddeda149354ce6fbe601e24",
}


def test_presets_dump_as_in_0_4_1():
    found = {}
    for name in presets.names():
        rubric = presets.load(name)
        text = rubric.model_dump_json() + "\n" + json.dumps(rubric.to_dict(), sort_keys=True)
        found[name] = hashlib.sha256(text.encode()).hexdigest()
    assert found == PRESET_DUMPS


class WordLimit(Length):
    # a subclass of a built in check with a field of its own, which 0.4.1 left out of dumps
    note: str = ""


DUMP_OPTIONS = [
    {},
    {"mode": "json"},
    {"exclude_none": True},
    {"exclude_defaults": True},
    {"exclude_unset": True},
    {"by_alias": True},
    {"round_trip": True},
]


def test_a_subclass_of_a_built_in_check_dumps_as_in_0_4_1():
    mine = Criterion(check=WordLimit(unit="words", max=50, note="house style"))
    plain = Criterion(check=Length(unit="words", max=50))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for options in DUMP_OPTIONS:
            assert mine.model_dump(**options) == plain.model_dump(**options)
        assert mine.model_dump_json() == plain.model_dump_json()
        assert mine.model_dump(mode="json")["check"] == {
            "type": "length",
            "unit": "words",
            "min": None,
            "max": 50,
        }
        rubric = Rubric([mine, Criterion("Is polite")])
        assert rubric.fingerprint() == (
            "1c68573c3479e0ff4359783e10a7d0e0ed0fa0eaed13d0efb3eecea125ea4191"
        )


def test_plugin_checks_dump_their_own_fields(site):
    class Tally(BaseCheck):
        type: Literal["tally"] = "tally"
        words: tuple[str, ...]
        limit: int | None = None
        label: str = Field("", alias="tag")

        def run(self, response):
            return Outcome(1.0)

        def describe(self):
            return "Counts " + ", ".join(self.words)

    criterion = Criterion(check=Tally(words=("a", "b"), tag="x"))
    full = {"type": "tally", "words": ("a", "b"), "limit": None, "label": "x"}
    in_json = {**full, "words": ["a", "b"]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert criterion.model_dump()["check"] == full
        assert criterion.model_dump(mode="json")["check"] == in_json
        assert json.loads(criterion.model_dump_json())["check"] == in_json
        assert criterion.model_dump(exclude_none=True)["check"] == {
            "type": "tally",
            "words": ("a", "b"),
            "label": "x",
        }
        assert criterion.model_dump(exclude_defaults=True)["check"] == {
            "words": ("a", "b"),
            "label": "x",
        }
        assert criterion.model_dump(by_alias=True)["check"] == {
            "type": "tally",
            "words": ("a", "b"),
            "limit": None,
            "tag": "x",
        }
        assert criterion.model_dump(include={"check": {"type"}}) == {"check": {"type": "tally"}}
        dumped = criterion.model_dump(mode="json", by_alias=True)
    # and it loads back as it was once the type is a plugin
    plugins.register(plugins.CHECKS, "tally", Tally)
    assert Criterion.model_validate(dumped) == criterion
    other = Criterion(check=Tally(words=("a", "b"), tag="y"))
    assert Rubric([other]).fingerprint() != Rubric([criterion]).fingerprint()


# built in names never reach the plugin machinery


def test_built_ins_never_look_for_plugins(site, monkeypatch):
    def nope(*args, **kwargs):
        raise AssertionError("looked for a plugin")

    monkeypatch.setattr(importlib.metadata, "entry_points", nope)
    monkeypatch.setattr(plugins, "find", nope)
    assert isinstance(from_spec("ollama:x"), Ollama)
    assert from_spec("vllm:m").base_url == "http://localhost:8000/v1"
    assert from_spec("llama.cpp:any").base_url == "http://localhost:8080/v1"
    assert decision_model("laya:auto").name == "auto"
    assert Criterion(check={"type": "contains", "text": "x"}).check == Contains(text="x")
    Rubric.from_dict(EVERY_CHECK)
    args = ["grade", "r.yaml", "-r", "x", "-j", "vllm:m", "-g", "batched"]
    assert type(make_grader(build_parser().parse_args(args))).__name__ == "Batched"
    assert plugins.used() == []


def test_built_in_names_stay_built_in(site):
    for name in ("ollama", "vllm", "llama.cpp", "jev", "transformers"):
        with pytest.raises(ValueError, match="built in"):
            plugins.register(plugins.JUDGES, name, Provider("http://localhost:1/v1"))
    with pytest.raises(ValueError, match="built in"):
        plugins.register(plugins.CHECKS, "contains", Contains)
    site.install(
        "shadow",
        entry_points={
            plugins.JUDGES: {"vllm": "shadow_mod:provider"},
            plugins.CHECKS: {"contains": "shadow_mod:Thing"},
        },
        modules={"shadow_mod": "raise RuntimeError('imported')\n"},
    )
    assert from_spec("vllm:m").base_url == "http://localhost:8000/v1"
    assert isinstance(Criterion(check={"type": "contains", "text": "x"}).check, Contains)
    assert "shadow_mod" not in sys.modules


def test_register_rules(site):
    local = Provider("http://localhost:9999/v1")
    with pytest.raises(ValueError, match="lower case"):
        plugins.register(plugins.JUDGES, "Acme", local)
    with pytest.raises(ValueError, match="unknown plugin group"):
        plugins.register("tessera.graders", "acme", local)
    plugins.register(plugins.JUDGES, "mine", local)
    with pytest.raises(ValueError, match="replace=True"):
        plugins.register(plugins.JUDGES, "mine", local)
    plugins.register(plugins.JUDGES, "mine", Provider("http://localhost:9998/v1"), replace=True)
    assert from_spec("mine:m").base_url == "http://localhost:9998/v1"
    assert plugins.used() == [{"group": "tessera.judges", "name": "mine"}]


# judge providers


def test_provider_plugin_works_like_a_built_in(site, monkeypatch):
    acme_judges(site, acme="acme_judges:provider")
    monkeypatch.setenv("ACME_KEY", "ak-secret-value")
    judge = from_spec("acme:m1")
    assert isinstance(judge, OpenAICompatible)
    assert judge.base_url == judge.home_url == "https://api.acme.test/v1"
    assert judge.api_key == "ak-secret-value"
    assert judge.cache_identity() == {}
    # somewhere else the key only goes when asked, as for the built in providers
    monkeypatch.setenv("TESSERA_FORWARD_KEYS", "0")
    moved = from_spec("acme:m1@https://proxy.test/v1")
    assert moved.api_key is None
    assert moved.cache_identity() == {"base_url": "https://proxy.test/v1"}
    assert from_spec("acme:m1@https://proxy.test/v1", forward_keys=True).api_key is not None
    monkeypatch.delenv("TESSERA_FORWARD_KEYS")
    assert from_spec("acme:m1@https://proxy.test/v1").api_key is None
    monkeypatch.setenv("TESSERA_FORWARD_KEYS", "1")
    assert from_spec("acme:m1@https://proxy.test/v1").api_key == "ak-secret-value"
    monkeypatch.delenv("ACME_KEY")
    with pytest.raises(ValueError, match="acme needs an api key, set ACME_KEY"):
        from_spec("acme:m1")
    assert plugins.used() == [
        {
            "group": "tessera.judges",
            "name": "acme",
            "distribution": "acme-judges",
            "version": "1.2",
        }
    ]


def test_a_provider_plugin_leaves_cache_keys_alone(site):
    messages = [{"role": "user", "content": "hi"}]

    def key():
        judge = OpenAICompatible("m", base_url="http://localhost:9999/v1")
        return CachedJudge(judge, Cache(None)).key(messages, {})

    before = key()
    acme_judges(site, acmelocal="acme_judges:local")
    from_spec("acmelocal:m")
    assert key() == before
    assert from_spec("acmelocal:m").cache_identity() == {}


async def test_factory_plugins(site):
    acme_judges(
        site,
        maker="acme_judges:factory",
        dmaker="acme_judges:decision",
        nothing="acme_judges:nothing",
    )
    judge = from_spec("maker:m1@http://box:1/v1", forward_keys=False, timeout=5)
    assert judge.name == "acme/m1"
    asked = sys.modules["acme_judges"].asked
    assert asked == [("m1", "http://box:1/v1", False, {"timeout": 5})]
    result = await PerCriterion(judge).grade(Rubric(["Is polite"]), "Thanks!")
    assert result.score == 1.0
    with pytest.raises(TypeError, match="made a decision model"):
        from_spec("dmaker:m")
    with pytest.raises(TypeError, match="which is not a judge"):
        from_spec("nothing:m")


def test_two_packages_with_one_name_are_both_refused(site):
    site.install("acme-one", entry_points={plugins.JUDGES: {"dup": "dup_one:provider"}})
    site.install("acme-two", "2.0", entry_points={plugins.JUDGES: {"dup": "dup_two:provider"}})
    with pytest.raises(ValueError) as found:
        from_spec("dup:m")
    assert "acme-one 1.0" in str(found.value) and "acme-two 2.0" in str(found.value)
    assert "register" in str(found.value)
    plugins.register(plugins.JUDGES, "dup", Provider("http://localhost:9999/v1"))
    assert from_spec("dup:m").base_url == "http://localhost:9999/v1"


def test_broken_plugins_say_why_and_break_nothing_else(site, caplog):
    caplog.set_level(logging.WARNING, logger="tessera.plugins")
    site.install(
        "acme-broken",
        "0.3",
        entry_points={plugins.JUDGES: {"exploding": "boom:p"}},
        modules={"boom": "raise RuntimeError('broken at import')\n"},
    )
    acme_judges(
        site,
        missing="no_such_module:provider",
        wrong="acme_judges:number",
        acmelocal="acme_judges:local",
    )
    with pytest.raises(ValueError, match="ModuleNotFoundError") as missing:
        from_spec("missing:m")
    assert str(missing.value).startswith(built_in_message("missing")[:40])
    assert "acme-judges 1.2" in str(missing.value)
    with pytest.raises(ValueError, match="RuntimeError: broken at import"):
        from_spec("exploding:m")
    with pytest.raises(ValueError, match="int is neither a Provider nor a function"):
        from_spec("wrong:m")
    with pytest.raises(ValueError, match="ModuleNotFoundError"):
        from_spec("missing:m")
    # each failure is logged once however often the name is asked for
    logged = [r.getMessage() for r in caplog.records]
    assert len([m for m in logged if "'missing'" in m]) == 1
    assert len(logged) == 3
    assert from_spec("acmelocal:m").base_url == "http://localhost:9999/v1"
    assert from_spec("vllm:m").base_url == "http://localhost:8000/v1"


def test_unreadable_metadata_is_named_too(site, monkeypatch):
    def broken(**kwargs):
        raise OSError("disk on fire")

    monkeypatch.setattr(importlib.metadata, "entry_points", broken)
    with pytest.raises(ValueError, match="could not be read, OSError: disk on fire"):
        from_spec("acme:m")
    assert from_spec("vllm:m").base_url == "http://localhost:8000/v1"


def test_plugins_off(site, monkeypatch):
    acme_judges(site, acmelocal="acme_judges:local")
    monkeypatch.setenv("TESSERA_PLUGINS", "0")
    with pytest.raises(ValueError) as found:
        from_spec("acmelocal:m")
    assert str(found.value) == built_in_message("acmelocal")
    assert plugins.names(plugins.JUDGES) == []
    plugins.register(plugins.JUDGES, "mine", Provider("http://localhost:9998/v1"))
    assert from_spec("mine:m").base_url == "http://localhost:9998/v1"
    monkeypatch.delenv("TESSERA_PLUGINS")
    assert from_spec("acmelocal:m").base_url == "http://localhost:9999/v1"


def test_names_come_from_metadata_alone(site):
    acme_judges(site, acme="acme_judges:provider", acmelocal="acme_judges:local")
    plugins.register(plugins.JUDGES, "ferret", Provider("http://localhost:1/v1"))
    assert plugins.names(plugins.JUDGES) == ["acme", "acmelocal", "ferret"]
    with pytest.raises(ValueError) as found:
        from_spec("nope:m")
    assert "try one of acme, acmelocal" in str(found.value) and ", ferret," in str(found.value)
    assert "acme_judges" not in sys.modules


# check types


RUBRIC = """
criteria:
  - requirement: Says thanks
    check: {type: wordlist, words: [thanks, cheers]}
    weight: 2
  - Is polite
"""


async def test_check_plugin_in_a_rubric_file(site):
    acme_checks(site, wordlist="acme_checks:WordList")
    rubric = Rubric.from_yaml(RUBRIC)
    judge = FunctionJudge(lambda messages: "reason: fine\nverdict: YES")
    result = await rubric.grade("Thanks a lot", judge=judge)
    assert result.criteria[0].verdict is Verdict.MET and result.score == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = rubric.to_dict()
        fingerprint = rubric.fingerprint()
    assert data["criteria"][0]["check"] == {"type": "wordlist", "words": ["thanks", "cheers"]}
    assert Rubric.from_dict(data).fingerprint() == fingerprint
    fewer = RUBRIC.replace("[thanks, cheers]", "[thanks]")
    assert Rubric.from_yaml(fewer).fingerprint() != fingerprint
    assert plugins.used()[0]["distribution"] == "acme-checks"


def test_check_objects_need_no_plugin(site):
    class Inline(BaseCheck):
        type: Literal["inline"] = "inline"
        size: int = 3

        def run(self, response):
            return Outcome(1.0 if len(response) <= self.size else 0.0)

        def describe(self):
            return f"At most {self.size} characters"

    rubric = Rubric([Criterion(check=Inline(size=5))])
    assert rubric.criteria[0].requirement == "At most 5 characters"
    assert grade_checks(rubric, "hi").score == 1.0
    assert rubric.to_dict()["criteria"][0]["check"] == {"type": "inline", "size": 5}
    other = Rubric([Criterion(check=Inline(size=6))])
    assert other.fingerprint() != rubric.fingerprint()
    # loading it back needs the type offered as a plugin, and says so as it always did
    with pytest.raises(RubricFormatError, match="input tag 'inline'"):
        Rubric.from_dict(rubric.to_dict())
    plugins.register(plugins.CHECKS, "inline", Inline)
    assert Rubric.from_dict(rubric.to_dict()).fingerprint() == rubric.fingerprint()


def test_a_raising_plugin_check_is_left_ungraded(site, monkeypatch):
    acme_checks(site, explodes="acme_checks:Explodes")
    rubric = Rubric.from_dict(
        {
            "criteria": [
                {"check": {"type": "explodes"}},
                {"check": {"type": "contains", "text": "x"}},
            ]
        }
    )
    found = grade_checks(rubric, "x")
    assert found.criteria[0].verdict is Verdict.ERROR
    assert found.criteria[0].error.startswith("check raised RuntimeError")
    assert found.score == 1.0 and found.coverage == 0.5

    # built in checks and their subclasses still count as failed
    class Mine(Contains):
        pass

    def boom(self, response):
        raise RuntimeError("boom")

    monkeypatch.setattr(Contains, "run", boom)
    for check in (Contains(text="x"), Mine(text="x")):
        result = grade_checks(Rubric([Criterion("Has x", check=check)]), "x")
        assert result.criteria[0].verdict is Verdict.UNMET
        assert "counted as failed" in result.criteria[0].reason


def test_broken_check_plugins_say_why(site):
    acme_checks(
        site,
        mislabelled="acme_checks:Mislabelled",
        notacheck="acme_checks:Outcome",
        shadow="acme_checks:Shadow",
        gone="acme_checks:Gone",
    )
    cases = {
        "mislabelled": "its type is 'other', it should be 'mislabelled'",
        "notacheck": "not a subclass of tessera.checks.BaseCheck",
        "shadow": "it is a built in check, Shadow",
        "gone": "AttributeError: ",
    }
    for kind, reason in cases.items():
        with pytest.raises(RubricFormatError) as found:
            Rubric.from_dict({"criteria": [{"check": {"type": kind}}]})
        # the case is kept, the names in it are class and exception names
        assert f"criterion 0 is invalid, value check type '{kind}' is not available, " in str(
            found.value
        )
        assert reason in str(found.value)
    assert isinstance(Criterion(check={"type": "contains", "text": "x"}).check, Contains)


# the mcp server reaches no plugin unless its operator says so


async def test_mcp_rubrics_use_plugin_checks_only_when_listed(site, monkeypatch):
    acme_checks(site, wordlist="acme_checks:WordList")
    text = "criteria:\n  - check: {type: wordlist, words: [thanks]}\n"
    with pytest.raises(RubricFormatError) as refused:
        load_rubric(text)
    # the env variable as it has to be set
    assert str(refused.value) == (
        "criterion 0 is invalid, value check type 'wordlist' is not available, the plugin "
        "'wordlist' isn't allowed here, list it in TESSERA_MCP_CHECKS to allow it"
    )
    assert "acme_checks" not in sys.modules
    # a typo reads as it always did
    with pytest.raises(RubricFormatError, match="does not match any of the expected tags"):
        load_rubric("criteria:\n  - check: {type: contain, text: x}\n")
    monkeypatch.setenv("TESSERA_MCP_CHECKS", "other, wordlist")
    assert (await grade(text, "Thanks!"))["score"] == 1.0
    # and outside the server the same rubric needs nothing listed
    monkeypatch.delenv("TESSERA_MCP_CHECKS")
    assert Rubric.from_yaml(text).criteria[0].check.type == "wordlist"


def test_mcp_wildcard_leaves_plugin_providers_out(site, monkeypatch):
    acme_judges(site, acmelocal="acme_judges:local")
    monkeypatch.setenv("TESSERA_MCP_JUDGES", "*")
    with pytest.raises(ValueError, match="doesn't ship with tessera"):
        pick_judge("acmelocal:m")
    with pytest.raises(ValueError, match="doesn't ship with tessera"):
        pick_judge("nosuch:m")
    assert "acme_judges" not in sys.modules
    assert pick_judge("vllm:m").base_url == "http://localhost:8000/v1"
    monkeypatch.setenv("TESSERA_MCP_JUDGES", "*, acmelocal:m")
    assert pick_judge("acmelocal:m").base_url == "http://localhost:9999/v1"
    monkeypatch.setenv("TESSERA_JUDGE", "acmelocal:other")
    assert pick_judge(None).model == "other"


def test_only_refuses_before_importing(site):
    acme_checks(site, wordlist="acme_checks:WordList")
    with plugins.only(plugins.CHECKS, ["something"], "ask nicely"):
        assert plugins.find(plugins.CHECKS, "wordlist", lambda found: None) is None
        assert plugins.why(plugins.CHECKS, "wordlist") == (
            "the plugin 'wordlist' isn't allowed here, ask nicely"
        )
        assert plugins.why(plugins.CHECKS, "nothing") is None
    assert "acme_checks" not in sys.modules
    assert plugins.find(plugins.CHECKS, "wordlist", lambda found: None) is not None


# run manifests


def test_manifest_lists_plugins_only_when_used(site):
    assert "plugins" not in manifest.build()
    acme_judges(site, acmelocal="acme_judges:local")
    assert "plugins" not in manifest.build()
    from_spec("acmelocal:m")
    assert manifest.build()["plugins"] == [
        {
            "group": "tessera.judges",
            "name": "acmelocal",
            "distribution": "acme-judges",
            "version": "1.2",
        }
    ]
