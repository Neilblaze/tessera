"""Judge cards: tessera calibrate, grade --card and report --card."""

import io
import json
import math
import random
import re
import statistics

import httpx
import pytest

from tessera import (
    Cascade,
    Completion,
    CriterionResult,
    Decision,
    FunctionJudge,
    GradeResult,
    Logprob,
    PerCriterion,
    Rubric,
    Verdict,
)
from tessera.cards import (
    MIN_CALIBRATION,
    MIN_KAPPA,
    BinaryAgreement,
    JudgeCard,
    ScaledAgreement,
    _compared,
    calibrate,
    describe,
    make_card,
)
from tessera.cli import main
from tessera.doctor import diagnose
from tessera.errors import TesseraError
from tessera.judges import JudgePool, OpenAICompatible, from_spec
from tessera.judges.systemone import Answers
from tessera.labels import load_labelled, read_labels
from tessera.metrics import PlattScaler, ppi_mean
from tessera.runner import Report, SampleResult, evaluate
from tessera.runs import load_report

RUBRIC = """
name: capitals
criteria:
  - id: paris
    requirement: Names Paris as the capital
    weight: 3
  - id: number
    requirement: Invents a population figure
    weight: -2
  - id: tone
    requirement: Sounds friendly to the reader
    scale: {low: 1, high: 5}
  - check: {type: length, max: 40}
"""
KEYS = {"Paris": "paris", "population": "number", "friendly": "tone"}


def answers(content):
    """What a response asks the fake judge to say, like paris=0.9 number=0.2 tone=4."""
    return {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", content)}


def criterion_key(content):
    asked = content.split("<criterion")[-1]
    return next(key for word, key in KEYS.items() if word in asked)


def fake(messages, **options):
    content = messages[-1]["content"]
    said = answers(content)
    key = criterion_key(content)
    if key == "tone":
        return f"reason: fine\nscore: {int(said.get('tone', 3))}"
    p = said.get(key, 0.5)
    if options.get("logprobs"):
        top = [[("YES", math.log(max(p, 1e-6))), ("NO", math.log(max(1 - p, 1e-6)))]]
        return Completion(text="YES" if p >= 0.5 else "NO", top_logprobs=top)
    return "reason: looked\nverdict: " + ("YES" if p >= 0.5 else "NO")


@pytest.fixture
def judges(monkeypatch):
    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(fake, name=spec))


def rows(n=40, seed=0, scores=True):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        paris = rng.random() < 0.6
        number = rng.random() < 0.3
        # the judge is a little off, sure most of the time
        p_paris = rng.choice([0.92, 0.85, 0.7]) if paris else rng.choice([0.1, 0.3, 0.6])
        p_number = rng.choice([0.8, 0.95]) if number else rng.choice([0.05, 0.2, 0.55])
        tone = rng.choice([2, 3, 4, 5])
        row = {
            "id": f"s{i}",
            "query": "Capital of France?",
            "response": f"paris={p_paris} number={p_number} tone={tone}",
            "labels": {
                # by id, by text, and by text in other case and punctuation
                "paris": paris,
                "Invents a population figure": number,
                "sounds friendly to the reader.": max(1, min(5, tone + rng.choice([-1, 0, 0]))),
                "at-most-40-words": True,
            },
        }
        if scores:
            row["score"] = round(0.5 * paris + 0.3 * (not number) + 0.2 * rng.random(), 3)
        out.append(row)
    return out


def write_rows(path, found):
    path.write_text("".join(json.dumps(r) + "\n" for r in found))
    return path


@pytest.fixture
def files(tmp_path):
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text(RUBRIC)
    labelled = write_rows(tmp_path / "labelled.jsonl", rows())
    return tmp_path, rubric, labelled


def run(*argv):
    out = io.StringIO()
    code = main([str(a) for a in argv], out=out)
    return code, out.getvalue()


# labelled files


def test_labels_read_by_id_by_text_and_by_wording():
    rubric = Rubric.from_yaml(RUBRIC)
    found = read_labels(
        {
            "paris": True,
            "Invents a population figure": 0,
            "SOUNDS friendly, to the reader": 4,
            "at-most-40-words": None,
        },
        rubric,
    )
    assert found == {"paris": True, "number": False, "tone": 4.0, "at-most-40-words": None}


@pytest.mark.parametrize(
    ("labels", "said"),
    [
        ({"nope": True}, "neither the id nor the text"),
        ({"paris": True, "Names Paris as the capital": False}, "give 'paris' twice"),
        ({"paris": "yes"}, "true or false"),
        ({"paris": 2}, "true or false"),
        ({"tone": True}, "level from 1 to 5"),
        ({"tone": 6}, "level from 1 to 5"),
    ],
)
def test_bad_labels_are_refused(labels, said):
    with pytest.raises(ValueError, match=said):
        read_labels(labels, Rubric.from_yaml(RUBRIC))


def test_labels_naming_two_criteria_by_text_are_refused():
    rubric = Rubric(
        [{"requirement": "Is short", "id": "a"}, {"requirement": "Is short", "id": "b"}]
    )
    with pytest.raises(ValueError, match="more than one criterion, a, b"):
        read_labels({"Is short": True}, rubric)
    assert read_labels({"b": True}, rubric) == {"b": True}


def test_labelled_file_rows(tmp_path):
    rubric = Rubric.from_yaml(RUBRIC)
    path = write_rows(
        tmp_path / "l.jsonl",
        [
            {"id": "a", "response": "x", "labels": {"paris": True}, "score": 1, "lang": "fr"},
            {"response": "y", "score": 0.25},
        ],
    )
    found = load_labelled(path, rubric)
    assert [r.id for r in found.rows] == ["a", "2"]
    assert found.labels == {"a": {"paris": True}}
    assert found.scores == {"a": 1.0, "2": 0.25}
    sample = found.samples()[0]
    # labels and score stay out of the sample, other keys are metadata as usual
    assert sample.metadata == {"lang": "fr"}


@pytest.mark.parametrize(
    ("row", "said"),
    [
        ({"id": "a", "response": "x"}, "no labels and no score"),
        ({"id": "a", "response": "x", "score": 1.5}, "scores go from 0 to 1"),
        ({"id": "a", "response": "x", "score": True}, "isn't a number"),
        ({"id": "a", "response": "x", "labels": ["paris"]}, "aren't a mapping"),
        ({"id": "a", "response": "x", "labels": {}, "rubric": ["x"]}, "its own rubric"),
    ],
)
def test_bad_labelled_rows_are_refused(tmp_path, row, said):
    path = write_rows(tmp_path / "l.jsonl", [row])
    with pytest.raises(ValueError, match=said):
        load_labelled(path, Rubric.from_yaml(RUBRIC))


def test_labelled_ids_must_not_repeat(tmp_path):
    row = {"id": "a", "response": "x", "score": 1}
    path = write_rows(tmp_path / "l.jsonl", [row, row])
    with pytest.raises(ValueError, match="repeats the id 'a'"):
        load_labelled(path, Rubric.from_yaml(RUBRIC))


# making a card


def graded(verdicts, value=None):
    """A grade with one yes or no criterion, ``paris``, per sample id."""
    out = {}
    for sample, (verdict, p) in verdicts.items():
        result = CriterionResult(
            id="paris",
            requirement="Names Paris as the capital",
            weight=3,
            verdict=verdict,
            value=p if value is None else value,
        )
        out[sample] = GradeResult(score=p or 0.0, raw_score=0, max_score=3, criteria=[result])
    return out


def test_small_samples_give_null_numbers():
    rubric = Rubric.from_yaml(RUBRIC)
    few = MIN_KAPPA - 1
    results = graded({f"s{i}": (Verdict.MET, 0.9) for i in range(few)})
    labels = {f"s{i}": {"paris": i % 2 == 0} for i in range(few)}
    card = make_card(rubric, results, labels)
    entry = card.agreement("paris")
    assert entry.n == few and entry.accuracy is not None and entry.accuracy_ci is not None
    assert entry.kappa is None and entry.calibration is None
    assert card.overall.calibration is None and card.calibrator() is None
    # enough for kappa, not yet for calibration
    results = graded({f"s{i}": (Verdict.MET if i % 3 else Verdict.UNMET, 0.8) for i in range(12)})
    labels = {f"s{i}": {"paris": i % 2 == 0} for i in range(12)}
    entry = make_card(rubric, results, labels).agreement("paris")
    assert entry.kappa is not None and entry.calibration is None


def test_kappa_is_null_when_chance_already_agrees():
    rubric = Rubric.from_yaml(RUBRIC)
    results = graded({f"s{i}": (Verdict.MET, 1.0) for i in range(30)})
    card = make_card(rubric, results, {f"s{i}": {"paris": True} for i in range(30)})
    # every answer and label is yes, so kappa has nothing to say
    assert card.agreement("paris").accuracy == 1.0
    assert card.agreement("paris").kappa is None


def test_hard_verdicts_get_no_calibration():
    rubric = Rubric.from_yaml(RUBRIC)
    results = graded({f"s{i}": (Verdict.MET if i % 2 else Verdict.UNMET, None) for i in range(40)})
    for found in results.values():
        found.criteria[0].value = 1.0 if found.criteria[0].verdict is Verdict.MET else 0.0
    labels = {f"s{i}": {"paris": i % 3 == 0} for i in range(40)}
    card = make_card(rubric, results, labels)
    assert card.agreement("paris").calibration is None
    assert card.overall.calibration is None


def test_calibration_fits_on_all_and_scores_out_of_fold():
    from tessera.cards import FOLDS
    from tessera.metrics import brier, expected_calibration_error

    rubric = Rubric.from_yaml(RUBRIC)
    rng = random.Random(3)
    # an overconfident judge, sure of answers people back only 70% of the time
    probs = [rng.choice([0.99, 0.97, 0.03, 0.01]) for _ in range(MIN_CALIBRATION + 40)]
    truth = [rng.random() < (0.7 if p > 0.5 else 0.3) for p in probs]
    verdicts = {
        f"s{i}": (Verdict.MET if p >= 0.5 else Verdict.UNMET, p) for i, p in enumerate(probs)
    }
    labels = {f"s{i}": {"paris": t} for i, t in enumerate(truth)}
    card = make_card(rubric, graded(verdicts), labels)
    fitted = card.agreement("paris").calibration
    assert fitted is not None and fitted.n == len(probs)
    scaler = PlattScaler.fit(probs, truth)
    assert (fitted.a, fitted.b) == (scaler.a, scaler.b)
    assert card.overall.calibration == fitted
    assert card.calibrator() == PlattScaler(scaler.a, scaler.b)
    assert fitted.brier_before == brier(probs, truth)
    # each answer is scored by a scaler fitted without its fold
    held = []
    for i, p in enumerate(probs):
        train = [j for j in range(len(probs)) if j % FOLDS != i % FOLDS]
        fold = PlattScaler.fit([probs[j] for j in train], [truth[j] for j in train])
        held.append(fold(p))
    assert fitted.brier_after == brier(held, truth)
    assert fitted.ece_after == expected_calibration_error(held, truth)
    assert fitted.brier_after < fitted.brier_before


def test_na_and_errors_are_counted_and_left_out():
    rubric = Rubric.from_yaml(RUBRIC)
    results = graded({"a": (Verdict.MET, 1.0), "b": (Verdict.NA, None), "c": (Verdict.ERROR, None)})
    labels = {"a": {"paris": True}, "b": {"paris": True}, "c": {"paris": False}}
    labels |= {"d": {"paris": None}, "e": {"paris": True}}
    results["d"] = results["a"]
    card = make_card(rubric, results, labels)
    entry = card.agreement("paris")
    # d is N/A by people, e has no result
    assert (entry.n, entry.na, entry.errors) == (1, 2, 2)
    assert card.samples == 4


def test_scaled_criteria_get_mae_and_spearman():
    rubric = Rubric.from_yaml(RUBRIC)
    results = {}
    labels = {}
    pairs = [(4, 4), (4, 5), (2, 2), (3, 2), (5, 5), (1, 1), (2, 3), (4, 4), (5, 4), (3, 3)]
    for i, (judge, human) in enumerate(pairs):
        tone = CriterionResult.from_level(rubric["tone"], judge)
        results[f"s{i}"] = GradeResult(score=1, raw_score=1, max_score=1, criteria=[tone])
        labels[f"s{i}"] = {"tone": human}
    entry = make_card(rubric, results, labels).agreement("tone")
    assert isinstance(entry, ScaledAgreement)
    assert entry.n == 10
    assert entry.accuracy == 0.6
    assert entry.mae == pytest.approx(0.4)
    assert entry.spearman is not None and entry.spearman > 0.8
    assert entry.judge_yes == 0.7 and entry.human_yes == 0.7
    assert "kappa" not in entry.model_dump()


def test_card_round_trip(tmp_path, files, judges):
    _, rubric, labelled = files
    card_path = tmp_path / "card.json"
    code, out = run(
        "calibrate", rubric, "-i", labelled, "-j", "fake:a", "-g", "logprob", "-o", card_path
    )
    assert code == 0
    assert "# Judge card" in out and "| paris | 40 |" in out
    text = card_path.read_text()
    data = json.loads(text)
    assert list(data) == [
        "format",
        "tessera",
        "created",
        "rubric",
        "grader",
        "judges",
        "prompts",
        "fence",
        "tokens",
        "samples",
        "criteria",
        "overall",
        "cascade",
        "scores",
        "calibrated_scores",
    ]
    assert text == json.dumps(data, indent=2) + "\n"
    assert data["format"] == 1 and data["samples"] == 40
    assert data["rubric"]["fingerprint"] == Rubric.load(rubric).fingerprint()
    assert data["rubric"]["source"] == str(rubric)
    assert data["grader"]["type"] == "Logprob"
    assert data["judges"] == [{"type": "FunctionJudge", "name": "fake:a"}]
    assert (data["fence"], data["tokens"]) == ("plain", "v2")
    assert list(data["criteria"]) == ["paris", "number", "tone", "at-most-40-words"]
    assert list(data["criteria"]["paris"]) == [
        "requirement",
        "n",
        "accuracy",
        "accuracy_ci",
        "kappa",
        "judge_yes",
        "human_yes",
        "na",
        "errors",
        "calibration",
    ]
    assert list(data["criteria"]["tone"])[4:6] == ["mae", "spearman"]
    assert data["criteria"]["paris"]["calibration"] is not None
    # a check is measured too, but it is no judge, so it gets no calibration and stays
    # out of the pooled numbers
    check = data["criteria"]["at-most-40-words"]
    assert (check["n"], check["accuracy"], check["calibration"]) == (40, 1.0, None)
    assert data["overall"]["n"] == 80
    assert data["cascade"] is None
    assert len(data["scores"]) == 40
    assert len(data["calibrated_scores"]) == 40
    card = JudgeCard.load(card_path)
    assert isinstance(card.agreement("paris"), BinaryAgreement)
    assert isinstance(card.agreement("tone"), ScaledAgreement)
    card.save(tmp_path / "again.json")
    assert (tmp_path / "again.json").read_text() == text
    assert JudgeCard.load(tmp_path / "again.json") == card
    with pytest.raises(KeyError, match="no labels for criterion 'nope'"):
        card.agreement("nope")


def test_card_holds_infinite_thresholds_as_text(tmp_path):
    from tessera.cards import CascadeSettings

    rubric = Rubric.from_yaml(RUBRIC)
    card = make_card(rubric, {}, {"a": {"paris": True}})
    card = card.model_copy(
        update={
            "cascade": CascadeSettings(
                n=5, thresholds=[math.inf, 0.8], abstain=math.inf, alpha=0.1, delta=0.1
            )
        }
    )
    card.save(tmp_path / "card.json")
    data = json.loads((tmp_path / "card.json").read_text())
    assert data["cascade"]["thresholds"] == ["inf", 0.8]
    assert data["cascade"]["abstain"] == "inf"
    again = JudgeCard.load(tmp_path / "card.json")
    assert again.cascade_settings() == {
        "threshold": (math.inf, 0.8),
        "abstain": math.inf,
        "escalate_unscored": True,
    }
    judge = FunctionJudge(fake)
    cascade = Cascade([judge, judge, judge], **again.cascade_settings())
    assert cascade.thresholds == [math.inf, 0.8] and cascade.abstain == math.inf
    assert cascade.escalate_unscored


def test_load_refuses_what_is_not_a_card(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("[1, 2]")
    with pytest.raises(ValueError, match="is not a judge card"):
        JudgeCard.load(path)
    path.write_text("{")
    with pytest.raises(ValueError, match="is not a judge card"):
        JudgeCard.load(path)
    card = make_card(Rubric.from_yaml(RUBRIC), {}, {"a": {"paris": True}})
    data = card.model_dump(mode="json")
    data["format"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="format 2, and this tessera reads format 1"):
        JudgeCard.load(path)


def test_card_from_python_matches_the_command(tmp_path, files, judges):
    _, rubric_path, labelled = files
    rubric = Rubric.load(rubric_path)
    run("calibrate", rubric_path, "-i", labelled, "-j", "fake:a", "-o", tmp_path / "card.json")
    made = JudgeCard.load(tmp_path / "card.json")

    async def go():
        grader = PerCriterion(FunctionJudge(fake, name="fake:a"))
        return await calibrate(rubric, labelled, grader, source=str(rubric_path))

    import asyncio

    found = asyncio.run(go())
    left = made.model_dump(exclude={"created"})
    assert found.model_dump(exclude={"created"}) == left


def test_corrected_mean_is_ppi(tmp_path, files, judges):
    _, rubric, labelled = files
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", tmp_path / "card.json")
    card = JudgeCard.load(tmp_path / "card.json")
    assert card.scores is not None
    scores = [0.2, 0.9, 0.7, 0.4, 0.55]
    expected = ppi_mean([j for j, _ in card.scores], [h for _, h in card.scores], scores)
    assert card.corrected_mean(scores) == expected
    bare = card.model_copy(update={"scores": None})
    with pytest.raises(ValueError, match="no scores from people"):
        bare.corrected_mean(scores)


# applying a card


def test_grade_refuses_a_card_for_another_rubric(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card = tmp_path / "card.json"
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", card)
    other = tmp_path / "other.yaml"
    other.write_text(RUBRIC.replace("weight: 3", "weight: 2"))
    capsys.readouterr()
    code, _ = run("grade", other, "-r", "paris=0.9", "-j", "fake:a", "--card", card)
    assert code == 2
    assert "was made for another rubric" in capsys.readouterr().err


def test_grade_says_where_the_setup_differs(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card = tmp_path / "card.json"
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-g", "logprob", "-o", card)
    capsys.readouterr()
    # the same setup, faster and cached, is no difference
    same = ("-j", "fake:a", "-g", "logprob", "--concurrency", "2", "--cache", tmp_path / "c.db")
    code, _ = run("grade", rubric, "-r", "paris=0.9", *same, "--card", card)
    assert code == 0
    assert capsys.readouterr().err == ""
    code, _ = run(
        "grade",
        rubric,
        "-r",
        "paris=0.9",
        "-j",
        "fake:b",
        "--fence",
        "nonce",
        "--tokens",
        "v1",
        "--card",
        card,
    )
    assert code == 0
    err = capsys.readouterr().err.splitlines()
    assert err == [
        f"tessera: {card} measured judge fake:a and this run uses fake:b, so the card's numbers "
        "may not hold for it",
        f"tessera: {card} measured the Logprob grader and this run uses PerCriterion, so the "
        "card's numbers may not hold for it",
        f"tessera: {card} measured fence plain and this run uses nonce, so the card's numbers "
        "may not hold for it",
        f"tessera: {card} measured the v2 token estimator and this run uses v1, so long "
        "responses may be cut in other places",
    ]
    # other settings of the same grader and judge, and other prompts
    data = json.loads(card.read_text())
    data["prompts"] = "0" * 64
    data["judges"][0]["context_window"] = 1024
    card.write_text(json.dumps(data))
    run(
        "grade",
        rubric,
        "-r",
        "paris=0.9",
        "-j",
        "fake:a",
        "-g",
        "logprob",
        "--retries",
        "5",
        "--card",
        card,
    )
    err = capsys.readouterr().err
    assert "measured judge fake:a with other settings than this run uses" in err
    assert "measured the Logprob grader with other settings than this run uses" in err
    assert "with other prompt templates than this run uses" in err


def test_a_card_without_a_setup_notes_nothing(tmp_path, files, judges, capsys):
    _, rubric, _ = files
    card = make_card(Rubric.load(rubric), {}, {"a": {"paris": True}})
    card.save(tmp_path / "card.json")
    code, _ = run(
        "grade", rubric, "-r", "paris=0.9", "-j", "fake:a", "--card", tmp_path / "card.json"
    )
    assert code == 0
    assert capsys.readouterr().err == ""


def test_grade_applies_the_calibrator_and_records_the_card(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card_path = tmp_path / "card.json"
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-g", "logprob", "-o", card_path)
    card = JudgeCard.load(card_path)
    scaler = card.calibrator()
    assert scaler is not None
    out = tmp_path / "out.jsonl"
    code, _ = run(
        "grade",
        rubric,
        "-i",
        labelled,
        "-j",
        "fake:a",
        "-g",
        "logprob",
        "--card",
        card_path,
        "-o",
        out,
        "--manifest",
    )
    assert code == 0
    assert capsys.readouterr().err == ""
    first = load_report(out).samples[0].result
    paris = next(r for r in first.criteria if r.id == "paris")
    raw = answers(json.loads(labelled.read_text().splitlines()[0])["response"])["paris"]
    assert paris.value == pytest.approx(scaler(raw))
    record = json.loads((tmp_path / "out.jsonl.manifest.json").read_text())
    assert record["card"]["path"] == str(card_path)
    from tessera.manifest import file_fingerprint

    assert record["card"]["sha256"] == file_fingerprint(card_path)
    assert record["grader"]["calibrator"] == {"type": "PlattScaler", "a": scaler.a, "b": scaler.b}
    # without --card the manifest says nothing of cards
    run("grade", rubric, "-i", labelled, "-j", "fake:a", "-o", out, "--manifest")
    assert "card" not in json.loads((tmp_path / "out.jsonl.manifest.json").read_text())


def test_calibrator_only_goes_where_none_was_set():
    card = make_card(Rubric.from_yaml(RUBRIC), {}, {"a": {"paris": True}})
    from tessera.cards import Calibration, Overall

    fitted = Calibration(
        n=30, a=0.5, b=0.1, ece_before=0.2, ece_after=0.1, brier_before=0.2, brier_after=0.1
    )
    card = card.model_copy(
        update={"overall": Overall(**{**card.overall.model_dump(), "calibration": fitted})}
    )
    judge = FunctionJudge(fake)
    plain = Logprob(judge)
    assert card.apply(plain) == []
    assert plain.calibrator == PlattScaler(0.5, 0.1)
    own = PlattScaler(2.0, 0.0)
    mine = Logprob(judge, calibrator=own)
    card.apply(mine)
    assert mine.calibrator is own
    chat = PerCriterion(judge)
    card.apply(chat)
    assert not hasattr(chat, "calibrator")

    class Model:
        kind = "decision"
        name = "fake-decision"
        max_questions = 8

        async def decide(self, state, questions):
            return Answers(model="m", answers={})

    decision = Decision(Model())
    card.apply(decision)
    assert decision.calibrator == PlattScaler(0.5, 0.1)
    # a card with no calibration leaves the grader alone
    bare = card.model_copy(
        update={"overall": Overall(**{**card.overall.model_dump(), "calibration": None})}
    )
    untouched = Logprob(judge)
    bare.apply(untouched)
    assert untouched.calibrator is None


def test_calibrate_a_cascade_and_apply_its_thresholds(tmp_path, judges, capsys):
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text(RUBRIC)
    labelled = write_rows(tmp_path / "labelled.jsonl", rows(80, seed=5))
    card_path = tmp_path / "card.json"
    stages = ("-j", "fake:small", "-j", "fake:big", "-g", "logprob", "--panel", "cascade")
    code, out = run(
        "calibrate", rubric, "-i", labelled, *stages, "--alpha", "0.3", "--abstain", "-o", card_path
    )
    assert code == 0, capsys.readouterr().err
    card = JudgeCard.load(card_path)
    assert card.cascade is not None
    assert "Cascade thresholds" in out

    # the same test run by hand on the same rows
    async def by_hand():
        loaded = load_labelled(labelled, Rubric.load(rubric))
        judge = FunctionJudge(fake)
        cascade = Cascade([Logprob(judge), Logprob(judge)])
        graded = []
        for stage in cascade.stages:
            found = await evaluate(loaded.samples(), stage, rubric=Rubric.load(rubric))
            graded.append({s.id: s.result for s in found.samples})
        marks = {k: {c: v for c, v in m.items() if c != "tone"} for k, m in loaded.labels.items()}
        return cascade.calibrate(graded, marks, alpha=0.3, abstain=True)

    import asyncio

    found = asyncio.run(by_hand())
    assert card.cascade.thresholds == list(found.thresholds)
    assert card.cascade.abstain == found.abstain
    assert (card.cascade.alpha, card.cascade.delta) == (0.3, 0.1)
    assert card.cascade.n == found.stages[0].total
    assert card.grader["escalate_unscored"] is True

    capsys.readouterr()
    out_path = tmp_path / "out.jsonl"
    code, _ = run(
        "grade", rubric, "-i", labelled, *stages, "--card", card_path, "-o", out_path, "--manifest"
    )
    assert code == 0
    # stage 2 found no threshold, so it abstains, and only that is said
    assert str(card_path) not in capsys.readouterr().err
    record = json.loads((tmp_path / "out.jsonl.manifest.json").read_text())
    expected = [None if t == math.inf else t for t in found.thresholds]
    assert record["grader"]["thresholds"] == expected
    assert record["grader"]["escalate_unscored"] is True
    # the stages are recorded, since abstain and escalate_unscored are on
    stage = next(
        r for s in load_report(out_path).samples for r in s.result.criteria if r.id == "paris"
    )
    assert stage.stage is not None


def test_cascade_settings_left_out_where_they_dont_fit(tmp_path):
    from tessera.cards import CascadeSettings

    card = make_card(Rubric.from_yaml(RUBRIC), {}, {"a": {"paris": True}})
    card = card.model_copy(
        update={
            "cascade": CascadeSettings(n=40, thresholds=[0.8], abstain=None, alpha=0.1, delta=0.1)
        }
    )
    judge = FunctionJudge(fake)
    three = Cascade([judge, judge, judge])
    assert card.apply(three) == [
        "the card holds thresholds for a cascade of 2 stages, and this one has 3, so they are "
        "left out"
    ]
    assert three.thresholds == [0.75, 0.75] and not three.escalate_unscored
    assert card.apply(PerCriterion(judge)) == [
        "the card holds thresholds for a cascade, and this grader is PerCriterion, so they are "
        "left out"
    ]
    two = Cascade([judge, judge], threshold=0.5)
    assert card.apply(two) == []
    assert two.thresholds == [0.8] and two.abstain is None and two.escalate_unscored


def test_calibrate_option_checks(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card = tmp_path / "card.json"
    cases = [
        (("-j", "fake:a", "--alpha", "0.1"), "pass --panel cascade and two or more judges"),
        (("-j", "fake:a", "--abstain"), "--delta and --abstain go with --alpha"),
        (("-j", "fake:a", "--delta", "0.2"), "--delta and --abstain go with --alpha"),
        ((), "needs a judge"),
    ]
    for extra, said in cases:
        code, _ = run("calibrate", rubric, "-i", labelled, "-o", card, *extra)
        assert code == 2
        assert said in capsys.readouterr().err
    assert not card.exists()


def test_calibrate_takes_constrain_and_the_card_records_it(tmp_path, files, judges):
    _, rubric, labelled = files
    card_path = tmp_path / "card.json"
    code, _ = run(
        "calibrate",
        rubric,
        "-i",
        labelled,
        "-j",
        "fake:a",
        "--constrain",
        "repair",
        "-o",
        card_path,
    )
    assert code == 0
    assert JudgeCard.load(card_path).grader["constrain"] == "repair"
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", card_path)
    assert "constrain" not in JudgeCard.load(card_path).grader


# --results


def test_calibrate_from_results(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    graded_path = tmp_path / "graded.jsonl"
    run(
        "grade",
        rubric,
        "-i",
        labelled,
        "-j",
        "fake:a",
        "-g",
        "logprob",
        "-o",
        graded_path,
        "--manifest",
    )
    run(
        "calibrate",
        rubric,
        "-i",
        labelled,
        "-j",
        "fake:a",
        "-g",
        "logprob",
        "-o",
        tmp_path / "graded_card.json",
    )
    capsys.readouterr()
    code, _ = run(
        "calibrate", rubric, "-i", labelled, "--results", graded_path, "-o", tmp_path / "card.json"
    )
    assert code == 0
    assert capsys.readouterr().err == ""
    fresh = JudgeCard.load(tmp_path / "graded_card.json").model_dump(exclude={"created"})
    reused = JudgeCard.load(tmp_path / "card.json").model_dump(exclude={"created"})
    # the setup comes from the manifest, which describes the cache and grader the same way
    assert reused == fresh


def test_calibrate_from_results_without_a_manifest(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    graded_path = tmp_path / "graded.jsonl"
    run("grade", rubric, "-i", labelled, "-j", "fake:a", "-o", graded_path)
    # extra results are left out
    with graded_path.open("a") as f:
        f.write(json.dumps({"id": "extra", "score": 1.0}) + "\n")
    capsys.readouterr()
    code, _ = run(
        "calibrate", rubric, "-i", labelled, "--results", graded_path, "-o", tmp_path / "card.json"
    )
    assert code == 0
    err = capsys.readouterr().err
    assert "1 results in" in err and "have no labelled row and are left out" in err
    assert "no manifest next to" in err and "can't say what graded the results" in err
    card = JudgeCard.load(tmp_path / "card.json")
    assert card.grader is None and card.judges is None and card.prompts is None
    assert card.samples == 40
    # with --judge the command line says what graded them
    run(
        "calibrate",
        rubric,
        "-i",
        labelled,
        "--results",
        graded_path,
        "-j",
        "fake:a",
        "-o",
        tmp_path / "card.json",
        "--cache",
        tmp_path / "never.db",
    )
    card = JudgeCard.load(tmp_path / "card.json")
    assert card.judges == [{"type": "FunctionJudge", "name": "fake:a"}]
    assert not (tmp_path / "never.db").exists()


def test_calibrate_from_results_checks_ids_and_rubric(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    graded_path = tmp_path / "graded.jsonl"
    run("grade", rubric, "-i", labelled, "-j", "fake:a", "-o", graded_path, "--manifest")
    lines = graded_path.read_text().splitlines()
    short = tmp_path / "short.jsonl"
    short.write_text("\n".join(lines[1:]) + "\n")
    capsys.readouterr()
    code, _ = run(
        "calibrate", rubric, "-i", labelled, "--results", short, "-o", tmp_path / "c.json"
    )
    assert code == 2
    assert "has no result for 1 of the labelled rows, the first is 's0'" in capsys.readouterr().err
    twice = tmp_path / "twice.jsonl"
    twice.write_text("\n".join([*lines, lines[0]]) + "\n")
    code, _ = run(
        "calibrate", rubric, "-i", labelled, "--results", twice, "-o", tmp_path / "c.json"
    )
    assert code == 2
    assert "ids repeat" in capsys.readouterr().err
    other = tmp_path / "other.yaml"
    other.write_text(RUBRIC.replace("weight: 3", "weight: 2"))
    code, _ = run(
        "calibrate", other, "-i", labelled, "--results", graded_path, "-o", tmp_path / "c.json"
    )
    assert code == 2
    assert "graded with another rubric" in capsys.readouterr().err
    code, _ = run(
        "calibrate",
        rubric,
        "-i",
        labelled,
        "--results",
        graded_path,
        "-j",
        "a:x",
        "-j",
        "b:y",
        "--panel",
        "cascade",
        "--alpha",
        "0.1",
        "-o",
        tmp_path / "c.json",
    )
    assert code == 2
    assert "can't use --results" in capsys.readouterr().err


def test_ungraded_rows_count_as_errors(files):
    _, rubric, labelled = files
    found = load_labelled(labelled, Rubric.load(rubric))
    report = Report(samples=[SampleResult(id=r.id, error="judge failed") for r in found.rows])
    card = make_card(Rubric.load(rubric), report, found.labels, scores=found.scores)
    assert card.samples == 0
    assert card.agreement("paris").errors == 40
    assert card.scores is None


# report --card


def test_report_corrects_each_run(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card_path = tmp_path / "card.json"
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", card_path)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    run("grade", rubric, "-i", labelled, "-j", "fake:a", "-o", a, "--manifest")
    write_rows(tmp_path / "other.jsonl", rows(25, seed=9, scores=False))
    run("grade", rubric, "-i", tmp_path / "other.jsonl", "-j", "fake:a", "-o", b)
    capsys.readouterr()
    code, out = run("report", a, b, "--card", card_path)
    assert code == 0
    err = capsys.readouterr().err
    assert f"no manifest next to {b} to check against {card_path}" in err
    plain = run("report", a, b)[1]
    # the report as it was, then the new section
    assert out.startswith(plain)
    section = out[len(plain) :]
    assert section.startswith("\n## Corrected by people's scores\n")
    assert "assumes the labelled samples were drawn like the samples of each run" in section
    card = JudgeCard.load(card_path)
    for name, path in (("a", a), ("b", b)):
        scored = load_report(path).scored
        found = card.corrected_mean(scored)
        line = (
            f"| {name} | {len(scored)} | {statistics.fmean(scored):.3f} | {found.estimate:.3f} "
            f"| {found.low:.3f} to {found.high:.3f} |"
        )
        assert line in section
    # with -o it goes to the file
    code, _ = run("report", a, b, "--card", card_path, "-o", tmp_path / "r.md")
    assert (tmp_path / "r.md").read_text() == out


def test_report_card_checks(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card_path = tmp_path / "card.json"
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", card_path)
    a = tmp_path / "a.jsonl"
    run("grade", rubric, "-i", labelled, "-j", "fake:b", "-o", a, "--manifest")
    capsys.readouterr()
    code, _ = run("report", a, "--card", card_path)
    assert code == 0
    assert "measured judge fake:a and run a uses fake:b" in capsys.readouterr().err
    record = json.loads((tmp_path / "a.jsonl.manifest.json").read_text())
    record["rubric"]["fingerprint"] = "0" * 64
    (tmp_path / "a.jsonl.manifest.json").write_text(json.dumps(record))
    code, _ = run("report", a, "--card", card_path)
    assert code == 2
    assert "graded with another rubric than" in capsys.readouterr().err
    # a card with no scores can't correct anything, and the report goes on without it
    no_scores = write_rows(tmp_path / "l2.jsonl", rows(scores=False))
    run("calibrate", rubric, "-i", no_scores, "-j", "fake:a", "-o", card_path)
    (tmp_path / "a.jsonl.manifest.json").unlink()
    capsys.readouterr()
    code, out = run("report", a, "--card", card_path)
    assert code == 0
    assert "fewer than 2 samples scored by people" in capsys.readouterr().err
    assert out == run("report", a)[1]


def test_check_rubric_raises_a_tessera_error():
    card = make_card(Rubric.from_yaml(RUBRIC), {}, {"a": {"paris": True}})
    card.check_rubric(Rubric.from_yaml(RUBRIC))
    with pytest.raises(TesseraError, match="x.json was made for another rubric"):
        card.check_rubric(Rubric(["Something else"]), name="x.json")


# judge pools


def at(model, *hosts):
    return [f"vllm:{model}@http://{host}:8000/v1" for host in hosts]


def on(model, *hosts):
    return [a for spec in at(model, *hosts) for a in ("-j", spec)]


@pytest.fixture
def servers(monkeypatch):
    """Judges at the address their spec names, answering as fake does, over http."""

    def respond(request):
        sent = json.loads(request.content)
        reply = {"choices": [{"message": {"content": fake(sent["messages"])}}], "model": "m"}
        return httpx.Response(200, json=reply)

    def make(spec):
        model, _, url = spec.partition(":")[2].partition("@")
        return OpenAICompatible(model, base_url=url, transport=httpx.MockTransport(respond))

    monkeypatch.setattr("tessera.cli.from_spec", make)


def test_a_pool_compares_as_the_model_it_pools():
    one = PerCriterion(from_spec(at("Qwen/Qwen3-4B", "gpu1")[0]))
    two = PerCriterion(JudgePool(at("Qwen/Qwen3-4B", "gpu1", "gpu2")))
    three = PerCriterion(JudgePool(at("Qwen/Qwen3-4B", "gpu3", "gpu4", "gpu5")))
    other = PerCriterion(JudgePool(at("Qwen/Qwen3-8B", "gpu1", "gpu2")))
    two.judge.calls = [3, 9]
    found = [describe(g) for g in (one, two, three, other)]
    judges = [_compared(d["judges"]) for d in found]
    assert judges[0] == judges[1] == judges[2] != judges[3]
    graders = [_compared(d["grader"]) for d in found]
    assert graders[0] == graders[1] == graders[2] != graders[3]
    assert graders[0]["judge"] == {"type": "OpenAICompatible", "name": "Qwen/Qwen3-4B"}


def test_a_card_holds_for_a_spread_run_of_its_model(tmp_path, files, servers, capsys):
    _, rubric, labelled = files
    card = tmp_path / "card.json"
    assert run("calibrate", rubric, "-i", labelled, *on("qwen3-4b", "gpu1"), "-o", card)[0] == 0
    capsys.readouterr()
    for n, hosts in enumerate((("gpu1", "gpu2"), ("gpu3", "gpu4", "gpu5"))):
        graded = tmp_path / f"spread{n}.jsonl"
        pool = (*on("qwen3-4b", *hosts), "--spread", "--card", card)
        code, _ = run("grade", rubric, "-i", labelled, *pool, "-o", graded, "--manifest")
        assert code == 0
        assert "measured" not in capsys.readouterr().err
        code, _ = run("report", graded, "--card", card)
        assert code == 0
        assert "measured" not in capsys.readouterr().err
    # another model, pooled or not, still gets the note
    other = (*on("qwen3-8b", "gpu1", "gpu2"), "--spread")
    code, _ = run("grade", rubric, "-r", "paris=0.9", *other, "--card", card)
    assert code == 0
    assert "measured judge qwen3-4b and this run uses qwen3-8b" in capsys.readouterr().err


def test_doctor_takes_spread_runs_for_one_judge(tmp_path, files, servers):
    _, rubric, labelled = files
    found = []
    for name, judges in (
        ("two", (*on("qwen3-4b", "gpu1", "gpu2"), "--spread")),
        ("three", (*on("qwen3-4b", "gpu3", "gpu4", "gpu5"), "--spread")),
        ("alone", on("qwen3-4b", "gpu9")),
    ):
        graded = tmp_path / f"{name}.jsonl"
        assert run("grade", rubric, "-i", labelled, *judges, "-o", graded, "--manifest")[0] == 0
        found.append(graded)
    note = "graded with different graders or judges"
    loaded = Rubric.load(rubric)
    assert not any(note in n for n in diagnose(loaded, found).notes)
    code, out = run("doctor", rubric, *found)
    assert code == 0 and note not in out
    other = tmp_path / "other.jsonl"
    pool = (*on("qwen3-8b", "gpu1", "gpu2"), "--spread")
    assert run("grade", rubric, "-i", labelled, *pool, "-o", other, "--manifest")[0] == 0
    assert any(note in n for n in diagnose(loaded, [*found, other]).notes)


# report --card on a run graded with the card


def soft_or_word(messages, **options):
    """The fake judge, with paris answered in a word, no probabilities, when it is 0.6."""
    content = messages[-1]["content"]
    if criterion_key(content) == "paris" and answers(content).get("paris") == 0.6:
        return Completion(text="reason: looked\nverdict: YES")
    return fake(messages, **options)


def test_calibrated_scores_are_what_a_run_with_the_card_scores(tmp_path, files, monkeypatch):
    _, rubric, labelled = files
    monkeypatch.setattr(
        "tessera.cli.from_spec", lambda spec: FunctionJudge(soft_or_word, name=spec)
    )
    card_path = tmp_path / "card.json"
    setup = ("-j", "fake:a", "-g", "logprob")
    run("calibrate", rubric, "-i", labelled, *setup, "-o", card_path)
    card = JudgeCard.load(card_path)
    assert card.calibrator() is not None and card.scores and card.calibrated_scores
    plain, carded = tmp_path / "plain.jsonl", tmp_path / "carded.jsonl"
    run("grade", rubric, "-i", labelled, *setup, "-o", plain)
    run("grade", rubric, "-i", labelled, *setup, "--card", card_path, "-o", carded)
    graded = load_report(carded)
    # the run had a verdict in a word, a check and a scaled criterion, none of them mapped
    words = [r for s in graded.samples for r in s.result.criteria if r.id == "paris"]
    assert any(r.confidence is None for r in words)
    # the plain pairs are the run without the card, the rescored ones the run with it
    assert [j for j, _ in card.scores] == pytest.approx(load_report(plain).scored, abs=1e-12)
    assert [j for j, _ in card.calibrated_scores] == pytest.approx(graded.scored, abs=1e-12)
    assert [h for _, h in card.calibrated_scores] == [h for _, h in card.scores]
    assert card.calibrated_scores != card.scores
    # the same as a Logprob grader given the card's calibrator from python
    import asyncio

    grader = Logprob(FunctionJudge(soft_or_word, name="fake:a"), calibrator=card.calibrator())
    found = load_labelled(labelled, Rubric.load(rubric))
    report = asyncio.run(evaluate(found.samples(), grader, rubric=Rubric.load(rubric)))
    assert [j for j, _ in card.calibrated_scores] == pytest.approx(report.scored, abs=1e-12)


def test_no_calibrated_scores_without_a_calibrator(tmp_path, files, judges):
    _, rubric, labelled = files
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", tmp_path / "card.json")
    card = JudgeCard.load(tmp_path / "card.json")
    # hard verdicts fit no calibrator
    assert card.calibrator() is None and card.scores and card.calibrated_scores is None
    with pytest.raises(ValueError, match="no scores rescored with its calibrator"):
        card.corrected_mean([0.2, 0.5, 0.9], calibrated=True)


def test_corrected_mean_takes_the_calibrated_pairs(tmp_path, files, judges):
    _, rubric, labelled = files
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-g", "logprob", "-o", tmp_path / "c")
    card = JudgeCard.load(tmp_path / "c")
    assert card.calibrated_scores is not None
    scores = [0.2, 0.9, 0.7, 0.4, 0.55]
    pairs = card.calibrated_scores
    expected = ppi_mean([j for j, _ in pairs], [h for _, h in pairs], scores)
    assert card.corrected_mean(scores, calibrated=True) == expected
    assert card.corrected_mean(scores) != expected


def corrected_rows(out):
    """The corrected mean of each run in report --card's section, by run name."""
    section = out.split("## Corrected by people's scores")[1]
    rows = [line.split(" | ") for line in section.splitlines() if line.startswith("| ")]
    return {cells[0][2:]: cells[3] for cells in rows[2:]}


def test_report_corrects_a_run_graded_with_the_card(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card_path = tmp_path / "card.json"
    setup = ("-j", "fake:a", "-g", "logprob")
    run("calibrate", rubric, "-i", labelled, *setup, "-o", card_path)
    card = JudgeCard.load(card_path)
    for name, extra in (("plain", ()), ("carded", ("--card", card_path))):
        out = tmp_path / f"{name}.jsonl"
        run("grade", rubric, "-i", labelled, *setup, *extra, "-o", out, "--manifest")
    capsys.readouterr()
    plain, carded = tmp_path / "plain.jsonl", tmp_path / "carded.jsonl"
    code, out = run("report", plain, carded, "--card", card_path)
    assert code == 0
    assert capsys.readouterr().err == ""
    # on the labelled rows themselves, both runs come back to people's mean
    people = statistics.fmean(h for _, h in card.scores)
    assert corrected_rows(out) == {"plain": f"{people:.3f}", "carded": f"{people:.3f}"}
    scored = load_report(carded).scored
    assert card.corrected_mean(scored, calibrated=True).estimate == pytest.approx(people)
    # the plain pairs would have pulled it away
    assert card.corrected_mean(scored).estimate != pytest.approx(people, abs=1e-3)
    assert "For carded, graded with the card's calibrator" in out
    assert "For plain" not in out


def test_report_says_when_it_cant_tell_how_a_run_was_graded(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    card_path = tmp_path / "card.json"
    setup = ("-j", "fake:a", "-g", "logprob")
    run("calibrate", rubric, "-i", labelled, *setup, "-o", card_path)
    carded = tmp_path / "carded.jsonl"
    run("grade", rubric, "-i", labelled, *setup, "--card", card_path, "-o", carded, "--manifest")
    kept = tmp_path / "carded.jsonl.manifest.json"
    record = json.loads(kept.read_text())
    # a manifest that doesn't describe the grader
    kept.write_text(json.dumps({k: v for k, v in record.items() if k != "grader"}))
    capsys.readouterr()
    code, out = run("report", carded, "--card", card_path)
    assert code == 0
    assert (
        f"tessera: {kept} doesn't say how {carded} was graded, so its mean is corrected as "
        f"for a run graded without the calibrator {card_path} holds"
    ) in capsys.readouterr().err
    assert "For carded" not in out
    # no manifest at all
    kept.unlink()
    code, _ = run("report", carded, "--card", card_path)
    err = capsys.readouterr().err
    assert code == 0
    assert f"no manifest next to {carded} to check against {card_path}" in err
    assert f"tessera: nothing says how {carded} was graded, so its mean is corrected" in err
    # a card with the calibrator but no rescored scores, from before they were kept
    kept.write_text(json.dumps(record))
    data = json.loads(card_path.read_text())
    data["calibrated_scores"] = None
    card_path.write_text(json.dumps(data))
    code, out = run("report", carded, "--card", card_path)
    assert code == 0
    assert "the card has no scores rescored with it" in capsys.readouterr().err
    assert "For carded" not in out
    # a card with no calibrator has nothing to tell
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", card_path)
    kept.unlink()
    capsys.readouterr()
    run("report", carded, "--card", card_path)
    err = capsys.readouterr().err
    assert "no manifest next to" in err and "nothing says how" not in err


def test_calibrate_from_results_rescores_as_the_run_scored(tmp_path, files, monkeypatch):
    _, rubric, labelled = files

    def no_tone(messages, **options):
        # tone goes ungraded on some rows, which --on-error fail counts as missed, and the
        # question asked again comes after the first one
        asked = "\n".join(m["content"] for m in messages)
        if criterion_key(asked) == "tone" and answers(asked).get("tone") == 2:
            return "no idea"
        return fake(messages, **options)

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(no_tone, name=spec))
    setup = ("-j", "fake:a", "-g", "logprob", "--on-error", "fail")
    graded = tmp_path / "graded.jsonl"
    run("grade", rubric, "-i", labelled, *setup, "-o", graded, "--manifest")
    for kept in (True, False):
        if not kept:
            (tmp_path / "graded.jsonl.manifest.json").unlink()
        extra = () if kept else setup
        card_path = tmp_path / "card.json"
        code, _ = run(
            "calibrate", rubric, "-i", labelled, "--results", graded, *extra, "-o", card_path
        )
        assert code == 0
        card = JudgeCard.load(card_path)
        carded = tmp_path / "carded.jsonl"
        run("grade", rubric, "-i", labelled, *setup, "--card", card_path, "-o", carded)
        found = load_report(carded)
        assert any(r.verdict is Verdict.ERROR for s in found.samples for r in s.result.criteria)
        assert [j for j, _ in card.calibrated_scores] == pytest.approx(found.scored, abs=1e-12)


# calibrate when nothing could be graded


def test_calibrate_exits_2_on_an_unexpected_error(tmp_path, files, monkeypatch, capsys):
    _, rubric, labelled = files

    def broken(messages, **options):
        raise RuntimeError("boom")

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(broken, name=spec))
    card = tmp_path / "card.json"
    code, out = run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", card)
    assert code == 2 and out == ""
    said = [line for line in capsys.readouterr().err.splitlines() if line.startswith("tessera:")]
    crashed = (
        "tessera: 40 of 40 samples stopped on an error tessera didn't expect, 's0' with "
        "RuntimeError: boom"
    )
    assert said == [
        "tessera: none of the 40 labelled rows were graded, so no card was written",
        crashed,
    ]
    assert not card.exists()
    # the line grade gives on the same rows
    code, _ = run("grade", rubric, "-i", labelled, "-j", "fake:a", "-o", tmp_path / "g.jsonl")
    assert code == 2 and crashed in capsys.readouterr().err

    def some(messages, **options):
        if answers(messages[-1]["content"]).get("paris") == 0.85:
            raise RuntimeError("boom")
        return fake(messages, **options)

    monkeypatch.setattr("tessera.cli.from_spec", lambda spec: FunctionJudge(some, name=spec))
    code, out = run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", card)
    assert code == 2 and "# Judge card" in out
    given = [json.loads(line)["response"] for line in labelled.read_text().splitlines()]
    missed = sum("paris=0.85" in response for response in given)
    assert 0 < missed < 40
    err = capsys.readouterr().err
    assert f"tessera: {missed} of 40 labelled rows were not graded" in err
    assert f"tessera: {missed} of 40 samples stopped on an error tessera didn't expect" in err
    assert JudgeCard.load(card).samples == 40 - missed


def test_calibrate_writes_no_card_when_no_row_was_graded(tmp_path, files, capsys):
    _, rubric, labelled = files
    ids = [json.loads(line)["id"] for line in labelled.read_text().splitlines()]
    failed = tmp_path / "failed.jsonl"
    Report(samples=[SampleResult(id=i, error="judge failed, down") for i in ids]).to_jsonl(failed)
    card = tmp_path / "card.json"
    code, out = run("calibrate", rubric, "-i", labelled, "--results", failed, "-o", card)
    assert code == 2 and out == ""
    assert (
        "tessera: none of the 40 labelled rows were graded, so no card was written"
        in capsys.readouterr().err
    )
    assert not card.exists()


# --early-exit, recorded in cards as in manifests


def test_early_exit_is_recorded_and_compared(tmp_path, files, judges, capsys):
    _, rubric, labelled = files
    setup = ("-j", "fake:a", "-g", "logprob")
    card = tmp_path / "card.json"
    run("calibrate", rubric, "-i", labelled, *setup, "--early-exit", "-o", card)
    assert JudgeCard.load(card).grader["early_exit"] is True
    capsys.readouterr()
    graded = tmp_path / "graded.jsonl"
    code, _ = run(
        "grade",
        rubric,
        "-i",
        labelled,
        *setup,
        "--early-exit",
        "--card",
        card,
        "-o",
        graded,
        "--manifest",
    )
    assert code == 0 and capsys.readouterr().err == ""
    code, _ = run("report", graded, "--card", card)
    assert code == 0 and capsys.readouterr().err == ""
    # without it the run is set up otherwise than the card
    run("grade", rubric, "-r", "paris=0.9", *setup, "--card", card)
    assert "measured the Logprob grader with other settings" in capsys.readouterr().err
    # a card from results graded with it, with the manifest and without
    plain = tmp_path / "plain.jsonl"
    run("grade", rubric, "-i", labelled, *setup, "--early-exit", "-o", plain, "--manifest")
    for kept in (True, False):
        if not kept:
            (tmp_path / "plain.jsonl.manifest.json").unlink()
        extra = () if kept else (*setup, "--early-exit")
        run("calibrate", rubric, "-i", labelled, "--results", plain, *extra, "-o", card)
        assert JudgeCard.load(card).grader["early_exit"] is True
        capsys.readouterr()
        code, _ = run("grade", rubric, "-r", "paris=0.9", *setup, "--early-exit", "--card", card)
        assert code == 0 and capsys.readouterr().err == ""
    # without --early-exit nothing changes
    run("calibrate", rubric, "-i", labelled, *setup, "-o", card)
    assert "early_exit" not in JudgeCard.load(card).grader
    import asyncio

    grader = Logprob(FunctionJudge(fake, name="fake:a"))
    made = asyncio.run(calibrate(Rubric.load(rubric), labelled, grader, early_exit=True))
    assert made.grader is not None and made.grader["early_exit"] is True


# labelled rows and report --card without scores


def test_a_row_with_empty_labels_needs_a_score(tmp_path):
    rubric = Rubric.from_yaml(RUBRIC)
    path = write_rows(tmp_path / "l.jsonl", [{"id": "a", "response": "x", "labels": {}}])
    with pytest.raises(ValueError, match="line 1 has empty labels and no score"):
        load_labelled(path, rubric)
    row = {"id": "a", "response": "x", "labels": {}, "score": 1}
    assert load_labelled(write_rows(tmp_path / "l.jsonl", [row]), rubric).scores == {"a": 1.0}


def test_calibrate_refuses_a_row_with_empty_labels(tmp_path, files, judges, capsys):
    _, rubric, _ = files
    found = rows(5)
    found.append({"id": "blank", "response": "paris=0.9", "labels": {}})
    labelled = write_rows(tmp_path / "blank.jsonl", found)
    code, _ = run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-o", tmp_path / "c.json")
    assert code == 2
    assert "line 6 has empty labels and no score" in capsys.readouterr().err
    assert not (tmp_path / "c.json").exists()


def test_report_card_without_scores_keeps_the_report(tmp_path, files, judges, capsys):
    _, rubric, _ = files
    card = tmp_path / "card.json"
    found = rows(scores=False)
    found[0]["score"] = 0.5
    labelled = write_rows(tmp_path / "one.jsonl", found)
    run("calibrate", rubric, "-i", labelled, "-j", "fake:a", "-g", "logprob", "-o", card)
    assert len(JudgeCard.load(card).scores or []) == 1
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    run("grade", rubric, "-i", labelled, "-j", "fake:a", "-g", "logprob", "-o", old)
    run("grade", rubric, "-i", labelled, "-j", "fake:a", "-o", new)
    for gate in ((), ("--fail-if-worse",), ("--no-worse-than", "0.01")):
        capsys.readouterr()
        without = run("report", old, new, *gate)
        capsys.readouterr()
        code, out = run("report", old, new, *gate, "--card", card)
        assert (code, out) == without
        err = capsys.readouterr().err
        assert f"tessera: {card} holds fewer than 2 samples scored by people" in err
        assert "## Corrected" not in out
