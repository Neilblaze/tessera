"""Smoke tests for benchmarks/mast.py and benchmarks/blame.py, on their sample data."""

import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import pytest

from tessera import FunctionJudge
from tessera.agents.mast import MODES

ROOT = Path(__file__).parent.parent


def script(name: str):
    spec = importlib.util.spec_from_file_location(
        f"bench_{name}", ROOT / "benchmarks" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    # dataclasses look their module up while the class is built
    sys.modules[f"bench_{name}"] = module
    spec.loader.exec_module(module)
    return module


mast = script("mast")
blame = script("blame")

MAST_DATA = ROOT / "benchmarks" / "data" / "mast_sample.json"
WHO_DATA = ROOT / "benchmarks" / "data" / "who_and_when"


def question(messages) -> str:
    """The question asked, also when the last message is a repair."""
    return next(m["content"] for m in messages if m["role"] == "user")


# ---------------------------------------------------------------------------
# MAST


def mast_truth() -> dict[str, dict[str, int | None]]:
    """Labels by the marker each sample trace carries, like ``one``."""
    out = {}
    for row in json.loads(MAST_DATA.read_text()):
        marker = re.search(r"\(sample trace (\w+)\)", row["trace"]["trajectory"]).group(1)
        out[marker] = row["mast_annotation"]
    return out


def mast_oracle() -> FunctionJudge:
    truth = mast_truth()
    by_check = {mode.check: mode.code.removeprefix("FM-") for mode in MODES}

    def fn(messages):
        content = question(messages)
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        marker = re.search(r"\(sample trace (\w+)\)", content).group(1)
        present = truth[marker][by_check[criterion]]
        return f"reason: read it\nverdict: {'YES' if present else 'NO'}"

    return FunctionJudge(fn, "oracle")


@pytest.fixture
def mast_judges(monkeypatch):
    table = {
        "oracle": mast_oracle(),
        "no": FunctionJudge(lambda m: "verdict: NO", "no"),
        "mute": FunctionJudge(lambda m: "hmm", "mute"),
    }
    monkeypatch.setattr(mast, "from_spec", lambda spec: table[spec])
    monkeypatch.setattr(mast, "tune", lambda judge: judge)


def test_mast_sample_loads():
    traces, skipped = mast.load(MAST_DATA)
    assert skipped == 0
    assert [t.mas for t in traces] == ["ChatDev", "AG2", "HyperAgent", "Magentic"]
    # one label in the sample is null and left out
    assert sum(len(t.labels) for t in traces) == 4 * 14 - 1
    assert sum(sum(t.labels.values()) for t in traces) == 6
    ag2 = traces[1].run
    assert ag2.task.startswith("(sample trace two)")
    assert ag2.agents() == ["mathproxyagent", "assistant"]
    assert traces[2].run.task.startswith("(sample trace three)")
    assert "fm-2-4" not in traces[2].labels


async def test_mast_report(mast_judges, tmp_path):
    out = tmp_path / "mast.md"
    text = await mast.main(["-j", "oracle", "-j", "no", "-o", str(out)])
    assert out.read_text() == text
    assert text.startswith("# MAST agreement\n")
    assert "4 traces and 55 labelled pairs from mast_sample.json." in text
    assert "| oracle | 55 | 1.00 | 1.00 | 1.00 | 6 | 6 | 0 |" in text
    # a judge that never finds anything is right where nothing went wrong, and no better
    assert "| no | 55 | 0.89 | 0.00 | 0.00 | 0 | 6 | 0 |" in text
    assert "## oracle" in text and "## no" in text
    assert "| FM-1.3 | step repetition | 4 | 2 | 2 | 1.00 | 1.00 | 1.00 |" in text
    assert "| FM-2.4 | information withholding | 3 | 0 | 0 | 1.00 |  |  |" in text
    assert "| overall |  | 55 | 6 | 6 | 1.00 | 1.00 | 1.00 |" in text
    # a row per mode and an overall row for each judge
    assert len(re.findall(r"^\| FM-", text, re.M)) == 2 * 14


async def test_mast_unanswered_pairs_are_missed(mast_judges):
    text = await mast.main(["-j", "mute", "--limit", "2"])
    assert "2 traces and 28 labelled pairs" in text
    assert "| mute | 0 |  |  |  | 0 | 0 | 28 |" in text


async def test_mast_early_exit_and_step_tokens(mast_judges):
    text = await mast.main(["-j", "oracle", "--early-exit", "--step-tokens", "40"])
    assert "| oracle | 55 | 1.00 |" in text
    with pytest.raises(SystemExit):
        mast.parse_args(["-j", "x", "--step-tokens", "900"])


def human_row(round_name: str, codes: list[str], votes: dict[str, list[bool]]) -> dict:
    return {
        "round": round_name,
        "mas_name": "AG2",
        "benchmark_name": "GSM-Plus",
        "trace_id": 7,
        "trace": "agent: made up log line\nagent: another made up line",
        "annotations": [
            {
                "failure mode": f"{code} Some name\n\nA definition.",
                **{f"annotator_{k}": v for k, v in enumerate(votes.get(code, [0, 0, 0]), 1)},
            }
            for code in codes
        ],
    }


def test_mast_reads_the_human_labelled_layout(tmp_path):
    final = list(mast.CODES)
    draft = ["1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "2.1", "2.2", "3.1"]
    rows = [
        human_row("Round 2", draft, {}),
        human_row("Final", final, {"1.3": [True, True, False], "3.2": [True, False, False]}),
    ]
    path = tmp_path / "MAD_human_labelled_dataset.json"
    path.write_text(json.dumps(rows))
    traces, skipped = mast.load(path)
    assert skipped == 1
    assert len(traces) == 1
    labels = traces[0].labels
    assert len(labels) == 14
    # present when most of the three said so
    assert labels["fm-1-3"] is True
    assert labels["fm-3-2"] is False
    # json lines work the same
    lines = tmp_path / "rows.jsonl"
    lines.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert mast.load(lines)[1] == 1


def test_mast_traces_become_runs():
    long_line = "x" * 6000
    run = mast.to_trajectory("first line\n" + long_line + "\nlast line", tokens=100)
    assert len(run.steps) > 5
    assert all(s.role == "assistant" for s in run.steps)
    assert "".join(s.content.replace("\n", "") for s in run.steps).count("x") == 6000
    chat = {
        "problem_statement": ["Add 2 and 2."],
        "trajectory": [
            {"content": "What is 2 + 2?", "role": "user"},
            {"content": "4", "role": "assistant", "name": "solver"},
        ],
    }
    run = mast.to_trajectory({"trajectory": json.dumps(chat)})
    assert run.task == "Add 2 and 2."
    assert [(s.role, s.agent) for s in run.steps] == [("user", None), ("assistant", "solver")]
    lines = {"prompt": "make a game", "content": "step one\nstep two"}
    run = mast.to_trajectory(json.dumps(lines))
    assert run.task == "make a game"
    assert "step two" in run.steps[0].content
    assert mast.to_trajectory("not json {").steps[0].content == "not json {"


async def test_mast_download_fetches_once(monkeypatch, tmp_path):
    asked = []

    def fake_urlopen(url, timeout=None):
        asked.append(url)
        return io.BytesIO(MAST_DATA.read_bytes())

    monkeypatch.setattr(mast.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(mast, "from_spec", lambda spec: FunctionJudge(lambda m: "verdict: NO"))
    monkeypatch.setattr(mast, "tune", lambda judge: judge)
    path = tmp_path / "data" / "MAD_full_dataset.json"
    text = await mast.main(["-j", "no", "-d", str(path), "--download"])
    assert asked == [
        "https://huggingface.co/datasets/mcemri/MAST-Data/resolve/main/MAD_full_dataset.json"
    ]
    assert path.read_bytes() == MAST_DATA.read_bytes()
    assert "4 traces" in text
    # already there, so not fetched again
    await mast.main(["-j", "no", "-d", str(path), "--download"])
    assert len(asked) == 1
    with pytest.raises(ValueError, match="--download fetches"):
        await mast.main(["-j", "no", "-d", str(tmp_path / "other.json"), "--download"])


# ---------------------------------------------------------------------------
# Who&When


def who_truth() -> dict[str, tuple[int, str]]:
    """The blamed step, counted from 1, and agent, by the marker in each sample case."""
    out = {}
    for subset in blame.SUBSETS:
        for case in blame.load(WHO_DATA, subset):
            marker = re.search(r"\(sample case (\w+)\)", case.run.question).group(1)
            out[marker] = (case.step, case.agent)
    return out


def blame_oracle(seen: list[str] | None = None) -> FunctionJudge:
    """A judge that knows each case's culprit and answers in the format asked."""
    truth = who_truth()

    def fn(messages):
        content = question(messages)
        if seen is not None:
            seen.append(content)
        target, agent = truth[re.search(r"\(sample case (\w+)\)", content).group(1)]
        if "step: the number" in content:
            return f"reason: there\nstep: {target}\nagent: {agent}"
        step = re.search(r"Is step (\d+) the decisive mistake", content)
        if step:
            return f"verdict: {'YES' if int(step.group(1)) == target else 'NO'}"
        window = re.search(r"Is the decisive mistake one of steps (\d+) to (\d+)", content)
        if window:
            inside = int(window.group(1)) <= target <= int(window.group(2))
            return f"verdict: {'YES' if inside else 'NO'}"
        halves = re.search(r"Is it in steps (\d+) to (\d+), or in steps (\d+) to (\d+)", content)
        first = int(halves.group(1)) <= target <= int(halves.group(2))
        return f"reason: look\nanswer: {'FIRST' if first else 'SECOND'}"

    return FunctionJudge(fn, "oracle")


@pytest.fixture
def blame_judges(monkeypatch):
    seen: list[str] = []
    table = {
        "oracle": blame_oracle(seen),
        "mute": FunctionJudge(lambda m: "no idea", "mute"),
    }
    monkeypatch.setattr(blame, "from_spec", lambda spec: table[spec])
    monkeypatch.setattr(blame, "tune", lambda judge: judge)
    return seen


def test_who_and_when_sample_loads():
    hand = blame.load(WHO_DATA, "hand-crafted")
    made = blame.load(WHO_DATA, "algorithm-generated")
    assert [c.id for c in hand] == ["1", "2"]
    assert [(c.step, c.agent) for c in hand] == [(4, "WebSurfer"), (5, "Orchestrator")]
    assert [(c.step, c.agent) for c in made] == [
        (2, "Arithmetic_Expert"),
        (3, "Verification_Expert"),
    ]
    first = hand[0].run
    assert first.steps[0].role == "user"
    # the speaker's part in brackets is dropped from the agent and kept in the text
    assert first.steps[2].agent == "Orchestrator"
    assert first.steps[2].content.startswith("(-> WebSurfer) ")
    assert first.steps[2].metadata["speaker"] == "Orchestrator (-> WebSurfer)"
    # the code runner's output is a tool result, never an agent's step
    terminal = made[0].run.steps[2]
    assert (terminal.role, terminal.name) == ("tool", "Computer_terminal")
    assert hand[0].answer == "11"
    # every labelled step is an agent's, in the sample
    for case in hand + made:
        assert case.run.steps[case.step - 1].agent == case.agent


async def test_blame_report(blame_judges, tmp_path):
    out = tmp_path / "blame.md"
    text = await blame.main(["-j", "oracle", "-j", "mute", "-o", str(out)])
    assert out.read_text() == text
    assert text.startswith("# Blame on Who&When\n")
    assert "2 hand-crafted and 2 algorithm-generated failed runs." in text
    assert "The right answer was in the prompt." in text
    assert "## oracle" in text and "## mute" in text
    assert text.count("### hand-crafted") == 2
    assert text.count("### algorithm-generated") == 2
    for method in blame.METHODS:
        # the oracle names the agent and the exact step every time
        assert re.search(
            rf"\| {method} \| 2 \| 1\.00 \| 1\.00 \| 1\.00 \| 1\.00 \| [\d.]+ \| 0\.00 \| 0 \|",
            text,
        )
        # a judge that never answers leaves every run unknown, and names nothing
        assert f"| {method} | 2 | 0.00 | 0.00 | 0.00 | 0.00 |" in text
    assert len(re.findall(r"\| 1\.00 \| 0 \|$", text, re.M)) == 2 * len(blame.METHODS)
    # the right answer went in as what should have happened
    assert any("<expected>\n11\n</expected>" in c for c in blame_judges)


async def test_blame_methods_subsets_and_no_answer(blame_judges):
    text = await blame.main(
        ["-j", "oracle", "-m", "binary_search", "-s", "algorithm-generated", "--no-answer"]
    )
    assert "2 algorithm-generated failed runs. The right answer was not in the prompt." in text
    assert "### hand-crafted" not in text
    assert "| binary_search | 2 | 1.00 | 1.00 |" in text
    assert "| all_at_once |" not in text
    assert blame_judges
    assert not any("<expected>" in c for c in blame_judges)


async def test_blame_counts_steps_near_the_label(monkeypatch):
    # names the step after the labelled one every time
    truth = who_truth()

    def fn(messages):
        target, agent = truth[re.search(r"\(sample case (\w+)\)", question(messages)).group(1)]
        return f"step: {target + 1}\nagent: none"

    monkeypatch.setattr(blame, "from_spec", lambda spec: FunctionJudge(fn))
    monkeypatch.setattr(blame, "tune", lambda judge: judge)
    text = await blame.main(["-j", "late", "-m", "all_at_once", "-s", "hand-crafted"])
    # case one's next step is the Orchestrator's, case two's the Orchestrator's own
    assert "| all_at_once | 2 | 0.50 | 0.00 | 1.00 | 1.00 | 1.0 | 0.00 | 0 |" in text


async def test_a_case_that_breaks_is_counted(monkeypatch):
    def fn(messages):
        raise RuntimeError("server went away")

    monkeypatch.setattr(blame, "from_spec", lambda spec: FunctionJudge(fn))
    monkeypatch.setattr(blame, "tune", lambda judge: judge)
    text = await blame.main(["-j", "x", "-m", "auto", "-s", "hand-crafted"])
    assert "| auto | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 | 2 |" in text


def test_who_and_when_reads_json_lines(tmp_path):
    row = json.loads((WHO_DATA / "Hand-Crafted" / "1.json").read_text())
    # the Hugging Face copy spells the answer groundtruth and adds mistake_type
    row["groundtruth"] = row.pop("ground_truth")
    row["mistake_type"] = None
    (tmp_path / "Hand-Crafted.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    cases = blame.load(tmp_path, "hand-crafted", limit=1)
    assert len(cases) == 1
    assert cases[0].answer == "11"
    assert cases[0].step == 4
    with pytest.raises(FileNotFoundError, match="Algorithm-Generated"):
        blame.load(tmp_path, "algorithm-generated")
