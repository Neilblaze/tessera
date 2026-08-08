import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from tessera import Completion, FunctionJudge

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("bench", ROOT / "benchmarks" / "agreement.py")
bench = importlib.util.module_from_spec(spec)
# dataclasses look their module up while the class is built
sys.modules["bench"] = bench
spec.loader.exec_module(bench)

DATA = ROOT / "benchmarks" / "data" / "support_labels.jsonl"
TRUTH = {}
for line in DATA.read_text().splitlines():
    row = json.loads(line)
    for text, met in row["labels"].items():
        TRUTH[(row["response"], text)] = met


def asked(messages):
    content = messages[-1]["content"]
    criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
    response = re.search(r"<response>\n(.*?)\n</response>", content, re.S).group(1)
    return TRUTH[(response, criterion)]


class Oracle:
    name = "oracle"
    model = "oracle"

    async def complete(self, messages, **options):
        met = asked(messages)
        if options.get("logprobs"):
            top = [("YES", -0.1), ("NO", -2.4)] if met else [("NO", -0.1), ("YES", -2.4)]
            return Completion(text=top[0][0], top_logprobs=[top])
        return Completion(text=f"verdict: {'YES' if met else 'NO'}")


@pytest.fixture
def judges(monkeypatch):
    table = {"oracle": Oracle(), "yes": FunctionJudge(lambda m: "verdict: YES", "yes")}
    monkeypatch.setattr(bench, "from_spec", lambda spec: table[spec])
    monkeypatch.setattr(bench, "tune", lambda judge: judge)


def test_sample_data_loads():
    rows, criteria = bench.load(DATA)
    assert len(rows) == 16
    assert len(criteria) == 5
    assert sum(len(r.labels) for r in rows) == 71


async def test_report(judges, tmp_path):
    out = tmp_path / "r.md"
    text = await bench.main(["-j", "oracle", "-j", "yes", "-o", str(out)])
    assert out.read_text() == text
    assert "71 labelled pairs." in text
    assert "| oracle | 71 | 1.00 |" in text
    assert "| yes | 71 |" in text
    assert "## Judges against each other" in text
    assert "## Calibration" not in text


async def test_logprob_adds_calibration(judges):
    text = await bench.main(["-j", "oracle", "-g", "logprob"])
    assert "## Calibration" in text
    assert "| oracle | 71 | 1.00 |" in text


def test_long_criteria_get_their_own_ids(tmp_path):
    path = tmp_path / "d.jsonl"
    labels = {
        "Says the refund will arrive within five to seven days": True,
        "Says the refund will arrive within five to seven business days": False,
    }
    path.write_text(json.dumps({"response": "x", "labels": labels}) + "\n")
    rows, criteria = bench.load(path)
    assert len({c.id for c in criteria.values()}) == 2
    assert len(rows[0].labels) == 2
