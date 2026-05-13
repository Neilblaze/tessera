import re

import pytest

from tessera import FunctionJudge
from tessera.agents import Step, ToolCall, Trajectory
from tessera.agents.mast import MODES, failure_modes, mast_rubric


def test_fourteen_modes_in_three_groups():
    assert len(MODES) == 14
    assert {m.category for m in MODES} == {"specification", "inter-agent", "verification"}
    rubric = mast_rubric()
    assert len(rubric) == 14
    assert all(c.is_penalty for c in rubric)
    assert rubric["fm-1-3"].tags == ("mast", "FM-1.3", "specification")
    assert rubric["fm-2-4"].allow_na


def test_category_filter():
    assert len(mast_rubric(["verification"])) == 3
    with pytest.raises(ValueError):
        mast_rubric(["nope"])


async def test_grading_a_looping_run():
    steps = [Step(role="user", content="Find the cheapest flight")]
    for _ in range(3):
        steps.append(
            Step(role="assistant", tool_calls=[ToolCall(name="search", arguments={"q": "x"})])
        )
        steps.append(Step(role="tool", content="no results"))

    def fn(messages):
        content = messages[-1]["content"]
        criterion = re.search(r"<criterion[^>]*>\n(.*?)\n</criterion>", content, re.S).group(1)
        if "Repeats a step" in criterion:
            return "reason: same search three times\nverdict: YES"
        if "another agent" in criterion:
            return "verdict: NA"
        return "verdict: NO"

    result = await mast_rubric().grade(Trajectory(steps=steps), judge=FunctionJudge(fn))
    assert failure_modes(result) == ["FM-1.3"]
    assert len(result.not_applicable) == 3
    assert result.score == pytest.approx(1 - 1 / 11)
