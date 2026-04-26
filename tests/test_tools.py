import pytest

from tessera.agents import Step, ToolCall, Trajectory
from tessera.agents.tools import match_calls, same_value, tool_f1

SEARCH = {"name": "search", "arguments": {"q": "lisbon flights"}}
BOOK = {"name": "book", "arguments": {"flight": "TP1234"}}
PAY = {"name": "pay"}


def calls(*items):
    return [ToolCall(name=i["name"], arguments=i.get("arguments", {})) for i in items]


@pytest.mark.parametrize(
    ("mode", "actual", "passed"),
    [
        ("strict", calls(SEARCH, BOOK), True),
        ("strict", calls(BOOK, SEARCH), False),
        ("strict", calls(SEARCH, PAY, BOOK), False),
        ("ordered", calls(SEARCH, PAY, BOOK), True),
        ("ordered", calls(BOOK, SEARCH), False),
        ("unordered", calls(BOOK, SEARCH), True),
        ("unordered", calls(BOOK, SEARCH, PAY), False),
        ("superset", calls(BOOK, SEARCH, PAY), True),
        ("superset", calls(SEARCH), False),
        ("subset", calls(SEARCH), True),
        ("subset", calls(SEARCH, PAY), False),
    ],
)
def test_modes(mode, actual, passed):
    assert match_calls([SEARCH, BOOK], actual, mode=mode).passed is passed


def test_scores_and_leftovers():
    m = match_calls([SEARCH, BOOK], calls(SEARCH, PAY), mode="unordered")
    assert m.precision == 0.5
    assert m.recall == 0.5
    assert m.f1 == 0.5
    assert [c.name for c in m.missing] == ["book"]
    assert [c.name for c in m.extra] == ["pay"]


def test_argument_modes():
    actual = [ToolCall(name="search", arguments={"q": "Lisbon  Flights", "limit": 5})]
    assert match_calls([SEARCH], actual).passed
    assert not match_calls([SEARCH], actual, args="exact").passed
    assert match_calls(["search"], actual, args="ignore").passed
    loose = match_calls([SEARCH], actual, args=lambda e, a: "lisbon" in a["q"].lower())
    assert loose.passed


def test_matching_is_not_greedy():
    # the loose expected call could steal the only call the strict one accepts
    expected = [{"name": "get", "arguments": {}}, {"name": "get", "arguments": {"id": 2}}]
    actual = calls({"name": "get", "arguments": {"id": 2}}, {"name": "get", "arguments": {"id": 9}})
    assert match_calls(expected, actual, mode="unordered").passed


def test_trajectory_input_and_f1():
    t = Trajectory(
        steps=[
            Step(role="assistant", tool_calls=calls(SEARCH)),
            Step(role="tool", content="ok"),
            Step(role="assistant", tool_calls=calls(BOOK, PAY)),
        ]
    )
    assert tool_f1([SEARCH, BOOK], t) == pytest.approx(0.8)
    assert match_calls([], t, mode="subset").passed is False
    assert match_calls([], [], mode="strict").passed


def test_same_value():
    assert same_value(1, 1.0)
    assert not same_value(True, 1)
    assert same_value({"a": [1, "X"]}, {"a": [1, "x"]})
    assert not same_value([1, 2], [2, 1])
