from tessera.agents import Step, ToolCall, Trajectory


def run() -> Trajectory:
    return Trajectory(
        steps=[
            Step(role="system", content="You are a travel agent."),
            Step(role="user", content="Find me a flight to Lisbon on Friday."),
            Step(
                role="assistant",
                agent="planner",
                content="Let me search.",
                tool_calls=[ToolCall(name="search_flights", arguments='{"to": "LIS"}', id="c1")],
            ),
            Step(role="tool", name="search_flights", tool_call_id="c1", content="TP1234 09:10"),
            Step(
                role="assistant",
                agent="booker",
                tool_calls=[ToolCall(name="book", arguments="{broken", id="c2")],
            ),
            Step(role="tool", name="book", tool_call_id="c2", error="missing passenger name"),
            Step(role="assistant", agent="booker", content="I need your full name to book."),
        ]
    )


def test_basics():
    t = run()
    assert t.question == "Find me a flight to Lisbon on Friday."
    assert t.answer == "I need your full name to book."
    assert t.agents() == ["planner", "booker"]
    assert t.stats() == {
        "steps": 7,
        "assistant_turns": 3,
        "tool_calls": 2,
        "tool_errors": 1,
        "agents": 2,
    }


def test_arguments_are_parsed_and_broken_ones_kept():
    calls = run().tool_calls()
    assert calls[0].arguments == {"to": "LIS"}
    assert calls[1].arguments == {"_raw": "{broken"}
    assert ToolCall(name="x", arguments="[1, 2]").arguments == {"_value": [1, 2]}
    assert ToolCall(name="x", arguments=None).arguments == {}


def test_render_is_compact_and_skips_system():
    text = run().render()
    assert "travel agent" not in text
    assert text.splitlines()[0] == "[2] user: Find me a flight to Lisbon on Friday."
    assert '    calls search_flights(to="LIS")' in text
    assert "[6] tool book\n    error: missing passenger name" in text
    assert "[5] assistant (booker)" in text


def test_render_window_and_long_tool_output():
    t = run()
    t.steps[3] = t.steps[3].model_copy(update={"content": "row " * 2000})
    text = t.render(start=3, end=4, max_step_tokens=50)
    assert text.startswith("[4] tool search_flights")
    assert "tokens cut" in text


def test_explicit_final_answer_wins():
    t = run().model_copy(update={"final_answer": "Booked."})
    assert t.answer == "Booked."
