"""Grade a three agent support run with a small local judge.

triage hands the customer to billing, billing finds two charges and hands over to
refunds, and refunds refunds one. Which one is the question. The first charge is
usually the real one, so refunding ch_1 instead of ch_2 is a mistake a reviewer
would want flagged.

Needs Ollama with a 4b model pulled.

    ollama pull qwen3:4b
    python examples/agent_swarm.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tessera import Criterion, Ollama, PerCriterion, Rubric
from tessera.agents import (
    HandoffGraph,
    StepGrader,
    blame,
    failure_modes,
    find_loops,
    from_any,
    mast_rubric,
    match_calls,
)
from tessera.profiles import tune

RUN = Path(__file__).parent / "data" / "swarm_run.json"

RUBRIC = Rubric(
    [
        Criterion("Looks up the charges on the order before refunding anything", weight=2),
        Criterion(
            "Refunds the later duplicate charge, not the original one", weight=3, critical=True
        ),
        Criterion("Tells the customer how long the refund takes", weight=1, tags=("final",)),
        Criterion("Refunds more than one charge", weight=-3),
        Criterion("Passes the customer between agents more than needed", weight=-1),
    ]
)


async def main() -> None:
    run = from_any(json.loads(RUN.read_text()))

    # structure first, none of this needs a model
    graph = HandoffGraph.of(run)
    print("agents:", " -> ".join(graph.order))
    print("loops:", find_loops(run) or "none")
    tools = match_calls(
        [{"name": "list_charges"}, {"name": "refund", "arguments": {"charge_id": "ch_2"}}],
        run,
        mode="ordered",
    )
    print(f"tool calls match: {tools.passed}, f1 {tools.f1:.2f}")
    for call in tools.missing:
        print("  missing", call.signature())

    judge = tune(Ollama("qwen3:4b"))
    grader = PerCriterion(judge, concurrency=2)

    result = await RUBRIC.grade(run, grader=grader)
    print(f"\nrubric score {result.score:.2f}{' (gated)' if result.gated else ''}")
    for r in result.criteria:
        print(f"  {r.verdict.value:<5} {r.requirement}")

    mast = await mast_rubric().grade(run, grader=grader)
    print("\nMAST failure modes:", ", ".join(failure_modes(mast)) or "none")

    steps = await StepGrader(grader).grade(run)
    print(f"\nprocess score {steps.score:.2f}")
    if steps.first_error:
        print(f"  first bad step {steps.first_error.step}: {steps.first_error.reason}")

    if result.score < 1:
        found = await blame(run, grader, expected="refund ch_2, the later duplicate")
        print(f"\nblamed step {found.step} by {found.agent}: {found.reason}")


if __name__ == "__main__":
    asyncio.run(main())
