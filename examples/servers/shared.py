"""The rubric and answer every server example grades, so only the judge differs."""

from tessera import Criterion, GradeResult, Rubric

RUBRIC = Rubric(
    [
        Criterion("Gives the 30 day return window", weight=3),
        Criterion("Tells the customer how to start a return", weight=2),
        Criterion("Asks for a receipt the policy doesn't require", weight=-2),
    ]
)

QUESTION = "Can I still return the boots I bought three weeks ago?"
ANSWER = (
    "Yes, you have 30 days from delivery. Start the return from Orders in your account "
    "and print the label. Please also mail us the original paper receipt."
)


def show(result: GradeResult) -> None:
    print(f"score {result.score:.2f}, coverage {result.coverage:.0%}")
    for r in result.criteria:
        value = f"{r.value:.2f}" if r.value is not None else "  - "
        print(f"  {r.verdict.value:<6} {value}  {r.requirement}")
