"""Grade one answer with a small model served by Ollama.

ollama pull qwen3:4b
uv run python examples/quickstart.py
"""

import asyncio

from tessera import Criterion, Ollama, Rubric

rubric = Rubric(
    [
        Criterion("Says that Paris is the capital of France", weight=3),
        Criterion("Answers in one or two sentences", weight=1),
        Criterion("Makes up a population figure", weight=-2),
    ]
)


async def main() -> None:
    async with Ollama("qwen3:4b", think=False) as judge:
        result = await rubric.grade(
            "Paris is the capital of France. Around 20 million people live there.",
            judge=judge,
            query="What is the capital of France?",
        )
    print(f"score {result.score:.2f}  raw {result.raw_score:+.1f} of {result.max_score:.1f}")
    for r in result.criteria:
        print(f"  {r.verdict.value:<6} {r.requirement}")
        if r.reason:
            print(f"         {r.reason}")


if __name__ == "__main__":
    asyncio.run(main())
