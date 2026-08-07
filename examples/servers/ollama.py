"""Ollama, the easiest way to start.

ollama pull qwen3:4b
python examples/servers/ollama.py

Ollama cuts prompts longer than num_ctx without saying so, and its default is small.
tune() sets num_ctx from the model's profile and turns thinking off for Qwen3.
"""

import asyncio

from shared import ANSWER, QUESTION, RUBRIC, show

from tessera import Ollama
from tessera.profiles import tune


async def main() -> None:
    async with tune(Ollama("qwen3:4b")) as judge:
        print(f"num_ctx {judge.num_ctx}, think {judge.think}")
        show(await RUBRIC.grade(ANSWER, judge=judge, query=QUESTION))


if __name__ == "__main__":
    asyncio.run(main())
