"""LM Studio.

Download Qwen3 4B Instruct 2507 in the app, then
lms load <the model you downloaded> --identifier qwen3-4b-instruct-2507
lms server start
python examples/servers/lmstudio.py

The identifier is the name the API knows the model by. Giving it the usual name lets
tessera find the model's profile.
"""

import asyncio

from shared import ANSWER, QUESTION, RUBRIC, show

from tessera.judges import autoconfigure, from_spec
from tessera.profiles import tune


async def main() -> None:
    judge = tune(from_spec("lmstudio:qwen3-4b-instruct-2507"))
    async with judge:
        info = await autoconfigure(judge)
        print(f"{info.kind}, context {info.context}")
        for note in info.notes:
            print(f"  {note}")
        show(await RUBRIC.grade(ANSWER, judge=judge, query=QUESTION))


if __name__ == "__main__":
    asyncio.run(main())
