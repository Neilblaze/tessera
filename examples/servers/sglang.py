"""SGLang.

python -m sglang.launch_server --model-path Qwen/Qwen3-4B-Instruct-2507 --port 30000
python examples/servers/sglang.py
"""

import asyncio

from shared import ANSWER, QUESTION, RUBRIC, show

from tessera.judges import autoconfigure, from_spec


async def main() -> None:
    judge = from_spec("sglang:Qwen/Qwen3-4B-Instruct-2507")
    async with judge:
        info = await autoconfigure(judge)
        print(f"{info.kind}, context {info.context}")
        show(await RUBRIC.grade(ANSWER, judge=judge, query=QUESTION))


if __name__ == "__main__":
    asyncio.run(main())
