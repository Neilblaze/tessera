"""mlx-lm on Apple silicon.

pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080
python examples/servers/mlx.py
"""

import asyncio

from shared import ANSWER, QUESTION, RUBRIC, show

from tessera import PerCriterion
from tessera.judges import from_spec
from tessera.profiles import tune


async def main() -> None:
    judge = tune(from_spec("mlx:mlx-community/Qwen3-4B-Instruct-2507-4bit"))
    async with judge:
        # mlx_lm.server handles one request at a time, more in flight only queue up
        show(await RUBRIC.grade(ANSWER, grader=PerCriterion(judge, concurrency=1), query=QUESTION))


if __name__ == "__main__":
    asyncio.run(main())
