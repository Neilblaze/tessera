"""vLLM, for a GPU box and many samples at once.

vllm serve Qwen/Qwen3-4B-Instruct-2507 --max-model-len 16384
python examples/servers/vllm.py

vLLM batches requests, so it is the one server where a high concurrency pays off.
"""

import asyncio

from shared import ANSWER, QUESTION, RUBRIC, show

from tessera import Logprob, PerCriterion
from tessera.judges import autoconfigure, from_spec


async def main() -> None:
    judge = from_spec("vllm:Qwen/Qwen3-4B-Instruct-2507")
    async with judge:
        info = await autoconfigure(judge)
        print(f"{info.kind}, context {info.context}")
        show(await RUBRIC.grade(ANSWER, grader=PerCriterion(judge, concurrency=16), query=QUESTION))
        # same judge, but the score comes from p(yes) instead of a parsed verdict
        show(await RUBRIC.grade(ANSWER, grader=Logprob(judge, concurrency=16), query=QUESTION))


if __name__ == "__main__":
    asyncio.run(main())
