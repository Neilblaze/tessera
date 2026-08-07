"""llama.cpp's llama-server.

llama-server -hf Qwen/Qwen3-4B-GGUF:Q4_K_M -a Qwen3-4B-Q4_K_M --jinja -c 8192 -np 1
python examples/servers/llamacpp.py

--jinja lets the chat template read enable_thinking, which tune() sends. The context
from -c is split between the -np slots, autoconfigure() reads the real share per slot.
llama-server answers with whatever it loaded, the -a alias just gives it the name
tessera uses to find the profile. It also returns token probabilities, so the Logprob
grader works.
"""

import asyncio

from shared import ANSWER, QUESTION, RUBRIC, show

from tessera import Logprob, OpenAICompatible
from tessera.judges import autoconfigure
from tessera.profiles import tune


async def main() -> None:
    judge = tune(OpenAICompatible("Qwen3-4B-Q4_K_M", base_url="http://localhost:8080/v1"))
    async with judge:
        info = await autoconfigure(judge)
        print(f"{info.kind}, context {info.context}")
        for note in info.notes:
            print(f"  {note}")
        show(await RUBRIC.grade(ANSWER, grader=Logprob(judge), query=QUESTION))


if __name__ == "__main__":
    asyncio.run(main())
