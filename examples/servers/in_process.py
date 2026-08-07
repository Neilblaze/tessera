"""No server at all, the model runs inside Python with transformers.

pip install "tessera-evals[local] @ git+https://github.com/Neilblaze/tessera"
python examples/servers/in_process.py

The first run downloads the model. Generation runs one request at a time.
"""

import asyncio

from shared import ANSWER, QUESTION, RUBRIC, show

from tessera import Logprob
from tessera.judges import Transformers
from tessera.profiles import tune


async def main() -> None:
    judge = tune(Transformers("Qwen/Qwen3-1.7B"))
    print(f"template kwargs {judge.template_kwargs}")
    show(await RUBRIC.grade(ANSWER, grader=Logprob(judge, concurrency=1), query=QUESTION))


if __name__ == "__main__":
    asyncio.run(main())
