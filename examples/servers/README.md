# One example per local server

Each script grades the same answer with the same rubric from `shared.py`, so the only
thing that changes is how the judge is reached. Start the server, then run the script
from the repo root.

| Server | Start it with | Script |
| --- | --- | --- |
| Ollama | `ollama pull qwen3:4b` | `ollama.py` |
| llama.cpp | `llama-server -hf Qwen/Qwen3-4B-GGUF:Q4_K_M -a Qwen3-4B-Q4_K_M --jinja -c 8192 -np 1` | `llamacpp.py` |
| vLLM | `vllm serve Qwen/Qwen3-4B-Instruct-2507 --max-model-len 16384` | `vllm.py` |
| SGLang | `python -m sglang.launch_server --model-path Qwen/Qwen3-4B-Instruct-2507 --port 30000` | `sglang.py` |
| LM Studio | `lms load <model> --identifier qwen3-4b-instruct-2507` then `lms server start` | `lmstudio.py` |
| mlx-lm | `mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080` | `mlx.py` |
| none | `pip install "tessera-evals[local] @ git+https://github.com/Neilblaze/tessera"` | `in_process.py` |

The answer asks for a receipt the policy doesn't need and never says how to start
the return, so a working judge should land somewhere around 0.2.
