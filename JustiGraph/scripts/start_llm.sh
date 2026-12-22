#!/usr/bin/env bash
# Creates (once) the separate vLLM env used for the narratives and serves the open-weights model locally
# (127.0.0.1 only). Step 05 starts/stops the server by itself; use this script only to create the env or to
# run the server manually. The env is created in ~/justigraph/env-llm.
set -euo pipefail
ROOT=~/justigraph
ENV=$ROOT/env-llm
MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
export HF_HOME=$ROOT/hf_cache
if [[ ! -x "$ENV/bin/vllm" ]]; then
  conda create -y -p "$ENV" python=3.11
  "$ENV/bin/pip" install vllm
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
exec "$ENV/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port 8000 --max-model-len 8192 \
     --gpu-memory-utilization 0.45 --served-model-name "$MODEL"
