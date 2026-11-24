#!/bin/bash
# vllm serve with the cases' fixed options; extra options follow.
# Usage: vllm-serve.sh PORT [vllm options...]; GPUs from CUDA_VISIBLE_DEVICES.
# MODEL and SERVED name another checkpoint (default Qwen3.6-35B-A3B); MODEL_ARGS replaces the
# Qwen3.6 options (vision off, its tool-call and reasoning parsers).
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${EVOSERVE_CASES_ENV:-$SCRIPT_DIR/baseline.sh}"
port=$1; shift
model=${MODEL:-${QWEN:?set MODEL, or EVOSERVE_MODELS_DIR to the directory holding Qwen3.6-35B-A3B}}
default_args=(--limit-mm-per-prompt '{"image":0,"video":0}' --enable-auto-tool-choice
  --tool-call-parser qwen3_coder --reasoning-parser qwen3)
if [ -n "${MODEL_ARGS+set}" ]; then read -r -a model_args <<< "$MODEL_ARGS"; else model_args=("${default_args[@]}"); fi
exec "$VLLM/bin/vllm" serve "$model" --served-model-name "${SERVED:-Qwen3.6-35B-A3B}" \
  --host 0.0.0.0 --port "$port" --max-model-len "${MAX_MODEL_LEN:-16384}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.85}" --max-logprobs 20 "${model_args[@]}" "$@"
