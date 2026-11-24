#!/bin/bash
# SGLang server with the cases' fixed options; extra options follow.
# Usage: sglang-serve.sh PORT [sglang options...]; GPUs from CUDA_VISIBLE_DEVICES.
# MODEL and SERVED name another checkpoint (default Qwen3.6-35B-A3B); MODEL_ARGS replaces the
# Qwen3.6 options (its tool-call and reasoning parsers).
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${EVOSERVE_CASES_ENV:-$SCRIPT_DIR/baseline.sh}"
port=$1; shift
model=${MODEL:-${QWEN:?set MODEL, or EVOSERVE_MODELS_DIR to the directory holding Qwen3.6-35B-A3B}}
export PATH=$SGLANG/bin:$PATH
default_args=(--tool-call-parser qwen3_coder --reasoning-parser qwen3)
if [ -n "${MODEL_ARGS+set}" ]; then read -r -a model_args <<< "$MODEL_ARGS"; else model_args=("${default_args[@]}"); fi
exec "$SGLANG/bin/python" -m sglang.launch_server --model-path "$model" \
  --served-model-name "${SERVED:-Qwen3.6-35B-A3B}" --host 0.0.0.0 --port "$port" \
  --context-length "${MAX_MODEL_LEN:-16384}" --mem-fraction-static "${GPU_UTIL:-0.85}" \
  "${model_args[@]}" "$@"
