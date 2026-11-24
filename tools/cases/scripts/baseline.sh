# Environment of the baseline servers (vllm-serve.sh, sglang-serve.sh): their pinned
# installations under the cases' work tree and per-host caches. A case that pins other
# installations sources this file from an environment file of its own (EVOSERVE_CASES_ENV).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ENVS=$EVOSERVE_CASES_WORK/envs
VLLM=$ENVS/vllm-0.34.0
SGLANG=$ENVS/sglang-0.5.23
CACHE=$EVOSERVE_CASES_WORK/cache/$(hostname)
mkdir -p "$CACHE"
export VLLM_CACHE_ROOT=$CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export TRITON_CACHE_DIR=$CACHE/triton
export FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer
export SGLANG_CACHE_DIR=$CACHE/sglang
export XDG_CACHE_HOME=$CACHE/xdg
export HF_HUB_OFFLINE=1
export MAX_JOBS=16
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
# The checkpoint the servers load unless MODEL names another.
if [ -n "${EVOSERVE_MODELS_DIR:-}" ]; then
  QWEN=$EVOSERVE_MODELS_DIR/Qwen3.6-35B-A3B
fi
