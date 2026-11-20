# Environment of the baseline servers: the pinned installs on Lustre, caches on Lustre.
CASES=/workspace/dev/uniserve-v1/artifacts/cases
ENVS=/workspace/dev/uniserve-v1/target/agents/cases/envs
VLLM=$ENVS/vllm-0.34.0
SGLANG=$ENVS/sglang-0.5.23
CACHE=/workspace/dev/uniserve-v1/target/agents/cases/cache/$(hostname)
mkdir -p "$CACHE"
export VLLM_CACHE_ROOT=$CACHE/vllm
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export TRITON_CACHE_DIR=$CACHE/triton
export FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer
export SGLANG_CACHE_DIR=$CACHE/sglang
export XDG_CACHE_HOME=$CACHE/xdg
export HF_HUB_OFFLINE=1
export MAX_JOBS=16
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
QWEN=/workspace/models/Qwen3.6-35B-A3B
QWEN_NVFP4=/workspace/models/Qwen3.6-35B-A3B-NVFP4
