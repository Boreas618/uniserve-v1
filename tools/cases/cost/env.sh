# Environment of the serving-cost comparison's baseline servers (protocol.md): the
# baseline servers' environment (../scripts/baseline.sh: caches, MAX_JOBS, offline
# Hub), SGLang from the pinned reference checkout's environment (`sglang-ref`,
# SGLang at 505120f0c3), vLLM 0.34.0 (`vllm-0.34.0`), and the pinned
# Qwen3.6-35B-A3B snapshot every system loads, from the Hugging Face cache
# (HF_HUB_CACHE). sglang-serve.sh and vllm-serve.sh source it through
# EVOSERVE_CASES_ENV.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/baseline.sh"
SGLANG=$ENVS/sglang-ref
QWEN=$HF_HUB_CACHE/models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7
# Kernel compilation in the servers (Triton, FlashInfer and torch JIT) at most
# eight jobs at a time, as the EvoServe server's.
export MAX_JOBS=8
