# Environment of the memory-shifting SGLang server: the baseline servers'
# environment (../scripts/baseline.sh: caches, MAX_JOBS, offline Hub) with SGLang
# taken from the environment of the pinned reference checkout (SGLang at
# 505120f0c3), `sglang-ref`. sglang-serve.sh sources it through
# EVOSERVE_CASES_ENV.
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/baseline.sh"
SGLANG=$ENVS/sglang-ref
