#!/bin/bash
# The SMT solver TLAPS runs for each obligation (`tlaps_prove` of env.sh): z3 as tlapm runs it,
# with its memory capped at $Z3_MEMORY_MB (default derived from host available memory / TLAPS
# threads) and its time at $Z3_SECONDS (default 600), so no obligation's search holds the host.
#   z3-capped.sh FILE
set -euo pipefail
source "$(dirname "$0")/env.sh"
mem_mb=${Z3_MEMORY_MB:-$(default_z3_memory_mb)}
ulimit -v $(( (mem_mb + 1024) * 1024 ))
T=$(resolve_tla_tools)
exec "$T"/tlaps/lib/tlapm/backends/bin/z3 -T:${Z3_SECONDS:-600} memory_max_size="$mem_mb" -smt2 -v:0 AUTO_CONFIG=false smt.MBQI=true "$1"
