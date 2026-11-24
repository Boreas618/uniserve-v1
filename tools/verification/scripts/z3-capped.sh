#!/bin/bash
# The SMT solver TLAPS runs for each obligation (`tlaps_prove` of env.sh): z3 as tlapm runs it,
# with its memory capped at $Z3_MEMORY_MB (default 12000) and its time at $Z3_SECONDS (default
# 600), so that no obligation's search holds the host.
#   z3-capped.sh FILE
ulimit -v $(( ${Z3_MEMORY_MB:-12000} * 1024 + 1048576 ))
source "$(dirname "$0")/env.sh"
T=$(resolve_tla_tools)
exec "$T"/tlaps/lib/tlapm/backends/bin/z3 -T:${Z3_SECONDS:-600} memory_max_size=${Z3_MEMORY_MB:-12000} -smt2 -v:0 AUTO_CONFIG=false smt.MBQI=true "$1"
