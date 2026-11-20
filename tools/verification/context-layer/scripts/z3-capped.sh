#!/bin/bash
# The SMT solver TLAPS runs for each obligation (prove.sh): z3 as tlapm runs it,
# with its memory capped at $Z3_MEMORY_MB (default 8000) and its time at
# $Z3_SECONDS (default 180), so that no obligation's search holds the host.
#   z3-capped.sh FILE
ulimit -v $(( ${Z3_MEMORY_MB:-8000} * 1024 + 1048576 ))
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
exec "$T"/tlaps/lib/tlapm/backends/bin/z3 -T:${Z3_SECONDS:-180} memory_max_size=${Z3_MEMORY_MB:-8000} -smt2 -v:0 AUTO_CONFIG=false smt.MBQI=true "$1"
