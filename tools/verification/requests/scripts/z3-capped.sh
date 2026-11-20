#!/bin/bash
# Capped z3 wrapper for TLAPS (12 GB memory, 600 s per obligation).
ulimit -v $(( ${Z3_MEMORY_MB:-12000} * 1024 + 1048576 ))
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
exec "$T"/tlaps/lib/tlapm/backends/bin/z3 -T:${Z3_SECONDS:-600} memory_max_size=${Z3_MEMORY_MB:-12000} -smt2 -v:0 AUTO_CONFIG=false smt.MBQI=true "$1"
