#!/bin/bash
# Runs TLC on one configuration of the buffer pool's model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, RULES, ONLY and LIVE, the logs and the verdict).
#   tlc.sh MODULE [CONFIG] [-- TLC_ARGUMENT...]
# Its liveness, P4, is checked by liveness.sh under `LiveSpec`.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_WORKERS=${TLC_WORKERS:-32} TLC_HEAP=${TLC_HEAP:-32g}
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
