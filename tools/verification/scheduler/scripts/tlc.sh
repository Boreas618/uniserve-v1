#!/bin/bash
# Runs TLC on one configuration of the scheduler's models and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, RULES, ONLY and LIVE, the logs and the verdict).
#   tlc.sh MODULE [CONFIG] [-- TLC_ARGUMENT...]
# LIVE=1 checks S6 (`Progress`).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_WORKERS=${TLC_WORKERS:-32} TLC_HEAP=${TLC_HEAP:-32g}
TLC_LIVE_PROPERTIES="Progress"
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
