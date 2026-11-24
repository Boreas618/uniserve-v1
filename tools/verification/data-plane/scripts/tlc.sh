#!/bin/bash
# Runs TLC on one configuration of the data plane's model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, RULES, ONLY and LIVE, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
# LIVE=1 checks D8 (`Finality`, `Released` of `PlaneFinality`).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_WORKERS=${TLC_WORKERS:-32} TLC_HEAP=${TLC_HEAP:-32g}
TLC_LIVE_PROPERTIES="Finality Released"
TLC_LIVE_MODULE=PlaneFinality
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
