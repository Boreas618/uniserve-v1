#!/bin/bash
# Runs TLC on one configuration of the GraphLease model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, ONLY and LIVE, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
# LIVE=1 checks `RetiredReleased` under `FairSpec`.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_LIVE_PROPERTIES="RetiredReleased"
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
