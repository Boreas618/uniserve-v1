#!/bin/bash
# Runs TLC on one configuration of the Device model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, ONLY, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
set -u
source "$(dirname "$0")/../../scripts/env.sh"
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
