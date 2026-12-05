#!/bin/bash
# Runs TLC on one configuration of the ClientRelease model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS and ONLY, the logs and the verdict). Every
# configuration checks R2 and R3 under `FairSpec` itself.
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
set -u
source "$(dirname "$0")/../../scripts/env.sh"
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
