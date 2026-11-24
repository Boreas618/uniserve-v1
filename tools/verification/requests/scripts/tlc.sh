#!/bin/bash
# Runs TLC on one configuration of the Requests model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, RULES, ONLY and LIVE, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
# LIVE=1 checks Q2 and the progress of `RequestsLiveness`.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_LIVE_PROPERTIES="Q2_TokensAppendOnly RequestsFinish EngineRecovers"
TLC_LIVE_MODULE=RequestsLiveness
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
