#!/bin/bash
# Runs TLC on one configuration of the Connections model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, RULES, ONLY and LIVE, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
# LIVE=1 checks C1 to C3's liveness (`ConnectionsLiveness`).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_LIVE_PROPERTIES="C3_Survival C1_Delivered C2_WrittenOrClosed C3_ExecFinishes C3_EngineRecovers"
TLC_LIVE_MODULE=ConnectionsLiveness
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
