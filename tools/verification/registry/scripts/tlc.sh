#!/bin/bash
# Runs TLC on one configuration of the Registry model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, RULES, ONLY and LIVE, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
# LIVE=1 checks R5 and the progress of `RegistryLiveness`.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_LIVE_PROPERTIES="R5_UnregisterFallback CallEnds StepEnds TrialDecides PrepareCompletes"
TLC_LIVE_MODULE=RegistryLiveness
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
