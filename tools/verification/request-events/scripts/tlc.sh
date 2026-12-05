#!/bin/bash
# Runs TLC on one configuration of the RequestEvents model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, RULES, ONLY and LIVE, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
# LIVE=1 checks E7 (`RequestEventsLiveness`) under `FairSpec`.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
TLC_LIVE_PROPERTIES="E7_RequestEnds"
TLC_LIVE_MODULE=RequestEventsLiveness
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
