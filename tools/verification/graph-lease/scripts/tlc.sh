#!/bin/bash
# Runs TLC on one configuration of the GraphLease model and prints its verdict (`tlc_run` of
# ../../scripts/env.sh states the options HAZARDS, ONLY and LIVE, the logs and the verdict).
#   tlc.sh CONFIG [-- TLC_ARGUMENT...]
# LIVE=1 checks config-specific liveness under `FairSpec` (or `LIVE_PROPS` when set).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
cfg="${1:-}"
if [ -n "${LIVE_PROPS:-}" ]; then
    TLC_LIVE_PROPERTIES="$LIVE_PROPS"
else
    case "$cfg" in
        MC_GraphLease) TLC_LIVE_PROPERTIES="RetiredReleased" ;;
        MC_Capture)    TLC_LIVE_PROPERTIES="RenewEventually DrainedEventually" ;;
        MC_Gate)       TLC_LIVE_PROPERTIES="GateProgress" ;;
        *)             TLC_LIVE_PROPERTIES="RetiredReleased" ;;
    esac
fi
tlc_run "$(cd "$(dirname "$0")/.." && pwd)" "$@"
