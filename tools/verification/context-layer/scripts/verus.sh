#!/bin/bash
# Verifies the shipped `Contexts` state machine in place (`core/src/contexts/`).
#   verus.sh [extra verus args...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/context-layer}/verus-contexts.log" \
    --verify-module contexts::types \
    --verify-module contexts::keys \
    --verify-module contexts::spec \
    --verify-module contexts::safety \
    --verify-module contexts::machine \
    --verify-module contexts::ops_basic \
    --verify-module contexts::ops_admit \
    --verify-module contexts::ops_reserve \
    --verify-module contexts::ops_forward \
    --verify-module contexts::ops_commit \
    --verify-module contexts::ops_commit::catalogue \
    --verify-module contexts::ops_commit::preservation \
    --verify-module contexts::ops_fault \
    --verify-module contexts::ops_move \
    --verify-module contexts::ops_tier \
    "$@"
