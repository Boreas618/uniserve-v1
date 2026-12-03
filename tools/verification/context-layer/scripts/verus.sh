#!/bin/bash
# Verifies the shipped `Contexts` state machine in place (`core/src/contexts/`).
#   verus.sh [extra verus args...]
set -euo pipefail

source "$(dirname "$0")/../../scripts/env.sh"
VERUS=$(resolve_verus)
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
LOGS=${VERUS_LOGS:-$ROOT/artifacts/verification/context-layer}
mkdir -p "$LOGS"
LOG="$LOGS/verus-contexts.log"

"$VERUS" \
    --edition=2024 \
    --crate-type=lib \
    --triggers-mode silent \
    --num-threads "${VERUS_THREADS:-8}" \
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
    "$ROOT/core/src/lib.rs" \
    "$@" 2>&1 | tee "$LOG"

verus_verified "$LOG"
