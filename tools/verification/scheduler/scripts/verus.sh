#!/bin/bash
# Verifies the shipped `Scheduler` and `Executor` state machines in place
# (`crates/core/src/scheduler.rs`).
#   verus.sh [extra verus args...]
set -euo pipefail

VERUS=${VERUS:-/workspace/dev/tools/verus/verus-arm64-linux/verus}
export PATH=/root/.cargo/bin:$PATH
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
LOGS=${VERUS_LOGS:-$ROOT/artifacts/verification/scheduler}
mkdir -p "$LOGS"
LOG="$LOGS/verus-scheduler.log"

"$VERUS" \
    --edition=2024 \
    --crate-type=lib \
    --triggers-mode silent \
    --num-threads "${VERUS_THREADS:-8}" \
    --verify-only-module scheduler \
    "$ROOT/crates/core/src/lib.rs" \
    "$@" 2>&1 | tee "$LOG"

grep -q "0 errors" "$LOG"
