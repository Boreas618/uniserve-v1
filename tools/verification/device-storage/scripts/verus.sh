#!/bin/bash
# Verifies the shipped `DeviceStorage` state machine in place
# (`crates/core/src/device_storage.rs`).
#   verus.sh [extra verus args...]
set -euo pipefail

VERUS=${VERUS:-/workspace/dev/tools/verus/verus-arm64-linux/verus}
export PATH=/root/.cargo/bin:$PATH
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
LOGS=${VERUS_LOGS:-$ROOT/artifacts/verification/device-storage}
mkdir -p "$LOGS"
LOG="$LOGS/verus-device-storage.log"

"$VERUS" \
    --edition=2024 \
    --crate-type=lib \
    --triggers-mode silent \
    --num-threads "${VERUS_THREADS:-8}" \
    --verify-only-module device_storage \
    "$ROOT/crates/core/src/lib.rs" \
    "$@" 2>&1 | tee "$LOG"

grep -q "0 errors" "$LOG"
