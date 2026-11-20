#!/bin/bash
# Verifies the shipped `DeviceStorage` state machine in place
# (`core/src/device_storage/`).
#   verus.sh [extra verus args...]
set -euo pipefail

source "$(dirname "$0")/../../scripts/env.sh"
VERUS=$(resolve_verus)
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
LOGS=${VERUS_LOGS:-$ROOT/artifacts/verification/device-storage}
mkdir -p "$LOGS"
LOG="$LOGS/verus-device-storage.log"

"$VERUS" \
    --edition=2024 \
    --crate-type=lib \
    --triggers-mode silent \
    --num-threads "${VERUS_THREADS:-8}" \
    --verify-module device_storage::types \
    --verify-module device_storage::spec \
    --verify-module device_storage::ops \
    "$ROOT/core/src/lib.rs" \
    "$@" 2>&1 | tee "$LOG"

grep -q "0 errors" "$LOG"
