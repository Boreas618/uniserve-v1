#!/bin/bash
# Verifies the shipped `DeviceModel` in place (`core/src/device.rs`), its log in $VERUS_LOGS
# (default artifacts/verification/device).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/device}/verus-device.log" \
    --verify-only-module device \
    "$@"
