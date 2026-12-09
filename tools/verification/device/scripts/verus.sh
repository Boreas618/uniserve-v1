#!/bin/bash
# Verifies the shipped `DeviceModel` (`core/src/device/`) and the region `PermissionMap`
# (`core/src/regions.rs`) in place, its log in $VERUS_LOGS
# (default artifacts/verification/device).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/device}/verus-device.log" \
    --verify-module device::types --verify-module device::invariants \
    --verify-module device::proofs --verify-module device::ops \
    --verify-module regions \
    --verify-module dual_pool --verify-module dual_pool::expand \
    "$@"
