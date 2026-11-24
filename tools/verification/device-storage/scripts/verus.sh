#!/bin/bash
# Verifies the shipped `DeviceStorage` state machine in place (`core/src/device_storage/`):
# its types, its specification and its operations,
# its log in $VERUS_LOGS (default artifacts/verification/device-storage).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/device-storage}/verus-device-storage.log" \
    --verify-module device_storage::types \
    --verify-module device_storage::spec \
    --verify-module device_storage::ops \
    "$@"
