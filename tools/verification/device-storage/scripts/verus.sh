#!/bin/bash
# Verifies the shipped `DeviceStorage` state machine in place (`core/src/device_storage/`):
# its types, its specification, its operations and every step of the machine,
# its log in $VERUS_LOGS (default artifacts/verification/device-storage).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/device-storage}/verus-device-storage.log" \
    --verify-module device_storage::types \
    --verify-module device_storage::spec \
    --verify-module device_storage::spec::actions \
    --verify-module device_storage::spec::proofs \
    --verify-module device_storage::spec::steps \
    --verify-module device_storage::ops \
    --verify-module device_storage::ops::collections \
    --verify-module device_storage::actions \
    --verify-module device_storage::claims \
    --verify-module device_storage::derivations \
    --verify-module device_storage::image \
    --verify-module device_storage::ledger \
    --verify-module device_storage::moves \
    --verify-module device_storage::procs \
    --verify-module device_storage::queries \
    --verify-module device_storage::reclaim \
    --verify-module device_storage::retention \
    --verify-module device_storage::sessions \
    --verify-module device_storage::tensors \
    --verify-module device_storage::tensors::batch \
    --verify-module device_storage::tensors::puts \
    --verify-module device_storage::transfer_spec \
    "$@"
