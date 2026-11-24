#!/bin/bash
# Verifies the shipped `BufferPool` state machine in place (`core/src/buffer_pool/`),
# its log in $VERUS_LOGS (default artifacts/verification/buffer-pool).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/buffer-pool}/verus-buffer-pool.log" \
    --verify-only-module buffer_pool \
    "$@"
