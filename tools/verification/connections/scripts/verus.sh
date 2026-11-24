#!/bin/bash
# Verifies the shipped `Connections` state machine in place (`core/src/connections.rs`),
# its log in $VERUS_LOGS (default artifacts/verification/connections).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/connections}/verus-connections.log" \
    --verify-only-module connections \
    "$@"
