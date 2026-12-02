#!/bin/bash
# Verifies the shipped `Connections` state machine in place
# (`core/src/connections.rs`, `core/src/connections/`),
# its log in $VERUS_LOGS (default artifacts/verification/connections).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/connections}/verus-connections.log" \
    --verify-only-module connections \
    --verify-module connections::actions \
    --verify-module connections::handlers \
    --verify-module connections::handoff \
    --verify-module connections::observers \
    --verify-module connections::ranges \
    --verify-module connections::safety \
    --verify-module connections::sorted \
    "$@"
