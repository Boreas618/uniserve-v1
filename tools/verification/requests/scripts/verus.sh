#!/bin/bash
# Verifies the shipped `Requests` state machine in place
# (`core/src/requests.rs`, `core/src/requests/`),
# its log in $VERUS_LOGS (default artifacts/verification/requests).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/requests}/verus-requests.log" \
    --verify-only-module requests \
    --verify-module requests::handlers \
    --verify-module requests::spec \
    "$@"
