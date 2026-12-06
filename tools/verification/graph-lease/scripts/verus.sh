#!/bin/bash
# Verifies the shipped `core/src/graph_lease/` modules in place with Verus.
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/graph-lease}/verus-graph-lease.log" \
    --verify-module graph_lease::gate \
    --verify-module graph_lease::capture \
    --verify-module graph_lease::lifecycle \
    "$@"
