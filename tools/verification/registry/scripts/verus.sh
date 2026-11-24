#!/bin/bash
# Verifies the shipped `Handles<T>` and `Registry` / `Binding` modules in place
# (`core/src/handles.rs` and `core/src/registry.rs`),
# its log in $VERUS_LOGS (default artifacts/verification/registry).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/registry}/verus-registry.log" \
    --verify-only-module handles \
    --verify-only-module registry \
    "$@"
