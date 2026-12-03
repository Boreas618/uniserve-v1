#!/bin/bash
# Verifies the shipped `Handles<T>` and `Registry` / `Binding` modules in place
# (`core/src/handles.rs`, `core/src/handles/`, `core/src/registry.rs` and `core/src/registry/`),
# its log in $VERUS_LOGS (default artifacts/verification/registry).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/registry}/verus-registry.log" \
    --verify-only-module handles \
    --verify-module handles::calls \
    --verify-module handles::lending \
    --verify-module handles::table \
    --verify-only-module registry \
    --verify-module registry::register \
    --verify-module registry::spec \
    --verify-module registry::unregister \
    "$@"
