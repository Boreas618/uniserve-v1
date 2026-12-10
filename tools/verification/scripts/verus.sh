#!/bin/bash
# Generic parameterized Verus runner for any model under `tools/verification/`.
#   verus.sh MODEL [VERUS_ARGUMENT...]
set -euo pipefail

if (($# < 1)); then
    echo "usage: verus.sh MODEL [VERUS_ARGUMENT...]" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPTS_DIR/env.sh"

model=$1
shift

eval "$(python3 "$SCRIPTS_DIR/runner.py" verus-env "$model")"
log="${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/$model}/$VERUS_LOG_NAME"

verus_check "$log" "${VERUS_FLAGS[@]}" "$@"
