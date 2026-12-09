#!/bin/bash
# Generic parameterized Verus runner for any model under `tools/verification/`.
#   verus.sh MODEL [VERUS_ARGUMENT...]
set -euo pipefail

if (($# < 1)); then
    echo "usage: verus.sh MODEL [VERUS_ARGUMENT...]" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
VERIF_DIR=$(cd "$SCRIPTS_DIR/.." && pwd)
source "$SCRIPTS_DIR/env.sh"

model=$1
shift
model_dir="$VERIF_DIR/$model"

eval "$(python3 "$SCRIPTS_DIR/runner.py" verus-env "$model")"
log="${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/$model}/$VERUS_LOG_NAME"

if [[ -z $VERUS_STANDALONE ]]; then
    verus_check "$log" "${VERUS_FLAGS[@]}" "$@"
    exit $?
fi

# Standalone Verus proof crate (e.g. `slab-cells`): enforce zero escapes and verify directly.
proof_entry="$model_dir/$VERUS_STANDALONE"
proof_dir=$(dirname "$proof_entry")
status=0
tokens=$(grep -rnP '((?<!fn )(?<![.\w])(admit|assume)\s*\(|\b(assume_specification|external_body|external_fn_specification|external_type_specification|unsafe|serde)\b|verifier(::|\()external|verifier::rlimit)' \
    "$proof_dir") || status=$?
if ((status > 1)); then
    echo "FAIL: cannot search $proof_dir for verification escapes (grep exit $status)" >&2
    exit 1
fi
escapes=$(grep -vE '^[^:]+:[0-9]+:\s*(//|///|//!)' <<<"$tokens" | grep -v '^$') || true
if [[ -n $escapes ]]; then
    printf '%s\n' "$escapes" >&2
    echo "FAIL: forbidden verification escape in $proof_dir" >&2
    exit 1
fi

verus=$(resolve_verus)
mkdir -p "$(dirname "$log")"
status=0
(
    if [[ -n ${VERUS_Z3_MEMORY_MB:-} ]]; then
        ulimit -v $(( VERUS_Z3_MEMORY_MB * 1024 + 1048576 ))
    fi
    "$verus" \
        --edition=2024 \
        --crate-type=lib \
        --triggers-mode silent \
        --num-threads "${VERUS_THREADS:-8}" \
        "$proof_entry" \
        "$@"
) 2>&1 | tee "$log" || status=$?
if ((status != 0)); then
    echo "FAIL: Verus exited with status $status; log $log" >&2
    exit 1
fi
verus_verified "$log"
