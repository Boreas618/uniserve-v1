#!/bin/bash
# Generic parameterized TLAPS proof runner for any model under `tools/verification/`.
#   prove.sh MODEL [MODULE...]
set -euo pipefail

if (($# < 1)); then
    echo "usage: prove.sh MODEL [MODULE...]" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
VERIF_DIR=$(cd "$SCRIPTS_DIR/.." && pwd)
source "$SCRIPTS_DIR/env.sh"

model=$1
shift
model_dir="$VERIF_DIR/$model"

eval "$(python3 "$SCRIPTS_DIR/runner.py" proof-env "$model")"
if (($#)); then
    modules=("$@")
else
    modules=("${PROOF_MODULES[@]}")
fi

tlaps_prove "$model_dir" "${PROOF_OPTIONS[@]}" -- "${modules[@]}"
