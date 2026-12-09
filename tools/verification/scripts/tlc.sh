#!/bin/bash
# Generic parameterized TLC runner for any model under `tools/verification/`.
#   tlc.sh MODEL MODULE [CONFIG] [-- TLC_ARGUMENT...]
set -euo pipefail

if (($# < 2)); then
    echo "usage: tlc.sh MODEL MODULE [CONFIG] [-- TLC_ARGUMENT...]" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
VERIF_DIR=$(cd "$SCRIPTS_DIR/.." && pwd)
source "$SCRIPTS_DIR/env.sh"

model=$1
shift
module=$1
config=$module
if (($# >= 2)) && [[ $2 != -* ]]; then
    config=$2
fi

eval "$(python3 "$SCRIPTS_DIR/runner.py" tlc-env "$model" "$config")"
tlc_run "$VERIF_DIR/$model" "$@"
