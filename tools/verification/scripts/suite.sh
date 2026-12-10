#!/bin/bash
# Generic parameterized verification suite runner for any model under `tools/verification/`.
#   suite.sh MODEL [PART...]
set -euo pipefail

if (($# < 1)); then
    echo "usage: suite.sh MODEL [PART...]" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
exec python3 "$SCRIPTS_DIR/runner.py" suite "$@"
