#!/bin/bash
# Verifies the unbounded Handles<T> implementation with Verus.
#   verus.sh [extra verus args...]
set -euo pipefail
VERUS=${VERUS:-/workspace/dev/tools/verus/verus-arm64-linux/verus}
export PATH=/root/.cargo/bin:$PATH
here=$(cd "$(dirname "$0")/.." && pwd)
logs=${VERUS_LOGS:-$(cd "$here/../../.." && pwd)/artifacts/verification/registry}; mkdir -p "$logs"
log="$logs/verus-handles.log"
"$VERUS" "$here/verus/handles.rs" "$@" 2>&1 | tee "$log"
