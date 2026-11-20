#!/bin/bash
# Single-command in-place Verus verification of the entire shipped `uniserve-core` crate
# (`crates/core/src/lib.rs`) plus zero-escape and zero-copy audit.
#
# Usage:
#   verus_core.sh [extra verus args...]
set -euo pipefail

VERUS=${VERUS:-/workspace/dev/tools/verus/verus-arm64-linux/verus}
export PATH=/root/.cargo/bin:$PATH
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
LOGS=${VERUS_LOGS:-$ROOT/artifacts/verification/verus-core}
mkdir -p "$LOGS"
LOG="$LOGS/verus-core.log"

# Audit 1: zero duplicate Verus copies under tools/verification/*/verus/.
if find "$ROOT/tools/verification" -type d -name verus | grep -q .; then
    echo "FAIL: duplicate verus/ directories still exist under tools/verification/" >&2
    find "$ROOT/tools/verification" -type d -name verus >&2
    exit 1
fi

# Audit 2: zero trust escapes or unsafe/serde in crates/core/src/.
# Note: `fn admit(&mut self, ...)` and `.admit(...)` are domain methods (session/request
# admission), whereas Verus's proof escape is a bare `admit(...)` call; use PCRE lookbehind
# so method declarations/calls are not misclassified while every Verus escape (`admit(`,
# `assume(`, `assume_specification`, `external_body`, `external_fn_specification`,
# `external_type_specification`, `verifier::external`, `verifier(external`) and `unsafe` /
# `serde` are strictly rejected.
if grep -rnP '((?<!fn )(?<![.\w])(admit|assume)\s*\(|\b(assume_specification|external_body|external_fn_specification|external_type_specification|unsafe|serde)\b|verifier(::|\()external)' \
    "$ROOT/crates/core/src" | grep -vE '^\s*[^:]+:[0-9]+:\s*(//|///|//!|#!\[\s*forbid\(unsafe_code\)\])'; then
    echo "FAIL: forbidden verification escape or unsafe/serde token in crates/core/src" >&2
    exit 1
fi

"$VERUS" \
    --edition=2024 \
    --crate-type=lib \
    --triggers-mode silent \
    --num-threads "${VERUS_THREADS:-8}" \
    "$ROOT/crates/core/src/lib.rs" \
    "$@" 2>&1 | tee "$LOG"

grep -q "0 errors" "$LOG"
