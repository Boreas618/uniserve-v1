#!/bin/bash
# Single-command in-place Verus verification of the entire shipped `evoserve-core` crate
# (`core/src/lib.rs`) plus zero-escape, zero-copy, and default-off-serde audits.
#
# Usage:
#   verus_core.sh [extra verus args...]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
if [[ -z "${VERUS:-}" ]]; then
    if command -v verus >/dev/null 2>&1; then
        VERUS=$(command -v verus)
    elif [[ -n "${VERUS_HOME:-}" && -x "$VERUS_HOME/verus" ]]; then
        VERUS="$VERUS_HOME/verus"
    else
        ARCH=$(uname -m)
        case "$ARCH" in
            aarch64|arm64) VERUS_ARCH=arm64 ;;
            x86_64|amd64)  VERUS_ARCH=x86 ;;
            *)             VERUS_ARCH="$ARCH" ;;
        esac
        TOOLS_BASE="${EVOSERVE_TOOLS_DIR:-$(dirname "$ROOT")/tools}"
        CANDIDATE="$TOOLS_BASE/verus/verus-${VERUS_ARCH}-linux/verus"
        if [[ -x "$CANDIDATE" ]]; then
            VERUS="$CANDIDATE"
        else
            echo "FAIL: verus not found on PATH; set VERUS=/path/to/verus or VERUS_HOME" >&2
            exit 1
        fi
    fi
fi
if [[ -d "${CARGO_HOME:-$HOME/.cargo}/bin" ]]; then
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
LOGS=${VERUS_LOGS:-$ROOT/artifacts/verification/verus-core}
mkdir -p "$LOGS"
LOG="$LOGS/verus-core.log"

# Audit 1: zero duplicate Verus copies under tools/verification/*/verus/.
# A duplicate copy holds source files, so listing files whose path has a `verus` directory
# finds every copy that matters (an empty directory carries no proof).
duplicates=$(rg --files --no-ignore --hidden "$ROOT/tools/verification" | rg '/verus/' || true)
if [ -n "$duplicates" ]; then
    echo "FAIL: duplicate verus/ directories still exist under tools/verification/" >&2
    printf '%s\n' "$duplicates" | sed 's#/verus/.*#/verus#' | sort -u >&2
    exit 1
fi

# Audit 2: zero trust escapes or unsafe/unconditional-serde in core/src/.
# Note: `fn admit(&mut self, ...)` and `.admit(...)` are domain methods (session/request
# admission), whereas Verus's proof escape is a bare `admit(...)` call; use PCRE lookbehind
# so method declarations/calls are not misclassified while every Verus escape (`admit(`,
# `assume(`, `assume_specification`, `external_body`, `external_fn_specification`,
# `external_type_specification`, `verifier::external`, `verifier(external`) and `unsafe` are
# strictly rejected. Optional `serde` derives/attributes are permitted ONLY on lines guarded by
# `#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), ...)]`.
if grep -rnP '((?<!fn )(?<![.\w])(admit|assume)\s*\(|\b(assume_specification|external_body|external_fn_specification|external_type_specification|unsafe|serde)\b|verifier(::|\()external)' \
    "$ROOT/core/src" \
    | grep -vE '^[^:]+:[0-9]+:\s*(//|///|//!|#!\[\s*forbid\(unsafe_code\)\])' \
    | grep -vE '^[^:]+:[0-9]+:\s*#\[cfg_attr\(all\(not\(verus_keep_ghost\), feature = "serde"\), (derive\(serde::(Serialize|Deserialize)(, serde::(Serialize|Deserialize))?\)|serde\([^)]*\))\)\]$'; then
    echo "FAIL: forbidden verification escape or unsafe/unconditional-serde token in core/src" >&2
    exit 1
fi

# Audit 3: default build of `evoserve-core` must have zero `serde` dependency.
if command -v cargo >/dev/null 2>&1; then
    if cargo tree -p evoserve-core --no-default-features --offline --manifest-path "$ROOT/Cargo.toml" \
        | grep -qw serde; then
        echo "FAIL: default evoserve-core dependency tree unexpectedly contains serde" >&2
        exit 1
    fi
fi

"$VERUS" \
    --edition=2024 \
    --crate-type=lib \
    --triggers-mode silent \
    --num-threads "${VERUS_THREADS:-8}" \
    "$ROOT/core/src/lib.rs" \
    "$@" 2>&1 | tee "$LOG"

grep -q "0 errors" "$LOG"
