#!/bin/bash
# Single-command in-place Verus verification of the entire shipped `evoserve-core` crate
# (`core/src/lib.rs`) plus zero-escape, zero-copy, and default-off-serde audits.
#
# Every audit reads its input whole and fails when it cannot: a search or dependency graph that
# does not complete is a failure, not an empty finding. The proof passes only when Verus exits
# zero and its log states at least one function verified and zero errors.
#
# Usage:
#   verus_core.sh [extra verus args...]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
source "$(dirname "$0")/env.sh"
VERUS=$(resolve_verus)
LOGS=${VERUS_LOGS:-$ROOT/artifacts/verification/verus-core}
mkdir -p "$LOGS"
LOG="$LOGS/verus-core.log"

# Audit 1: zero duplicate Verus copies under tools/verification/*/verus/.
# A duplicate copy holds source files, so the files below a `verus` directory find every copy
# that matters (an empty directory carries no proof). Bash's own globbing reads the tree, ignored
# and hidden files included, so the audit needs no external search tool.
shopt -s globstar nullglob dotglob
duplicates=()
for path in "$ROOT"/tools/verification/**/verus/**; do
    if [[ -f $path ]]; then
        duplicates+=("${path%%/verus/*}/verus")
    fi
done
shopt -u globstar nullglob dotglob
if ((${#duplicates[@]})); then
    echo "FAIL: duplicate verus/ directories still exist under tools/verification/" >&2
    printf '%s\n' "${duplicates[@]}" | sort -u >&2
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
# grep exits 0 with matches, 1 without, and 2 when it cannot search (an unreadable tree, a grep
# without PCRE): only 0 and 1 are findings.
status=0
tokens=$(grep -rnP '((?<!fn )(?<![.\w])(admit|assume)\s*\(|\b(assume_specification|external_body|external_fn_specification|external_type_specification|unsafe|serde)\b|verifier(::|\()external)' \
    "$ROOT/core/src") || status=$?
if ((status > 1)); then
    echo "FAIL: cannot search core/src for verification escapes (grep exit $status)" >&2
    exit 1
fi
escapes=$(grep -vE '^[^:]+:[0-9]+:\s*(//|///|//!|#!\[\s*forbid\(unsafe_code\)\])' <<<"$tokens" \
    | grep -vE '^[^:]+:[0-9]+:\s*#\[cfg_attr\(all\(not\(verus_keep_ghost\), feature = "serde"\), (derive\(serde::(Serialize|Deserialize)(, serde::(Serialize|Deserialize))?\)|serde\([^)]*\))\)\]$' \
    | grep -v '^$') || true
if [[ -n $escapes ]]; then
    printf '%s\n' "$escapes" >&2
    echo "FAIL: forbidden verification escape or unsafe/unconditional-serde token in core/src" >&2
    exit 1
fi

# Audit 3: default build of `evoserve-core` must have zero `serde` dependency. The graph must be
# read in full, its root the crate itself, before its absence of serde means anything.
if ! graph=$(cargo tree -p evoserve-core --no-default-features --offline --manifest-path "$ROOT/Cargo.toml"); then
    echo "FAIL: cannot read the dependency graph of evoserve-core" >&2
    exit 1
fi
if [[ ${graph%%$'\n'*} != "evoserve-core v"* ]]; then
    echo "FAIL: the dependency graph read does not start at evoserve-core" >&2
    exit 1
fi
if grep -qw serde <<<"$graph"; then
    echo "FAIL: default evoserve-core dependency tree unexpectedly contains serde" >&2
    exit 1
fi

"$VERUS" \
    --edition=2024 \
    --crate-type=lib \
    --triggers-mode silent \
    --num-threads "${VERUS_THREADS:-8}" \
    "$ROOT/core/src/lib.rs" \
    "$@" 2>&1 | tee "$LOG"

verus_verified "$LOG"
