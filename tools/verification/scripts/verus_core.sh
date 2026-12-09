#!/bin/bash
# Single-command in-place Verus verification of the entire shipped `hlse-core` crate
# (`core/src/lib.rs`) plus its zero-escape and default-off-serde audits.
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
LOG=${VERUS_LOGS:-$ROOT/artifacts/verification/verus-core}/verus-core.log

# Audit 1: zero trust escapes or unsafe/unconditional-serde in core/src/.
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
    | grep -vE '^[^:]+:[0-9]+:\s*#\[cfg\(all\(not\(verus_keep_ghost\), feature = "serde"\)\)\]$' \
    | grep -vE '^[^:]+:[0-9]+:\s*#\[cfg_attr\(all\(not\(verus_keep_ghost\), feature = "serde"\), (derive\(serde::(Serialize|Deserialize)(, serde::(Serialize|Deserialize))?\)|serde\([^)]*\))\)\]$' \
    | grep -v '^$') || true
if [[ -n $escapes ]]; then
    printf '%s\n' "$escapes" >&2
    echo "FAIL: forbidden verification escape or unsafe/unconditional-serde token in core/src" >&2
    exit 1
fi

# Audit 2: default build of `hlse-core` must have zero `serde` dependency. The graph must be
# read in full, its root the crate itself, before its absence of serde means anything.
if ! graph=$(cargo tree -p hlse-core --no-default-features --offline --manifest-path "$ROOT/Cargo.toml"); then
    echo "FAIL: cannot read the dependency graph of hlse-core" >&2
    exit 1
fi
if [[ ${graph%%$'\n'*} != "hlse-core v"* ]]; then
    echo "FAIL: the dependency graph read does not start at hlse-core" >&2
    exit 1
fi
if grep -qw serde <<<"$graph"; then
    echo "FAIL: default hlse-core dependency tree unexpectedly contains serde" >&2
    exit 1
fi

verus_check "$LOG" "$@"

# When running the full core proof (no caller-supplied `--verify-module` filter), also verify the
# standalone Verus slab-allocator model so `just verus-core` catches any proof regression there.
if (($# == 0)); then
    VERUS_LOGS="${VERUS_LOGS:-$ROOT/artifacts/verification/slab-cells}" \
        "$ROOT/tools/verification/slab-cells/scripts/verify.sh"
fi
