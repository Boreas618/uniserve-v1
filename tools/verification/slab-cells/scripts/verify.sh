#!/bin/bash
# Verifies the executable model of the slab allocator's cells (`proof/lib.rs`) with Verus, after
# the zero-escape audit of `verus_core.sh` over `proof/`; its log in $VERUS_LOGS (default
# artifacts/verification/slab-cells).
#
# Every z3 the run starts has its memory capped at $Z3_MEMORY_MB (default 12000), as
# `z3-capped.sh` caps it. The proof passes only when Verus exits zero and its log states at least
# one function verified and zero errors; no function raises Verus's resource limit.
#   verify.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
PROOF="$(cd "$(dirname "$0")/../proof" && pwd)"
LOG=${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/slab-cells}/verify.log

# Audit: no trust escape (`verus_core.sh`'s search) and no raised resource limit. grep exits 0
# with matches, 1 without, and 2 when it cannot search: only 0 and 1 are findings.
status=0
tokens=$(grep -rnP '((?<!fn )(?<![.\w])(admit|assume)\s*\(|\b(assume_specification|external_body|external_fn_specification|external_type_specification|unsafe|serde)\b|verifier(::|\()external|verifier::rlimit)' \
    "$PROOF") || status=$?
if ((status > 1)); then
    echo "FAIL: cannot search $PROOF for verification escapes (grep exit $status)" >&2
    exit 1
fi
escapes=$(grep -vE '^[^:]+:[0-9]+:\s*(//|///|//!)' <<<"$tokens" | grep -v '^$') || true
if [[ -n $escapes ]]; then
    printf '%s\n' "$escapes" >&2
    echo "FAIL: forbidden verification escape in $PROOF" >&2
    exit 1
fi

verus=$(resolve_verus)
mkdir -p "$(dirname "$LOG")"
status=0
(
    ulimit -v $(( ${Z3_MEMORY_MB:-12000} * 1024 + 1048576 ))
    "$verus" \
        --edition=2024 \
        --crate-type=lib \
        --triggers-mode silent \
        --num-threads "${VERUS_THREADS:-8}" \
        "$PROOF/lib.rs" \
        "$@"
) 2>&1 | tee "$LOG" || status=$?
if ((status != 0)); then
    echo "FAIL: Verus exited with status $status; log $LOG" >&2
    exit 1
fi
verus_verified "$LOG"
