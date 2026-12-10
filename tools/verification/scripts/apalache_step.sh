#!/bin/bash
# Generic parameterized Apalache inductive-step runner for any model declaring `[apalache]`.
#   apalache_step.sh MODEL OUT_DIR [GROUP...]
set -euo pipefail

if (($# < 2)); then
    echo "usage: apalache_step.sh MODEL OUT_DIR [GROUP...]" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
VERIF_DIR=$(cd "$SCRIPTS_DIR/.." && pwd)
source "$SCRIPTS_DIR/env.sh"

model=$1
out=$(mkdir -p "$2" && cd "$2" && pwd)
shift 2
model_dir="$VERIF_DIR/$model"

eval "$(python3 "$SCRIPTS_DIR/runner.py" apalache-env "$model")"
if (($#)); then
    groups=("$@")
else
    groups=("${APALACHE_DEFAULT_GROUPS[@]}")
fi

jobs=${APALACHE_JOBS:-$(default_workers)}
heap=${APALACHE_HEAP:-$(default_heap "$jobs")}

: > "$out/result.txt"

run_group() {
    local n=$1
    JVM_ARGS="-Xmx${heap}" APALACHE_WORK="$out/modules-$n" \
        "$SCRIPTS_DIR/apalache.sh" "$model_dir" \
        --init=IndInit --next="Next$n" --inv=IndInv --length=1 \
        --cinit="${CINIT:-ConstInit}" "${APALACHE_EXTRA_ARGS[@]}" \
        --tuning-options='search.invariantFilter=1->.*' \
        --out-dir="$out/$n" > "$out/$n.log" 2>&1 || true
    echo "Next$n: $(grep -E 'The outcome is|invariant [0-9]+ violated|Error' "$out/$n.log" | tr -s ' ' | cut -c1-80 | tr '\n' ';')" \
        >> "$out/result.txt"
}

for n in "${groups[@]}"; do
    while (($(jobs -r | wc -l) >= jobs)); do
        wait -n || true
    done
    run_group "$n" &
done
wait
sort -V "$out/result.txt"
