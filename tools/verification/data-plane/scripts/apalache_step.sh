#!/bin/bash
# The inductive step of IndInv under Apalache, one process per group of actions
# (Next1 to Next17 of MC_Apalache), at most $APALACHE_JOBS (default 8) at once,
# for the constants $CINIT (default ConstInit; ConstInitTwo is the other set).
# Prints one line per group: NoError, or the violated invariant's number; the
# counterexamples are under OUT/<group>.
#   apalache_step.sh OUT [GROUP...]
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
groups=${*:-$(seq 1 17)}
here=$(cd "$(dirname "$0")/.." && pwd)
: > "$out/result.txt"
step() {
    JVM_ARGS="-Xmx${APALACHE_HEAP:-24g}" APALACHE_WORK="$out/modules-$1" "$here/../scripts/apalache.sh" "$here" \
        --init=IndInit --next=Next$1 --inv=IndInv --length=1 --cinit=${CINIT:-ConstInit} --no-deadlock \
        --tuning-options='search.invariantFilter=1->.*' --out-dir="$out/$1" > "$out/$1.log" 2>&1
    echo "Next$1: $(grep -E 'The outcome is|invariant [0-9]+ violated|Error' "$out/$1.log" | tr -s ' ' | cut -c1-80 | tr '\n' ';')" >> "$out/result.txt"
}
for n in $groups; do
    while [ "$(jobs -r | wc -l)" -ge "${APALACHE_JOBS:-8}" ]; do wait -n || true; done
    step "$n" &
done
wait
sort -V "$out/result.txt"
