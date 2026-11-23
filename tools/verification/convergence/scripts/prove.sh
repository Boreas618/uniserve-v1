#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line.
#   prove.sh [MODULE...]
# The default is every module that proves a property of the model as it stands: RevisionsProof
# (`Revisions` C1), ActionProperties (E1, E2 and E4 of `Convergence`), and FoldLemmas,
# UpdaterTypeInvariant and ConvergenceTypeInvariant (the typing of every daemon output and of
# `Convergence`, and E3), and StreamInvariant (C2's engine streams). The modules `Convergence*.tla` prove the synchronous model's invariant
# and run only when named. Each runs in proof/, which keeps the fingerprints of proved
# obligations (.tlacache), with model/ and properties/ on its include path, and writes its log
# to proof/<module>.log.
set -u
ulimit -c 0
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
export Z3_MEMORY_MB=${Z3_MEMORY_MB:-8000}
here=$(cd "$(dirname "$0")/.." && pwd)
modules=${*:-RevisionsProof ActionProperties FoldLemmas UpdaterTypeInvariant ConvergenceTypeInvariant StreamInvariant}
cd "$here/proof"
status=0
for module in $modules; do
    tlapm -I ../model -I ../properties --threads "${TLAPS_THREADS:-8}" --stretch "${TLAPS_STRETCH:-2}" \
        --smt-logic ALL ${TLAPS_METHOD:+--method "$TLAPS_METHOD"} \
        --solver "$here/scripts/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1
    rc=$?
    pkill -f "[t]lacache/$module.tlaps/" 2>/dev/null || true
    [ $rc -ne 0 ] && status=1
    echo "$module: $(grep -E 'obligations (proved|failed)' "$module.log" | tail -1)"
done
exit $status
