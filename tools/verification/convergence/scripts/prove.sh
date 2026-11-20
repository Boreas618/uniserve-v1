#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line.
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: RevisionsProof
# (`Revisions` C1), ConvergenceBase (initiation, safety from IndInv, shared
# lemmas), ConvergenceActions (requests, replicas, E1/E2/E4), ConvergenceEngine1
# and ConvergenceEngine2 (engine actions), ConvergenceReceive1 and
# ConvergenceReceive2 (engine Receive command processing), ConvergenceUpdater1
# and ConvergenceUpdater (Deliver and updater subroutines), ConvergenceDaemonBase,
# ConvergenceDaemonGen1 and ConvergenceDaemonGen (generation daemon actions),
# ConvergenceDaemonEpoch1, ConvergenceDaemonEpoch2, ConvergenceDaemonEpoch3 and
# ConvergenceDaemonEpoch (epoch daemon actions), ConvergenceDaemon (combined
# daemon steps and E3), and ConvergenceProof (assembly of C2, C3, and E1 to E4).
# Each runs in proof/, which keeps the fingerprints of proved obligations
# (.tlacache), with model/ and properties/ on its include path, and writes its
# log to proof/<module>.log.
set -u
ulimit -c 0
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
export Z3_MEMORY_MB=${Z3_MEMORY_MB:-8000}
here=$(cd "$(dirname "$0")/.." && pwd)
modules=${*:-RevisionsProof ConvergenceBase ConvergenceActions ConvergenceEngine1 ConvergenceEngine2 ConvergenceReceive1 ConvergenceReceive2 ConvergenceUpdater1 ConvergenceUpdater ConvergenceDaemonBase ConvergenceDaemonGen1 ConvergenceDaemonGen ConvergenceDaemonEpoch1 ConvergenceDaemonEpoch2 ConvergenceDaemonEpoch3 ConvergenceDaemonEpoch ConvergenceDaemon ConvergenceProof}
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
