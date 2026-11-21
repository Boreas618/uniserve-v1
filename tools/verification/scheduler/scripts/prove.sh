#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line.
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: ExecProof
# (`KvExecutor` X1 to X4 and `Rising`), SeqOpsProof, then `KvScheduler`
# (SchedBase, the five inductive step modules, and SchedProof covering S1 to
# S5), then CoreProof (the core scheduler of `model/Scheduler.tla`: C1 to C4,
# R1 to R3 and S2). Each runs in proof/, which keeps the fingerprints of proved
# obligations (.tlacache), with the modules of model/ and properties/ on its
# include path, and its log is proof/<module>.log.
# TLAPS_THREADS sets the threads of each (default 8). Each obligation's z3
# runs through z3-capped.sh (default 8 GB and 30 s per obligation here; override
# via Z3_MEMORY_MB / Z3_SECONDS), and any solver left when tlapm ends is
# stopped.
set -u
ulimit -c 0
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
export Z3_MEMORY_MB=${Z3_MEMORY_MB:-8000}
export Z3_SECONDS=${Z3_SECONDS:-30}
here=$(cd "$(dirname "$0")/.." && pwd)
modules=${*:-"ExecProof SeqOpsProof SchedBase SchedStepEnv SchedStepPool SchedStepApply SchedStepChoose SchedStepInstall SchedProof CoreProof"}
cd "$here/proof"
status=0
for module in $modules; do
    tlapm -I ../model -I ../properties --threads "${TLAPS_THREADS:-8}" \
        --stretch "${TLAPS_STRETCH:-2}" --smt-logic ALL \
        ${TLAPS_METHOD:+--method "$TLAPS_METHOD"} \
        --solver "$here/scripts/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1
    rc=$?
    pkill -f "[t]lacache/$module.tlaps/" 2>/dev/null || true
    [ $rc -ne 0 ] && status=1
    echo "$module: $(grep -E 'obligations (proved|failed)' "$module.log" | tail -1)"
done
exit $status
