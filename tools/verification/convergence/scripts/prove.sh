#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line.
#   prove.sh [MODULE...]
# The default is every module that proves a property of the model as it stands: MemberExecProof
# (`MemberExec` safety), RevisionsProof (`Revisions` C1), ActionProperties (E1, E2 and E4 of
# `Convergence`), FoldLemmas, UpdaterTypeInvariant and ConvergenceTypeInvariant (the typing of
# every daemon output and of `Convergence`, and E3), StreamInvariant (C2's engine streams),
# RollbackInvariant (the daemon side of C2's rollbacks), and RouteInvariant and RoutedStartedProof
# (C4). Each runs in proof/, which keeps the fingerprints of proved obligations (.tlacache), with
# model/ and properties/ on its include path, and writes its log to proof/<module>.log; a module
# SANY does not parse fails unproved. RouteInvariant's and RollbackInvariant's tlapm each grow to
# tens of gigabytes: prove-capped.sh proves one module under a memory cap.
set -u
ulimit -c 0
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
export Z3_MEMORY_MB=${Z3_MEMORY_MB:-8000}
here=$(cd "$(dirname "$0")/.." && pwd)
modules=${*:-MemberExecProof SanitizerProof RevisionsProof ActionProperties FoldLemmas UpdaterTypeInvariant ConvergenceTypeInvariant StreamInvariant RollbackInvariant RouteInvariant RoutedStartedProof}
cd "$here/proof"
status=0
for module in $modules; do
    # A module that SANY does not parse is not proved (`tla_parse` of env.sh).
    if ! parsed=$(tla_parse "$here" "$module"); then
        printf '%s\n' "$parsed"
        status=1
        continue
    fi
    tlapm -I ../model -I ../properties --threads "${TLAPS_THREADS:-8}" --stretch "${TLAPS_STRETCH:-2}" \
        --smt-logic ALL ${TLAPS_METHOD:+--method "$TLAPS_METHOD"} \
        --solver "$VERIFICATION_SCRIPTS/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1
    rc=$?
    reap_provers "$module" "$here"
    [ $rc -ne 0 ] && status=1
    echo "$module: $(grep -E 'obligations (proved|failed)' "$module.log" | tail -1)"
done
exit $status
