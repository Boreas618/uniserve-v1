#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line.
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: ContextProof
# (initiation, safety from IndInv, and shared lemmas), the step modules
# ContextStep1 to ContextStep3, and their assembly ContextStep. Each runs in
# proof/, which keeps the fingerprints of proved obligations (.tlacache), with
# model/ and properties/ on its include path, and its log is proof/<module>.log.
# A module is first parsed by SANY and fails unproved when it does not parse.
# TLAPS_THREADS sets the threads of each (default 16).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
here=$(cd "$(dirname "$0")/.." && pwd)
modules=${*:-ContextProof ContextStep1 ContextStep2 ContextStep3 ContextStep}
cd "$here/proof"
status=0
for module in $modules; do
    # A module that SANY does not parse is not proved (`tla_parse` of env.sh).
    if ! parsed=$(tla_parse "$here" "$module"); then
        printf '%s\n' "$parsed"
        status=1
        continue
    fi
    Z3_MEMORY_MB="${Z3_MEMORY_MB:-8192}" Z3_SECONDS="${Z3_SECONDS:-180}" \
    tlapm -I ../model -I ../properties --threads "${TLAPS_THREADS:-16}" --stretch 6 --smt-logic ALL \
        --solver "$VERIFICATION_SCRIPTS/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1 || status=1
    reap_provers "$module" "$here"
    echo "$module: $(grep -E 'obligations (proved|failed)' "$module.log" | tail -1)"
done
exit $status
