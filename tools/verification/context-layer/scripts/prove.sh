#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line.
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: ContextProof
# (initiation, safety from IndInv, and shared lemmas), the step modules
# ContextStep1 to ContextStep3, and their assembly ContextStep. Each runs in
# proof/, which keeps the fingerprints of proved obligations (.tlacache), with
# model/ and properties/ on its include path, and its log is proof/<module>.log.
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
    tlapm -I ../model -I ../properties --threads "${TLAPS_THREADS:-16}" --stretch 6 --smt-logic ALL \
        --solver "$here/scripts/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1 || status=1
    pkill -f "tlacache/$module.tlaps/" 2>/dev/null
    echo "$module: $(grep -E 'obligations (proved|failed)' "$module.log" | tail -1)"
done
exit $status
