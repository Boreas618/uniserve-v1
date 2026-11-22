#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line.
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: StorageArith
# (arithmetic over finite sums, maxima and minima), StorageProof (initiation,
# safety from IndInv, the shared lemmas), the steps StorageStep1 to StorageStep5,
# their assembly StorageStep, and the step properties StorageAction.
# Each runs in proof/, which keeps the fingerprints of proved
# obligations (.tlacache), with the modules of model/ and properties/ on its
# include path, and its log is proof/<module>.log.
# TLAPS_THREADS sets the threads of each (default 16). Each obligation's z3 runs
# through z3-capped.sh (12 GB and 600 s each by default), so the threads times
# that cap bound the memory a module takes, and the solvers a module leaves
# when its tlapm ends are stopped.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
here=$(cd "$(dirname "$0")/.." && pwd)
modules=${*:-StorageArith StorageProof StorageStep1 StorageStep2 StorageStep3 StorageStep4 StorageStep5 StorageStep StorageAction}
cd "$here/proof"
status=0
for module in $modules; do
    tlapm -I ../model -I ../properties --threads "${TLAPS_THREADS:-16}" --stretch "${TLAPS_STRETCH:-6}" \
        --solver "$here/scripts/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1 || status=1
    pkill -f "[t]lacache/$module.tlaps/" 2>/dev/null
    echo "$module: $(grep -E 'obligations (proved|failed)' "$module.log" | tail -1)"
done
exit $status
