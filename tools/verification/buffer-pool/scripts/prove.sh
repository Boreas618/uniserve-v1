#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: KvProof, the
# shared lemmas KvFrame, the steps KvStep1 to KvStep12, their assembly KvStep,
# then KvProofP7, KvSafeP7, KvProofP4, KvCopyP4 and KvCrossP4.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
export TLAPS_THREADS=${TLAPS_THREADS:-48}
modules=(
    KvProof KvFrame KvStep1 KvStep2 KvStep3 KvStep4 KvStep5 KvStep6 KvStep7 KvStep8 KvStep9
    KvStep10 KvStep11 KvStep12 KvStep KvProofP7 KvSafeP7 KvProofP4 KvCopyP4 KvCrossP4
    SharedCapTailProof ResizeOrderProof ImportDedupProof
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" -- "${modules[@]}"
