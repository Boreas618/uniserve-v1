#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: StorageArith
# (arithmetic over finite sums, maxima and minima), StorageProof (initiation,
# safety from IndInv, the shared lemmas), the steps StorageStep1 to StorageStep5, the
# derivations' steps StorageStep6, their assembly StorageStep, and the step properties
# StorageAction.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
modules=(
    StorageArith StorageProof StorageStep1 StorageStep2 StorageStep3 StorageStep4 StorageStep5
    StorageStep6 StorageStep StorageAction
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" -- "${modules[@]}"
