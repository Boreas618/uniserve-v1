#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is every module, in the order the proof builds on: PlaneProof
# (initiation, safety from IndInv, the shared lemmas), the steps PlaneStep1 to
# PlaneStep6, and their assembly PlaneStep.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
modules=(
    PlaneProof PlaneStep1 PlaneStep2 PlaneStep3 PlaneStep4 PlaneStep5 PlaneStep6 PlaneStep
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" -- "${modules[@]}"
