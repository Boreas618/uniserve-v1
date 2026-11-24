#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is RequestsProof, then RequestsStep.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
modules=(
    RequestsProof RequestsStep
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" -- "${modules[@]}"
