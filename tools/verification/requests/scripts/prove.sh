#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is RequestsSums, RequestsProof, then RequestsStep.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
modules=(
    RequestsSums RequestsProof RequestsStep
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" -- "${modules[@]}"
