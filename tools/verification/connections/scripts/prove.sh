#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is ConnectionsProof, then ConnectionsStep.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
modules=(
    ConnectionsProof ConnectionsStep
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" -- "${modules[@]}"
