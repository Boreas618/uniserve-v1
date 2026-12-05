#!/bin/bash
# Proves modules of proof/ with TLAPS and prints each one's verdict line
# (`tlaps_prove` of ../../scripts/env.sh states the run, its logs and its limits).
#   prove.sh [MODULE...]
# The default is every module of proof/, each after the modules it extends.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
modules=(
    RequestEventsProof RequestEventsStep RequestEventsEngines RequestEventsConsumer
    RequestEventsTake RequestEventsFull
)
(($#)) && modules=("$@")
tlaps_prove "$(cd "$(dirname "$0")/.." && pwd)" -- "${modules[@]}"
