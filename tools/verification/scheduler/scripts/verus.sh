#!/bin/bash
# Verifies the shipped `Scheduler` and the executor's parties in place
# (`core/src/scheduler.rs`, `core/src/scheduler/`),
# its log in $VERUS_LOGS (default artifacts/verification/scheduler).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/scheduler}/verus-scheduler.log" \
    --verify-only-module scheduler \
    --verify-module scheduler::check \
    --verify-module scheduler::handlers \
    --verify-module scheduler::launch \
    --verify-module scheduler::observers \
    --verify-module scheduler::proposal \
    --verify-module scheduler::safety \
    --verify-module scheduler::executor \
    --verify-module scheduler::executor::rank \
    --verify-module scheduler::executor::word \
    --verify-module scheduler::executor::group \
    --verify-module scheduler::executor::safety \
    "$@"
