#!/bin/bash
# Verifies the shipped `Scheduler` and `Executor` state machines in place
# (`core/src/scheduler.rs`, `core/src/scheduler/executor.rs`),
# its log in $VERUS_LOGS (default artifacts/verification/scheduler).
#   verus.sh [VERUS_ARGUMENT...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/scheduler}/verus-scheduler.log" \
    --verify-only-module scheduler \
    --verify-module scheduler::executor \
    --verify-module scheduler::executor::table \
    --verify-module scheduler::executor::safety \
    "$@"
