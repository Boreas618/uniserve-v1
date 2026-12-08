#!/bin/bash
# Verifies the shipped `Updater` state machine in place (`core/src/updater/`).
#   verus.sh [extra verus args...]
set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
verus_check "${VERUS_LOGS:-$REPO_ROOT/artifacts/verification/convergence}/verus-updater.log" \
    --verify-module updater::types \
    --verify-module updater::helpers \
    --verify-module updater::sanitizer \
    --verify-module updater::spec \
    --verify-module updater::spec::actions \
    --verify-module updater::spec::proofs \
    --verify-module updater::spec::properties \
    --verify-module updater::transitions \
    --verify-module updater::transitions::answers \
    --verify-module updater::transitions::claims \
    --verify-module updater::transitions::prepare \
    --verify-module updater::transitions::programs \
    --verify-module updater::transitions::progress \
    --verify-module updater::transitions::recovery \
    --verify-module updater::transitions::reports \
    --verify-module updater::transitions::retention \
    --verify-module updater::transitions::rollback \
    "$@"
