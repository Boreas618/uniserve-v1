#!/bin/bash
# Runs one control point of ../controls/profiles.toml into ../controls/<point>/. Control runs are
# not benchmark points and run side by side on separate GPUs: each holds a lock of its own, in the
# point's temporary directory, as its measurement lock.
set -euo pipefail
REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
ARTIFACTS=${EVOSERVE_ARTIFACTS_DIR:-$REPO/artifacts}
CASES_WORK=${EVOSERVE_CASES_WORK:-$REPO/target/agents/cases}
FFMPEG_LIB=${EVOSERVE_FFMPEG_LIB:-$CASES_WORK/ffmpeg-lib}
EVAL_BIN=${EVOSERVE_EVAL_BIN:-$CASES_WORK/cargo/release/evoserve-eval}
point=$1; profile=${2:-$ARTIFACTS/cases/controls/profiles.toml}
root=$(dirname "$profile")
export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TMPDIR=$CASES_WORK/tmp/$point
mkdir -p "$TMPDIR"
export EVOSERVE_MEASURE_LOCK=$TMPDIR/control.lock
exec "$EVAL_BIN" run --config "$profile" "$point" --output-root "$root" --launch-timeout-s 3600
