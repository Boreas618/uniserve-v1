#!/bin/bash
# Runs one control point of ../controls/profiles.toml into ../controls/<point>/; the harness lock
# lives in a temporary directory of the point's own, since control runs are not benchmark points
# and run side by side on separate GPUs.
set -euo pipefail
REPO=${UNISERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
ARTIFACTS=${UNISERVE_ARTIFACTS_DIR:-$REPO/artifacts}
CASES_WORK=${UNISERVE_CASES_WORK:-$REPO/target/agents/cases}
FFMPEG_LIB=${UNISERVE_FFMPEG_LIB:-$CASES_WORK/ffmpeg-lib}
EVAL_BIN=${UNISERVE_EVAL_BIN:-$CASES_WORK/cargo/release/uniserve-eval}
point=$1; profile=${2:-$ARTIFACTS/cases/controls/profiles.toml}
root=$(dirname "$profile")
export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TMPDIR=$CASES_WORK/tmp/$point
mkdir -p "$TMPDIR"
exec "$EVAL_BIN" run --config "$profile" "$point" --output-root "$root" --launch-timeout-s 3600
