#!/bin/bash
# Runs one control point of ../controls/profiles.toml into ../controls/<point>/; the harness lock
# lives in a temporary directory of the point's own, since control runs are not benchmark points
# and run side by side on separate GPUs.
set -euo pipefail
point=$1; profile=${2:-/workspace/dev/uniserve-v1/artifacts/cases/controls/profiles.toml}
root=$(dirname "$profile")
export LD_LIBRARY_PATH=/workspace/dev/uniserve-v1/target/agents/cases/ffmpeg-lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TMPDIR=/workspace/dev/uniserve-v1/target/agents/cases/tmp/$point
mkdir -p "$TMPDIR"
exec /workspace/dev/uniserve-v1/target/agents/cases/cargo/release/uniserve-eval run --config "$profile" "$point" --output-root "$root" --launch-timeout-s 3600
