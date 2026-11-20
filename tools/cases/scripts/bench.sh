#!/bin/bash
# Runs one benchmark measurement point of a case's profile into <output root>/<point>/.
# Usage: bench.sh PROFILE POINT OUTPUT_ROOT [uniserve-eval run options...]. Measurement points run one
# at a time on the cluster. The readiness limit is 3600 s unless the options state
# `--launch-timeout-s`: a point whose servers started in a known time states a limit a few minutes
# over it, so a start that hangs ends early.
set -euo pipefail
profile=$1; point=$2; root=$3; shift 3
export LD_LIBRARY_PATH=/workspace/dev/uniserve-v1/target/agents/cases/ffmpeg-lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TMPDIR=/workspace/dev/uniserve-v1/target/agents/cases/tmp/bench-$(hostname)
mkdir -p "$TMPDIR" "$root"
launch=(--launch-timeout-s 3600)
request=(--request-timeout-s 3600)
for arg in "$@"; do
  [ "$arg" = --launch-timeout-s ] && launch=()
  [ "$arg" = --request-timeout-s ] && request=()
done
exec /workspace/dev/uniserve-v1/target/agents/cases/cargo/release/uniserve-eval run --config "$profile" "$point" \
  --output-root "$root" "${request[@]}" "${launch[@]}" "$@"
