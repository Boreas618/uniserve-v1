#!/bin/bash
# Runs one benchmark measurement point of a case's profile into <output root>/<point>/.
# Usage: bench.sh PROFILE POINT OUTPUT_ROOT [uniserve-eval run options...]. Measurement points run one
# at a time on the cluster. The readiness limit is 3600 s unless the options state
# `--launch-timeout-s`: a point whose servers started in a known time states a limit a few minutes
# over it, so a start that hangs ends early.
set -euo pipefail
REPO=${UNISERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${UNISERVE_CASES_WORK:-$REPO/target/agents/cases}
FFMPEG_LIB=${UNISERVE_FFMPEG_LIB:-$CASES_WORK/ffmpeg-lib}
EVAL_BIN=${UNISERVE_EVAL_BIN:-$CASES_WORK/cargo/release/uniserve-eval}
profile=$1; point=$2; root=$3; shift 3
export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TMPDIR=$CASES_WORK/tmp/bench-$(hostname)
mkdir -p "$TMPDIR" "$root"
launch=(--launch-timeout-s 3600)
request=(--request-timeout-s 3600)
for arg in "$@"; do
  [ "$arg" = --launch-timeout-s ] && launch=()
  [ "$arg" = --request-timeout-s ] && request=()
done
exec "$EVAL_BIN" run --config "$profile" "$point" \
  --output-root "$root" "${request[@]}" "${launch[@]}" "$@"
