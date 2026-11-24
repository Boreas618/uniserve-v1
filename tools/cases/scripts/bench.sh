#!/bin/bash
# Runs one benchmark measurement point of a case's profile into <output root>/<point>/.
# Usage: bench.sh PROFILE POINT OUTPUT_ROOT [evoserve-eval run options...]. Measurement points run one
# at a time on a host, each holding the host's measurement lock (EVOSERVE_MEASURE_LOCK). The readiness limit is 3600 s unless the options state
# `--launch-timeout-s`: a point whose servers started in a known time states a limit a few minutes
# over it, so a start that hangs ends early.
set -euo pipefail
REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${EVOSERVE_CASES_WORK:-$REPO/target/agents/cases}
FFMPEG_LIB=${EVOSERVE_FFMPEG_LIB:-$CASES_WORK/ffmpeg-lib}
EVAL_BIN=${EVOSERVE_EVAL_BIN:-$CASES_WORK/cargo/release/evoserve-eval}
profile=$1; point=$2; root=$3; shift 3
export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TMPDIR=$CASES_WORK/tmp/bench-$(hostname)
mkdir -p "$TMPDIR" "$root"
# The host's measurement lock (EVOSERVE_MEASURE_LOCK), which the evaluator then holds through the
# descriptor it inherits.
source "$REPO/tools/cases/scripts/measure_lock.sh"
hold_measure_lock
launch=(--launch-timeout-s 3600)
request=(--request-timeout-s 3600)
for arg in "$@"; do
  [ "$arg" = --launch-timeout-s ] && launch=()
  [ "$arg" = --request-timeout-s ] && request=()
done
exec "$EVAL_BIN" run --config "$profile" "$point" \
  --output-root "$root" "${request[@]}" "${launch[@]}" "$@"
