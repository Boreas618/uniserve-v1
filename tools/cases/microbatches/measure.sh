#!/bin/bash
# Measures the decode throughput of an expert union's microbatches end to end on two GPUs of this
# host: `GPUS=<a>,<b> measure.sh [point...]` (default every point of profiles.toml, in order:
# c64-whole c64-split c256-whole c256-split).
#
# Every point serves Qwen3.6-35B-A3B over an expert union of two members through `evoserve serve`
# of its package (packages/whole runs every step whole, packages/split cuts each decode of 32 rows
# or more in two) and drives the profile's fixed load with `evoserve-eval`, one server and one harness at a
# time. The script builds both executables from this tree first, writes the prompts, resolves every
# point's plan into the run's directory before the first point starts, then runs the points
# serially into artifacts/microbatches/runs/<UTC time>/<point>/; each point's server is stopped
# before the next starts. A point that fails stops the batch (`set -e`), leaving its output.
set -euo pipefail

REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
ARTIFACTS=${EVOSERVE_ARTIFACTS_DIR:-$REPO/artifacts}
export EVOSERVE_ROOT=$REPO
export EVOSERVE_MICROBATCHES_WORK=${EVOSERVE_MICROBATCHES_WORK:-$REPO/target/microbatches}
export GPUS=${GPUS:?the two GPUs of the expert union, as GPUS=0,1}
export MAX_JOBS=${MAX_JOBS:-16} CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-24}

case=$REPO/tools/cases/microbatches
profile=$case/profiles.toml
points=("$@")
[ ${#points[@]} -gt 0 ] || points=(c64-whole c64-split c256-whole c256-split)

# The executables of this tree: the server every point starts and the harness.
(cd "$REPO" && cargo build --release -p evoserve-cli -p eval)
eval_bin=$REPO/target/release/evoserve-eval

run=$ARTIFACTS/microbatches/runs/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$run"
for server in whole split; do
  mkdir -p "$EVOSERVE_MICROBATCHES_WORK/$server/state" \
    "$EVOSERVE_MICROBATCHES_WORK/$server/tmp"
done
python3 "$case/prompts.py" "$EVOSERVE_MICROBATCHES_WORK/prompts.jsonl"
cp "$EVOSERVE_MICROBATCHES_WORK/prompts.jsonl" "$run/prompts.jsonl"

# Every point's plan resolves before the first one serves: a profile that does not resolve fails here.
for point in "${points[@]}"; do
  "$eval_bin" plan --config "$profile" "$point" > "$run/$point.plan.json"
done

# The host's measurement lock (EVOSERVE_MEASURE_LOCK), held across the points; each harness takes
# it through the descriptor it inherits.
source "$REPO/tools/cases/scripts/measure_lock.sh"
hold_measure_lock
for point in "${points[@]}"; do
  echo "measure.sh: $point" >&2
  "$eval_bin" run --config "$profile" "$point" --output-root "$run" --launch-timeout-s 2400
done
echo "measure.sh: the points' results are in $run" >&2
