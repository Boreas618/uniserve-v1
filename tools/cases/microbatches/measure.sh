#!/bin/bash
# Measures the decode throughput of an expert union's microbatches end to end on two GPUs of this
# host: `GPUS=<a>,<b> measure.sh [point...]` (default every point of profiles.toml, in order:
# c64-whole c64-split c256-whole c256-split).
#
# Every point serves Qwen3.6-35B-A3B over an expert union of two members through `uniserve serve`
# of its package (packages/whole runs every step whole, packages/split is the built-in runner as it
# ships) and drives the profile's fixed load with `uniserve-eval`, one server and one harness at a
# time. The script builds both executables from this tree first, writes the prompts, resolves every
# point's plan into the run's directory before the first point starts, then runs the points
# serially into artifacts/microbatches/runs/<UTC time>/<point>/; each point's server is stopped
# before the next starts. A point that fails stops the batch (`set -e`), leaving its output.
set -euo pipefail

REPO=${UNISERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
ARTIFACTS=${UNISERVE_ARTIFACTS_DIR:-$REPO/artifacts}
export UNISERVE_ROOT=$REPO
export UNISERVE_MICROBATCHES_WORK=${UNISERVE_MICROBATCHES_WORK:-$REPO/target/microbatches}
export GPUS=${GPUS:?the two GPUs of the expert union, as GPUS=0,1}
export MAX_JOBS=${MAX_JOBS:-16} CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-24}

case=$REPO/tools/cases/microbatches
profile=$case/profiles.toml
points=("$@")
[ ${#points[@]} -gt 0 ] || points=(c64-whole c64-split c256-whole c256-split)

# The executables of this tree: the server every point starts and the harness.
(cd "$REPO" && cargo build --release -p uniserve-cli -p eval)
eval_bin=$REPO/target/release/uniserve-eval

run=$ARTIFACTS/microbatches/runs/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$run"
for server in whole split; do
  mkdir -p "$UNISERVE_MICROBATCHES_WORK/$server/state" \
    "$UNISERVE_MICROBATCHES_WORK/$server/tmp"
done
python3 "$case/prompts.py" "$UNISERVE_MICROBATCHES_WORK/prompts.jsonl"
cp "$UNISERVE_MICROBATCHES_WORK/prompts.jsonl" "$run/prompts.jsonl"

# Every point's plan resolves before the first one serves: a profile that does not resolve fails here.
for point in "${points[@]}"; do
  "$eval_bin" plan --config "$profile" "$point" > "$run/$point.plan.json"
done

for point in "${points[@]}"; do
  echo "measure.sh: $point" >&2
  "$eval_bin" run --config "$profile" "$point" --output-root "$run" --launch-timeout-s 2400
done
echo "measure.sh: the points' results are in $run" >&2
