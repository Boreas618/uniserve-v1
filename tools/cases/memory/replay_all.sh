#!/bin/bash
# Case 5 pass item 4 (artifacts/cases/memory/protocol.md): replays every recorded
# Storage Server buffer-pool trace across cases 1 to 4 (and case 5) through
# `tools/verification/buffer-pool/scripts/replay.sh`.
#
# Usage:
#   replay_all.sh [TRACE_DIR ...]
# With no arguments, scans target/agents/cases/{iteration,shape,layers,bespoke,memory}/traces/.
# Exits 0 iff at least one trace is found and every trace replays `ok`.
set -uo pipefail

REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${EVOSERVE_CASES_WORK:-$REPO/target/agents/cases}
REPLAY=$REPO/tools/verification/buffer-pool/scripts/replay.sh
WORK=$CASES_WORK/memory/replay
export TMPDIR=$CASES_WORK/tmp/replay-$(hostname)
export REPLAY_JOBS=${REPLAY_JOBS:-32}
mkdir -p "$WORK" "$TMPDIR"

dirs=()
if [ $# -gt 0 ]; then
  dirs=("$@")
else
  for case_name in iteration shape layers bespoke memory; do
    base=$CASES_WORK/$case_name/traces
    [ -d "$base" ] || continue
    while IFS= read -r d; do
      dirs+=("$d")
    done < <(find "$base" -mindepth 2 -maxdepth 2 -type d | sort)
  done
fi

if [ ${#dirs[@]} -eq 0 ]; then
  echo "replay_all.sh: no buffer-pool traces found" >&2
  exit 1
fi

echo "| Case / Run / Host | Verdict | Detail |"
echo "| --- | --- | --- |"
overall=0
for dir in "${dirs[@]}"; do
  # Skip empty trace directories that contain no `.trace` / trace files.
  if [ -z "$(ls -A "$dir" 2>/dev/null)" ]; then
    continue
  fi
  label=${dir#"$CASES_WORK/"}
  slug=$(echo "$label" | tr '/ ' '__')
  rw=$WORK/$slug
  rm -rf "$rw"
  mkdir -p "$rw"
  out=$(REPLAY_WORK="$rw" "$REPLAY" "$dir" 2>&1)
  rc=$?
  verdict=$(awk '{print $1}' <<< "$out")
  detail=$(sed -E 's/^[^ ]+ +//' <<< "$out" | tr '\n' ' ')
  echo "| \`$label\` | $verdict | $detail |"
  [ $rc -ne 0 ] && overall=1
  # Clean multi-GB intermediate state dumps once verdict is captured.
  rm -rf "$rw/states"
done
exit $overall
