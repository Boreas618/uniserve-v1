#!/bin/bash
# Every TLC check of the GraphLease model: the design, its hazards, its witnesses and its
# liveness, one `ok` or `FAIL` line per run in $TLC_LOGS/suite.txt.
#   suite.sh [design|hazards|witnesses|liveness]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/graph-lease/suite}
parts=${*:-design hazards witnesses liveness}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

hazards="
MC_GraphLease MissingLease NoUnmappedUse
MC_GraphLease EarlyDrop NoUnmappedUse
MC_GraphLease IgnoreLeases NoUnmappedUse
"

witnesses="NoRetiringWhileLeased NoDropBeforeLastReplay NoRemapAfterGraph"

for part in $parts; do
    case $part in
        design)
            TLC_WORKERS=4 TLC_HEAP=4g tlc_expect "$results" MC_GraphLease MC_GraphLease none ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=2 TLC_HEAP=2g HAZARDS=$hazard ONLY=NoUnmappedUse \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$hazards"
            wait ;;
        witnesses)
            for name in $witnesses; do
                TLC_WORKERS=2 TLC_HEAP=2g ONLY=$name \
                    tlc_expect "$results" "MC_GraphLease $name" MC_GraphLease "$name" &
            done
            wait ;;
        liveness)
            TLC_WORKERS=4 TLC_HEAP=4g LIVE=1 \
                tlc_expect "$results" "MC_GraphLease FairSpec" MC_GraphLease none ;;
        *) echo "unknown part: $part" >&2; exit 2 ;;
    esac
done
cat "$results"
! grep -q '^FAIL' "$results"
