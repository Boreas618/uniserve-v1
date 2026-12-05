#!/bin/bash
# Verification suite for RequestEvents: design configurations, hazards, witnesses and liveness.
#   suite.sh [design|hazards|witnesses|liveness]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/request-events/suite}
parts=${*:-design hazards witnesses liveness}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

configs="MC_Drain MC_Migrate MC_Exec MC_Abandon"

# At most SUITE_JOBS checks run at once (default 4: 16 TLC workers and 32 GB of heap at most).
throttle() {
    while (($(jobs -rp | wc -l) >= ${SUITE_JOBS:-4})); do
        wait -n
    done
}

# Each hazard removes one guard of the shipped code, in a configuration that reaches it, and
# must violate its target property.
hazards="
MC_Drain KeepMigratable E2_NoMigratable
MC_Drain KeepRepeatedScores E1_ScoresExact
MC_Drain DropFirstScheduled E2_ScheduledFirst
MC_Drain ReachPastToken E4_PositionCommitted
MC_Drain ForgetTokens E1_TokensExact
MC_Migrate SkipBudget E6_MigrationBudget
MC_Migrate CancelSkipsEngine E3_NoOrphan
MC_Exec MigrateWithoutRecord E5_AdoptedStays
MC_Abandon DropPendingOnAbandon E2_EndsWithTerminal
MC_Exec ResetPositionsOnExec E1_ScoresExact|E1_ScoresWhole
MC_Exec ResetCountOnExec E6_MigrationBudget
"

witnesses="
MC_Migrate NoFinishedAfterMigration NoRescored NoHandedOff NoLossContinued NoError NoCancelled NoCancelledContinuation
MC_Exec NoTakenOverFinish NoAdoptedEnd NoTakeoverAfterMigration NoPendingHandedOver
MC_Abandon NoAbandonedThenFinished
"

for part in $parts; do
    case $part in
        design)
            for cfg in $configs; do
                throttle
                TLC_WORKERS=4 TLC_HEAP=8g tlc_expect "$results" "$cfg" "$cfg" none &
            done
            wait ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] || continue
                throttle
                TLC_WORKERS=2 TLC_HEAP=4g HAZARDS=$hazard \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$hazards"
            wait
            # A migration the dropped future held is lost at an exec: the request never ends.
            TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=DropPendingOnAbandon LIVE=1 ONLY=E7_RequestEnds \
                tlc_expect "$results" "MC_Exec DropPendingOnAbandon FairSpec" MC_Exec E7_RequestEnds ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    throttle
                    TLC_WORKERS=2 TLC_HEAP=4g ONLY=$name tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses"
            wait ;;
        liveness)
            for cfg in $configs; do
                throttle
                TLC_WORKERS=4 TLC_HEAP=8g LIVE=1 tlc_expect "$results" "$cfg FairSpec" "$cfg" none &
            done
            wait ;;
        *) echo "unknown part $part" >&2; exit 2 ;;
    esac
done
cat "$results"
! grep -q '^FAIL' "$results"
