#!/bin/bash
# The suite of the device storage model: every configuration of the design
# completes with no violation, every hazard violates the property stated for
# it, and every witness of reachability is violated. Prints one line per run
# and exits non-zero when a run differs from what is stated here.
#   suite.sh [design|hazards|witnesses|finality]...      (all by default)
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/device-storage/suite}
parts=${*:-design hazards witnesses finality}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC
# workers each takes.
design="MC_Tasks:8 MC_Quota:16 MC_Restart:8 MC_Foreign:8 MC_Claims:48"

# configuration, hazard switched on, the invariants one of which is reported.
hazards="
MC_Tasks EarlyEnd TaskEnd
MC_Quota ShrinkingLimit QuotaBound
MC_Quota UnadmittedReplace QuotaBound
MC_Quota StaleAccess Scoped
MC_Foreign ForeignRead Scoped
MC_Restart KeptChildReservation ReservedLive
MC_Quota NoAdmission QuotaBound
MC_Claims UnfencedWriter OneWriter
MC_Claims TrialVisible Scoped
MC_Claims UnheldEpoch Scoped
MC_Claims BlindPromote Scoped
MC_Tasks PriorityBlind PriorityOrder
MC_Finality BusyHandover TaskFinality
"

# configuration and the witnesses it must violate.
witnesses="
MC_Claims NoClaimAnew NoPromotion
MC_Quota NoFullQuota
MC_Tasks NoLostTask NoCancelledEnd NoOvertaking
MC_Restart NoHandover
"

# Runs one configuration and records whether it ended as `expected`: "none" for
# a complete search without a violation, else a pattern of property names.
run() {
    local label=$1 config=$2 expected=$3 output violated
    shift 3
    output=$(./tlc.sh "$config" "$@" 2>&1)
    violated=$(echo "$output" | sed -nE 's/^Error: (Invariant|Temporal properties|Temporal property|Action property) (.*) (is|was) violated.*/\2/p' | head -1)
    [ -z "$violated" ] && echo "$output" | grep -q "^Error: Temporal properties were violated" && violated=TaskFinality
    if [ "$expected" = none ]; then
        if echo "$output" | grep -q "Model checking completed. No error has been found."; then
            echo "ok    $label: $(echo "$output" | grep 'distinct states found' | tail -1)" >> "$results"
        else
            echo "FAIL  $label: expected a complete search, got: ${violated:-$(echo "$output" | tail -1)}" >> "$results"
        fi
    elif [ -n "$violated" ] && echo "$violated" | grep -Eqx "$expected"; then
        echo "ok    $label: $violated" >> "$results"
    else
        echo "FAIL  $label: expected $expected, got: ${violated:-no violation}" >> "$results"
    fi
}

for part in $parts; do
    case $part in
        design)
            for entry in $design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g run "$config" "$config" none &
            done ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] || continue
                if [ "$config" = MC_Finality ]; then
                    TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard run "$config $hazard" "$config" "$expected" &
                else
                    TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$expected" run "$config $hazard" "$config" "$expected" &
                fi
            done <<< "$hazards" ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY=$name run "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses" ;;
        finality)
            # Liveness checked once, on the whole state graph: S7 in every configuration
            # with a task, `MC_Tasks` and `MC_Restart` under `FairSpec` on their own constants.
            TLC_WORKERS=16 TLC_HEAP=96g run MC_Finality MC_Finality none -- -lncheck final &
            for config in MC_Tasks MC_Restart; do
                TLC_WORKERS=16 TLC_HEAP=64g LIVE=1 run "$config FairSpec" "$config" none &
            done ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
