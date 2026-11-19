#!/bin/bash
# The suite of the data plane's model: every configuration of the design
# completes with no violation of PlaneSafety, ConfigUntouched or the proof's
# inductive invariant IndInv, every hazard violates the property stated for it,
# every witness of reachability is violated, D8 holds in the design
# configurations its liveness check reaches and in the finality
# configurations, and it fails across two replicas of one page each without
# either guard that gives a request's pages room there (ReserveFirst,
# UnleasedHold).
# Prints one line per run and exits non-zero when a run differs from what is
# stated here.
#   suite.sh [design|hazards|validation|witnesses|finality]...      (all by default)
# The design part runs MC_Switch, by far the largest, after the others, on
# $SWITCH_WORKERS workers (default 96) and a heap of $SWITCH_HEAP (default 200g).
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/data-plane/suite}
parts=${*:-design hazards validation witnesses finality}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC
# workers each takes.
design="MC_Handoff:8 MC_Reshard:8 MC_Hybrid:8 MC_Stale:16 MC_Reuse:32"

# The safety properties: a hazard's run checks them and not IndInv, whose
# clauses state the design's guards and so would be reported first.
safety="Faithful Filled Integrity Reserved LeaseHeld Holding UnkeyedPushed OneKey Resharded"

# configuration, hazard switched on, the invariants one of which is reported.
hazards="
MC_Handoff EarlyRelease LeaseHeld
MC_Handoff UnreservedPush Reserved
MC_Handoff KeyedTail UnkeyedPushed
MC_Reuse Unfenced Filled
MC_Stale StaleAddress Integrity|Filled
MC_Switch SeedBlind Filled
MC_Switch SeedlessKey Faithful|Filled
MC_Switch RoleFlush Holding|Reserved|LeaseHeld
MC_Reshard SameRank Resharded
MC_Reshard LayoutBlind Integrity|Filled
"

# configuration, hazard, and properties checked alone, one of which must be
# violated: the wrong content itself where the run above reports a guard first.
validation="
MC_Handoff KeyedTail Filled|Faithful
MC_Reuse EarlyRelease Filled|Faithful
MC_Reuse UnreservedPush Filled|Faithful
MC_Switch RoleFlush Filled|Faithful
MC_Reshard SameRank Filled|Faithful
"

# configuration and the witnesses it must violate.
witnesses="
MC_Handoff NoPush NoRead NoPullHost NoPullStore NoUnkeyedRead NoStaleMiss NoExpiredRead NoFailedPush NoLapsedHold
MC_Reuse NoReuse
MC_Switch NoSeedMix NoRoleDrain
MC_Reshard NoReshard NoStaleMiss
MC_Hybrid NoStatePush NoStateRead NoStateComputed
"

# Runs one configuration and records whether it ended as `expected`: "none" for
# a complete search without a violation, else a pattern of property names.
run() {
    local label=$1 config=$2 expected=$3 output violated
    output=$(./tlc.sh "$config" 2>&1)
    violated=$(echo "$output" | sed -nE 's/^Error: (Invariant|Temporal property|Action property) (.*) (is|was) violated.*/\2/p' | head -1)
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
            done
            wait
            TLC_WORKERS=${SWITCH_WORKERS:-96} TLC_HEAP=${SWITCH_HEAP:-200g} run MC_Switch MC_Switch none ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$safety" \
                    run "$config $hazard" "$config" "$expected" &
            done <<< "$hazards" ;;
        validation)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="${expected//|/ }" \
                    run "$config $hazard ${expected//|/ }" "$config" "$expected" &
            done <<< "$validation" ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY=$name run "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses" ;;
        finality)
            # D8 in each design configuration whose states without symmetry TLC's
            # liveness check reaches, and in a configuration of the features of each
            # of the two it does not (MC_Reuse, MC_Switch: up to 72 times their states).
            for entry in MC_Handoff:8 MC_Reshard:8 MC_Hybrid:16 MC_Stale:48; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 4))g LIVE=1 run "$config FairSpec" "$config" none &
            done
            for config in MC_FinalityReuse MC_FinalitySwitch MC_FinalityRoom; do
                TLC_WORKERS=8 TLC_HEAP=64g run "$config" "$config" none &
            done
            for hazard in ReserveFirst UnleasedHold; do
                TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard run "MC_FinalityRoom $hazard" MC_FinalityRoom Finality &
            done ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
