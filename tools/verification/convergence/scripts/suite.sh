#!/bin/bash
# The suite of the convergence model: every configuration of the design completes with no
# violation, every hazard violates the property stated for it, and every witness of reachability
# is violated. Prints one line per run and exits non-zero when a run differs from what is stated
# here.
#   suite.sh [design|hazards|validation|witnesses]...      (all by default)
# TLC_SCALE multiplies the workers and heap of the design's configurations (1 by default: about
# 70 workers and 140 GB together).
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/convergence/suite}
parts=${*:-design hazards validation witnesses}
scale=${TLC_SCALE:-1}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC workers each takes.
design="MC_Generation:24 MC_GenerationWake:16 MC_Epoch:24 MC_EpochFaults:16 MC_Shared:8 MC_Replicas:16 MC_Revisions:4"

# configuration, hazard switched on, the properties one of which is reported.
hazards="
MC_Generation PerRankSwitch OneGeneration
MC_Generation RollbackPerRank NoNewAfterRollback|OneGeneration
MC_Generation UninstalledSwitch HeldGraphs
MC_Generation ReleaseAtSwitch ReleasedAfterCommit|HeldGraphs
MC_Generation EarlyRolledBack NoNewAfterRollback
MC_Epoch EarlyRolledBack NoNewAfterRollback
MC_Epoch RetireEarly Holding|Faithful
MC_Epoch ShrinkHeld Holding|Faithful
MC_Epoch KeepPublishes Faithful
MC_Epoch Rebind Holding|Faithful|KeptEpoch
MC_Replicas RoleFlush Holding|Faithful|RoleOnly
MC_Revisions EarlyCurrent CurrentConverged
MC_Revisions UnlockedConverge CurrentConverged
MC_Revisions PruneCurrent CurrentConverged
MC_Revisions UnpinnedCollect LocksOnDisk
MC_Revisions LockedOnly LocksOnDisk
MC_Revisions ResolveAtStart RunsCurrent
"

# configuration, hazard, and the property checked alone that must be violated: the wrong
# content or the wrong graph itself where the run above may report another guard first.
validation="
MC_Generation RollbackPerRank OneGeneration
MC_Generation ReleaseAtSwitch HeldGraphs
MC_Epoch RetireEarly Faithful
MC_Epoch ShrinkHeld Faithful
MC_Epoch Rebind Faithful
MC_Replicas RoleFlush Faithful
"

# configuration and the witnesses it must violate.
witnesses="
MC_Generation NoCommit NoRollback NoNewBatch NoRunAfterRollback
MC_Epoch NoCommit NoRollback NoGrow NoKeepRead NoTargetRequest
MC_Shared NoCommit NoRollback NoSharedPage NoRelaunch
MC_Replicas NoCommit NoRoleSwitch NoBystanderAfterCommit
MC_Revisions NoCurrent NoAbandoned NoCurrentAfterEnded
"

# Runs one configuration and records whether it ended as `expected`: "none" for a complete
# search without a violation, else a pattern of property names.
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
                config=${entry%:*}; workers=$((${entry#*:} * scale))
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g run "$config" "$config" none &
            done ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard run "$config $hazard" "$config" "$expected" &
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
    esac
    wait
done
sort "$results"
! grep -q "^FAIL" "$results"
