#!/bin/bash
# The suite of the scheduler's model: every configuration of the design
# completes with no violation, every hazard violates the property stated for
# it, every witness of reachability is violated, and S6 holds in every
# configuration under `FairSpec`. Prints one line per run
# and exits non-zero when a run differs from what is stated here.
#   suite.sh [design|hazards|witnesses|finality|executor]...      (all by default)
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/scheduler/suite}
parts=${*:-design hazards witnesses finality executor}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC
# workers each takes.
design="MC_Step:16 MC_Stale:32 MC_Short:8 MC_Host:16 MC_Starve:8"

# configuration, hazard switched on, the invariants one of which is reported.
hazards="
MC_Starve ViewUnheld Batched
MC_Step PastEnd Reads|Writes|NoDefect
MC_Step Unstamped Stamps
MC_Stale NoResync NoFullLoop
MC_Stale TrustView Reads
MC_Host StoreLoop NoStoreLoop
"

# configuration and the witnesses it must violate.
witnesses="
MC_Step NoDone NoDuplicate
MC_Stale NoStaleFull NoShortPin NoListing
MC_Short NoPreempt
MC_Host NoHostCopy
"

# Runs one configuration and records whether it ended as `expected`: "none" for
# a complete search without a violation, else a pattern of property names.
run() {
    local label=$1 config=$2 expected=$3 output violated
    output=$(./tlc.sh "$config" 2>&1)
    violated=$(echo "$output" | sed -nE 's/^Error: (Invariant|Temporal property|Action property) (.*) (is|was) violated.*/\2/p' | head -1)
    # TLC names no temporal property it finds violated.
    if [ -z "$violated" ] && echo "$output" | grep -q "^Error: Temporal properties were violated"; then
        violated=Temporal
    fi
    if [ "$expected" = none ]; then
        if echo "$output" | grep -q "Model checking completed. No error has been found."; then
            echo "ok    $label: $(echo "$output" | grep 'distinct states found' | tail -1)" >> "$results"
        else
            echo "FAIL  $label: expected a complete search, got: ${violated:-$(echo "$output" | tail -1)}" >> "$results"
        fi
    elif [ -n "$violated" ] && echo "$violated" | grep -Eqx "$expected"; then
        echo "ok    $label: $violated in $(echo "$output" | grep -c '^State [0-9]*:') states" >> "$results"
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
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard run "$config $hazard" "$config" "$expected" &
            done <<< "$hazards" ;;
        witnesses)
            while read -r config names; do
                [ -z "$config" ] && continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY="$name" run "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses" ;;
        finality)
            # S6 in every configuration of the design, under `FairSpec`.
            for entry in $design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g LIVE=1 run "$config FairSpec" "$config" none &
            done
            # With `Reads` alone among the invariants, so that the stall reports as itself.
            TLC_WORKERS=8 TLC_HEAP=16g LIVE=1 HAZARDS=ViewUnheld ONLY=Reads run "MC_Starve FairSpec ViewUnheld" MC_Starve Progress & ;;
        executor)
            # The executor (`KvExecutor`): the design, each hazard with the guarantee
            # it breaks, and with that guarantee left out, the isolation it gives.
            TLC_WORKERS=32 TLC_HEAP=32g run "MC_Executor" MC_Executor none &
            for entry in LargestWord:Completed LaunchReport:Completed EndedStamp:Stamped; do
                hazard=${entry%:*}; expected=${entry#*:}
                TLC_WORKERS=8 TLC_HEAP=16g HAZARDS=$hazard run "MC_Executor $hazard" MC_Executor "$expected" &
                TLC_WORKERS=8 TLC_HEAP=16g HAZARDS=$hazard ONLY=Isolated run "MC_Executor $hazard Isolated" MC_Executor Isolated &
            done ;;
    esac
done
wait
sort "$results"
! grep -q '^FAIL' "$results"
