#!/bin/bash
# The suite of the context layer's model: every configuration of the design
# completes with no violation, every hazard violates the property stated for
# it, and every witness of reachability is violated. Prints one line per run
# and exits non-zero when a run differs from what is stated here.
#   suite.sh [design|hazards|witnesses]...      (all by default)
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/context-layer/suite}
parts=${*:-design hazards witnesses}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC
# workers each takes.
design="MC_Text:16 MC_Hybrid:16 MC_Window:8 MC_Content:4 MC_Handoff:8 MC_Groups:32"

# configuration, hazard switched on, the properties one of which is reported.
hazards="
MC_Text CommitAll Coherent
MC_Hybrid KeepLive Coherent
MC_Hybrid SnapshotDraft Snapshotted
MC_Text ReclaimHeld Retained|Isolated|Coherent
MC_Window WindowEarly Retained
MC_Hybrid MapDeepest Retained|Coherent
MC_Hybrid FaultKeep Coherent
MC_Text Versionless Keyed|Coherent
MC_Text PreemptStep Isolated|Coherent
MC_Handoff MoveAppended HandoffKeeps
MC_Text FaultReleases FaultKeeps
"

# configuration and the witnesses it must violate.
witnesses="
MC_Text NoHit NoRejected NoDone NoDeduplicated NoReclaimed NoReplaced NoFaultCommit
MC_Hybrid NoSnapshotHit NoFaultCommit
MC_Window NoWindow NoHit
MC_Content NoHit
MC_Handoff NoMovedCommit
MC_Groups NoMovedCommit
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
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY="$name" run "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses" ;;
    esac
done
wait
sort "$results"
! grep -q '^FAIL' "$results"
