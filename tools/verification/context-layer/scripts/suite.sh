#!/bin/bash
# The suite of the context layer's model: every configuration of the design
# completes with no violation, every hazard violates the property stated for
# it, and every witness of reachability is violated; plus in-place Verus proof,
# Rust->TLC traces, TLC->Rust bidirectional replay, and Rust-side hazards.
# Prints one line per run and exits non-zero when a run differs from what is
# stated here.
#   suite.sh [design|hazards|witnesses|verus|trace|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
ROOT=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/context-layer/suite}
parts=${*:-design hazards witnesses verus trace bidirectional rust-hazards}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC
# workers each takes.
design="MC_Text:24 MC_Hybrid:24 MC_Window:12 MC_Content:4 MC_Handoff:12 MC_Groups:24 MC_Mtp:12 MC_MtpLong:8 MC_Tenants:8 MC_Replace:8 MC_GroupFault:12 MC_Tier:8 MC_Disagg:8 MC_SkipReading:8 MC_NoWrite:8 MC_Tail:16 MC_Snapshots:16"

# configuration, hazard switched on, the properties one of which is reported.
hazards="
MC_Text CommitAll Coherent
MC_Hybrid KeepLive Coherent
MC_Hybrid SnapshotDraft Snapshotted
MC_Snapshots SnapshotsHeld OneSnapshot
MC_Text ReclaimHeld Retained|Isolated|Coherent
MC_Window WindowEarly Retained
MC_Hybrid MapDeepest Retained|Coherent
MC_Hybrid FaultKeep Coherent
MC_Text Versionless Keyed|Coherent
MC_Text PreemptStep Isolated|Coherent
MC_Handoff MoveAppended HandoffKeeps
MC_Text FaultReleases FaultKeeps
MC_Text ReserveLanded Reserved|Isolated
MC_Text DiscardKeeps Released
MC_Text ForwardUnplaced Placement
MC_Hybrid WithdrawRan Coherent
MC_Hybrid ShortPlaced Coherent
MC_Mtp ForgetRunning Released
MC_Mtp AheadUnreserved Reserved|Isolated
MC_Mtp AheadKept Released
MC_Mtp KeyShort Coherent|Keyed
MC_Mtp ShortReleasesUnplaced ShortReleasesHeld
MC_Mtp WithdrawReleasesUnplaced WithdrawReleasesHeld
MC_MtpLong CommitReleasesUnplaced CommitReleasesHeld
MC_MtpLong DiscardReleasesUnplaced DiscardReleasesHeld
MC_Text KeepFilled Filled
MC_Window WindowLate Windowed
MC_Tenants Saltless SaltIsolated
MC_Replace ReplaceInFlight Released
MC_Replace Versionless Keyed|Coherent
MC_Tier LoadUncompleted Coherent|Isolated
MC_Tier TierPartial Isolated|Coherent|Retained
MC_Disagg ImportStated Snapshotted|Keyed
MC_NoWrite PublishNoWrite WriteAround
MC_Tail TailHeld Isolated|TailPrivate|Coherent
MC_Tail TailAhead Published
"

# configuration and the witnesses it must violate.
witnesses="
MC_Text NoHit NoRejected NoDone NoDeduplicated NoReclaimed NoReplaced NoFaultCommit NoOverlapped NoBehind NoLandedBehind NoDiscarded NoWithdrawn NoShort NoLearned
MC_Hybrid NoSnapshotHit NoFaultCommit NoDraftBoundary
MC_Snapshots NoSnapshotReleased NoSnapshotHit
MC_Window NoWindow NoHit
MC_Content NoHit
MC_Handoff NoMovedCommit
MC_Groups NoMovedCommit NoLearned
MC_Mtp NoHit NoRejected NoReused
MC_Tenants NoHit NoSnapshotHit NoReused
MC_Replace NoReplaced NoReplacedAdmitted NoHit NoSnapshotHit
MC_GroupFault NoFaultSpared NoFaultCommit
MC_Tier NoStored NoDemoted NoLoaded NoTierHit NoTierLearned NoSnapshotHit
MC_Disagg NoImported NoImportCommit NoImportLost NoHit NoSnapshotHit
MC_SkipReading NoSkipped NoDeduplicated NoHit
MC_NoWrite NoUnwritten NoHit NoSnapshotHit
MC_Tail NoTail NoTailHit NoHit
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
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/contexts/: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/contexts/: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            if out=$("$PYTHON" ./trace.py 2>&1); then
                echo "ok    rust->tlc context-layer: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  rust->tlc context-layer: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" ./tlc_drive.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  tlc->rust context-layer: see lines above" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" ./rust_hazards.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards context-layer: see lines above" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q '^FAIL' "$results"
