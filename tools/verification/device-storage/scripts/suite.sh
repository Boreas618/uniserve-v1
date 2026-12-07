#!/bin/bash
# The suite of the device storage model: every configuration of the design
# completes with no violation, every hazard violates the property stated for
# it, and every witness of reachability is violated; plus in-place Verus proof,
# Rust->TLC traces, TLC->Rust bidirectional replay, and Rust-side hazards.
# Prints one line per run and exits non-zero when a run differs from what is
# stated here.
#   suite.sh [design|hazards|witnesses|finality|verus|trace|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/device-storage/suite}
parts=${*:-design hazards witnesses finality verus trace bidirectional rust-hazards}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC
# workers each takes.
design="MC_Tasks:8 MC_Quota:32 MC_Restart:8 MC_Foreign:8 MC_Claims:48 MC_Moves:8 MC_Merge:8 MC_Sessions:4 MC_Derive:32 MC_Device:8 MC_Outside:4 MC_Reclaim:4"

# configuration, hazard switched on, the invariants one of which is reported.
hazards="
MC_Tasks EarlyEnd TaskEnd
MC_Quota ShrinkingLimit QuotaBound
MC_Quota UnadmittedReplace,HiddenReplace QuotaBound
MC_Quota HiddenReplace CopyKept
MC_TrialMoves HiddenMerge MergeSeen
MC_Quota StaleAccess Scoped
MC_Foreign ForeignRead Scoped
MC_Restart KeptChildReservation ReservedLive
MC_Quota NoAdmission QuotaBound
MC_Claims UnfencedWriter OneWriter
MC_Claims TrialVisible Scoped
MC_Claims UnheldEpoch Scoped
MC_Claims BlindPromote Scoped
MC_Tasks PriorityBlind PriorityOrder
MC_Finality BusyHandover TaskFinality|Temporal
MC_Moves StatedAdmission QuotaBound
MC_Merge ForeignMerge OwnStorage
MC_Sessions UnclaimedSession SessionScoped
MC_Derive EarlyPublish DeriveHidden
MC_Claims DiscardedReuse PublishedReadable
MC_Device NoDeviceAdmission DeviceBound
MC_Quota NoBatchAdmission QuotaBound
MC_Quota BatchStatedAdmission QuotaBound
MC_Device NoBatchDeviceAdmission DeviceBound
MC_Quota PartialBatchGrant BatchAtomicity
MC_Outside LostOutside NoLostOutside
MC_Outside NoOutsideLimitAdmission OutsideBound
MC_Reclaim NoDeadline PendingFinality|Temporal
MC_Reclaim DropDemandOnDeath Safety
MC_Reclaim NoWindowExclusion Safety
MC_Reclaim NoExhaustedCheckOnPromote Safety
MC_Reclaim RefuseZeroShortfallOnExhausted Safety
MC_Reclaim DropOverrunDemandOnDeath Safety
MC_Reclaim WindowBlockDropsRequest Safety
MC_Reclaim AllowNewerEpochTarget Safety
"

# configuration and the witnesses it must violate.
witnesses="
MC_Claims NoClaimAnew NoTakeover
MC_Quota NoFullQuota NoAllocated NoBatchAllocated
MC_Tasks NoLostTask NoCancelledEnd NoOvertaking
MC_Restart NoHandover
MC_Moves NoPacked NoRelocation NoPrune
MC_Sessions NoSessionClosing
MC_Derive NoDerived NoLostDerive NoRemoteDerived
MC_Device NoFullRoom NoOutsideBeside NoFullOutside NoHandover
MC_Outside NoFullRoom NoOutsideBeside NoFullOutside NoHandover
"

for part in $parts; do
    case $part in
        design)
            for entry in $design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g tlc_expect "$results" "$config" "$config" none &
            done ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] || continue
                if [ "$config" = MC_Finality ] || [ "$config" = MC_Reclaim ]; then
                    TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard tlc_expect "$results" "$config $hazard" "$config" "$expected" &
                else
                    TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$expected" tlc_expect "$results" "$config $hazard" "$config" "$expected" &
                fi
            done <<< "$hazards" ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY=$name tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses" ;;
        finality)
            # Liveness checked once, on the whole state graph: S7 in every configuration
            # with a task, `MC_Tasks` and `MC_Restart` under `FairSpec` on their own constants.
            TLC_WORKERS=16 TLC_HEAP=96g tlc_expect "$results" MC_Finality MC_Finality none -- -lncheck final &
            for config in MC_Tasks MC_Restart; do
                TLC_WORKERS=16 TLC_HEAP=64g LIVE=1 tlc_expect "$results" "$config FairSpec" "$config" none &
            done ;;
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/device_storage/: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/device_storage/: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            if out=$(./tests.sh 2>&1); then
                echo "ok    rust->tlc device-storage: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  rust->tlc device-storage: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" ./tlc_drive.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  tlc->rust device-storage: see lines above" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" ./rust_hazards.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards device-storage: see lines above" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
