#!/bin/bash
# The Device model's checks: the design configurations, the hazards (each defect class shown
# violating a property of what the device does), the non-vacuity witnesses, the in-place
# Verus proof of `DeviceModel`, and the Rust-side hazard mutations (`rust_hazards.py`).
# One `ok` or `FAIL` line per run in $TLC_LOGS/suite.txt.
#   suite.sh [design|hazards|witnesses|verus|rust-hazards]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/device/suite}
parts=${*:-design hazards witnesses verus rust-hazards}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

device="NoUnmappedUse ReportCovers NoRace NoUninitRead NoStaleEntry NoWriteToReadOnlyAlias GuardPageIsolation NoTableOverwriteWhileLeased"
ownership="DriverHostStateSync NoHandleLeak NoDoubleUnmap NoGuardChunkMapped NoBackingUAF NoPermanentLeak InFlightLeased"
dual_pool="DualPoolConservation GuardPageIsolation SlideGuardAfterObserved OwnerExactDetach NoBorrowedPeerDetach NoUnboundedDetach ExpandSingleSession NoExpandDuringDrain NoConcurrentExpandOrBound NoRwToRoStealWhileRoReclaimable NoPinnedDonorSpin"

hazards="
MC_Order UnawaitedMove ReportCovers
MC_Order UnawaitedWork ReportCovers
MC_Order FailedNotLost ReportCovers
MC_Order UnorderedReuse NoRace
MC_Lease EarlyReturn NoUnmappedUse
MC_Lease ReleaseOnMessage NoUnmappedUse
MC_Lease ReissueLive NoUnmappedUse
MC_Lease RemapUnobserved NoUnmappedUse
MC_Contents ReadUnwritten NoUninitRead
MC_Contents StaleContents NoUninitRead
MC_Contents PartialFill NoUninitRead
MC_Tables GiveBackUncleared NoStaleEntry
MC_Tables UnmapEarly NoStaleEntry
MC_Tables GrowReissue none
MC_Tables GiveBackUncleared,GrowReissue NoStaleEntry
MC_DualArena WriteToReadOnlyAlias NoWriteToReadOnlyAlias
MC_DualArena MapGuardPage GuardPageIsolation
MC_DualArena TableOverwriteWhileLeased NoTableOverwriteWhileLeased
"

ownership_hazards="
MC_Ownership BareHandleLeak NoHandleLeak
MC_Ownership PartialMapNoRollback DriverHostStateSync
MC_Ownership MutateBeforeDriver DriverHostStateSync
MC_Ownership DropAfterUnmapError NoDoubleUnmap
MC_Ownership ParkLoseHandle NoHandleLeak
MC_Ownership MoveIntoGuard NoGuardChunkMapped
MC_Ownership DetachedLender NoBackingUAF
MC_Ownership DestructiveDestroy NoBackingUAF
MC_Ownership ManuallyDropLeak NoPermanentLeak
MC_Ownership EarlyLeaseDrop InFlightLeased
"

dual_pool_hazards="
MC_DualPool SlideGuardBeforeObserved SlideGuardAfterObserved
MC_DualPool DropForeignHandleOnDetach OwnerExactDetach
MC_DualPool DetachWhilePeerBorrows NoBorrowedPeerDetach
MC_DualPool DetachUnboundedMapped NoUnboundedDetach
MC_DualPool ExpandWhileShared ExpandSingleSession
MC_DualPool ExpandDuringDrain NoExpandDuringDrain
MC_DualPool ExpandDuringResizeOrBound NoConcurrentExpandOrBound
MC_DualPool RwToRoStealWhileRoReclaimable NoRwToRoStealWhileRoReclaimable
MC_DualPool SpinOnPinnedDonor NoPinnedDonorSpin
"

witnesses="
MC_Order NoMoveReported NoOrderedByWait NoReuseByStamp NoLostWork
MC_Lease NoRemap NoReturn NoLeasedRemap
MC_Contents NoPlacedRead
MC_Tables NoRegrownRead
MC_DualArena NoTableRewriteAfterReturn
MC_Ownership NoRollbackWitness NoParkedDrainWitness NoBatchMoveWitness
MC_DualPool NoMigrateWitness NoDetachParkWitness NoExpandDonorWitness
"

for part in $parts; do
    case $part in
        design)
            for cfg in MC_Ownership MC_DualArena MC_DualPool MC_DualPoolLive MC_Tables MC_Lease MC_Contents MC_Order; do
                TLC_WORKERS=${TLC_WORKERS:-16} TLC_HEAP=${TLC_HEAP:-24g} tlc_expect "$results" "$cfg" "$cfg" none
            done ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$device" \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected"
            done <<< "$hazards"
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$expected" \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected"
            done <<< "$ownership_hazards"
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$expected" \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected"
            done <<< "$dual_pool_hazards" ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY=$name tlc_expect "$results" "$config $name" "$config" "$name"
                done
            done <<< "$witnesses" ;;
        verus)
            if ./verus.sh > "$TLC_LOGS/verus.out" 2>&1; then
                echo "ok    verus: $(tail -1 "$TLC_LOGS/verus.out")" >> "$results"
            else
                echo "FAIL  verus: $(tail -1 "$TLC_LOGS/verus.out")" >> "$results"
            fi ;;
        rust-hazards)
            if python3 ./rust_hazards.py > "$TLC_LOGS/rust_hazards.out" 2>&1; then
                cat "$TLC_LOGS/rust_hazards.out" >> "$results"
            else
                cat "$TLC_LOGS/rust_hazards.out" >> "$results"
                echo "FAIL  rust-hazards: see $TLC_LOGS/rust_hazards.out" >> "$results"
            fi ;;
    esac
done
cat "$results"
grep -q '^FAIL' "$results" && exit 1
exit 0
