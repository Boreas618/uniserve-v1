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

device="NoUnmappedUse ReportCovers NoRace NoUninitRead NoStaleEntry"
ownership="DriverHostStateSync NoHandleLeak NoDoubleUnmap NoBackingUAF NoPermanentLeak InFlightLeased"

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
"

ownership_hazards="
MC_Ownership BareHandleLeak NoHandleLeak
MC_Ownership PartialMapNoRollback DriverHostStateSync
MC_Ownership MutateBeforeDriver DriverHostStateSync
MC_Ownership DropAfterUnmapError NoDoubleUnmap
MC_Ownership DetachedLender NoBackingUAF
MC_Ownership DestructiveDestroy NoBackingUAF
MC_Ownership ManuallyDropLeak NoPermanentLeak
MC_Ownership EarlyLeaseDrop InFlightLeased
"

witnesses="
MC_Order NoMoveReported NoOrderedByWait NoReuseByStamp NoLostWork
MC_Lease NoRemap NoReturn NoLeasedRemap
MC_Contents NoPlacedRead
MC_Tables NoRegrownRead
MC_Ownership NoRollbackWitness NoParkedDrainWitness
"

for part in $parts; do
    case $part in
        design)
            for cfg in MC_Ownership MC_Tables MC_Lease MC_Contents MC_Order; do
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
            done <<< "$ownership_hazards" ;;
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
