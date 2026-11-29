#!/bin/bash
# The Device model's checks: the design configurations, the hazards (each defect class shown
# violating a property of what the device does), the non-vacuity witnesses, and the in-place
# Verus proof of `DeviceModel`. One `ok` or `FAIL` line per run in $TLC_LOGS/suite.txt.
#   suite.sh [design|hazards|witnesses|verus]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/device/suite}
parts=${*:-design hazards witnesses verus}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

device="NoUnmappedUse ReportCovers NoRace NoUninitRead NoStaleEntry"

hazards="
MC_Order UnawaitedMove ReportCovers
MC_Order UnawaitedWork ReportCovers
MC_Order FailedNotLost ReportCovers
MC_Order UnorderedReuse NoRace
MC_Lease EarlyReturn NoUnmappedUse
MC_Lease ReleaseOnMessage NoUnmappedUse
MC_Lease ReissueLive NoUnmappedUse
MC_Contents ReadUnwritten NoUninitRead
MC_Contents StaleContents NoUninitRead
MC_Contents PartialFill NoUninitRead
MC_Tables GiveBackUncleared NoStaleEntry
MC_Tables UnmapEarly NoStaleEntry
MC_Tables GrowReissue none
MC_Tables GiveBackUncleared,GrowReissue NoStaleEntry
"

witnesses="
MC_Order NoMoveReported NoOrderedByWait NoReuseByStamp NoLostWork
MC_Lease NoRemap NoReturn
MC_Contents NoPlacedRead
MC_Tables NoRegrownRead
"

for part in $parts; do
    case $part in
        design)
            for cfg in MC_Tables MC_Lease MC_Contents MC_Order; do
                TLC_WORKERS=${TLC_WORKERS:-16} TLC_HEAP=${TLC_HEAP:-24g} tlc_expect "$results" "$cfg" "$cfg" none
            done ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$device" \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected"
            done <<< "$hazards" ;;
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
    esac
done
cat "$results"
grep -q '^FAIL' "$results" && exit 1
exit 0
