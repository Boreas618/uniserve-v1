#!/bin/bash
# The suite of the buffer pool's design model: every configuration of the design
# completes with no violation, every rule left out violates a property, and every
# hazard of the system as built that is modelled violates one; z3 answers
# `unsat` to every goal of the address arithmetic; the pinned properties match
# their pins; plus in-place Verus proof, Rust->TLC step checks, TLC->Rust
# bidirectional replay, and Rust-side hazards. Prints one line per run and exits
# non-zero when a run differs from what is stated here.
#   suite.sh [pins|design|mutations|hazards|validation|addresses|verus|trace|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
root=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$root/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$(mktemp -d)}
export TLC_WORKERS=${TLC_WORKERS:-24}
parts=${*:-pins design mutations hazards validation addresses verus trace bidirectional rust-hazards}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design.
design="MC_Core MC_Copies MC_Handoff MC_Trial MC_TrialTiers MC_Resize MC_Tiers MC_Loss MC_LossCopies MC_Finality MC_FinalityCross MC_Cross MC_HostParts MC_HostSplit MC_RegionMemory MC_CapTail MC_ResizeOrder MC_ImportDedup"

# configuration, rule left out, the invariants one of which is reported.
mutations="
MC_Core NoR1 NoLeak
MC_Core NoR2 FreeUnheld
MC_Core NoR3 WriteIsolation|ReadIsolation
MC_Core NoR4 KeyStable
MC_Copies NoR5 Exclusive|KeyStable
MC_Core NoR6 WriteIsolation|SharedUnwritten
MC_Core NoR7 KeyStable
MC_Trial NoR8 TrialVisibility
MC_TrialTiers NoR8 TrialVisibility
MC_Handoff NoR9 TaskIsolation
MC_Tiers NoR9 TaskIsolation
MC_Resize NoR10 OneRegion
MC_Cross NoR5 TaskIsolation
MC_HostParts NoR11 CopiesPlaced
MC_HostSplit NoR11 CopiesPlaced
"

# configuration, hazard switched on, the properties one of which is reported.
hazards="
MC_Handoff H1 TaskIsolation
MC_Handoff H15 TaskIsolation
MC_Handoff H16 TaskIsolation
MC_Copies H3 CopyIsolation
MC_Tiers H4 Exactness
MC_Copies H5 CopyIsolation|FreeUnheld
MC_Finality H6 TaskFinality
MC_Trial H7 WriteIsolation|ReadIsolation
MC_Core H8 WriteIsolation|ReadIsolation
MC_Core H10 WriteIsolation|SharedUnwritten
MC_Core H11 Exactness
MC_Core H12 NoLeak
MC_Finality H13 CopyFinality
MC_Cross H14 ReadIsolation
MC_CapTail UncappedSharedResizePastPeerMapped ActiveWriterCapExact
MC_CapTail ReclaimBelowReach TailReclaimSafe
MC_CapTail ReclaimRwBeforeRoUnpinned TailReclaimSafe
MC_CapTail DeadlockedWriteArenaBound TailReclaimSafe
MC_ResizeOrder UpcallBeforeResized ResizeBeforeUpcall|ResizeOrderInv
MC_ImportDedup CrossSessionDedupLeak SessionScopedImportDedup
MC_ImportDedup UnfinishedImportDedup CompletedOnly
MC_ImportDedup LeakedImportDedupOnClose SessionScopedImportDedup|NoLeakOnClose
"

# configuration, rule left out or hazard switched on, and a property checked
# alone, which must be violated: the behaviour each property was admitted with
# where the runs above report another property first.
validation="
MC_Core H12 CapacityIdentity
MC_Core NoR2 CapacityIdentity
MC_Cross NoR3 CrossingsPlaced
MC_Cross NoR9 CrossingTaskIsolation
MC_HostSplit NoR5 CopiesPlaced
MC_Handoff NoR3 ImportsPlaced
MC_ResizeOrder UpcallBeforeResized ResizeBeforeUpcall
MC_ImportDedup LeakedImportDedupOnClose NoLeakOnClose
"

# Reachability witnesses for ResizeOrder and ImportDedup (each must be violated).
witnesses="
MC_ResizeOrder NoGrowth NoRetryUpcall NoDelivered
MC_ImportDedup NoDedupReuse NoImportFail NoSessionClose NoTakeAdopt
"

for part in $parts; do
    case $part in
        pins)
            if ./pins.py check > "$TLC_LOGS/pins.txt" 2>&1; then echo "ok    pins: $(cat "$TLC_LOGS/pins.txt")" >> "$results"
            else echo "FAIL  pins: $(tr '\n' ';' < "$TLC_LOGS/pins.txt")" >> "$results"; fi ;;
        design)
            for config in $design; do tlc_expect "$results" "$config" "$config" none & done
            tlc_expect "$results" "MC_ArenaLeaseCarry" "MC_ArenaLease" none MC_ArenaLeaseCarry &
            tlc_expect "$results" "MC_CapTailLive" "MC_CapTail" none MC_CapTailLive &
            LIVE=1 TLC_LIVE_PROPERTIES=ResizeOrderFinality tlc_expect "$results" "MC_ResizeOrder FairSpec" MC_ResizeOrder none &
            LIVE=1 TLC_LIVE_PROPERTIES=ImportDedupFinality tlc_expect "$results" "MC_ImportDedup FairSpec" MC_ImportDedup none & ;;
        mutations)
            while read -r config rule expected; do
                [ -n "$config" ] && RULES=$rule tlc_expect "$results" "$config $rule" "$config" "$expected"
            done <<< "$mutations" ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && HAZARDS=$hazard tlc_expect "$results" "$config $hazard" "$config" "$expected"
            done <<< "$hazards"
            HAZARDS=StaleCarriedAfterLease tlc_expect "$results" "MC_ArenaLeaseCarry StaleCarriedAfterLease" "MC_ArenaLease" NoStaleCarryReuse MC_ArenaLeaseCarry
            HAZARDS=DeadlockedDrainedLenderCap tlc_expect "$results" "MC_CapTailLive DeadlockedDrainedLenderCap" "MC_CapTail" DrainedLenderUnblocksSuccessor MC_CapTailLive ;;
        validation)
            while read -r config change property; do
                [ -n "$config" ] || continue
                if [ "${change#NoR}" != "$change" ]; then
                    RULES=$change ONLY=$property tlc_expect "$results" "$config $change $property" "$config" "$property"
                else
                    HAZARDS=$change ONLY=$property tlc_expect "$results" "$config $change $property" "$config" "$property"
                fi
            done <<< "$validation"
            while read -r config names; do
                [ -z "$config" ] && continue
                for name in $names; do
                    ONLY="$name" tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses" ;;
        addresses)
            answers=$("${TLA_TOOLS:-$(resolve_tla_tools)}"/tlaps/lib/tlapm/backends/bin/z3 ../proof/addresses.smt2 | sort | uniq -c | tr -s ' ' | tr '\n' ';')
            if [ "$answers" = " 13 unsat;" ]; then echo "ok    addresses: 13 goals unsat" >> "$results"
            else echo "FAIL  addresses: expected 13 unsat, got:$answers" >> "$results"; fi ;;
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/buffer_pool/: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/buffer_pool/: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            if out=$(./agreement_steps.sh core 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust->tlc buffer-pool core: see lines above" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" ./tlc_drive.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  tlc->rust buffer-pool: see lines above" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" ./rust_hazards.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards buffer-pool: see lines above" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
