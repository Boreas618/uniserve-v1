#!/bin/bash
# The suite of the scheduler's model: every configuration of the design
# completes with no violation, every hazard violates the property stated for
# it, every witness of reachability is violated, S6 holds in every
# configuration under `FairSpec` (with the watchdog), the core scheduler's
# model (`core`: its configurations, hazards and witnesses), the scheduler
# driver's shortage-relief and host-tier store-pacing models (`driver`: their
# configurations, hazards, witnesses and finality), plus in-place Verus proof,
# Rust->TLC traces, TLC->Rust bidirectional replay, and Rust-side hazards.
# Prints one line per run and exits non-zero when a run differs from what is
# stated here.
#   suite.sh [design|hazards|witnesses|finality|executor|core|driver|verus|trace|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
root=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$root/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$root/artifacts/verification/scheduler/suite}
export TLC_STATES=${TLC_STATES:-$TLC_LOGS}
parts=${*:-design hazards witnesses finality executor core driver verus trace bidirectional rust-hazards}
mkdir -p "$TLC_LOGS" "$TLC_STATES"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, with the TLC
# workers each takes.
design="MC_Step:16 MC_Stale:24 MC_Short:8 MC_Host:16 MC_Starve:8"

# configuration, hazard switched on, the invariants one of which is reported.
hazards="
MC_Starve ViewUnheld Batched
MC_Starve NoWatchdog Batched
MC_Step PastEnd Reads|Writes|NoDefect
MC_Step NoCheck Reads|Writes|NoDefect
MC_Step Unstamped Stamps
MC_Stale NoResync NoFullLoop
MC_Stale TrustView Reads
MC_Host StoreLoop NoStoreLoop
"

# configuration and the witnesses it must violate.
witnesses="
MC_Step NoDone NoDuplicate NoRefused NoStalled NoTakeoverDone NoCustomBatch
MC_Stale NoStaleFull NoShortPin NoListing
MC_Short NoPreempt
MC_Host NoHostCopy
MC_Starve NoStalled NoTakeoverDone
"

# The core scheduler (`model/Scheduler.tla`, `properties/SchedulerCore.tla`):
# its configurations with their TLC workers, each hazard with the property it
# breaks, and the witnesses each configuration must violate.
core_design="MC_Core:16 MC_Window:8"
core_hazards="
MC_Core NoDepth Depth|FromCandidates
MC_Window NoWindow Window|FromCandidates
MC_Core AnyFinish InOrder
MC_Core KeepPending Stated
MC_Core NoCheck Isolation
MC_Core Twice Incremental
MC_Window NoWatchdog Watchdog
"
core_witnesses="
MC_Core NoLaunch NoRefusedAnswer NoRefusal NoPipelined NoDrop NoAccepted NoRefusedWork
MC_Window NoStalled NoFullGroup
"

# The scheduler driver's shortage-relief and host-tier store-pacing protocols
# (`model/ShortageRelief.tla`, `model/StorePacing.tla`): configurations,
# hazards, witnesses, and `FairSpec` finality (`Progress`).
driver_design="MC_Relief:8 MC_DualRelief:4 MC_Pacing:16 MC_PacingSmall:4 MC_DrainWave:8"
driver_hazards="
MC_Relief NoCredit NoFalsePreempt
MC_Relief NoDeduct CreditConservative
MC_Relief DoubleCountYield CreditConservative
MC_Relief OversizeEvict EvictChunked
MC_Relief KeepUnheld NoDupEvict
MC_DualRelief EvictRoCacheOnRwShortage DualArenaReliefIsolation
MC_DualRelief CreditRoEvictToRw DualArenaReliefIsolation
MC_DualRelief PreemptZeroPageVictim NoZeroPagePreemption
MC_DualRelief SpinOnZeroPlaced NoZeroPlacedBusySpin
MC_Pacing UnpacedStore BudgetBounded
MC_Pacing OversizeWave CarrierAndWaveBounded
MC_Pacing LeakOnSkip InFlightExact
MC_Pacing EvictBeforeStore NoEvictWhileStoring
MC_Pacing CarrierStorm CarrierAndWaveBounded
MC_DrainWave DoubleLend LendAtMostOnce
MC_DrainWave FallbackEarly DeadlineFallbackSafe
MC_DrainWave ExpandDuringDrain NoExpandDuringDrain
"
driver_witnesses="
MC_Relief NoCreditHit NoMultiChunkEvict NoYieldPreempt NoAllDone
MC_DualRelief NoDualPreempt NoParkAndWake NoWithheldDue NoDecodeDone
MC_Pacing NoMultiWave NoBehindStore NoCoalescedCarrier NoReoffer NoAllStored
MC_DrainWave NoFullWave NoPeerDecode NoFallback NoUncordon NoAllDrained
"

for part in $parts; do
    case $part in
        design)
            for entry in $design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g tlc_expect "$results" "$config" "$config" none
            done ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$hazards"
            wait ;;
        witnesses)
            while read -r config names; do
                [ -z "$config" ] && continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY="$name" tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses"
            wait ;;
        finality)
            # S6 in every configuration of the design, under `FairSpec` and the watchdog.
            for entry in $design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g LIVE=1 tlc_expect "$results" "$config FairSpec" "$config" none
            done
            # With `Reads` alone among the invariants, so that the stall reports as `Progress`.
            TLC_WORKERS=8 TLC_HEAP=16g LIVE=1 HAZARDS=ViewUnheld ONLY=Reads tlc_expect "$results" "MC_Starve FairSpec ViewUnheld" MC_Starve Progress &
            TLC_WORKERS=8 TLC_HEAP=16g LIVE=1 HAZARDS=NoWatchdog ONLY=Reads tlc_expect "$results" "MC_Starve FairSpec NoWatchdog" MC_Starve Progress &
            wait ;;
        executor)
            # The executor (`KvExecutor`): the design, each hazard with the guarantee
            # it breaks, and with that guarantee left out, the isolation it gives.
            TLC_WORKERS=24 TLC_HEAP=32g tlc_expect "$results" "MC_Executor" MC_Executor none
            for entry in LargestWord:Completed LaunchReport:Completed EndedStamp:Stamped; do
                hazard=${entry%:*}; expected=${entry#*:}
                TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard tlc_expect "$results" "MC_Executor $hazard" MC_Executor "$expected" &
                TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY=Isolated tlc_expect "$results" "MC_Executor $hazard Isolated" MC_Executor Isolated &
            done
            wait ;;
        core)
            for entry in $core_design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g tlc_expect "$results" "$config" "$config" none
            done
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$core_hazards"
            wait
            while read -r config names; do
                [ -z "$config" ] && continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY="$name" tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$core_witnesses"
            wait ;;
        driver)
            for entry in $driver_design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g tlc_expect "$results" "$config" "$config" none
            done
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$driver_hazards"
            wait
            while read -r config names; do
                [ -z "$config" ] && continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY="$name" tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$driver_witnesses"
            wait
            for entry in $driver_design; do
                config=${entry%:*}; workers=${entry#*:}
                TLC_WORKERS=$workers TLC_HEAP=$((workers * 2))g LIVE=1 tlc_expect "$results" "$config FairSpec" "$config" none
            done
            TLC_WORKERS=4 TLC_HEAP=8g LIVE=1 HAZARDS=StarveDecodeBehindGrowingShortage \
                tlc_expect "$results" "MC_DualRelief FairSpec StarveDecodeBehindGrowingShortage" MC_DualRelief Progress
            TLC_WORKERS=8 TLC_HEAP=8g LIVE=1 HAZARDS=NoDeadlineFallback \
                tlc_expect "$results" "MC_DrainWave FairSpec NoDeadlineFallback" MC_DrainWave Progress ;;
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/scheduler.rs: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/scheduler.rs: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            if out=$("$PYTHON" ./trace.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust->tlc scheduler+executor: see lines above" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" ./tlc_drive.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  tlc->rust scheduler+executor: see lines above" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" ./rust_hazards.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards scheduler+executor: see lines above" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q '^FAIL' "$results"
