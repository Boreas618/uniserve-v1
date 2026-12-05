#!/bin/bash
# Full verification suite for Requests: design configs, hazards, witnesses,
# liveness, in-place Verus proof, Rust->TLC traces, TLC->Rust bidirectional
# replay, and Rust-side hazards.
#   suite.sh [design|hazards|witnesses|liveness|verus|trace|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/requests/suite}
parts=${*:-design hazards witnesses liveness verus trace bidirectional rust-hazards}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# Each hazard: configuration, hazard switched on, its target properties (one of which TLC must
# report violated). The run checks those properties alone, invariants and action properties alike,
# so another property failing first neither hides nor stands in for the target.
hazards="
MC_Decode PartialRankCommit Q1_TokenFromCompletedStep
MC_Decode UnlaunchedToken Q1_TokenFromCompletedStep
MC_MultiReq WrongRequestToken Q1_TokenFromCompletedStep
MC_Decode OverwriteToken Q2_TokensAppendOnly
MC_Decode RecordBeforeContext Q1_TokenFromCompletedStep|Q3_PositionCommitted
MC_Decode IgnoreStop Q5_RunningMeetsNoStop
MC_Decode ForgetRunning Q5_EndsOnce
MC_Preempt PreemptKeepsPos Q3_PositionCommitted
MC_Loss LoseDropsBlocks Q3_PositionCommitted
MC_Decode CommitOutOfOrder Q3_PositionCommitted
"

witnesses="
MC_Decode NoAdmitted NoMounted NoLaunched NoRankDone NoCtxCommitted NoPosCommitted NoTokenCommitted NoRequestDone NoStopped NoMapped NoDiscarded NoForgotten NoPipelined NoSpeculativeCommit
MC_Loss NoLost
MC_Preempt NoPreempted NoRemounted NoTokenAfterPreempt
"

for part in $parts; do
    case $part in
        design)
            for cfg in MC_Decode MC_Loss MC_MultiReq MC_Preempt; do
                TLC_WORKERS=16 TLC_HEAP=16g tlc_expect "$results" "$cfg" "$cfg" none &
            done
            wait ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="${expected//|/ }" \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$hazards"
            wait ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY=$name tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses"
            wait ;;
        liveness)
            for cfg in MC_Decode MC_Loss MC_MultiReq MC_Preempt; do
                TLC_WORKERS=16 TLC_HEAP=32g LIVE=1 tlc_expect "$results" "$cfg FairSpec" "$cfg" none &
            done
            wait ;;
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/requests.rs: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/requests.rs: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            if out=$("$PYTHON" ./trace.py --export 2>&1); then
                echo "ok    rust->tlc requests: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  rust->tlc requests: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" "$ROOT/tools/verification/tlc_drive.py" requests 2>&1); then
                echo "$out" >> "$results"
            else
                echo "FAIL  tlc->rust requests: $(echo "$out" | tail -5 | tr '\n' ' ')" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" "$ROOT/tools/verification/rust_hazards.py" requests 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards requests: see lines above" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
