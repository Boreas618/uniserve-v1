#!/bin/bash
# The suite of the convergence model: every configuration of the design completes with no
# violation, every hazard violates the property stated for it, every witness of reachability
# is violated, plus in-place Verus proof, Rust->TLC transition alignment (`steps.py`), TLC->Rust
# bidirectional replay (`tlc_drive.py`), and Rust-side hazards (`rust_hazards.py`).
# Prints one line per run and exits non-zero when a run differs from what is stated here.
#   suite.sh [design|hazards|validation|witnesses|verus|trace|bidirectional|rust-hazards]...
# TLC_THREADS bounds the TLC workers running at once (16 by default): the design's
# configurations run one after another on all of them, the other parts four runs at a time.
set -u
cd "$(dirname "$0")"
ROOT=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/convergence/suite}
parts=${*:-design hazards validation witnesses verus trace bidirectional rust-hazards}
threads=${TLC_THREADS:-16}
# The Rust drivers compile the shipped core against the Verus libraries a build of
# `hlse-core` left under `$CARGO_TARGET_DIR` (or the repository's `target/`).
deps=()
[ -n "${CARGO_TARGET_DIR:-}" ] && deps=(--deps-dir "$CARGO_TARGET_DIR/debug/deps")
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# The configurations of the design, each searched completely, cheapest first.
design="MC_Sanitizer MC_MemberExec MC_Program MC_Revisions MC_Handover MC_Unproven MC_Lease MC_UnprovenTarget MC_ReplicasUnproven MC_Steer MC_GenerationWake MC_Recovery MC_Leadership MC_Shared MC_Generation MC_GenerationUndeliver MC_GenerationTwice MC_GenerationTwiceUndeliver MC_GenerationQuiet MC_Borrow MC_Epoch MC_Replicas MC_EpochFaults"

# configuration, hazard switched on, the properties one of which is reported.
hazards="
MC_Generation PerRankSwitch OneGeneration
MC_Generation RollbackPerRank NoNewAfterRollback|OneGeneration
MC_Generation UninstalledSwitch HeldGraphs
MC_Generation ReleaseAtSwitch ReleasedAfterCommit|HeldGraphs
MC_Generation EarlyRolledBack NoNewAfterRollback
MC_GenerationQuiet UntaggedReports NoCauselessRollback
MC_Epoch EarlyRolledBack NoNewAfterRollback
MC_Epoch RetireEarly Holding|Faithful
MC_Epoch ShrinkHeld Holding|Faithful
MC_Epoch KeepPublishes Faithful
MC_Epoch Rebind Holding|Faithful|KeptEpoch
MC_Epoch LendReleased Holding|Faithful
MC_Borrow BorrowUnretained Holding
MC_Borrow KeepCopied CopiesReleased
MC_Replicas RoleFlush Holding|Faithful|RoleOnly
MC_Unproven ReclaimUnproven Holding|Faithful
MC_Lease ExpireEarly Holding|Faithful
MC_Recovery RetainUnproven Holding|Faithful
MC_Recovery ServeUnstarted RoutedStarted
MC_Steer CommitPart CommitWhole
MC_Program ProgramUncopied SourceBeforeProgram
MC_Steer RelaunchFailedServes LostRelaunched
MC_Steer RelaunchStale TargetsTracked
MC_Revisions EarlyCurrent CurrentConverged
MC_Revisions PruneCurrent CurrentConverged
MC_Revisions UncheckedConverge CurrentCommitted
MC_Revisions ConvergeInFlight CurrentCommitted
MC_Revisions RefuseCommitted WaitsForCommitted
MC_Revisions TrimEnds CurrentCommitted
MC_Revisions StartNewest ServesCurrent
MC_Leadership KeepApplying OneLeader|CurrentKept
MC_Leadership ResumeUnasked OneLeader
MC_Handover KeepApplying OneLeader
MC_Handover ReclaimRunning OldEmpty|Holding|Faithful
MC_MemberExec SkipMemberRollback UniformClusterWhenIdle|NoOrphanBackupWhenIdle
MC_MemberExec DropBackupEarly UpgradedMemberHoldsBackup|UniformClusterWhenIdle
MC_Sanitizer ColdStartSpawnsSanitizer NoColdStartEarlySanitizer
MC_Sanitizer EarlySanitizerUnpublishedWeights EarlySanitizerNeedsPublishedWeights
MC_Sanitizer EarlySanitizerPastSettle NoEarlySanitizerPastSettle
MC_Sanitizer PromoteUnsanitizedTarget NoUnsanitizedTargetParked
MC_Sanitizer ConcurrentSanitizerRuns AtMostOneSanitizerRun
MC_Sanitizer SanitizerWhileHeld NoSanitizerWhileHeld
MC_Sanitizer LazySkipOnNonZeroDiff SoundLazyCalibrationSkip
"

# configuration, hazard, and the property checked alone that must be violated: the wrong
# content or the wrong graph itself where the run above may report another guard first.
validation="
MC_Generation RollbackPerRank OneGeneration
MC_Generation ReleaseAtSwitch HeldGraphs
MC_Epoch RetireEarly Faithful
MC_Epoch ShrinkHeld Faithful
MC_Epoch Rebind Faithful
MC_Epoch LendReleased Faithful
MC_Replicas RoleFlush Faithful
MC_Lease ExpireEarly Faithful
MC_Handover ReclaimRunning Holding
"

# configuration and the witnesses it must violate.
witnesses="
MC_Generation NoCommit NoRollback NoNewBatch NoRunAfterRollback NoHotSubsetTrial
MC_Epoch NoCommit NoRollback NoGrow NoKeepRead NoLend NoTargetRequest
MC_Shared NoCommit NoRollback NoSharedPage NoRelaunch
MC_Borrow NoCommit NoRollback NoCopyHeld NoBorrowAlone
MC_Replicas NoCommit NoRoleSwitch NoBystanderAfterCommit
MC_Program NoCommit NoRollback NoAbandon NoDeclinedCommit
MC_Recovery NoCommit NoAbandon NoPartialRecovery NoRecoveredRequest NoRetained NoHeldStorage
MC_Unproven NoCommit NoHeldStorage
MC_Steer NoCommit NoRollback NoPartTrial NoRelaunchedTarget NoCommitAfterLoss NoSplitRequest
MC_UnprovenTarget NoRollback NoRevokedRollback
MC_GenerationTwice NoRollback
MC_GenerationQuiet NoSecondCommit
MC_Revisions NoCurrent NoAbandoned NoCurrentAfterEnded NoCurrentInFlight
MC_Leadership NoHandover NoTakenWhileDown NoResumedRefused NoResumedLost NoLaterCurrent
MC_Handover NoHandover NoKeptAcross NoMigratedAcross NoRoutedByNew NoOldReaped
MC_MemberExec NoUpgradeCommit NoPartialRollback NoApplyRollback NoChainedExecRollback
MC_Sanitizer NoColdStartParked NoEarlyTargetParked NoSerialTargetParked NoHoldAfterActiveRun NoLazyCalibrationSkip NoNonZeroCalibrationRun NoMultiGenVerify
"

# Runs one configuration and records whether it ended as `expected`: "none" for a complete
# search without a violation, else a pattern of property names.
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
        echo "ok    $label: $violated" >> "$results"
    else
        echo "FAIL  $label: expected $expected, got: ${violated:-no violation}" >> "$results"
    fi
}

# Starts `run` in the background once fewer than four runs of four workers are under way.
pooled() {
    while [ "$(jobs -rp | wc -l)" -ge $((threads / 4)) ]; do wait -n; done
    TLC_WORKERS=4 TLC_HEAP=8g run "$@" &
}

for part in $parts; do
    case $part in
        design)
            for config in $design; do
                TLC_WORKERS=$threads TLC_HEAP=$((threads * 3))g run "$config" "$config" none
            done ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && HAZARDS=$hazard pooled "$config $hazard" "$config" "$expected"
            done <<< "$hazards" ;;
        validation)
            while read -r config hazard expected; do
                [ -n "$config" ] && HAZARDS=$hazard ONLY="${expected//|/ }" \
                    pooled "$config $hazard ${expected//|/ }" "$config" "$expected"
            done <<< "$validation" ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    ONLY=$name pooled "$config $name" "$config" "$name"
                done
            done <<< "$witnesses" ;;
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/updater/: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/updater/: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            enum_dir="${CONVERGENCE_TRANSITIONS:-$TLC_LOGS/enumeration}"
            mkdir -p "$enum_dir"
            if ! ls "$enum_dir"/*.jsonl >/dev/null 2>&1; then
                if ! CONVERGENCE_TRANSITIONS="$enum_dir" cargo test --manifest-path "$ROOT/Cargo.toml" -p daemon --lib -- updates::enumeration >/dev/null 2>&1; then
                    echo "FAIL  rust->tlc convergence: updates::enumeration failed" >> "$results"
                    continue
                fi
            fi
            if out=$("$PYTHON" ./steps.py enumeration "$enum_dir" 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust->tlc convergence: see lines above" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" ./tlc_drive.py "${deps[@]}" 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  tlc->rust convergence: see lines above" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" ./rust_hazards.py "${deps[@]}" 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards convergence: see lines above" >> "$results"
            fi ;;
    esac
    wait
done
sort "$results"
! grep -q "^FAIL" "$results"
