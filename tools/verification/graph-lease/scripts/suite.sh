#!/bin/bash
# Complete formal suite of the GraphLease model:
#   - design: complete symmetry-free state-space checks across MC_GraphLease, MC_Lifecycle,
#             MC_Capture, MC_Gate;
#   - hazards: all 11 TLA+ hazards violating their exact safety properties;
#   - witnesses: non-vacuity reachability witnesses across all 4 sub-models;
#   - liveness: FairSpec symmetry-free liveness checks (RetiredReleased, RenewEventually, GateProgress);
#   - verus: in-place Verus proof of `core/src/graph_lease/{gate,capture,lifecycle}.rs`;
#   - bidirectional: TLC -> Rust trace replay via `tlc_drive.py` (0 mismatches);
#   - rust-hazards: dual-side single-guard Rust mutations across all 11 hazards via `rust_hazards.py`.
#   suite.sh [design|hazards|witnesses|liveness|verus|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$ROOT/.venv/bin/python" ]]; then
        PYTHON="$ROOT/.venv/bin/python"
    else
        PYTHON=$(command -v python3)
    fi
fi
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/graph-lease/suite}
parts=${*:-design hazards witnesses liveness verus bidirectional rust-hazards}
deps=()
[ -n "${CARGO_TARGET_DIR:-}" ] && deps=(--deps-dir "$CARGO_TARGET_DIR/debug/deps")
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

hazards="
MC_GraphLease MissingLease NoUnmappedUse NoUnmappedUse
MC_GraphLease EarlyDrop NoUnmappedUse NoUnmappedUse
MC_GraphLease IgnoreLeases NoUnmappedUse NoUnmappedUse
MC_GraphLease RetargetDropsLease RetargetLeaseInherited|NoUnmappedUse RetargetLeaseInherited NoUnmappedUse
MC_Lifecycle UnexaminedLeakedAtCommit UnexaminedEvictedOnCommit UnexaminedEvictedOnCommit
MC_Lifecycle UnexaminedUsedAsTrial UnexaminedNeverServedAsTrial UnexaminedNeverServedAsTrial
MC_Capture StaleBackgroundInstall NoStaleInstallAfterCancel NoStaleInstallAfterCancel
MC_Capture DrainBeforeWorkDropped NoUnmapWhileCaptureHoldsLease NoUnmapWhileCaptureHoldsLease
MC_Capture ColdCaptureBlocksRenew RenewPreemptsColdCapture RenewPreemptsColdCapture
MC_Gate GateMutualExclusionBroken GateMutualExclusion GateMutualExclusion
MC_Gate LockOrderInversion LockOrderAcyclic LockOrderAcyclic
"

witnesses="
MC_GraphLease NoRetiringWhileLeased NoDropBeforeLastReplay NoRemapAfterGraph NoRetargetWitness
MC_Lifecycle NoUnexaminedCommitWitness NoUnexaminedTrialWitness
MC_Capture NoDrainedWitness NoRenewWitness
MC_Gate NoValidNestingWitness
"

for part in $parts; do
    case $part in
        design)
            for cfg in MC_GraphLease MC_Lifecycle MC_Capture MC_Gate; do
                TLC_WORKERS=4 TLC_HEAP=4g tlc_expect "$results" "$cfg" "$cfg" none
            done ;;
        hazards)
            while read -r config hazard expected only_props; do
                [ -n "$config" ] && TLC_WORKERS=2 TLC_HEAP=2g HAZARDS=$hazard ONLY="$only_props" \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$hazards"
            wait ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=2 TLC_HEAP=2g ONLY=$name \
                        tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses"
            wait ;;
        liveness)
            for cfg in MC_GraphLease MC_Capture MC_Gate; do
                TLC_WORKERS=4 TLC_HEAP=4g LIVE=1 \
                    tlc_expect "$results" "$cfg FairSpec" "$cfg" none
            done ;;
        verus)
            if out=$(./verus.sh 2>&1); then
                echo "ok    verus: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  verus: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" ./tlc_drive.py "${deps[@]}" 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  bidirectional: see lines above" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" ./rust_hazards.py "${deps[@]}" 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards: see lines above" >> "$results"
            fi ;;
        *) echo "unknown part: $part" >&2; exit 2 ;;
    esac
done
cat "$results"
! grep -q '^FAIL' "$results"
