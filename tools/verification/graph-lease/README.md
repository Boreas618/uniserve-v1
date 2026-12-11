# The GraphLease model

The formal model and verification suite for HLSE's graph-lease, dual-generation bucket lifecycle, capture-thread coordination, two-tier CUDA driver-gate state machines, and `PermissionMap` / `ledger::model` refinement (`core/src/graph_lease/{mod,lifecycle,capture,gate,refinement}.rs`, consumed by `backends/platform/src/driver_gate.rs`, `backends/engine/src/runner/graphs/update.rs`, and `backends/engine/src/worker/{capture,thread,mod}.rs`).

The model covers four coupled domains:

1. **Graph region leases & retarget inheritance (`GraphLifecycle`):** ranges (`mapped`, `epoch`, `owned`), graphs (`gstate`, `names`, `leases`, `launched`, `observed`, `retargeted`), and the stream queue (`queue`). In-place `Retarget(src, dst)` (`Graph::with_functions`) inherits every addressed range and live lease of `src`.
2. **Dual-generation hot-first / lazy-cold bucket lifecycle (`GraphLifecycle`):** `Steady` / `Preparing` / `Trial` phases, single `roles: BucketId -> BucketRole` table (`Pending` / `Held` / `Switched` / `Unexamined`), and `active` `(bucket, gen)` graphs. Unexamined older-generation cold buckets are never served as the trial generation, are evicted at `Commit`, and are preserved at `Rollback`.
3. **Capture-thread coordination & lease drain (`CaptureCoordinator`):** background `Work` (`activeWork`, `queuedWork`), default capture instances (`defaultInst`), stashed captures (`stash`), background cancellation (`bgCancelled`), retirement (`retired`), lease drains (`pendingDrains`, `drained`), high-priority `Renew` (`renewPending`), and reversible cold-capture pause/resume (`coldPausedBelow`, `coldCommittedGen`). Cancelled generations never enter `stash` or install; `DrainGeneration` completes only when all capture-thread leases are zero; pending `Renew` always preempts cold background captures; cold-capture pause is lifted cleanly on rollback and permanently superseded on commit.
4. **Production bipartite driver gates, `GroupHold`, and five-rank lock ordering (`BipartiteGate`, `ThreadLockState`, proof-only `GateSystem`):** Tier 1 (`CAPTURE_PLAN_GATE`: `Capture` vs `Plan` / `GroupHold(Eager)`, with symmetric anti-daisy-chaining so background captures yield at bucket boundaries whenever `Plan` / `Eager` waits), Tier 2 (`GATE`: `GroupHold` / solo `GraphLaunch` vs `DriverOp` with strict-priority deferral), per-device window (`DeviceWindow`), `GRAPH_DRIVER_LOCK`, explicit waiting states, cross-thread `GroupHold` acquire/join/leave/release, and strict five-rank wait-graph acyclicity (`LaunchBarrier < DeviceWindow < CapturePlan < GraphDriver < DriverGate`).

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `GraphLease.tla`: combined 4-sub-model specification, 12 named hazards in `Hazards`, 11 non-vacuity witnesses, safety (`Safety`) and liveness (`FairSpec`) properties |
| `proof/` | `GraphLeaseProof.tla`: unbounded TLAPS inductive safety proof over arbitrary finite/infinite constant sets (`673/673` obligations proved) |
| `configs/` | `MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, `MC_Gate`, `MC_GateLive` (symmetry-free finite TLC instances) |
| `scripts/` | `tlc_drive.py` + `driver.rs` (bidirectional TLC -> Rust trace replay); generic TLC, TLAPS, Verus, and suite runners live in [`../scripts/`](../scripts/) and read `model.toml` |

| Property | States | Established |
| --- | --- | --- |
| `NoUnmappedUse` | No range is unmapped or remapped while a live graph or queued replay addresses it | Proved (TLAPS `GraphLeaseProof`, Verus `core/src/graph_lease/{lifecycle,refinement}.rs` refined to `PermissionMap` + `ledger::model`); checked (TLC `MC_GraphLease`); violated by `MissingLease`, `EarlyDrop`, `IgnoreLeases` (TLA+ & Rust) |
| `RetargetLeaseInherited` | Every live (including retargeted) graph leases all ranges it addresses | Proved (TLAPS, Verus `lifecycle.rs` + `refinement.rs::theorem_retarget_inherits_region_protection`); checked (TLC `MC_GraphLease`); violated by `RetargetDropsLease` (TLA+ & Rust) |
| `UnexaminedNeverServedAsTrial` | During `Trial`, unexamined older-gen cold buckets never serve as the trial generation | Proved (TLAPS, Verus); checked (TLC `MC_Lifecycle`); violated by `UnexaminedUsedAsTrial` (TLA+ & Rust) |
| `UnexaminedEvictedOnCommit` | `Commit` evicts all unexamined older-gen graphs; `PendingEmptyBeforeCommit` gates commit | Proved (TLAPS, Verus); checked (TLC `MC_Lifecycle`); violated by `UnexaminedLeakedAtCommit` (TLA+ & Rust) |
| `NoStaleInstallAfterCancel` | Background-cancelled generations never enter `stash` or install | Proved (TLAPS, Verus `core/src/graph_lease/capture.rs`); checked (TLC `MC_Capture`); violated by `StaleBackgroundInstall` (TLA+ & Rust) |
| `NoUnmapWhileCaptureHoldsLease` | No generation is marked drained while any capture-thread lease of it remains held | Proved (TLAPS, Verus `core/src/graph_lease/{capture,refinement}.rs` refined to `PermissionMap` + `ledger::model`); checked (TLC `MC_Capture`); violated by `DrainBeforeWorkDropped` (TLA+ & Rust) |
| `RenewPreemptsColdCapture` | Pending high-priority `Renew` always preempts starting or advancing cold captures | Proved (TLAPS, Verus); checked (TLC `MC_Capture`); violated by `ColdCaptureBlocksRenew` (TLA+ & Rust) |
| `GateMutualExclusion` | Neither tier ever runs both sides concurrently | Proved (TLAPS, Verus `core/src/graph_lease/gate.rs`); checked (TLC `MC_Gate`); violated by `GateMutualExclusionBroken` |
| `LockOrderAcyclic` / `WaitGraphAcyclic` | Five-rank total lock order and physical wait-for graph (including `GroupHold`, `DeviceWindow`, `GRAPH_DRIVER_LOCK`, and explicit waiting) remain strictly acyclic | Proved (TLAPS, Verus `GateSystem`); checked (TLC `MC_Gate`); violated by `OmitGroupParticipation` (self-wait cycle) and `ReverseTierOrder` (2-thread AB-BA wait cycle) |
| `RetiredReleased`, `RenewEventually`, `DrainedEventually`, `GateProgress` | Liveness under `FairSpec` without symmetry (serving & Tier 2 Side A unconditional; wait/outer-scope progress under serving gaps `[]<>~DrShouldDeferB`) | Checked (TLC `MC_GraphLease`, `MC_Capture`, `MC_GateLive`) |

## Running the checks

```bash
tools/verification/scripts/suite.sh graph-lease                 # design, hazards, witnesses, liveness, verus, bidirectional
tools/verification/scripts/prove.sh graph-lease                 # TLAPS unbounded safety proof (673 obligations)
tools/verification/scripts/verus.sh graph-lease                 # Verus in-place proof of core/src/graph_lease/
tools/verification/scripts/tlc.sh graph-lease MC_GraphLease     # one configuration
```

## Not established

Native CUDA driver calls behind the FFI boundary (`cuGraphClone`, `cuGraphExecKernelNodeSetParams`, `cuStreamBeginCapture`) are trusted; the formal models prove the Rust state machines driving them and verify bidirectional step equivalence between TLA+ traces and `hlse_core::graph_lease` (`0` mismatches across 120 traces / 56 actions).
