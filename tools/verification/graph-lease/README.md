# The GraphLease model

The formal model and verification suite for EvoServe's graph-lease, dual-generation bucket lifecycle, capture-thread coordination, and two-tier CUDA driver-gate state machines (`core/src/graph_lease/{mod,lifecycle,capture,gate}.rs`, consumed by `backends/platform/src/driver_gate.rs`, `backends/engine/src/runner/graphs/update.rs`, and `backends/engine/src/worker/{capture,thread,mod}.rs`).

The model covers four coupled domains:

1. **Graph region leases & retarget inheritance (`GraphLifecycle`):** ranges (`mapped`, `epoch`, `owned`), graphs (`gstate`, `names`, `leases`, `launched`, `observed`, `retargeted`), and the stream queue (`queue`). In-place `Retarget(src, dst)` (`Graph::with_functions`) inherits every addressed range and live lease of `src`.
2. **Dual-generation hot-first / lazy-cold bucket lifecycle (`GraphLifecycle`):** `Steady` / `Preparing` / `Trial` phases, `examined` / `pending` / `switched` / `held` / `unexamined` sets, and `active` `(bucket, gen)` graphs. Unexamined older-generation cold buckets are never served as the trial generation, are evicted at `Commit`, and are preserved at `Rollback`.
3. **Capture-thread coordination & lease drain (`CaptureCoordinator`):** background `Work` (`activeWork`, `queuedWork`), default capture instances (`defaultInst`), stashed captures (`stash`), background cancellation (`bgCancelled`), retirement (`retired`), lease drains (`pendingDrains`, `drained`), and high-priority `Renew` (`renewPending`). Cancelled generations never enter `stash` or install; `DrainGeneration` completes only when all capture-thread leases are zero; pending `Renew` always preempts cold background captures.
4. **Two-tier bipartite driver gate (`BipartiteGate`, `ThreadLockState`, `TwoTierGate`):** tier 1 (`capture_vs_plan`) and tier 2 (`submit_vs_driver_op`) mutual exclusion and strict lock-order acyclicity (`capture` and `plan` never nest; `driver_op` never nests `capture`, `plan`, or `submit`).

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `GraphLease.tla`: unified 4-sub-model specification, 11 named hazards in `Hazards`, 9 non-vacuity witnesses, safety (`Safety`) and liveness (`FairSpec`) properties |
| `proof/` | `GraphLeaseProof.tla`: unbounded TLAPS inductive safety proof over arbitrary finite/infinite constant sets (`515/515` obligations proved) |
| `configs/` | `MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, `MC_Gate` (symmetry-free finite TLC instances) |
| `scripts/` | `tlc.sh`, `prove.sh`, `verus.sh`, `tlc_drive.py` + `driver.rs` (bidirectional TLC -> Rust trace replay), `rust_hazards.py` + `harness.rs` (11 single-guard Rust mutations), and `suite.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| `NoUnmappedUse` | No range is unmapped or remapped while a live graph or queued replay addresses it | Proved (TLAPS `GraphLeaseProof`, Verus `core/src/graph_lease/lifecycle.rs`); checked (TLC `MC_GraphLease`); violated by `MissingLease`, `EarlyDrop`, `IgnoreLeases` (TLA+ & Rust) |
| `RetargetLeaseInherited` | Every live (including retargeted) graph leases all ranges it addresses | Proved (TLAPS, Verus); checked (TLC `MC_GraphLease`); violated by `RetargetDropsLease` (TLA+ & Rust) |
| `UnexaminedNeverServedAsTrial` | During `Trial`, unexamined older-gen cold buckets never serve as the trial generation | Proved (TLAPS, Verus); checked (TLC `MC_Lifecycle`); violated by `UnexaminedUsedAsTrial` (TLA+ & Rust) |
| `UnexaminedEvictedOnCommit` | `Commit` evicts all unexamined older-gen graphs; `PendingEmptyBeforeCommit` gates commit | Proved (TLAPS, Verus); checked (TLC `MC_Lifecycle`); violated by `UnexaminedLeakedAtCommit` (TLA+ & Rust) |
| `NoStaleInstallAfterCancel` | Background-cancelled generations never enter `stash` or install | Proved (TLAPS, Verus `core/src/graph_lease/capture.rs`); checked (TLC `MC_Capture`); violated by `StaleBackgroundInstall` (TLA+ & Rust) |
| `NoUnmapWhileCaptureHoldsLease` | No generation is marked drained while any capture-thread lease of it remains held | Proved (TLAPS, Verus); checked (TLC `MC_Capture`); violated by `DrainBeforeWorkDropped` (TLA+ & Rust) |
| `RenewPreemptsColdCapture` | Pending high-priority `Renew` always preempts starting or advancing cold captures | Proved (TLAPS, Verus); checked (TLC `MC_Capture`); violated by `ColdCaptureBlocksRenew` (TLA+ & Rust) |
| `GateMutualExclusion` | Neither tier ever runs both sides concurrently | Proved (TLAPS, Verus `core/src/graph_lease/gate.rs`); checked (TLC `MC_Gate`); violated by `GateMutualExclusionBroken` (TLA+ & Rust) |
| `LockOrderAcyclic` | Per-thread lock acquisition order stays strictly acyclic | Proved (TLAPS, Verus); checked (TLC `MC_Gate`); violated by `LockOrderInversion` (TLA+ & Rust) |
| `RetiredReleased`, `RenewEventually`, `DrainedEventually`, `GateProgress` | Liveness under `FairSpec` without symmetry | Checked (TLC `MC_GraphLease`, `MC_Capture`, `MC_Gate`) |

## Running the checks

```bash
tools/verification/graph-lease/scripts/suite.sh                 # design, hazards, witnesses, liveness, verus, bidirectional, rust-hazards
tools/verification/graph-lease/scripts/prove.sh                 # TLAPS unbounded safety proof (515 obligations)
tools/verification/graph-lease/scripts/verus.sh                 # Verus in-place proof of core/src/graph_lease/
tools/verification/graph-lease/scripts/tlc.sh MC_GraphLease     # one configuration
```

## Not established

Native CUDA driver calls behind the FFI boundary (`cuGraphClone`, `cuGraphExecKernelNodeSetParams`, `cuStreamBeginCapture`) are trusted; the formal models prove the Rust state machines driving them and verify bidirectional step equivalence between TLA+ traces and `hlse_core::graph_lease` (`0` mismatches across 120 traces / 34 actions).
