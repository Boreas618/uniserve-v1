# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. Runs execute with TLC under the shared runner of `../scripts/env.sh`; logs live under `artifacts/verification/graph-lease/`.

## 1. GraphLease design, hazards, witnesses and liveness (`suite.sh`), 2026-12-02

- **Model:** `GraphLease.tla` under `MC_GraphLease` (two ranges, two graphs, at most two replays, each range's addresses mapped again at most once).
- **Prediction:**
  - The design completes exhaustively with `TypeOK` and `NoUnmappedUse` holding, in under 100,000 distinct states.
  - The three hazards violate `NoUnmappedUse`: `MissingLease` (a range the nodes address is not leased, so its owner's release unmaps it under a live graph), `EarlyDrop` (a dropped graph's leases return before the point behind its last replay, so the owner unmaps a range a queued replay uses) and `IgnoreLeases` (the owner unmaps on its own release, whatever holds the range).
  - The three witnesses are violated: `NoRetiringWhileLeased`, `NoDropBeforeLastReplay`, `NoRemapAfterGraph`.
  - `RetiredReleased` holds under `FairSpec`.
- **Outcome:** As predicted, all eight runs `ok` (`suite.sh`, logs in `artifacts/ownership/graph-lease/tlc/`):
  - Design: complete, 109,915 states generated, 39,992 distinct, `TypeOK` and `NoUnmappedUse` hold.
  - Hazards (3/3): `MissingLease` violates `NoUnmappedUse` in 4 states, `IgnoreLeases` in 4, `EarlyDrop` in 7.
  - Witnesses (3/3 violated): `NoRetiringWhileLeased` in 3 states, `NoDropBeforeLastReplay` in 4, `NoRemapAfterGraph` in 5.
  - Liveness: `RetiredReleased` holds under `FairSpec` without symmetry (2 branches over 79,984 states of the behaviour graph).

## 2. Four-domain upgrade, TLAPS unbounded proof, Verus proof, bidirectional replay & 11 dual-side hazards (`prove.sh` + `suite.sh`), 2026-12-06

- **Model & Code:** Upgraded `GraphLease.tla` covering graph leases + retarget inheritance, dual-generation hot-first/lazy-cold bucket lifecycle, capture-thread coordination + lease drain + `Renew` preemption, and two-tier bipartite driver gate + lock-order acyclicity; new unbounded proof `proof/GraphLeaseProof.tla`; in-place Verus implementation in `core/src/graph_lease/{mod,lifecycle,capture,gate}.rs`; bidirectional TLC -> Rust replay (`tlc_drive.py` + `driver.rs`); 11 dual-side single-guard Rust mutations (`rust_hazards.py` + `harness.rs`).
- **Prediction:**
  - SANY parses all modules (`GraphLease`, `GraphLeaseProof`, `MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, `MC_Gate`) with 0 errors.
  - TLAPS proves `Init => IndInv`, `IndInv /\ [Next]_vars => IndInv'`, and `IndInv => Safety` for all arbitrary constant sets with 0 failed obligations.
  - TLC completes exhaustively without symmetry across all 4 configs (`MC_GraphLease`, `MC_Lifecycle`, `MC_Capture`, `MC_Gate`), violates all 11 hazards on their exact target safety properties, violates all 9 non-vacuity witnesses, and satisfies all `FairSpec` liveness properties (`RetiredReleased`, `RenewEventually`, `DrainedEventually`, `GateProgress`).
  - Verus verifies `core/src/graph_lease/{gate,capture,lifecycle}.rs` with 0 errors at `--rlimit 5` across Z3 seeds `7`, `13`, `29` and under whole-crate `verus_core.sh`.
  - Bidirectional TLC -> Rust replay records 0 mismatches across all 4 configs and all 34 actions; Rust mutation suite passes baseline and catches all 11/11 single-guard mutations on their exact properties.
- **Outcome:** As predicted:
  - TLAPS (`prove.sh`): `GraphLeaseProof: [INFO]: All 515 obligations proved.`
  - TLC design (4/4 `ok`): `MC_GraphLease` 60,180 distinct states; `MC_Lifecycle` 2,920 distinct; `MC_Capture` 9,308 distinct; `MC_Gate` 204 distinct.
  - TLC hazards (11/11 `ok`): `MissingLease` (4), `EarlyDrop` (7), `IgnoreLeases` (4), `RetargetDropsLease` (3), `UnexaminedLeakedAtCommit` (6), `UnexaminedUsedAsTrial` (5), `StaleBackgroundInstall` (5), `DrainBeforeWorkDropped` (3), `ColdCaptureBlocksRenew` (4), `GateMutualExclusionBroken` (3), `LockOrderInversion` (3).
  - TLC witnesses (9/9 `ok`): `NoRetiringWhileLeased`, `NoDropBeforeLastReplay`, `NoRemapAfterGraph`, `NoRetargetWitness`, `NoUnexaminedCommitWitness`, `NoUnexaminedTrialWitness`, `NoDrainedWitness`, `NoRenewWitness`, `NoValidNestingWitness`.
  - TLC liveness (3/3 `ok`, symmetry-free `FairSpec`): `MC_GraphLease`, `MC_Capture`, `MC_Gate`.
  - Verus (`verus.sh` `--rlimit 5`, Z3 seeds `7 / 13 / 29`): `166 verified, 0 errors` across all 3 seeds; whole-crate `verus_core.sh`: `5112 verified, 0 errors` (Audit 1/2 pass, 0 new rlimits).
  - Bidirectional TLC -> Rust (`tlc_drive.py`): 4/4 configs, 120 traces, 2,794 steps, 34 actions, `0 mismatches`.
  - Rust mutation hazards (`rust_hazards.py`): baseline `ok` + 11/11 single-guard mutations `ok`.
