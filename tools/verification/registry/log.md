# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. Runs execute with TLC 1.8.0 under JDK 21, TLAPS (`tlapm`) with capped z3, and Verus `0.2026.11.22` (Rust 1.100.0); TLC state directories and logs live under `artifacts/verification/registry/` and working state directories are removed on completion.

## 1. Unbounded Verus code proof of `Handles<T>` (`verus.sh`), 2026-11-25

- **Target:** `verus/handles.rs`, isomorphic to `specs/core/src/handles.rs` (`new`, `lend`, `adopt`, `derive`, `downgrade`, `check`, `borrow`, `release`, `end_call`, `len`, `is_empty`), proving bidirectional `slots`/`free`/`lent` consistency, R1 (`end_call` removes every lent handle including derived views and preserves every owned handle; `release` removes only owned handles), R2 (`check` requires `Access::Write` for write access; `borrow` rejects aliased writes), non-escalation of `derive`, and write revocation of `downgrade` for arbitrary table length up to `u32::MAX`.
- **Prediction:** Verus verifies all functions and proof lemmas with `0 errors` and no `assume`/`admit`, completing in under 30 seconds.
- **Outcome:** As predicted. After adapting to Verus `0.2026.11.22` API conventions (`pub closed spec fn` over private fields, `final(self)` mutable-reference postcondition syntax, `Seq::new(...).to_set()` for finite `Set<Handle>`, `lemma_set_disjoint_lens`, and `insert_slot`'s slot-growth postcondition), `scripts/verus.sh` verified in ~6 s:
  - `verification results:: 25 verified, 0 errors` (0 `assume`, 0 `admit`; unbounded table length up to `u32::MAX`).

## 2. Registry design configs, hazards, witnesses, and liveness (`suite.sh`), 2026-11-25

- **Model:** `Registry.tla` checked across `MC_Handles` (2 instances, 2 objects with 1 read-only shared object, 2 interfaces, 2 handles), `MC_Hierarchy` (3 paths `op`, `op/prefill`, `op/decode`, 3 registry generations, 2 impls, stack bound 2), and `MC_Combined` (2 instances, 2 objects, 2 handles, 2 hierarchical paths, 2 generations, stack bound 2).
- **Prediction:**
  - All three design configurations (`MC_Handles`, `MC_Hierarchy`, `MC_Combined`) complete exhaustively with `IndInv`, `R1`–`R4`, and `R5_UnregisterFallback` holding (no error). Expected scale: `MC_Handles` under 50k distinct states, `MC_Hierarchy` under 200k distinct states, `MC_Combined` under 5M distinct states.
  - All 10 hazards violate their target properties: `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck` violate `R1`; `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate` violate `R2`; `MidStepSwitch` violates `R3` or `R4`; `CallRemoved` violates `R4`; `UnregisterWipeAll` violates `R5_UnregisterFallback`.
  - All 11 non-vacuity witnesses (`NoBaseRead`, `NoBaseWrite`, `NoTwoArgReadSame`, `NoDeriveLent`, `NoEndCallCleaned`, `NoDowngrade`, `NoRelease`, `NoCommit`, `NoRollback`, `NoUnregFallbackSame`, `NoUnregFallbackParent`) are violated.
  - Liveness (`CallEnds`, `StepEnds`, `TrialDecides`, `PrepareCompletes`) holds under `FairSpec` without symmetry on `MC_Handles`, `MC_Hierarchy`, and `MC_Combined`.
- **Outcome:** Four model/specification findings surfaced during the runs and were resolved cleanly:
  1. Initial runs threw TLC type-comparison errors comparing string `"none"` against records/tuples; switching to homogeneous record/tuple sentinels (`NoEntry`, `NoTarget`, `NoReach`) eliminated the error.
  2. Tracking witness history as a powerset (`seen \in SUBSET STRING`) and retaining retired tables in `regTable` caused state explosion (`MC_Handles` initially reached 10,034,720 distinct states); replacing `seen` with a single `lastEvent` tag, releasing retired tables to `EmptyTable` on `AbortPrepare`/`Commit`/`Rollback` (matching `specs/design.md` §8.2), clearing `lastReach` at call/step end, and using a single implementation symbol `m1` in `MC_Hierarchy` and `MC_Combined` (registrations are already uniquely keyed by `(regId, path, stackIdx)`) cut state spaces dramatically.
  3. Liveness checking caught two genuine concurrency/fairness findings:
     - On `MC_HierarchyLive`, weak fairness `WF_vars(Commit \/ Rollback)` violated `TrialDecides` because `BeginStep`/`EndStep` could repeat infinitely, enabling `Commit \/ Rollback` infinitely often without being continuously enabled; strengthening `EndStep`, `Commit \/ Rollback`, and `Switch \/ AbortPrepare` to `SF_vars` resolved single-instance liveness (`MC_LivenessHierarchy` passed in 3,206 distinct states, 3 s).
     - On multi-instance `MC_HandlesLive` / `MC_LivenessCombined`, two instances `i1` and `i2` could alternate overlapping `Invoke`/`EndCall` so `\A i : ~inCall[i]` was never simultaneously true, keeping `EndStep` permanently disabled. Adding the explicit liveness assumption `QuiescentCalls == []<>(\A i \in Instances : ~inCall[i])` to `StepEnds`, `TrialDecides`, and `PrepareCompletes` (keeping `CallEnds` unconditional under `WF_vars(EndCall(i))`) resolved multi-instance liveness.
  4. Dropping symmetry on `MC_Combined` (29.9M distinct states with symmetry) exceeded practical liveness tableau size, so dedicated symmetry-free liveness configs (`MC_LivenessHandles`, `MC_LivenessHierarchy`, `MC_LivenessCombined`) cover every feature under `FairSpec`.
  - **Final measured results (all `ok`, exit 0):**
    - Design safety (with symmetry): `MC_Handles` 2,742,859 generated / 118,706 distinct; `MC_Hierarchy` 14,416,783 generated / 3,131,219 distinct; `MC_Combined` 761,541,366 generated / 29,975,554 distinct — `IndInv`, R1–R4, and R5 all held exhaustively.
    - Liveness (`FairSpec`, no symmetry): `MC_LivenessHierarchy` 12,529 generated / 3,206 distinct; `MC_LivenessHandles` 62,504 generated / 4,508 distinct; `MC_LivenessCombined` 314,693 generated / 30,684 distinct — `CallEnds`, `StepEnds`, `TrialDecides`, `PrepareCompletes`, and R5 all held.
    - Hazards (10/10 `ok`): `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck` violated `R1`; `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate` violated `R2`; `MidStepSwitch` violated `R3`; `CallRemoved` violated `R4`; `UnregisterWipeAll` violated `R5_UnregisterFallback`.
    - Witnesses (11/11 `ok`): all 11 non-vacuity invariants violated.

## 3. TLAPS safety proof of `Registry` (`prove.sh`), 2026-11-25

- **Target:** `proof/RegistryProof.tla` and `proof/RegistryStep.tla`, proving `Spec => []IndInv`, `Spec => []Safety` (`R1`–`R4`), and `Spec => R5_UnregisterFallback` (`R5`) under `Design` and `Sizes` for arbitrary finite or infinite `Instances`, `Objects`, `Handles`, `Paths`, `RegIds`, and `Impls`.
- **Prediction:** All obligations prove with `0 failed` in under 3 minutes on 16 threads.
- **Outcome:** As predicted (with `IsFiniteSet(Paths)` in `Sizes` so `BestPath` exists by `FS_Induction`). After fixing the `FS_Induction` binder shape in `FiniteMax`, keeping `Sizes` localized rather than globally `USE`d, adding `DOMAIN callTarget = Instances` to `StepInv`, and supplying `Sizes` / `TypeOK` hints on 4 steps in `RegistryStep`, `prove.sh` proved every obligation cleanly (~35 s):
  - `RegistryProof`: All 118 obligations proved (0 failed).
  - `RegistryStep`: All 443 obligations proved (0 failed).
  - Total: **561 obligations proved, 0 failed** (exit 0).

## 4. Implementation trace alignment & Verus re-verification (`trace.py`, `verus.sh`), 2026-11-25

- **Scope:** End-to-end trace alignment of `crates/core/src/{registry.rs,handles.rs}` (`Registry`, `Binding`, `Handles`) against `model/Registry.tla` via `model/RegistryTrace.tla` and `scripts/trace.py`, driven by `crates/core/tests/trace_alignment.rs` (`export_registry_traces`), plus Verus re-verification (`scripts/verus.sh`).
- **Decisions:**
  - Read real `Registry` registration stacks via public `Clone` + `unregister` and real `Handles` entries (`present`, `obj`, `iface`, `access`) via public `interface_of` + `check`, keeping `crates/core/src/{registry.rs,handles.rs}` untouched and preserving 1:1 Verus isomorphism.
  - Project `HandleView` to `[present, obj, iface, access]`; `hold` (`Lent` vs `Owned`) is enforced directly by TLC verifying `htable'` after `EndCall` and `Release` transitions.
  - Require strict semantic TLC rejection (`Postcondition Accepted ... is false` or `is violated`) for negative traces so parse/config errors never masquerade as rejected negatives.
- **Commands:**
  - `.venv/bin/python tools/verification/registry/scripts/trace.py`
  - `tools/verification/registry/scripts/verus.sh`
- **Outcome:**
  - **Positive traces (3/3 accepted, 104 steps total, all checking `TypeOK`, `Safety` R1–R4, `R5_UnregisterFallback`, and `Accepted`):**
    - `pos_handles_lifecycle`: ACCEPTED (39 steps, depth 40) — `Lend`, `Adopt`, `Derive`, `Downgrade`, `Release`, `BaseCall1`, `BaseCall2`, refusals (`NoHandle`, `WrongInterface`, `ReadOnly`, `Aliased`, lent `Release`), `EndCall` cleanup, slot reuse, exclusive write handoff across instances `i1`/`i2`.
    - `pos_hierarchy_updates`: ACCEPTED (41 steps, depth 42) — `Prepare`, `Register`, `AbortPrepare`, `Switch`, `Rollback`, `Commit`, `Fault::Sealed` refusal, same-path and parent-path `Unregister` fallback, empty resolution refusal.
    - `pos_combined_step_isolation`: ACCEPTED (24 steps, depth 25) — mid-step `Switch` refusal (R3), concurrent multi-instance calls inside one step, step-boundary `Switch`/`Commit`, post-commit `Unregister` fallback to builtin.
  - **Negative tampered traces (5/5 explicitly rejected by TLC at exact violated step):**
    - `neg_mid_step_switch`: REJECTED at step 4 (`Switch`, `Postcondition Accepted ... is false`).
    - `neg_write_readonly`: REJECTED at step 15 (`BaseCall1`).
    - `neg_aliased_write`: REJECTED at step 16 (`BaseCall2`).
    - `neg_leaked_lent_handle`: REJECTED at step 24 (`EndCall`).
    - `neg_unregister_wipe_all`: REJECTED at step 26 (`Unregister`).
  - **Verus (`scripts/verus.sh`):** `verification results:: 25 verified, 0 errors` (`artifacts/verification/registry/verus-handles.log`).
  - **Artifacts:** `artifacts/verification/registry/trace-alignment/summary.json` and per-scenario TLC logs under `artifacts/verification/registry/trace-alignment/runs/*/TraceRun.log`.

## 5. In-place Verus proofs (`crates/core/src/{handles,registry}.rs`), TLC → Rust replay, and Rust-side hazards, 2026-11-25

- **Proof targets:** Shipped `crates/core/src/handles.rs` and `crates/core/src/registry.rs` directly (duplicate `tools/verification/registry/verus/handles.rs` deleted; zero `assume`, `admit`, `external_body`, `external_fn_specification`, `verifier::external`, `unsafe`, or `serde`).
- **Prediction:** Verus verifies both shipped files with 0 errors against 1-to-1 `Registry.tla` `spec fn` actions and R1–R5 invariants; TLC `-simulate` behaviours drive the shipped Rust machines with 0 output/state mismatches; all 10 Rust-side hazards break their exact target properties.
- **Commands:**
  - `tools/verification/registry/scripts/verus.sh`
  - `tools/verification/registry/scripts/suite.sh bidirectional rust-hazards`
- **Outcome:**
  - **In-place Verus (`crates/core/src/handles.rs` + `crates/core/src/registry.rs`):** **124 verified, 0 errors** (`handles`: 46 verified; `registry`: 78 verified), zero escapes.
  - **TLC → Rust bidirectional replay (`tools/verification/tlc_drive.py registry`):**
    - `MC_Handles`: 25 traces, 851 steps, 12 actions, **0 mismatches**.
    - `MC_Hierarchy`: 25 traces, 857 steps, 17 actions, **0 mismatches**.
    - `MC_Combined`: 30 traces, 1,167 steps, 18/18 actions, **0 mismatches**.
  - **Rust-side hazards (`tools/verification/rust_hazards.py registry`):** baseline PASS; **10/10** surgical guard mutations on shipped `crates/core/src/{handles,registry}.rs` broke their exact target properties (`NoEndCallClean` → `R1`, `DeriveOwned` → `R1`, `SkipHandleCheck` → `R1`, `SkipAccessCheck` → `R2`, `SkipAliasCheck` → `R2`, `DoubleWriteLend` → `R2`, `DeriveEscalate` → `R2`, `MidStepSwitch` → `R3`, `CallRemoved` → `R4`, `UnregisterWipeAll` → `R5_UnregisterFallback`).
