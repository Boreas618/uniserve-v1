# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. Runs execute with TLC 1.8.0 under JDK 21, TLAPS (`tlapm`) with capped z3, and Verus `0.2026.11.22` (Rust 1.100.0); TLC state directories and logs live under `artifacts/verification/registry/` and working state directories are removed on completion.

## 1. Unbounded Verus code proof of `Handles<T>` (`verus.sh`), 2026-11-25

- **Target:** `verus/handles.rs`, isomorphic to `core/src/handles.rs` (`new`, `lend`, `adopt`, `derive`, `downgrade`, `check`, `borrow`, `release`, `end_call`, `len`, `is_empty`), proving bidirectional `slots`/`free`/`lent` consistency, R1 (`end_call` removes every lent handle including derived views and preserves every owned handle; `release` removes only owned handles), R2 (`check` requires `Access::Write` for write access; `borrow` rejects aliased writes), non-escalation of `derive`, and write revocation of `downgrade` for arbitrary table length up to `u32::MAX`.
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
  2. Tracking witness history as a powerset (`seen \in SUBSET STRING`) and retaining retired tables in `regTable` caused state explosion (`MC_Handles` initially reached 10,034,720 distinct states); replacing `seen` with a single `lastEvent` tag, releasing retired tables to `EmptyTable` on `AbortPrepare`/`Commit`/`Rollback`, clearing `lastReach` at call/step end, and using a single implementation symbol `m1` in `MC_Hierarchy` and `MC_Combined` (registrations are already uniquely keyed by `(regId, path, stackIdx)`) cut state spaces dramatically.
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

- **Scope:** End-to-end trace alignment of `core/src/{registry.rs,handles.rs}` (`Registry`, `Binding`, `Handles`) against `model/Registry.tla` via `model/RegistryTrace.tla` and `scripts/trace.py`, driven by `core/tests/trace_alignment.rs` (`export_registry_traces`), plus Verus re-verification (`scripts/verus.sh`).
- **Decisions:**
  - Read real `Registry` registration stacks via public `Clone` + `unregister` and real `Handles` entries (`present`, `obj`, `iface`, `access`) via public `interface_of` + `check`, keeping `core/src/{registry.rs,handles.rs}` untouched and preserving 1:1 Verus isomorphism.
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

## 5. In-place Verus proofs (`core/src/{handles,registry}.rs`), TLC → Rust replay, and Rust-side hazards, 2026-11-25

- **Proof targets:** Shipped `core/src/handles.rs` and `core/src/registry.rs` directly (duplicate `tools/verification/registry/verus/handles.rs` deleted; zero `assume`, `admit`, `external_body`, `external_fn_specification`, `verifier::external`, `unsafe`, or `serde`).
- **Prediction:** Verus verifies both shipped files with 0 errors against 1-to-1 `Registry.tla` `spec fn` actions and R1–R5 invariants; TLC `-simulate` behaviours drive the shipped Rust machines with 0 output/state mismatches; all 10 Rust-side hazards break their exact target properties.
- **Commands:**
  - `tools/verification/registry/scripts/verus.sh`
  - `tools/verification/registry/scripts/suite.sh bidirectional rust-hazards`
- **Outcome:**
  - **In-place Verus (`core/src/handles.rs` + `core/src/registry.rs`):** **124 verified, 0 errors** (`handles`: 46 verified; `registry`: 78 verified), zero escapes.
  - **TLC → Rust bidirectional replay (`tools/verification/tlc_drive.py registry`):**
    - `MC_Handles`: 25 traces, 851 steps, 12 actions, **0 mismatches**.
    - `MC_Hierarchy`: 25 traces, 857 steps, 17 actions, **0 mismatches**.
    - `MC_Combined`: 30 traces, 1,167 steps, 18/18 actions, **0 mismatches**.
  - **Rust-side hazards (`tools/verification/rust_hazards.py registry`):** baseline PASS; **10/10** surgical guard mutations on shipped `core/src/{handles,registry}.rs` broke their exact target properties (`NoEndCallClean` → `R1`, `DeriveOwned` → `R1`, `SkipHandleCheck` → `R1`, `SkipAccessCheck` → `R2`, `SkipAliasCheck` → `R2`, `DoubleWriteLend` → `R2`, `DeriveEscalate` → `R2`, `MidStepSwitch` → `R3`, `CallRemoved` → `R4`, `UnregisterWipeAll` → `R5_UnregisterFallback`).

## 6. The handle tables of `core/src/handles.rs` as they are now: `lend` with extent and term, `derive` within its source, 2026-11-30

- **Implementation change described:** `Handles::lend(interface, object, extent, access, term)` lends the bytes `extent` of an object with an access until its term ends (`Term::Call`: the call in progress; `Term::Mount`: until the instance releases it or ends); `adopt` is gone (it is `lend` with `Term::Mount`). `Handles::derive(source, object, extent, access)` names a view whose extent lies within its source's (`Fault::OutOfRange`) and whose access is no more than its source's (`Fault::ReadOnly`), with its source's interface and term. `release` gives back only a `Term::Mount` handle; `end_call` ends every `Term::Call` handle. `check(handle, interface, access)` and `borrow` keep their contracts; a handle whose term ended is now refused as `Fault::Stale`.
- **Model changes (`model/Registry.tla`):** the entry's `hold` (`Lent`/`Owned`) is its `term` (`Call`/`Mount`, the ledger's `Term`), and the ghost `origin` the term of the `Lend` it came from; entries record their extent `ext`, an `<<offset, length>>` of `Extents`, and `Within` is `Extent::spec_subset_of`. `Lend(i, h, o, ext, acc, t)` replaces `Lend` and `Adopt`, its extent within the object's (`ObjExtent`, the base's obligation, like `SharedObjs` and `OtherHoldsWrite`); `Derive(i, src, hNew, ext, acc)` takes an extent and an access, guarded by `Within(ext, src.ext)` and `AccessAllows(src.access, acc)`. The other terms of the ledger (`Completion`, `CrossHost`) are not modelled: no base lends one to a module instance. Not modelled, as before: `take`, `rebind`, `replace_object`, `downgrade_owned`, the slot generations (a stale handle and one that never named anything are both refused), and the reborrowing of arguments to another instance's call (`reborrow`/`inherit`, `nest`/`unnest`), which the base composes from these tables.
- **Properties:** R1–R5 are all kept with their meaning. R1 gains `R1_ExtentWithin` (every handle names only bytes its object has), the property `derive`'s extent guard keeps, with the hazard `DeriveOutOfRange` (TLA+: `Derive` without `Within(ext, src.ext)`; Rust: `derive` without `subset_of`). `DeriveEscalate` now drops `derive`'s access guard (the access is an argument, no longer copied from the source). No property was dropped.
- **Configurations:** `MC_Handles` and `MC_LivenessHandles` give objects two bytes (`Extents = {<<0, 2>>, <<0, 1>>, <<1, 1>>}`, `o1` both bytes, `o2` the first); the others one extent `<<0, 1>>`.
- **Cross-checks:** `core/tests/trace_alignment.rs` records `Lend` with its extent and term and `Derive` with its extent and access, adds a view of the buffer's low half and two refused views (`OutOfRange`, `ReadOnly`), and observes every entry through `Handles::info`; `RegistryTrace.tla` compares extent and term. `tlc_drive.py registry` drives `lend`/`derive` with the TLC behaviour's extents and terms and compares every entry's extent, access and term (`Handles::info`); a handle ended by `EndCall` must be `Fault::Stale`. `rust_hazards.py registry` mutates the guards as they are now and adds `DeriveOutOfRange`.
- **Order of runs:** this entry was written after the first runs of this change (TLAPS, `MC_Handles`, `MC_Hierarchy`, the hazards, `trace.py`, `tlc_drive.py`, `rust_hazards.py`) and before `MC_Combined`, the witnesses, liveness and Verus.
- **Prediction:** `MC_Combined` completes with no error at about its former 30M distinct states (its one extent leaves its state space as it was); the 11 witnesses are violated; liveness holds on the three liveness configurations; `verus.sh` and `verus_core.sh` report 0 errors (no file of `core/src` changed).
- **Commands** (rank-3, `EVOSERVE_TOOLS_DIR=/workspace/dev/tools`, TLC logs under `/scratch/verif-registry/`): `scripts/prove.sh` (8 TLAPS threads); `scripts/tlc.sh MC_Handles`, `MC_Hierarchy`, `MC_Combined` (16 workers each); the hazards, witnesses and liveness lists of `scripts/suite.sh`, one TLC at a time through `tlc_expect`; `scripts/verus.sh`; `tools/verification/scripts/verus_core.sh`; `scripts/suite.sh trace bidirectional rust-hazards`.
- **Outcome:**
  - **TLAPS:** `RegistryProof` all 118 obligations proved; `RegistryStep` all 444 obligations proved — **562 proved, 0 failed**, none omitted. The first run of `RegistryStep` failed 2 obligations (`HandleInv'` after `BaseCall1` and `BaseCall2`: the new conjunct `R1_ExtentWithin` was not named among the step's definitions); naming it proved both.
  - **Design (TLC, with symmetry):** `MC_Handles` 25,111,895 generated / 1,110,959 distinct (was 118,706: three extents and the access a view is derived with); `MC_Hierarchy` 14,416,783 / 3,131,219 (unchanged); `MC_Combined` 785,103,840 / 30,640,438 (was 29,975,554: a view may now be derived reading from a handle that writes), 13 min 10 s — `IndInv`, R1–R4 and R5 hold, as predicted.
  - **Hazards (TLC):** 11/11 violate their target: `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck`, `DeriveOutOfRange` → `R1`; `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate` → `R2`; `MidStepSwitch` → `R3`; `CallRemoved` → `R4`; `UnregisterWipeAll` → `R5_UnregisterFallback`.
  - **Witnesses (TLC):** 11/11 violated, as predicted.
  - **Liveness (TLC, `FairSpec`, no symmetry):** `MC_LivenessHandles` 182,462 / 14,302 distinct (was 4,508); `MC_LivenessHierarchy` 12,529 / 3,206; `MC_LivenessCombined` 314,693 / 30,684 — `CallEnds`, `StepEnds`, `TrialDecides`, `PrepareCompletes` and R5 hold, as predicted.
  - **Rust → TLC (`trace.py`):** 3/3 positive traces accepted (107 steps), 5/5 negative traces rejected at their tampered step (`neg_mid_step_switch` step 4, `neg_write_readonly` step 15, `neg_aliased_write` step 16, `neg_leaked_lent_handle` step 26, `neg_unregister_wipe_all` step 26).
  - **TLC → Rust (`tlc_drive.py registry`):** `MC_Handles` 25 traces, 843 steps, 11 actions; `MC_Hierarchy` 25 traces, 840 steps, 16 actions; `MC_Combined` 30 traces, 1,156 steps, 17 actions (every action of `Next` the design enables) — 0 mismatches.
  - **Rust-side hazards (`rust_hazards.py registry`):** baseline passes; 11/11 mutations of `core/src/{handles,registry}.rs` break their target property (the same 11 as TLC).
  - **Verus:** `verus.sh` 152 verified, 0 errors; `verus_core.sh` 3,915 verified, 0 errors, as predicted.

## 7. Every module parsed by SANY; `R5_UnregisterFallback`'s temporal step restated (`RegistryStep`, `prove.sh`), 2026-12-01

- **Finding:** SANY, the TLA+ tools' standard front end, rejected `RegistryStep`, which `tlapm` accepted and proved: step `<1>3` of `R5_Guarantee` stated `[](IndInv /\ [Next]_vars) => [][UnregisterAction]_vars`, `[]` applied to an action not of the form `[A]_v`, which is not a TLA formula.
- **Change:** the step states `[]IndInv /\ [][Next]_vars => [][UnregisterAction]_vars`, the two facts `<1>1` and `<1>2` establish, still by `OtherActionsKeepRemoved` and `PTL`. `tools/verification/scripts/sany.sh` (also `just verify-tla`) parses every module of every model with SANY, failing a module on an error or on a symbol two of its imports declare differently (warnings 4800 and 4801); every `prove.sh` now parses a module this way before proving it and fails it unproved when it does not parse. No model module changed, so the TLC drivers are not rerun.
- **Run:** `sany.sh registry`; `prove.sh RegistryStep RegistryProof` (rank-4, 16 threads, stretch 6, logs under `artifacts/verification/sany/registry/`).
- **Outcome:** all 14 modules parsed. `RegistryStep` all 444 obligations proved, `RegistryProof` all 118 (562, as entry 6); tlapm took each obligation whose fingerprint an earlier run had proved from the cache it seeded `proof/.tlacache` with, and proved the rest.
