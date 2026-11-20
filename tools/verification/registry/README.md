# The Registry machine design model and Verus handle-table proof

The formal verification of `specs/core.md` §3.1, §4.3, and §6.2 (`Registry` and `Handles<T>`, in the engine): per-instance handle tables (`lend`, `adopt`, `derive`, `downgrade`, `check`/`borrow`, `release`, `end_call`), hierarchical path registration (`register` while preparing, longest-prefix `resolve`, stack-popping `unregister` falling back to covered registrations), and step-boundary registry lifecycle (`BeginStep`/`EndStep`, `Prepare`, `AbortPrepare`, `Switch`, `Commit`, `Rollback`), plus in-place unbounded Verus proofs directly on the shipped `crates/core/src/handles.rs` and `crates/core/src/registry.rs` (no duplicate copy under `verus/`). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Registry.tla`: registry tables and generations (`regTable`, `usedRegs`, `retiredRegs`, `removedEntries`, `servingReg`, `prevReg`, `trialReg`, `updatePhase`), step boundaries and active calls (`stepActive`, `stepReg`, `stepCallRegs`, `stepDispatches`, `inCall`, `callTarget`), and per-instance handle tables (`htable`, `lastReach`). Ten hazards switched on by name in `Hazards`: `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck`, `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate`, `MidStepSwitch`, `CallRemoved`, `UnregisterWipeAll`. `RegistryTrace.tla`: trace-alignment harness checking JSONL runs of `uniserve-core` (`Registry`, `Binding`, `Handles`) as behaviours of `Registry` |
| `properties/` | `RegistrySafety.tla`: R1 (`R1_LentBound`, `R1_ReachValid`), R2 (`R2_WriteAccess`, `R2_NoAlias`, `R2_ExclusiveWriter`, `R2_SharedReadOnly`), R3 (`R3_StepSingleRegistry`), R4 (`R4_NoRemovedCall`), and R5 (`R5_UnregisterFallback`); `RegistryLiveness.tla`: `CallEnds`, `StepEnds`, `TrialDecides`, `PrepareCompletes` under `FairSpec`; `RegistryWitness.tla`: 11 reachability witnesses; `properties.toml` |
| `proof/` | `RegistryInductive.tla` (`IndInv`, `Design`, `Sizes`), `RegistryProof.tla` (`FiniteMax`, `BestPathProp`, `BestPathUnique`, `PopTopProps`, initiation, safety implication), `RegistryStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => R5_UnregisterFallback`) |
| `scripts/` | `tlc.sh`, `prove.sh`, `verus.sh` (verifies shipped `crates/core/src/{handles,registry}.rs` in place), `suite.sh` (`design`, `hazards`, `witnesses`, `liveness`, `verus`, `trace`, `bidirectional`, `rust-hazards`), `trace.py`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| R1 | A call reaches an object only through a handle lent to that instance for a call not yet returned (including derived views), or owned by that instance and not yet released | Proved (TLAPS + in-place Verus on `crates/core/src/handles.rs`) |
| R2 | An object is written only through a handle carrying `Access::Write` (never a shared read-only object), at most one call/instance holds a write handle to it at a time, and no single call aliases a write handle | Proved (TLAPS + in-place Verus on `crates/core/src/handles.rs`) |
| R3 | Every call within a step resolves in the same registry | Proved (TLAPS + in-place Verus on `crates/core/src/registry.rs`) |
| R4 | After a rollback or `unregister`, no call reaches the removed implementation | Proved (TLAPS + in-place Verus on `crates/core/src/registry.rs`) |
| R5 | Any key that resolved before `unregister` still resolves afterward, unless the removed registration covered nothing | Proved (TLAPS + in-place Verus on `crates/core/src/registry.rs`) |
| Liveness | Active calls return (`CallEnds`); under `QuiescentCalls` and strong fairness of step/update boundaries, steps end (`StepEnds`) and prepares/trials decide (`PrepareCompletes`, `TrialDecides`) | Checked (TLC, no symmetry) |

| Configuration | What it searches |
| --- | --- |
| `MC_Handles` | Two instances, two objects (one read-only shared, one writable), two interfaces, two handles, one path/generation: handle lifecycle, `derive`, `downgrade`, `release`, `end_call`, exclusive writers, and 1-arg/2-arg `BaseCall` aliasing |
| `MC_Hierarchy` | Three hierarchical paths (`op`, `op/prefill`, `op/decode`), three registry generations, stack bound 2: `Prepare`, `Register`, `AbortPrepare`, `Switch`, `Commit`, `Rollback`, `Unregister`, and same-path/parent-path fallback |
| `MC_Combined` | Two instances, two objects, two handles, two hierarchical paths (`op`, `op/a`), two generations, stack bound 2: full interaction of handle tables, multi-instance calls, step boundaries, updates, and `unregister` |
| `MC_LivenessHandles`, `MC_LivenessHierarchy`, `MC_LivenessCombined` | Symmetry-free liveness checks under `FairSpec` covering 2-handle/2-interface calls, hierarchical update/unregister cycles, and 2-instance concurrent calls with updates |

## Running the checks

```bash
tools/verification/registry/scripts/verus.sh                     # in-place Verus proof of crates/core/src/{handles,registry}.rs
tools/verification/registry/scripts/prove.sh                     # TLAPS proof (561 obligations)
tools/verification/registry/scripts/suite.sh                     # design, hazards, witnesses, liveness, verus, trace, bidirectional, rust-hazards
tools/verification/registry/scripts/suite.sh hazards witnesses liveness verus bidirectional rust-hazards
tools/verification/registry/scripts/trace.py                     # export & TLC-check uniserve-core traces (pos + neg)
tools/verification/registry/scripts/tlc.sh MC_Handles            # one configuration
HAZARDS=DeriveOwned tools/verification/registry/scripts/tlc.sh MC_Handles
```

TLC uses `tla2tools.jar` under JDK 21, TLAPS uses `tlapm` with `z3-capped.sh` from `TLA_TOOLS` (default `/workspace/dev/tools/tla`), and Verus uses `/workspace/dev/tools/verus/verus-arm64-linux/verus` (`0.2026.11.22`, Rust `1.100.0`). Logs and temporary state directories live under `artifacts/verification/registry/` and working state directories are removed on completion.

## What is established

- **Proved in place (Verus, unbounded table size up to `u32::MAX`, zero `assume`/`admit`/`external_body`/`unsafe`/`serde`):** the shipped `crates/core/src/handles.rs` (46 verified, 0 errors) and `crates/core/src/registry.rs` (78 verified, 0 errors) — **124 verified, 0 errors** directly on the shipped crate (`tools/verification/registry/verus/` deleted; `log.md` entry 5):
  - 1-to-1 `spec fn` actions matching `Registry.tla` (`spec_lend`, `spec_adopt`, `spec_derive`, `spec_downgrade`, `spec_release`, `spec_end_call`, `spec_base_call1`, `spec_base_call2`, `spec_prepare`, `spec_register`, `spec_abort_prepare`, `spec_switch`, `spec_commit`, `spec_rollback`, `spec_unregister`, `spec_begin_step`, `spec_end_step`, `spec_invoke`).
  - Bidirectional `slots`/`free`/`lent` structural consistency (`wf`), duplicate-free `free` and `lent`, exact cardinality `len() == view_map().dom().len()`, plus R1 (`r1_lent_bound`, `r1_reach_valid`), R2 (`r2_write_access`, `r2_no_alias`, `r2_exclusive_writer`, `r2_shared_read_only`), R3 (`r3_step_single_registry`), R4 (`r4_no_removed_call`), and R5 (`r5_unregister_fallback`) proved inductively and refined by every executable method.
- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`IsFiniteSet(Paths)`, acyclic prefix-chain `Covers`/`Depth`, distinct `NONE`):** `Spec => []IndInv`, `Spec => []Safety` (R1–R4), and `Spec => R5_UnregisterFallback` (R5) across `RegistryProof` (118 obligations) and `RegistryStep` (443 obligations) — **561 obligations proved, 0 failed** (`log.md` entry 3).
- **Checked (TLC, safety with symmetry):** `IndInv`, R1–R4, R5, and `ASSUME Sizes` hold exhaustively in `MC_Handles` (118,706 distinct states), `MC_Hierarchy` (3,131,219), and `MC_Combined` (29,975,554) (`log.md` entry 2).
- **Checked (TLC, liveness without symmetry):** `CallEnds` (unconditional under `WF(EndCall)`), `StepEnds`, `TrialDecides`, and `PrepareCompletes` (under `QuiescentCalls` and `SF` on `EndStep`, `Commit \/ Rollback`, `Switch \/ AbortPrepare`) hold in `MC_LivenessHierarchy` (3,206 distinct states), `MC_LivenessHandles` (4,508), and `MC_LivenessCombined` (30,684) (`log.md` entry 2).
- **Each guard is needed (dual-side, TLA+ and shipped Rust):** all 10 hazards violate their target properties on **both** the TLA+ side (`suite.sh hazards`) and the shipped Rust side (`suite.sh rust-hazards` mutating `crates/core/src/{handles,registry}.rs` in temporary copies): `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck` violate R1; `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate` violate R2; `MidStepSwitch` violates R3; `CallRemoved` violates R4; `UnregisterWipeAll` violates R5 (`log.md` entry 5).
- **Not vacuous:** all 11 reachability witnesses are violated, including lent view derivation (`NoDeriveLent`), `end_call` cleanup (`NoEndCallCleaned`), `downgrade` (`NoDowngrade`), `commit`/`rollback` (`NoCommit`, `NoRollback`), and both same-path and parent-path `unregister` fallback (`NoUnregFallbackSame`, `NoUnregFallbackParent`).
- **Bidirectional implementation cross-check (`suite.sh trace bidirectional`):**
  - **Rust → TLC (`crates/core/tests/trace_alignment.rs` + `model/RegistryTrace.tla` + `scripts/trace.py`):** 3/3 positive traces (104 steps) accepted by TLC and 5/5 tampered negative traces rejected at the exact violated step (`log.md` entry 4).
  - **TLC → Rust (`tools/verification/tlc_drive.py registry`):** genuine TLC `-simulate` behaviours across `MC_Handles` (25 traces, 851 steps, 12 actions), `MC_Hierarchy` (25 traces, 857 steps, 17 actions), and `MC_Combined` (30 traces, 1,167 steps, 18/18 actions) drive the shipped `Handles`, `Registry`, and `Binding` with **0 output or state mismatches** across 2,875 steps (`log.md` entry 5).
- **Scope:** safety (`R1`–`R5`) is proved unbounded in both TLAPS and in-place Verus directly on `crates/core/src/{handles,registry}.rs`, liveness is checked by TLC without symmetry, and both directions of TLA+ ↔ Rust cross-checking plus dual-side hazards run in `suite.sh`.
