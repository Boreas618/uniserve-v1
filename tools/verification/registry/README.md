# The Registry machine design model and Verus handle-table proof

The formal verification of the engine's handle tables and registry ([Model packages](../../../docs/architecture.md#model-packages); `Registry` and `Handles<T>`, in the engine): per-instance handle tables (`lend` of an object's bytes with an access and a term, `derive` of a view within its source's bytes and access, `downgrade`, `check`/`borrow`, `release`, `end_call`), hierarchical path registration (`register` while preparing, longest-prefix `resolve`, stack-popping `unregister` falling back to covered registrations), and step-boundary registry lifecycle (`BeginStep`/`EndStep`, `Prepare`, `AbortPrepare`, `Switch`, `Commit`, `Rollback`), plus in-place unbounded Verus proofs directly on the shipped `core/src/handles.rs` and `core/src/registry.rs` (no duplicate copy under `verus/`). Not modelled: the reborrowing of an argument to another instance's call (`reborrow`/`inherit`, `nest`/`unnest`), `take`, `rebind`, `replace_object`, `downgrade_owned`, and the slot generations that tell a stale handle from one that never named anything. Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Registry.tla`: registry tables and generations (`regTable`, `usedRegs`, `retiredRegs`, `removedEntries`, `servingReg`, `prevReg`, `trialReg`, `updatePhase`), step boundaries and active calls (`stepActive`, `stepReg`, `stepCallRegs`, `stepDispatches`, `inCall`, `callTarget`), and per-instance handle tables (`htable`: object, interface, extent, access, term; `lastReach`). Eleven hazards switched on by name in `Hazards`: `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck`, `DeriveOutOfRange`, `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate`, `MidStepSwitch`, `CallRemoved`, `UnregisterWipeAll`. `RegistryTrace.tla`: trace-alignment harness checking JSONL runs of `evoserve-core` (`Registry`, `Binding`, `Handles`) as behaviours of `Registry` |
| `properties/` | `RegistrySafety.tla`: R1 (`R1_LentBound`, `R1_ExtentWithin`, `R1_ReachValid`), R2 (`R2_WriteAccess`, `R2_NoAlias`, `R2_ExclusiveWriter`, `R2_SharedReadOnly`), R3 (`R3_StepSingleRegistry`), R4 (`R4_NoRemovedCall`), and R5 (`R5_UnregisterFallback`); `RegistryLiveness.tla`: `CallEnds`, `StepEnds`, `TrialDecides`, `PrepareCompletes` under `FairSpec`; `RegistryWitness.tla`: 11 reachability witnesses; `properties.toml` |
| `proof/` | `RegistryInductive.tla` (`IndInv`, `Design`, `Sizes`), `RegistryProof.tla` (`FiniteMax`, `BestPathProp`, `BestPathUnique`, `PopTopProps`, initiation, safety implication), `RegistryStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => R5_UnregisterFallback`) |
| `scripts/` | `tlc.sh`, `prove.sh`, `verus.sh` (verifies shipped `core/src/{handles,registry}.rs` and `core/src/{handles,registry}/` in place), `suite.sh` (`design`, `hazards`, `witnesses`, `liveness`, `verus`, `trace`, `bidirectional`, `rust-hazards`), `trace.py`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| R1 | A call reaches an object only through a handle lent to that instance for a call not yet returned (including derived views), or lent to it until it ends (`Term::Mount`) and not yet released; every handle names only bytes its object has (a view's within its source's) | Proved (TLAPS; `core/src/handles.rs` proves `end_call`, `release`, `check` and `derive` in place with Verus) |
| R2 | An object is written only through a handle carrying `Access::Write` (never a shared read-only object), at most one call/instance holds a write handle to it at a time, and no single call aliases a write handle | Proved (TLAPS; `core/src/handles.rs` proves `check`, `borrow` and `derive`'s access in place with Verus; exclusive and shared-read-only lending are the base's obligation, `Lend`'s guard) |
| R3 | Every call within a step resolves in the same registry | Proved (TLAPS + in-place Verus on `core/src/registry.rs`) |
| R4 | After a rollback or `unregister`, no call reaches the removed implementation | Proved (TLAPS + in-place Verus on `core/src/registry.rs`) |
| R5 | Any key that resolved before `unregister` still resolves afterward, unless the removed registration covered nothing | Proved (TLAPS + in-place Verus on `core/src/registry.rs`) |
| Liveness | Active calls return (`CallEnds`); under `QuiescentCalls` and strong fairness of step/update boundaries, steps end (`StepEnds`) and prepares/trials decide (`PrepareCompletes`, `TrialDecides`) | Checked (TLC, no symmetry) |

| Configuration | What it searches |
| --- | --- |
| `MC_Handles` | Two instances, two objects (one read-only shared of two bytes, one writable of one byte), two interfaces, two handles, three extents, one path/generation: handle lifecycle, both terms, `derive` of narrower views, `downgrade`, `release`, `end_call`, exclusive writers, and 1-arg/2-arg `BaseCall` aliasing |
| `MC_Hierarchy` | Three hierarchical paths (`op`, `op/prefill`, `op/decode`), three registry generations, stack bound 2: `Prepare`, `Register`, `AbortPrepare`, `Switch`, `Commit`, `Rollback`, `Unregister`, and same-path/parent-path fallback |
| `MC_Combined` | Two instances, two objects, two handles, two hierarchical paths (`op`, `op/a`), two generations, stack bound 2: full interaction of handle tables, multi-instance calls, step boundaries, updates, and `unregister` |
| `MC_LivenessHandles`, `MC_LivenessHierarchy`, `MC_LivenessCombined` | Symmetry-free liveness checks under `FairSpec` covering 2-handle/2-interface calls, hierarchical update/unregister cycles, and 2-instance concurrent calls with updates |

## Running the checks

```bash
tools/verification/registry/scripts/verus.sh                     # in-place Verus proof of core/src/{handles,registry}.rs and core/src/{handles,registry}/
tools/verification/registry/scripts/prove.sh                     # TLAPS proof (562 obligations)
tools/verification/registry/scripts/suite.sh                     # design, hazards, witnesses, liveness, verus, trace, bidirectional, rust-hazards
tools/verification/registry/scripts/suite.sh hazards witnesses liveness verus bidirectional rust-hazards
tools/verification/registry/scripts/trace.py                     # export & TLC-check evoserve-core traces (pos + neg)
tools/verification/registry/scripts/tlc.sh MC_Handles            # one configuration
HAZARDS=DeriveOwned tools/verification/registry/scripts/tlc.sh MC_Handles
```

The tools, their discovery and the options of `tlc.sh`, `prove.sh` and `verus.sh` are those of [Running the checks](../README.md#running-the-checks) (Verus `0.2026.11.22`, Rust `1.100.0`); TLC's output and Verus's log go to `artifacts/verification/registry/`.

## What is established

- **Proved in place (Verus, zero `assume`/`admit`/`external_body`/`unsafe`):** `verus.sh` verifies the modules `handles` and `registry` of the shipped crate, **152 verified, 0 errors** (`log.md` entry 6):
  - `core/src/registry/spec.rs`: 1-to-1 `spec fn` actions matching `Registry.tla`'s registry and step actions (`spec_prepare`, `spec_register`, `spec_abort_prepare`, `spec_switch`, `spec_commit`, `spec_rollback`, `spec_unregister`, `spec_begin_step`, `spec_end_step`, `spec_invoke`, `spec_reg_end_call`), with R3 (`r3_step_single_registry`), R4 (`r4_no_removed_call`) and R5 (`r5_unregister_fallback`) proved inductively and refined by every executable method.
  - `core/src/handles.rs`: the table's representation invariant (`wf`: slots, generations, free list, lent list, loans) and every operation's contract, among them what R1 and R2 need of one table: `end_call` ends every `Term::Call` handle and keeps every other, `release` gives back only a `Term::Mount` handle, `check` and `check_mut` grant `Access::Write` only through a handle that writes, `borrow` refuses a written alias, and `derive`'s view lies within its source's extent and access. `handles::refinement` (verified with the whole crate by `tools/verification/scripts/verus_core.sh`, 3,915 verified, 0 errors) proves every operation a sequence of the ledger's steps and, from the ledger's theorems, `theorem_handles_isolation` and `theorem_handles_reclamation`. The guards across instances of R2 (`R2_ExclusiveWriter`, `R2_SharedReadOnly`) are the base's obligations when it lends (`Lend`'s guards), not properties of one table.
- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`IsFiniteSet(Paths)`, acyclic prefix-chain `Covers`/`Depth`, `Extents` of naturals, distinct `NONE`):** `Spec => []IndInv`, `Spec => []Safety` (R1–R4), and `Spec => R5_UnregisterFallback` (R5) across `RegistryProof` (118 obligations) and `RegistryStep` (444 obligations) — **562 obligations proved, 0 failed** (`log.md` entry 6).
- **Checked (TLC, safety with symmetry):** `IndInv`, R1–R4, R5, and `ASSUME Sizes` hold exhaustively in `MC_Handles` (1,110,959 distinct states), `MC_Hierarchy` (3,131,219), and `MC_Combined` (30,640,438) (`log.md` entry 6).
- **Checked (TLC, liveness without symmetry):** `CallEnds` (unconditional under `WF(EndCall)`), `StepEnds`, `TrialDecides`, and `PrepareCompletes` (under `QuiescentCalls` and `SF` on `EndStep`, `Commit \/ Rollback`, `Switch \/ AbortPrepare`) hold in `MC_LivenessHierarchy` (3,206 distinct states), `MC_LivenessHandles` (14,302), and `MC_LivenessCombined` (30,684) (`log.md` entry 6).
- **Each guard is needed (dual-side, TLA+ and shipped Rust):** all 11 hazards violate their target properties on **both** the TLA+ side (`suite.sh hazards`) and the shipped Rust side (`suite.sh rust-hazards` mutating `core/src/{handles,registry}.rs` in temporary copies): `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck`, `DeriveOutOfRange` violate R1; `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate` violate R2; `MidStepSwitch` violates R3; `CallRemoved` violates R4; `UnregisterWipeAll` violates R5 (`log.md` entry 6).
- **Not vacuous:** all 11 reachability witnesses are violated, including lent view derivation (`NoDeriveLent`), `end_call` cleanup (`NoEndCallCleaned`), `downgrade` (`NoDowngrade`), `commit`/`rollback` (`NoCommit`, `NoRollback`), and both same-path and parent-path `unregister` fallback (`NoUnregFallbackSame`, `NoUnregFallbackParent`).
- **Bidirectional implementation cross-check (`suite.sh trace bidirectional`):**
  - **Rust → TLC (`core/tests/trace_alignment.rs` + `model/RegistryTrace.tla` + `scripts/trace.py`):** 3/3 positive traces (107 steps, every entry's object, interface, extent, access and term compared) accepted by TLC, including `derive` refused for an extent beyond its source's and for an access its source lacks, and 5/5 tampered negative traces rejected at the exact violated step (`log.md` entry 6).
  - **TLC → Rust (`tools/verification/tlc_drive.py registry`):** genuine TLC `-simulate` behaviours across `MC_Handles` (25 traces, 843 steps, 11 actions), `MC_Hierarchy` (25 traces, 840 steps, 16 actions), and `MC_Combined` (30 traces, 1,156 steps, 17/17 actions) drive the shipped `Handles`, `Registry`, and `Binding` with **0 output or state mismatches** across 2,839 steps (`log.md` entry 6).
- **Scope:** safety (`R1`–`R5`) is proved unbounded in TLAPS, the registry's R3–R5 and the table contracts R1 and R2 rest on in place in Verus on `core/src/{handles,registry}.rs`, liveness is checked by TLC without symmetry, and both directions of TLA+ ↔ Rust cross-checking plus dual-side hazards run in `suite.sh`.
