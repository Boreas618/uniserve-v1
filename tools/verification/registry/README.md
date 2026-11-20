# The Registry machine design model and Verus handle-table proof

The formal verification of `specs/core.md` §3.1, §4.3, and §6.2 (`Registry` and `Handles<T>`, in the engine): per-instance handle tables (`lend`, `adopt`, `derive`, `downgrade`, `check`/`borrow`, `release`, `end_call`), hierarchical path registration (`register` while preparing, longest-prefix `resolve`, stack-popping `unregister` falling back to covered registrations), and step-boundary registry lifecycle (`BeginStep`/`EndStep`, `Prepare`, `AbortPrepare`, `Switch`, `Commit`, `Rollback`), plus an unbounded Verus code proof of `Handles<T>` isomorphic to `specs/core/src/handles.rs`. Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Registry.tla`: registry tables and generations (`regTable`, `usedRegs`, `retiredRegs`, `removedEntries`, `servingReg`, `prevReg`, `trialReg`, `updatePhase`), step boundaries and active calls (`stepActive`, `stepReg`, `stepCallRegs`, `stepDispatches`, `inCall`, `callTarget`), and per-instance handle tables (`htable`, `lastReach`). Ten hazards switched on by name in `Hazards`: `NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck`, `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate`, `MidStepSwitch`, `CallRemoved`, `UnregisterWipeAll` |
| `properties/` | `RegistrySafety.tla`: R1 (`R1_LentBound`, `R1_ReachValid`), R2 (`R2_WriteAccess`, `R2_NoAlias`, `R2_ExclusiveWriter`, `R2_SharedReadOnly`), R3 (`R3_StepSingleRegistry`), R4 (`R4_NoRemovedCall`), and R5 (`R5_UnregisterFallback`); `RegistryLiveness.tla`: `CallEnds`, `StepEnds`, `TrialDecides`, `PrepareCompletes` under `FairSpec`; `RegistryWitness.tla`: 11 reachability witnesses; `properties.toml` |
| `proof/` | `RegistryInductive.tla` (`IndInv`, `Design`, `Sizes`), `RegistryProof.tla` (`FiniteMax`, `BestPathProp`, `BestPathUnique`, `PopTopProps`, initiation, safety implication), `RegistryStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => R5_UnregisterFallback`) |
| `verus/` | `handles.rs`: unbounded Verus proof of `Handles<T>` (`new`, `lend`, `adopt`, `derive`, `downgrade`, `check`, `borrow`, `release`, `end_call`, `len`, `is_empty`), isomorphic to `specs/core/src/handles.rs` |
| `configs/` | Safety configs (`MC_Handles`, `MC_Hierarchy`, `MC_Combined`) and symmetry-free liveness configs (`MC_LivenessHandles`, `MC_LivenessHierarchy`, `MC_LivenessCombined`) |
| `scripts/` | `tlc.sh`, `prove.sh`, `verus.sh`, `suite.sh`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| R1 | A call reaches an object only through a handle lent to that instance for a call not yet returned (including derived views), or owned by that instance and not yet released | Proved (TLAPS + Verus `Handles<T>`) |
| R2 | An object is written only through a handle carrying `Access::Write` (never a shared read-only object), at most one call/instance holds a write handle to it at a time, and no single call aliases a write handle | Proved (TLAPS + Verus `Handles<T>`) |
| R3 | Every call within a step resolves in the same registry | Proved (TLAPS) |
| R4 | After a rollback or `unregister`, no call reaches the removed implementation | Proved (TLAPS) |
| R5 | Any key that resolved before `unregister` still resolves afterward, unless the removed registration covered nothing | Proved (TLAPS) |
| Liveness | Active calls return (`CallEnds`); under `QuiescentCalls` and strong fairness of step/update boundaries, steps end (`StepEnds`) and prepares/trials decide (`PrepareCompletes`, `TrialDecides`) | Checked (TLC, no symmetry) |

| Configuration | What it searches |
| --- | --- |
| `MC_Handles` | Two instances, two objects (one read-only shared, one writable), two interfaces, two handles, one path/generation: handle lifecycle, `derive`, `downgrade`, `release`, `end_call`, exclusive writers, and 1-arg/2-arg `BaseCall` aliasing |
| `MC_Hierarchy` | Three hierarchical paths (`op`, `op/prefill`, `op/decode`), three registry generations, stack bound 2: `Prepare`, `Register`, `AbortPrepare`, `Switch`, `Commit`, `Rollback`, `Unregister`, and same-path/parent-path fallback |
| `MC_Combined` | Two instances, two objects, two handles, two hierarchical paths (`op`, `op/a`), two generations, stack bound 2: full interaction of handle tables, multi-instance calls, step boundaries, updates, and `unregister` |
| `MC_LivenessHandles`, `MC_LivenessHierarchy`, `MC_LivenessCombined` | Symmetry-free liveness checks under `FairSpec` covering 2-handle/2-interface calls, hierarchical update/unregister cycles, and 2-instance concurrent calls with updates |

## Running the checks

```bash
tools/verification/registry/scripts/verus.sh                     # unbounded Verus proof of Handles<T>
tools/verification/registry/scripts/prove.sh                     # TLAPS proof (561 obligations)
tools/verification/registry/scripts/suite.sh                     # design, hazards, witnesses, liveness, verus
tools/verification/registry/scripts/suite.sh hazards witnesses liveness verus   # quick checks (~1 min)
tools/verification/registry/scripts/tlc.sh MC_Handles            # one configuration
HAZARDS=DeriveOwned tools/verification/registry/scripts/tlc.sh MC_Handles
```

TLC uses `tla2tools.jar` under JDK 21, TLAPS uses `tlapm` with `z3-capped.sh` from `TLA_TOOLS` (default `/workspace/dev/tools/tla`), and Verus uses `/workspace/dev/tools/verus/verus-arm64-linux/verus` (`0.2026.11.22`, Rust `1.100.0`). Logs and temporary state directories live under `artifacts/verification/registry/` and working state directories are removed on completion.

## What is established

- **Proved (Verus, unbounded table size up to `u32::MAX`):** `verus/handles.rs` verifies all 25 functions and proof lemmas (`verification results:: 25 verified, 0 errors`, 0 `assume`, 0 `admit`; `log.md` entry 1):
  - Bidirectional `slots`/`free`/`lent` structural consistency (`wf`), duplicate-free `free` and `lent`, exact cardinality `len() == view_map().dom().len()` without underflow.
  - R1: `0` never resolves; `check` succeeds iff handle is live in `view_map()` with matching interface and access; `end_call` removes every `Hold::Lent` handle (including derived views) and preserves every `Hold::Owned` handle unchanged; `release` removes only `Hold::Owned` handles.
  - R2: write checks require `Access::Write` (`Access::Read` fails with `Fault::ReadOnly`); `borrow` returns `Ok(())` iff every argument passes `check_spec` and no handle is aliased when either argument requests `Access::Write` (else `Fault::Aliased`).
  - `derive` preserves interface and `hold` and never escalates access; `downgrade` permanently sets `Access::Read` while preserving object, interface, and `hold`.
- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`IsFiniteSet(Paths)`, acyclic prefix-chain `Covers`/`Depth`, distinct `NONE`):** `Spec => []IndInv`, `Spec => []Safety` (R1–R4), and `Spec => R5_UnregisterFallback` (R5) across `RegistryProof` (118 obligations) and `RegistryStep` (443 obligations) — **561 obligations proved, 0 failed** (`log.md` entry 3).
- **Checked (TLC, safety with symmetry):** `IndInv`, R1–R4, R5, and `ASSUME Sizes` hold exhaustively in `MC_Handles` (118,706 distinct states), `MC_Hierarchy` (3,131,219), and `MC_Combined` (29,975,554) (`log.md` entry 2).
- **Checked (TLC, liveness without symmetry):** `CallEnds` (unconditional under `WF(EndCall)`), `StepEnds`, `TrialDecides`, and `PrepareCompletes` (under `QuiescentCalls` and `SF` on `EndStep`, `Commit \/ Rollback`, `Switch \/ AbortPrepare`) hold in `MC_LivenessHierarchy` (3,206 distinct states), `MC_LivenessHandles` (4,508), and `MC_LivenessCombined` (30,684) (`log.md` entry 2).
- **Each guard is needed:** all 10 hazards violate their target properties (`NoEndCallClean`, `DeriveOwned`, `SkipHandleCheck` violate R1; `SkipAccessCheck`, `SkipAliasCheck`, `DoubleWriteLend`, `DeriveEscalate` violate R2; `MidStepSwitch` violates R3; `CallRemoved` violates R4; `UnregisterWipeAll` violates R5).
- **Not vacuous:** all 11 reachability witnesses are violated, including lent view derivation (`NoDeriveLent`), `end_call` cleanup (`NoEndCallCleaned`), `downgrade` (`NoDowngrade`), `commit`/`rollback` (`NoCommit`, `NoRollback`), and both same-path and parent-path `unregister` fallback (`NoUnregFallbackSame`, `NoUnregFallbackParent`).
- **Not established:** liveness is checked by TLC rather than proved by TLAPS; trace alignment of the full `Registry` crate against `Registry.tla` is deferred to C1 integration.
