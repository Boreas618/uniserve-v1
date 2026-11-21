# The context layer's design model

The model of the context layer of `specs/design.md` §6.2 to §6.4: the operations the base performs on the contexts a model declares, stated as actions over the blocks of the buffer pool, with the properties a declaration promises. It was written and checked before the layer was built (`specs/design.md` §10.4, §14.3 F12). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Contexts.tla`: requests with their records, the contexts a model declares (`append` or `overwrite`, with `window` and `content`), and the base's operations on them: `Admit` (map by key, the deepest position every context reaches; an overwritten value copied from its snapshot), `Pick` (reserve private positions for a step's bound past the committed positions and every step in flight; several steps of a request are in flight at once, in issue order), `Forward` (the device computes the oldest step that has not run from its progress: the record's tokens and past them its own proposals, writes the step's positions, and settles each overwritten value on the state after the positions that stood), `Commit` (the oldest step lands: record the tokens it committed, publish filled blocks, take a snapshot at the deepest boundary committed, drop what left a window, release what no step in flight still reserves), `Discard` (a request ends with steps in flight: none commits and every reservation is released), `Preempt` (`Victim::Request`), `Reclaim` (`Victim::Block`), `Fault` (the steps under way lost to a package's trap or a lost engine), `Replace` (a package replaced by one whose declaration changed) and `Move` (a request changes groups and its blocks, snapshots and overwritten values go with it). The buffer pool below is abstracted to its contract: a block is free, private or shared, lies in one group's memory, and each group holds a bounded number. Each hazard is behaviour that breaks one rule, switched on by its name in `Hazards`. `ContextsTrace.tla`: trace-alignment harness checking JSONL runs of `evoserve-core::Contexts` as behaviours of `Contexts` |
| `properties/` | `ContextSafety.tla`: `Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded` as invariants and `HandoffKeeps`, `FaultKeeps` as action properties; `ContextWitness.tla`: behaviours the design must reach, each stated as never happening so that TLC reports it; `properties.toml` lists them |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`) |
| `proof/` | Unbounded TLAPS safety proof under `Assumptions == Design /\ Sizes`: `ContextInductive.tla` (`IndInv`), `ContextProof.tla` (initiation `InitInv`, safety implication `InvSafe`, and shared arithmetic/set/sequence lemmas), `ContextStep1.tla` (`StepAdmit`, `StepPick`, `StepForward`), `ContextStep2.tla` (`StepCommit`), `ContextStep3.tla` (`ReleaseAllPreserves`, `StepPreempt`, `StepReplace`, `StepReclaim`, `StepFault`, `StepMove`), and `ContextStep.tla` (`Step`, `Invariant`, `Safe`, `HandoffSafe`, `FaultSafe`) |
| `scripts/` | `tlc.sh`, one TLC configuration; `suite.sh`, unified verification suite (`design`, `hazards`, `witnesses`, `verus`, `trace`, `bidirectional`, `rust-hazards`); `prove.sh`, all 5 TLAPS proof modules (using `z3-capped.sh`); `verus.sh`, in-place Verus verification of shipped `core/src/contexts/` (`tools/verification/context-layer/verus/` was deleted once the proof moved in place); `trace.py`, Rust→TLC trace alignment of `evoserve-core::Contexts`; `tlc_drive.py`, bidirectional TLC→Rust replay across all 6 design configs; `rust_hazards.py`, dual-side Rust hazard verification for baseline + all 11 hazards |
| `log.md` | Every run with its command, exact counts, log paths, and outcome |

| Property | States |
| --- | --- |
| `Coherent` | Every position a running request reads holds what its record names: an appended position the content of its prefix, or with `content` of its own input; an overwritten value the value after the record's committed tokens |
| `Retained` | A committed position of an appended context is never dropped while its request runs, unless its window passed it |
| `Keyed` | A shared block's content is a function of its key |
| `Snapshotted` | A snapshot is of a committed position |
| `Isolated` | A private block has one holder; a held block is in use in its request's group; a step writes only its own request's private blocks |
| `Bounded` | A group holds no more blocks than its memory |
| `HandoffKeeps` | A request that changes groups keeps every position it holds: it computes nothing again |
| `FaultKeeps` | A lost step costs a request only the positions it was given, unless it overwrote a value in place |
| `Reserved` | Every position past a running request's committed ones through the bound of its steps in flight lies in a private block of its own: a step's positions are covered whatever the steps before it commit, all its proposals standing included |
| `Published` | A shared block of a prefix or a snapshot holds positions some request committed: a step in flight publishes nothing |
| `Recorded` | A request's record grows only by tokens the model samples |
| `Released` | A request that is not running holds no step in flight and no private block |

| Hazard | The rule it breaks | Violates |
| --- | --- | --- |
| `CommitAll` | Commit keeps only the positions that stood | `Coherent` |
| `KeepLive` | An overwritten value returns to the last committed position | `Coherent` |
| `SnapshotDraft` | A snapshot is taken at a committed boundary | `Snapshotted` |
| `ReclaimHeld` | Only a block nobody holds is reclaimed | `Coherent` (also `Retained`) |
| `WindowEarly` | A window drops only positions it no longer reads | `Retained` |
| `MapDeepest` | A request starts from the deepest position every context reaches | `Coherent` |
| `FaultKeep` | A value a lost step overwrote is invalid | `Coherent` |
| `Versionless` | A key carries the version of the code that wrote the block | `Keyed` |
| `PreemptStep` | A request is preempted only at a step boundary | `Isolated` |
| `MoveAppended` | Every context travels with a request that changes groups | `HandoffKeeps` |
| `FaultReleases` | A lost step releases only what it invalidated | `FaultKeeps` |
| `ReserveLanded` | A step reserves its bound past every step in flight at its bound | `Reserved` |
| `DiscardKeeps` | A request that ends with steps in flight releases what they reserved | `Released` |

| Configuration | What it searches |
| --- | --- |
| `MC_Text` | Full attention: one appended context keyed by prefix; two requests whose prompts share a block; one draft a step, a lost step, a preemption, a change of declaration; five blocks |
| `MC_Hybrid` | Qwen3.6: one appended and one overwritten context; the same requests, drafts, a lost step and a preemption; six blocks |
| `MC_Window` | A sliding-window context (two positions) beside one declared `content`; two requests of different prefixes; a lost step and a preemption |
| `MC_Content` | One context declared `content` alone; two requests of different prefixes whose blocks share inputs |
| `MC_Handoff` | The hybrid declaration, one request, two groups, up to two changes of group, a lost step |
| `MC_Groups` | The hybrid declaration, two requests whose prompts share a block, each on a group of its own, one change of group: the blocks a request brings meet those the other published there |

## The model's actions in the tree

| Action | Where the tree performs it |
| --- | --- |
| `Admit` | The scheduler's admission: the deepest boundary every class accepts (`backends/engine/src/scheduler/kv/tables.rs`, `lookup`, `admission_requests`), its live block of each overwritten context, a private block of the context's class at `LIVE` in its table, and a recurrent state restored from the checkpoint its prefix ends at into it (`first_call_asks`, `restored`, `holds_state`, the batch's `StateCopy`) |
| `Pick` | The blocks of a call's positions at its bound (`next_call`, `first_call_asks`, `units_asked`), allocated by the buffer pool (`Allocate`), behind the calls in flight (`Request::pipelines`) |
| `Forward` | The runner's forward from the slot's progress on the device (`prepare_inputs`), over the slot's tables, the live block of each overwritten context settled on the state after the last accepted token (`backends/engine/src/runner/step/speculation.rs`, `columns::fill_state`) |
| `Commit` | The landing of a call's output (`update_decode`): `commit_filled` and `give_up_behind` (`commits.rs`), full blocks and the checkpoint the call kept within its landed tokens published under their keys, what left a window released, the call's rejected positions given back to the bound of the calls behind it |
| `Discard` | A request that finishes while calls are in flight: their outputs are dropped and its blocks released |
| `Preempt` | `Victim::Request`: the request ends as migratable and is submitted again with its tokens (`backends/engine/src/scheduler/schedule.rs`, `preempt`) |
| `Reclaim` | `Victim::Block`: a block of the shortage's blocks, evicted by key only while no request holds it (`Kv::blocks`, `Kv::victim`, `backends/engine/src/scheduler/kv/cache.rs`) |
| `Fault` | A scheduling policy that traps is instantiated again and its requests keep their blocks (`policy_failed`); a lost engine ends its requests as migratable, which resume from what they committed |
| `Replace` | A generation or an epoch whose layout differs: its requests look their prefix up by the new keys (`sdk/storage/src/key.rs` roots a key at the weights' and layout's seed) |
| `Move` | The handoff: `Lend` of the prefill's owner, `Import` of its pages and of its state's checkpoint into the decode's owner (`backends/engine/src/scheduler/kv/handoff.rs`, `backends/storage-server/src/sessions/imports.rs`) |

## Running the checks

```bash
# Full verification suite (design + hazards + witnesses + verus + trace + bidirectional + rust-hazards)
TLC_WORKERS=12 TLC_HEAP=24g tools/verification/context-layer/scripts/suite.sh
tools/verification/context-layer/scripts/suite.sh bidirectional rust-hazards
tools/verification/context-layer/scripts/suite.sh hazards witnesses
tools/verification/context-layer/scripts/tlc.sh MC_Hybrid
HAZARDS=KeepLive tools/verification/context-layer/scripts/tlc.sh MC_Hybrid
ONLY="NoSnapshotHit" tools/verification/context-layer/scripts/tlc.sh MC_Hybrid

# TLAPS unbounded safety proofs (all 5 modules)
TLAPS_THREADS=8 tools/verification/context-layer/scripts/prove.sh

# In-place Verus unbounded proof of shipped `core/src/contexts/`
tools/verification/context-layer/scripts/verus.sh

# Rust -> TLC trace alignment (export evoserve-core::Contexts traces + TLC check pos & neg)
tools/verification/context-layer/scripts/trace.py

# Bidirectional TLC -> Rust replay across all 6 design configs
tools/verification/context-layer/scripts/tlc_drive.py

# Dual-side Rust hazard checks (baseline + all 11 suite.sh hazards)
tools/verification/context-layer/scripts/rust_hazards.py
```

The TLA+ tools are TLC (`tla2tools.jar` 1.8.0) under JDK 21 and TLAPS (`tlapm`) in `TLA_TOOLS` (resolved via `$TLA_TOOLS` or `${EVOSERVE_TOOLS_DIR:-../tools}/tla`). `TLC_WORKERS` and `TLC_HEAP` set TLC's workers and Java heap; TLC logs go to `$TLC_LOGS` (default `artifacts/verification/context-layer/`) and state directories are removed on exit. `TLAPS_THREADS` sets `tlapm` worker threads; per-module proof logs are written to `tools/verification/context-layer/proof/<module>.log` with fingerprints cached in `proof/.tlacache/`. `verus.sh` runs Verus (`$VERUS` (or `verus` on `PATH`), `--num-threads "${VERUS_THREADS:-8}"`, `--verify-only-module contexts`) directly on shipped `core/src/lib.rs` (`core/src/contexts/`) and writes its log to `artifacts/verification/context-layer/verus-contexts.log`. Both `tlc_drive.py` and `rust_hazards.py` compile an isolated minimal `evoserve_core` crate (`collections`, `machine`, `contexts`) in a temporary directory with `rustc --edition=2024 -C panic=abort` against cached `vstd`/`verus_builtin`/`verus_builtin_macros` artifacts without touching workspace files or `target/`.

## What is established

Terms. **Proved (TLAPS):** mathematically proved for all parameter sizes satisfying `Assumptions == Design /\ Sizes` (unbounded requests, prompts, contexts, windows, blocks, groups, capacities, versions, and drafts). **Proved (Verus):** statically verified by SMT over unbounded pure-Rust state machine code (`#![forbid(unsafe_code)]`). **Checked (TLC):** no violation in a complete exhaustive search of a stated finite configuration. `log.md` holds each run's commands, counts, and log paths.

- **Proved (TLAPS, 5,672/5,672 obligations, 0 failed).** Under `Assumptions == Design /\ Sizes`, `Spec => []Safety` (`Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded`), `Spec => HandoffKeeps`, and `Spec => FaultKeeps` are proved across all 5 modules (`log.md` entry 7):
  - `proof/ContextProof.tla`: 641/641 obligations proved (`proof/ContextProof.log`)
  - `proof/ContextStep1.tla`: 1,678/1,678 obligations proved (`proof/ContextStep1.log`)
  - `proof/ContextStep2.tla`: 1,534/1,534 obligations proved (`proof/ContextStep2.log`)
  - `proof/ContextStep3.tla`: 1,628/1,628 obligations proved (`proof/ContextStep3.log`)
  - `proof/ContextStep.tla`: 191/191 obligations proved (`proof/ContextStep.log`)
- **Proved in place (Verus, 549 verified, 0 errors).** The standalone mirror directory `tools/verification/context-layer/verus/` was deleted; Verus now verifies the shipped `core/src/contexts/` (`Contexts` implementing `Machine`) directly in place via `scripts/verus.sh`, with zero escapes (`assume`, `admit`, `external_body`), zero `unsafe`, and zero `serde`. It encodes 1-to-1 TLA+ action `spec fn`s matching `model/Contexts.tla` across all operations (`try_new`, `add_request`, `admit`, `pick`, `forward`, `commit`, `preempt`, `reclaim`, `fault`, `replace`, `move_group`, plus `Machine::take` / `Machine::next`), proving unbounded inductive invariant preservation (`wf()`), C1–C6 safety (`coherent`, `retained`, `keyed`, `snapshotted`, `isolated`, `bounded`), C7 (`spec_handoff_keeps`), and C8 (`spec_fault_keeps`) (`log.md` entry 9).
- **Checked (TLC, 31/31 `ok`).** Every invariant and both action properties hold in `MC_Text` (7,473,612 generated / 1,340,658 distinct states), `MC_Hybrid` (3,443,699 / 729,773), `MC_Groups` (321,535 / 58,727), `MC_Window` (361,449 / 41,125), `MC_Handoff` (31,518 / 9,636), and `MC_Content` (2,254 / 622), with all 11 hazards violating their stated property and all 14 witnesses reached (`log.md` entries 6 and 7; `artifacts/verification/context-layer/suite/suite.txt`, `artifacts/verification/context-layer/suite-hw.txt`).
- **Rust → TLC trace alignment (`core/tests/trace_alignment.rs` + `model/ContextsTrace.tla` + `scripts/trace.py`):** real `evoserve-core::Contexts` runs are exported as JSONL traces and checked step-by-step by TLC against unmodified `Contexts.tla` actions (`Hazards = {}`, `TypeOK`, `Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded`, `HandoffKeeps`, `FaultKeeps`, and postcondition `TraceAccepted`). All **4/4 positive traces (76 steps)** are accepted (`pos_text_drafts_preempt_replace_fault` 26 steps, `pos_hybrid_snapshots_fault` 20 steps, `pos_window_and_content` 15 steps, `pos_multi_group_handoff` 15 steps), and all **5/5 tampered negative traces** are explicitly rejected by TLC (`neg_window_early_drop` step 4, `neg_reclaim_held` step 9, `neg_fault_keep_overwritten` step 10, `neg_commit_rejected_draft` step 12, `neg_move_drops_progress` step 12). Trace alignment surfaced and resolved two real divergences in `core/src/contexts/::commit` (`r2` truncation at `max_len` and pre-commit `lookup` planning, now matching `Contexts.tla`). Summary and TLC logs: `artifacts/verification/context-layer/trace-alignment/` (`log.md` entry 8).
- **Bidirectional TLC → Rust replay (`scripts/tlc_drive.py`, 6/6 configs `ok`, 180 traces, 3,908 steps, 0 mismatches):** genuine TLC `-simulate` behaviours (`30 traces × depth 35` per config) across all 6 design configs drive shipped `core/src/contexts/` step-by-step through `Machine::take` / `drain`, checking item-for-item `Vec<Output>` agreement, full post-state agreement (requests, tables, live blocks, steps, block states/groups/keys/slot `bval`, `ver`, `ever`), `Contexts::check().is_ok()`, and C1–C8 at every step (`log.md` entry 9):
  - `MC_Content`: 30 traces, 527 steps, 5 actions (`Admit,Commit,Forward,Pick,Reclaim`), 0 mismatches
  - `MC_Groups`: 30 traces, 675 steps, 6 actions (`Admit,Commit,Forward,Move,Pick,Reclaim`), 0 mismatches
  - `MC_Handoff`: 30 traces, 372 steps, 7 actions (`Admit,Commit,Fault,Forward,Move,Pick,Reclaim`), 0 mismatches
  - `MC_Hybrid`: 30 traces, 710 steps, 7 actions (`Admit,Commit,Fault,Forward,Pick,Preempt,Reclaim`), 0 mismatches
  - `MC_Text`: 30 traces, 695 steps, 8 actions (`Admit,Commit,Fault,Forward,Pick,Preempt,Reclaim,Replace`), 0 mismatches
  - `MC_Window`: 30 traces, 929 steps, 7 actions (`Admit,Commit,Fault,Forward,Pick,Preempt,Reclaim`), 0 mismatches
- **Dual-side Rust hazards (`scripts/rust_hazards.py`, baseline + 11/11 hazards `ok`):** unmutated shipped `core/src/contexts/` passes all 8 C1–C8 workloads and Verus baseline (`Contexts::commit_install_running`, 0 errors), with the sibling engine guard in `backends/engine/src/runner/step/speculation.rs` verified verbatim; every one of the 11 surgical guard mutations (`count == 1`) breaks its stated property (`CommitAll` → `Coherent`, `KeepLive` → `Coherent` via both Verus rejection on `Contexts::commit_install_running` and coupled runtime counterexample, `SnapshotDraft` → `Snapshotted`, `ReclaimHeld` → `Retained`, `WindowEarly` → `Retained`, `MapDeepest` → `Coherent`, `FaultKeep` → `Coherent`, `Versionless` → `Keyed`, `PreemptStep` → `Isolated`, `MoveAppended` → `HandoffKeeps`, `FaultReleases` → `FaultKeeps`) (`log.md` entry 9).
- **Abstracted.** The buffer pool is its contract: P1 to P3 of `tools/verification/buffer-pool` (one holder of a private block, a block committed only after the batch that wrote it, conservation of units) are what the model takes as atomic allocation, release and copy; the stamps, deferred work, tiers, regions, trial and the transfer of a move are that model's. Snapshots are taken at the deepest boundary a step commits, one per step. A lost step's overwritten value is invalid as a whole and the request starts again from what it can map; a request whose contexts are all appended loses only the positions it was given.
- **Scope.** Safety (`Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded`, `HandoffKeeps`, `FaultKeeps`) is proved unbounded in both TLAPS and in-place Verus on shipped `core/src/contexts/`, and cross-checked bidirectionally with `Contexts.tla` via Rust→TLC trace alignment (`trace.py`), TLC→Rust simulation replay (`tlc_drive.py`), and dual-side Rust hazard mutations (`rust_hazards.py`); liveness is not part of this model.
