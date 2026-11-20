# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. A run that times out or stops at a bound is INCONCLUSIVE. Runs are on rank-1 (144 cores, 956 GB) unless an entry names rank-3 (144 cores, 956 GB, its GPUs aside); TLC is the build in `/workspace/dev/tools/tla` under JDK 21; TLC's states lie on the shared disk (`artifacts/verification/`) and are removed when a run ends.

## 1. A generation update over two hosts (`MC_Generation`, first form), 2026-11-23

- **Model:** `Convergence` with `Updater` as first written, one world of a scheduler node and a peer on two hosts, two buckets, three batches, up to two events per wake, one fault, loss or failed capture; `OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`.
- **Prediction:** none was written before this run, the model's first; it is recorded as it happened.
- **Outcome:** INCONCLUSIVE: stopped after 17 minutes on 16 workers at 31,614,840 distinct states, depth 27, the queue at 3.6 million, no violation. Three batches interleave with every rank's position in the stream, two captures per rank and two wakes' orders. The bounds are cut in entry 2.

## 2. A generation update with cut bounds (`MC_Generation`), 2026-11-23

- **Model:** as entry 1 with two batches and one event per wake (`MC_Generation`); wakes of two events with one batch go to `MC_GenerationWake`.
- **Prediction:** none was written before this run; it is recorded as it happened.
- **Outcome:** the search completed: 44,584,735 states generated, 8,346,294 distinct, depth 43, no violation, in 2 min 40 s on 24 workers.

## 3. Hazards of the generation update (`MC_Generation`), 2026-11-23

- **Model:** as entry 2, each hazard alone with every invariant: `PerRankSwitch` (a bucket switches on every rank at the moment the scheduler node decides it, not by a job of the stream), `RollbackPerRank` (a rollback reverts every rank's graphs at the moment the scheduler node takes it), `UninstalledSwitch` (a bucket switches once the scheduler node's rank installed it), `ReleaseAtSwitch` (the kept graphs are released when the switch ends, not at the commit), `EarlyRolledBack` (the daemon ends a rollback once it is decided).
- **Prediction:** `PerRankSwitch` violates `OneGeneration`: a batch one rank ran before the switch runs on the other after it. `RollbackPerRank` violates `OneGeneration` the same way. `UninstalledSwitch` violates `HeldGraphs`: the peer's rank takes the bucket's job before it captured the graph. `ReleaseAtSwitch` violates `ReleasedAfterCommit`. `EarlyRolledBack` violates `NoNewAfterRollback`: a batch formed after the daemon's rollback ended runs the new generation on a scheduler node whose rollback command is still queued.
- **Outcome:** as predicted for `PerRankSwitch`, `UninstalledSwitch` and `ReleaseAtSwitch`; `RollbackPerRank` violates `NoNewAfterRollback` first, not `OneGeneration`: the reverted ranks still take the bucket jobs queued before the revert, which switch them to the new generation again after the rollback. `EarlyRolledBack`'s search completed with no violation (8,346,294 distinct states, as without it, in 11 min 36 s on 6 workers): the hazard as first written skipped only the epoch form's wait for its targets, and the generation form still waited for every engine's `RolledBack`; it is restated to end the rollback of either form at once, and checked in entry 7.

## 4. The implementation's transitions, first enumeration (`generation`, `epoch`, `epoch-weights`), 2026-11-23

- **Model:** `Updater` as of entry 3. The enumeration (`crates/daemon/src/updates/enumeration.rs`) drives the real updater over fake engines and nodes (`testkit::process`) through every input sequence of its configurations, breadth first, each input one engine event of a wake, an operator's decision, the trial's beginning and a threshold, a relaunch or an answer to an ask for room; `steps.py` checks every transition is `Act` of `Updater.tla`, with its outputs.
- **Prediction:** every transition of the three configurations is a step of the model.
- **Outcome:** `generation` (44 states, 705 transitions) and `epoch` (702 states, 15,871 transitions): every transition is a step. `epoch-weights` (1,035 states, 24,409 transitions): 360 are not, every one a relaunch that ends the rollback: the model sends `Grow` to the relaunched engine, the updater sends nothing. The relaunched engine's launch generation is unknown to the daemon's processes until the owner's notice of its start is read at the next wake, and a command to an unknown launch is dropped: a rollback whose targets had already left, ended by the relaunch, never grew the previous epoch into what the targets' release freed. Fixed at its owner: the update adopts the relaunched launch before it commands it (`Update::relaunched`), with the test `a_relaunch_that_ends_the_rollback_grows_the_engine_it_started`.

## 5. Revisions under crashes (`MC_Revisions`, first form), 2026-11-23

- **Model:** `Revisions`: three revisions over two module revisions; a change fixes its modules among the installed ones, its update ends in any phase, a committed change locks and converges; the leader crashes at any step and starts again from `current`; the store collects a module revision that no lock of `current` or of a converging revision names; the directory prunes any revision but `current` and the converging one. `CurrentConverged`, `LocksOnDisk`, `RunsOnDisk`, `RunsCurrent`.
- **Prediction:** the search completes with no violation.
- **Outcome:** `LocksOnDisk` is violated in four states: a change fixes `m1`, the store collects `m1`, the change's update commits and it locks `m1`. A change locks its modules only once it converged (`node.rs` writes `lock.toml` after the commit), so while it converges the revisions it fixed are named by no `lock.toml`, and `specs/configuration.md` §8's rule (the Build Server keeps every revision a kept `lock.toml` names) does not keep them. The Build Server collects nothing today, so the implementation never loses one; the rule is restated at its owner, `specs/configuration.md` §8: the Build Server also keeps every revision the converging change fixed. The model's collection keeps them (`Collect`), and `LockedOnly` switches that off.

## 6. Revisions with the collection restated, and their hazards (`MC_Revisions`), 2026-11-23

- **Model:** as entry 5 with `Collect` keeping what the converging change fixed. Hazards, each alone: `EarlyCurrent` (a revision becomes current when it is begun), `UnlockedConverge` (a revision converges with no lock written), `PruneCurrent` (the directory may prune `current`), `UnpinnedCollect` (the store collects any module revision), `LockedOnly` (the store keeps only what locks name), `ResolveAtStart` (a start after a crash resolves the modules again rather than reading `current`'s lock).
- **Prediction:** the search completes with no violation; `EarlyCurrent`, `UnlockedConverge` and `PruneCurrent` violate `CurrentConverged`, `UnpinnedCollect` and `LockedOnly` violate `LocksOnDisk`, `ResolveAtStart` violates `RunsCurrent`.
- **Outcome:** as predicted. The search completed: 6,842,851 states generated, 1,335,906 distinct, depth 31, no violation, in 9 s on 8 workers; each hazard violates the property predicted.

## 7. The suite on rank-3 (`suite.sh`), 2026-11-23

- **Model:** as entry 6, with `EarlyRolledBack` ending the rollback of either form at once (the epoch form leaving its targets running), and the configurations `MC_Generation`, `MC_GenerationWake`, `MC_Epoch`, `MC_EpochFaults`, `MC_Shared`, `MC_Replicas`, `MC_Revisions`, the seventeen hazards, six validations and nineteen witnesses `suite.sh` states.
- **Prediction:** the design part was started before this entry was written; its prediction is that every configuration completes with no violation, `MC_Epoch` near the 6,972,477 distinct states of its run on rank-1 before the suite, `MC_Shared` near 1,532,635 and `MC_Replicas` near 4,478,208, `MC_EpochFaults` and `MC_Generation` within ten million each. Written before the other parts started: every hazard violates a property of its pattern; with the property alone, `RollbackPerRank` violates `OneGeneration`, `ReleaseAtSwitch` `HeldGraphs` (the rollback after the early release runs the batch on a released graph), and `RetireEarly`, `ShrinkHeld`, `Rebind` and `RoleFlush` `Faithful` (a second request writes the page the first lost and the first reads it); every witness is violated. Risk named: `KeepPublishes` needs a migration, a continuation's end and a second request's reuse of its page, the deepest of the hazards' behaviours.
- **Outcome:** 48 of the 49 runs as stated, on rank-3. Design, every search complete with no violation: `MC_Generation` 8,346,294 distinct states (depth 43, 4 min 32 s), `MC_GenerationWake` 1,114,014 (depth 38), `MC_Epoch` 6,972,477 (depth 53), `MC_EpochFaults` 10,619,697 (depth 52, 23 min 7 s; above the ten million predicted), `MC_Shared` 1,532,635 (depth 33), `MC_Replicas` 4,478,208 (depth 47), `MC_Revisions` 1,335,906 (depth 31). Hazards: `PerRankSwitch` `OneGeneration`; `RollbackPerRank` `NoNewAfterRollback` (as in entry 3); `UninstalledSwitch` `HeldGraphs`; `ReleaseAtSwitch` `ReleasedAfterCommit`; `EarlyRolledBack` `NoNewAfterRollback` on both `MC_Generation` and `MC_Epoch` (restated as this entry states); `RetireEarly`, `ShrinkHeld` `Holding`; `KeepPublishes` `Faithful` (the risk named did not stop it); `RoleFlush` `Holding`; the six of `MC_Revisions` as in entry 6. `Rebind` violates `Holding`, which its pattern did not list (the FAIL of the run): the rebound request's page lies in its old epoch's storage, not in the epoch it was moved to, which `Holding` states before the wrong read; the pattern is widened to `Holding|Faithful|KeptEpoch`. Validation, each the property predicted: `RollbackPerRank` `OneGeneration`, `ReleaseAtSwitch` `HeldGraphs`, `RetireEarly`, `ShrinkHeld`, `Rebind`, `RoleFlush` `Faithful`. Every witness is violated.

## 8. The implementation's transitions, every configuration (`updates::enumeration`, `steps.py`), 2026-11-23

- **Model:** `Updater` as of entry 7. The code with the fix of entry 4. The enumeration's seven configurations, each a test of its own, breadth first to its depth: `generation` (two serving engines on two hosts, depth 9), `epoch` (previous epoch parked, depth 9), `epoch-weights` (kept as weights, started again for a rollback, depth 9), `epoch-hosts` (across layouts, a target world of a scheduler node and a peer on two hosts, depth 8), `epoch-replicas` (a replica the update leaves as it is, kept as weights, depth 9), `epoch-claims` (an epoch an earlier update dropped, the nodes refusing every claim or none from any step on, kept as weights, depth 8), `epoch-refused-spawn` (depth 4).
- **Prediction:** none was written before these runs; they are recorded as they happened.
- **Outcome:** every transition is a step of the model with its outputs: `generation` 705 transitions (44 states), `epoch` 15,871 (702), `epoch-weights` 24,409 (1,035), `epoch-hosts` 221,150 (8,623), `epoch-replicas` 20,218 (891), `epoch-claims` 33,581 (1,694 with the nodes' refusal), `epoch-refused-spawn` 24 (1): 315,958 transitions. Each configuration of depth 8 or more reaches both a committed and a rolled-back update.

## 9. The hazards again, with `Rebind`'s pattern widened (`suite.sh hazards`), 2026-11-23

- **Model:** as entry 7; `suite.sh` states `Holding|Faithful|KeptEpoch` for `Rebind`. On rank-1.
- **Prediction:** none was written before this run; it is recorded as it happened.
- **Outcome:** seventeen `ok`, each hazard the property entry 7 reported, `Rebind` `Holding`.

## 10. A daemon's first traced update, and the enumeration with kernels (`steps.py`), 2026-11-23

- **Model:** as entry 7. The update end-to-end cases (the generation update module of `tests/python/e2e` at the time, `test_relaunch_http.py`, `test_epoch_changes_http.py`, `test_live_updates_http.py`) on rank-3's GPUs 2 and 3, every deployment with `update_config.trace` set (`--serve-config`). The tree's head at the time served no Qwen3-30B-A3B (its engine's start found no kernel of `add_rms_norm` in generation 1, while the kernels moved into the built-in package), so the runs use the tree of `97bcfadae`, where this work began, with this work's commits to `crates/` applied.
- **Prediction:** none was written before this run; it is recorded as it happened.
- **Outcome:** the first deployment's daemon panicked at its first update: the trace named an epoch's modules by the JSON digest of its kernels and policy, and a module set's kernels are a map keyed by slots, which JSON cannot key (`crates/daemon/src/updates/mod.rs`, `digest_of`). The enumeration had not met it because its epochs pinned no kernel. Fixed at its owner: the kernels are digested as the list of their pairs (`trace::modules_name`), and the enumeration's epochs now pin a kernel package. The enumeration again, on the head with the fix: the seven configurations' 315,958 transitions are steps of the model, as in entry 8.

## 11. The update end-to-end cases' traces (`steps.py trace`), 2026-11-23

- **Model:** as entry 7. The four modules of entry 10 on rank-3's GPUs 2 and 3 (two workers, waits stretched threefold), from the tree of `97bcfadae` with this work's commits to `crates/` applied, entry 10's fix included; every daemon's trace in `artifacts/verification/f6/e2e/base/traces`.
- **Prediction:** none was written before this run; it is recorded as it happened.
- **Outcome:** the cases: 39 passed, 4 failed, 9 skipped (a second checkpoint the weight-update cases need is not published; the remote store case needs a Mooncake master), in 4 h 21 min; the four failures (the expert standby case in both its forms, the epoch change of dedicated experts, and the target that finds no storage; their causes are not this item's) left no daemon panic and no trace that is no step. The 47 traces, one per daemon process, hold 804 transitions after their opening records (26 applies, 21 of the epoch form and 5 of the generation form, ending in 18 commits, 7 rollbacks and 1 abandonment; 165 wakes of engine events; 18 commits; 3 thresholds; 3 relaunches; 4 standby promotions; 191 revisions begun, 178 locked and converged, 13 ended), and every one is a step of `Updater.tla` with its outputs; each trace's transitions chain from its first record, so each is one behaviour of the model's daemon from that state.

## 12. Revisions without locks, and the suite (`MC_Revisions`, `suite.sh`), 2026-11-23

- **Model:** `Revisions` and `Updater` restated for the daemon that selects and fixes no module revision: a revision is its stored package and its result (`revs[n]` = [result]), no lock is written and no `lock` step exists, a start brings up the stored package of `current` (`{"k":"start","rev":N}`), and the Build Server's store, its collection and the modules a change fixes are gone with `Modules`, `locks`, `fixed`, `store`, `runs`, `Install`, `Collect` and `Lock`. `serves` is the revision whose package the deployment executes. C1 is `CurrentConverged` (`current` names a stored, converged revision), `CurrentCommitted` (whose update neither rolled back nor was abandoned) and `ServesCurrent` (the deployment executes `current`'s package, a start after a crash included); `LocksOnDisk`, `RunsOnDisk` and `RunsCurrent` are gone. Hazards of `MC_Revisions`: `EarlyCurrent` and `PruneCurrent` as before; `UncheckedConverge` (a revision converges whatever its update's end, the converge guard's check of the ended updates taken away) and `StartNewest` (a start after a crash brings up the newest stored revision rather than `current`) replace `UnlockedConverge`, `UnpinnedCollect`, `LockedOnly` and `ResolveAtStart`. The other configurations are unchanged but for the revision steps of `Updater`, which they do not take. On rank-1.
- **Prediction:** `MC_Revisions` completes with no violation, in far fewer distinct states than the 1,335,906 of entry 7 (no store, no fixed modules: a few thousand); `EarlyCurrent` and `PruneCurrent` violate `CurrentConverged`, `UncheckedConverge` `CurrentCommitted`, `StartNewest` `ServesCurrent`; the three witnesses of `MC_Revisions` are violated. Every other run of the suite ends as in entry 7, with the distinct states of entry 7 for each design configuration.
- **Outcome:** as predicted. `suite.sh` on rank-1, 47 lines `ok` (`artifacts/verification/convergence/suite/suite.txt`): `MC_Revisions` complete with no violation in 25,128 distinct states (73,448 generated, 1 s); `EarlyCurrent` and `PruneCurrent` violate `CurrentConverged`, `UncheckedConverge` `CurrentCommitted`, `StartNewest` `ServesCurrent`; `NoCurrent`, `NoAbandoned` and `NoCurrentAfterEnded` are violated. The other design configurations complete with entry 7's distinct states (`MC_Generation` 8,346,294, `MC_GenerationWake` 1,114,014, `MC_Epoch` 6,972,477, `MC_EpochFaults` 10,619,697, `MC_Shared` 1,532,635, `MC_Replicas` 4,478,208), and every other hazard, validation run and witness ends as in entry 7.

## 13. The implementation's transitions after the revisions' lock and the module set left (`updates::enumeration`, `steps.py`), 2026-11-24

- **Model:** as entry 12. The code at `1c6c78b379`, after `75c84559b2` (the schedule through the registry; the revisions' lock, the Build Server's module set and `ModuleSet` gone from the epoch record, which keeps its build configuration alone), every configuration of entry 8, each test in a process of its own on rank-0 (`artifacts/verification/f6/enumeration-1c6c78b379/`).
- **Prediction:** none was written before this run; it is recorded as it happened.
- **Outcome:** `generation` and `epoch-refused-spawn` are every transition a step; the five epoch configurations each fail at the first target's hello (`epoch` 4 transitions no step, `epoch-claims` 8, `epoch-hosts` 56, `epoch-replicas` 4, `epoch-weights` 4). The hello writes the build its engines run into the epoch's record (`Update::hello`, `record.config.executable`), and the trace named the record's build configuration by the digest of the whole configuration, the build included (`tmods`, and `mods` of the record), so the name changed at the hello, which the model's `Hello` leaves alone; with the module set named instead (before `75c84559b2`) the build was no part of the name. The design is the model's: what built the epoch does not change when its build is learnt, which the model states apart (`build`). Fixed in the trace, the code's projection onto the model: `trace::config_name` names a build configuration without its build, for `tmods`, `mods` and `prev`. `epoch-hosts` aborted in its first run, the test binary out of memory maps for the probe threads each daemon `Recorder` of the enumeration starts (the defect stage-probes fixes in `crates/daemon/src/probes.rs`); it ran with that change.
- **Outcome, on the fix:** at `981b165e3f` with `trace::config_name` and the probes change (`artifacts/verification/f6/enumeration-981b165e3f/`): every configuration passes and every transition is a step of `Updater.tla` with its outputs: `generation` 705 transitions (44 states), `epoch` 15,871 (702), `epoch-weights` 24,409 (1,035), `epoch-hosts` 221,150 (8,623), `epoch-replicas` 20,218 (891), `epoch-claims` 33,581 (880), `epoch-refused-spawn` 24 (1): 315,958 transitions, as entry 8.

## 14. TLC regression suite after `Fold` rewrite and `Receive(l)` dead-engine guard, 2026-11-25

- **Model:** `Updater.tla` and `Convergence.tla` rewritten from `RECURSIVE` operators to `Fold` (and `DeliverOne` / `Deliver(env, out) == Fold(out, env, DeliverOne)`) so TLAPS can reason by induction over sequences without `RECURSIVE` definitions. In `Convergence.tla`'s `Receive(l)`, the `~Alive(l)` drop is factored out of `CASE` into `IF ~Alive(l) THEN UNCHANGED ... ELSE CASE ...` so dead-engine command dropping is deterministic under TLA+ semantics (previously `~Alive(l)` overlapped with command arms such as `m.k = "rollback"`, which TLC resolved by branch order while TLA+ `CASE` allows nondeterministic choice).
- **Prediction:** every configuration of `suite.sh` (all 7 design configurations, 15 hazards, 19 witnesses, and 6 validation checks = 47 runs) reproduces entry 12's exact distinct state counts and verdicts.
- **Outcome:** as predicted, 47/47 `ok` with zero violations on design configs and identical distinct state counts to entry 12:
  - **Design (7/7 complete, 0 errors, `artifacts/verification/convergence/suite-final-design/*.out`):**
    - `MC_Revisions`: 73,448 states generated, 25,128 distinct states (00s)
    - `MC_GenerationWake`: 6,267,417 generated, 1,114,014 distinct (01m 20s)
    - `MC_Shared`: 8,896,501 generated, 1,532,635 distinct (02m 17s)
    - `MC_Replicas`: 36,268,969 generated, 4,478,208 distinct (05m 29s)
    - `MC_Generation`: 44,584,735 generated, 8,346,294 distinct (06m 10s)
    - `MC_Epoch`: 44,254,105 generated, 6,972,477 distinct (08m 09s)
    - `MC_EpochFaults`: 110,368,831 generated, 10,619,697 distinct (25m 15s)
  - **Hazards & witnesses (34/34 `ok`, `artifacts/verification/convergence/suite-receive-check/suite.txt`):** all 15 hazards violate their target properties; all 19 witnesses are reached.
  - **Validation (6/6 `ok`, `artifacts/verification/convergence/suite-final/suite.txt`):** `RoleFlush`, `Rebind`, `ShrinkHeld`, `RetireEarly` violate `Faithful` alone; `RollbackPerRank` violates `OneGeneration` alone; `ReleaseAtSwitch` violates `HeldGraphs` alone.

## 15. TLAPS safety proofs of `Revisions` (C1) and `Convergence` (C2, C3, E1 to E4), 2026-11-25

- **Model:** as entry 14 (`Updater.tla`, `Convergence.tla`, `Revisions.tla`). Proof modules in `proof/`: `RevisionsInductive.tla` + `RevisionsProof.tla` for C1 under `Design /\ Sizes` (`Hazards = {}` and `MaxRevision \in Nat`), and `ConvergenceInductive.tla` + 17 proof modules culminating in `ConvergenceProof.tla` for C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`), C3 (`Faithful`, `Holding`), and E1 to E4 (`RoleOnly`, `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`) under `Design /\ Sizes` (`Hazards = {}` and well-formed model constants with `Len(Plan) \in {0, 1}`).
- **Command:** `TLAPS_THREADS=8 TLAPS_STRETCH=2 Z3_MEMORY_MB=8000 Z3_SECONDS=15 tools/verification/convergence/scripts/prove.sh` (summary in `artifacts/verification/convergence/prove-all.txt`, per-module logs in `tools/verification/convergence/proof/<module>.log`).
- **Outcome:** all 18/18 modules proved with **15,682 obligations proved, 0 failed**:
  - `RevisionsProof`: 346/346 (`proof/RevisionsProof.log`)
  - `ConvergenceBase`: 522/522 (`proof/ConvergenceBase.log`)
  - `ConvergenceActions`: 645/645 (`proof/ConvergenceActions.log`)
  - `ConvergenceEngine1`: 1,605/1,605 (`proof/ConvergenceEngine1.log`)
  - `ConvergenceEngine2`: 695/695 (`proof/ConvergenceEngine2.log`)
  - `ConvergenceReceive1`: 1,121/1,121 (`proof/ConvergenceReceive1.log`)
  - `ConvergenceReceive2`: 1,200/1,200 (`proof/ConvergenceReceive2.log`)
  - `ConvergenceUpdater1`: 947/947 (`proof/ConvergenceUpdater1.log`)
  - `ConvergenceUpdater`: 1,050/1,050 (`proof/ConvergenceUpdater.log`)
  - `ConvergenceDaemonBase`: 342/342 (`proof/ConvergenceDaemonBase.log`)
  - `ConvergenceDaemonGen1`: 774/774 (`proof/ConvergenceDaemonGen1.log`)
  - `ConvergenceDaemonGen`: 1,542/1,542 (`proof/ConvergenceDaemonGen.log`)
  - `ConvergenceDaemonEpoch1`: 394/394 (`proof/ConvergenceDaemonEpoch1.log`)
  - `ConvergenceDaemonEpoch2`: 1,654/1,654 (`proof/ConvergenceDaemonEpoch2.log`)
  - `ConvergenceDaemonEpoch3`: 915/915 (`proof/ConvergenceDaemonEpoch3.log`)
  - `ConvergenceDaemonEpoch`: 1,595/1,595 (`proof/ConvergenceDaemonEpoch.log`)
  - `ConvergenceDaemon`: 216/216 (`proof/ConvergenceDaemon.log`)
  - `ConvergenceProof`: 119/119 (`proof/ConvergenceProof.log`)

## 16. In-place Verus proof of shipped `crates/core/src/updater/mod.rs` and bidirectional TLC ↔ Rust + dual-side hazards (`verus.sh`, `suite.sh bidirectional rust-hazards`), 2026-11-25

- **Proof object:** shipped `crates/core/src/updater/mod.rs` (`Updater` implementing `Machine`, zero `unsafe`/`serde`, zero `assume`/`admit`/`external_body`).
- **Verus proof:** `tools/verification/convergence/scripts/verus.sh` -> **286 verified, 0 errors**. 1-to-1 `spec fn`s match `Updater.tla` / `Convergence.tla` / `Revisions.tla`; Verus proves `Updater::take` performs a `spec_step` preserving `inv()` and C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`), C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`), C3 (`Faithful`, `Holding`), and E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`).
- **Bidirectional cross-check (`tlc_drive.py`) & Rust hazards (`rust_hazards.py`):** `tools/verification/convergence/scripts/suite.sh bidirectional rust-hazards` -> **23/23 `ok` (exit 0)**:
  - `bidirectional` (all 7 configs, 2,654 total TLC steps / 709 daemon transitions cross-checked item-for-item via `steps.py`, 0 mismatches): `MC_Generation` (414 steps), `MC_GenerationWake` (275), `MC_Epoch` (311), `MC_EpochFaults` (214), `MC_Shared` (208), `MC_Replicas` (632), `MC_Revisions` (600).
  - `rust-hazards`: unmutated baseline passes + all 15/15 hazards (`PerRankSwitch`, `RollbackPerRank`, `UninstalledSwitch`, `ReleaseAtSwitch`, `EarlyRolledBack` generation + epoch, `RetireEarly`, `ShrinkHeld`, `Rebind`, `RoleFlush`, `KeepPublishes`, `EarlyCurrent`, `PruneCurrent`, `UncheckedConverge`, `StartNewest`) violate their stated properties when the corresponding shipped guard is mutated.
