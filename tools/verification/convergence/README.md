# Configuration convergence's model

The model of how a deployment moves to its next package while it serves (`specs/updates.md`, `specs/configuration.md` §8): applying a package over several nodes, an update in its two forms (a generation inside the serving engines, switched bucket by bucket; an epoch started beside the serving one per replica, which then drains), its trial, commit and rollback, role switches, and the revisions of the deployment's state directory, each a stored package, under a leader that may crash. Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Updater.tla`: the leader daemon's side as one function of its state and one input (`Act`, `Step`, `Sent`, `Allowed`): the phase machine of `backends/daemon/src/updates/update.rs` in both forms, the updater of `updates/mod.rs`, the epoch records of `backends/daemon/src/epoch.rs`, and the revisions of `backends/daemon/src/package/revision.rs` as `backends/daemon/src/http/node.rs` drives them. `Convergence.tla`: that function composed with its environment: engines whose worlds span hosts (each rank takes its world's stream of batches and jobs in order, captures its buckets in the background), nodes that spawn, stop (a stop returns once the process is reaped) and claim an epoch's storage per host, device pages owned by the epochs' storage and cached under the key of their content, requests routed to the epoch their replica serves, replicas that follow the routed epoch and switch roles, and the operator. `Revisions.tla`: the state directory under a leader that crashes at any step, through `Updater.tla`'s revision steps. Each hazard is behaviour switched on by its name in `Hazards` |
| `properties/` | `ConvergenceSafety.tla`: C2 and C3 as invariants, and E1 to E4, the data plane's assumptions of convergence, as properties of the steps; `RevisionsSafety.tla`: C1; `ConvergenceWitness.tla`, `RevisionsWitness.tla`: behaviours the design must reach, each stated as never happening so that TLC reports it; `properties.toml` lists them |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`) |
| `proof/` | TLAPS safety proofs: `RevisionsInductive.tla` and `RevisionsProof.tla` (C1 under `Design /\ Sizes`); `ConvergenceInductive.tla` and the 17-module proof chain (`ConvergenceBase.tla`, `ConvergenceActions.tla`, `ConvergenceEngine1.tla`, `ConvergenceEngine2.tla`, `ConvergenceReceive1.tla`, `ConvergenceReceive2.tla`, `ConvergenceUpdater1.tla`, `ConvergenceUpdater.tla`, `ConvergenceDaemonBase.tla`, `ConvergenceDaemonGen1.tla`, `ConvergenceDaemonGen.tla`, `ConvergenceDaemonEpoch1.tla`, `ConvergenceDaemonEpoch2.tla`, `ConvergenceDaemonEpoch3.tla`, `ConvergenceDaemonEpoch.tla`, `ConvergenceDaemon.tla`, `ConvergenceProof.tla`) proving C2, C3, and E1 to E4 under `Design /\ Sizes`, with each module's verification log in `proof/<module>.log` |
| `scripts/` | `tlc.sh`, one configuration; `suite.sh`, every TLC/Verus/bidirectional/hazard run with the verdict expected of it; `prove.sh`, all 18 TLAPS proof modules in dependency order (using `z3-capped.sh` for bounded Z3 invocations); `verus.sh`, in-place Verus proof of shipped `core/src/updater/`; `steps.py`, the implementation's transitions checked as steps of `Updater.tla`; `tlc_drive.py`, bidirectional TLC→Rust replay across all 7 configs; `rust_hazards.py`, dual-side Rust hazard checks (15/15 hazards) |
| `log.md` | Every run with the prediction written before it and its outcome |

The tools are TLC (`tla2tools.jar`, the build `TLA_TOOLS` holds, resolved via `$TLA_TOOLS` or `${EVOSERVE_TOOLS_DIR:-../tools}/tla`) under a JDK 21. A configuration runs from `configs/` with `model/` and `properties/` as TLC's library. TLC's states and logs go to `$TLC_LOGS`, by default `artifacts/verification/convergence/` under the repository, and the states are removed when a run ends.

| Configuration | What it searches |
| --- | --- |
| `MC_Generation` | A generation update of one replica whose world spans two hosts (a scheduler node and a peer, one rank each), two buckets, two batches, one fault, loss or failed capture anywhere, the operator's commit, rollback and threshold at any step; one event per wake |
| `MC_GenerationWake` | `MC_Generation` with up to two events per wake (the daemon handles a wake's events before it moves the phase on) and one batch |
| `MC_Epoch` | An epoch update of one replica across layouts and nodes: the serving engine on host 1, the target's world on hosts 1 and 2; two requests, pages on both hosts; the drain migrates (`in_flight = keep`) and gives memory back, the target grows into it |
| `MC_EpochFaults` | `MC_Epoch` with one request, one fault or loss anywhere and host 2's node refusing the target's claim at any step |
| `MC_Shared` | An epoch update that keeps the layout and the seed: the target maps the serving epoch's segments, and the previous epoch keeps its weights alone, exits as the trial begins and is started again by a rollback |
| `MC_Replicas` | An epoch update of one of two replicas on two hosts, the other serving its epoch on through it; role switches of both replicas at any step; a target that greets with another build |
| `MC_Revisions` | Three revisions with every end of their updates, crash, start from `current` and pruning |

## Running the checks

```bash
tools/verification/convergence/scripts/suite.sh                     # every TLC part
tools/verification/convergence/scripts/suite.sh hazards witnesses   # the quick TLC parts
tools/verification/convergence/scripts/tlc.sh MC_Epoch
HAZARDS=RetireEarly tools/verification/convergence/scripts/tlc.sh MC_Epoch
ONLY="NoKeepRead" tools/verification/convergence/scripts/tlc.sh MC_Epoch

# TLAPS proofs (all 18 modules, 15,682 obligations).
TLAPS_THREADS=8 TLAPS_STRETCH=2 Z3_MEMORY_MB=8000 Z3_SECONDS=15 \
    tools/verification/convergence/scripts/prove.sh

# In-place Verus proof of shipped core/src/updater/ (391 verified, 0 errors).
tools/verification/convergence/scripts/verus.sh

# Bidirectional TLC -> Rust cross-check (all 7 configs) and dual-side Rust hazards (15/15).
tools/verification/convergence/scripts/suite.sh bidirectional rust-hazards

# The implementation against the model.
CONVERGENCE_TRANSITIONS=artifacts/verification/convergence/enumeration \
    cargo test -p daemon --lib -- updates::enumeration
tools/verification/convergence/scripts/steps.py enumeration artifacts/verification/convergence/enumeration
tools/verification/convergence/scripts/steps.py trace artifacts/verification/convergence/traces/*.jsonl
```

`TLC_WORKERS` and `TLC_HEAP` set TLC's workers and its Java heap (defaults 32 and 32g); `suite.sh` runs each part's runs side by side, its design part on about 108 workers and 216 GB together (`TLC_SCALE` multiplies them).

A daemon records its trace of convergence when `update_config.trace` names a directory (`docs/configuration.md`): every input its updater and its revisions act on, what it sent and the state it left (`backends/daemon/src/updates/trace.rs`). A run of the update end-to-end cases records theirs with `--serve-config` naming a file that states it.

## What is established

Terms. Proved: machine-checked in TLAPS for every configuration that satisfies the stated assumptions, with no bound on steps, hosts, launches, buckets, batches, requests, epochs, or revisions. Checked: no violation in a complete TLC search of a stated configuration. A run that times out or stops at a bound is INCONCLUSIVE. `log.md` holds each claim's runs and figures.

- **Proved (TLAPS).** Every safety and action property of `properties.toml` — C1, C2, C3, and E1 to E4 — is proved across 18 modules (**15,682 obligations proved, 0 failed**, `scripts/prove.sh`, `log.md` entry 15):
  - **C1 (`RevisionsProof.tla`, 346 obligations):** under `Design /\ Sizes` (`Hazards = {}` and `MaxRevision \in Nat`), `Spec => [](CurrentConverged /\ CurrentCommitted /\ ServesCurrent)` (`THEOREM Safe`).
  - **C2, C3, and E1 to E4 (`ConvergenceProof.tla` and its 16 supporting modules, 15,336 obligations):** under `Design /\ Sizes` (`Hazards = {}` and well-formed model constants: `Plan` of length 0 or 1 satisfying `PlanOk`, well-typed `Info`, `Pages0`, `Route0`, `Relaunch`, and non-zero IDs), `Spec => []Safety /\ RoleOnly /\ SwitchMovesNoBlock /\ KeptEpoch /\ OneAtATime` (`THEOREM Safe`), where `Safety` is `OneGeneration /\ HeldGraphs /\ NoNewAfterRollback /\ ReleasedAfterCommit /\ Faithful /\ Holding`.

  | Module | Obligations proved | Role |
  | --- | ---: | --- |
  | `RevisionsProof` | 346 | `Revisions` C1 (`InitInv`, `IndStep`, `Invariant`, `Safe`) |
  | `ConvergenceBase` | 522 | `InitInv`, `InvSafe` (C2/C3 from `IndInv`), shared sequence/graph lemmas |
  | `ConvergenceActions` | 645 | Request & replica steps (`Arrive`, `Decode`, `Finish`, `Migrate`, `Follow`, `RoleSwitch`), E1, E2, E4 |
  | `ConvergenceEngine1` | 1,605 | Engine lifecycle/generation steps (`PrepareEnds`, `Fault`, `Lose`, `Greet`, `Park`, `GiveBack`, `Drained`, `Run`, `Install`) |
  | `ConvergenceEngine2` | 695 | World batch/switch steps (`SwitchWhole`, `SwitchBucket`, `SwitchEnds`, `GoesBack`, `Batch`) |
  | `ConvergenceReceive1` | 1,121 | `Receive(l)` command-handler lemmas (generation & page/claim helpers) |
  | `ConvergenceReceive2` | 1,200 | `StepReceive` across all command kinds |
  | `ConvergenceUpdater1` | 947 | `DeliverOne` / `Deliver` preservation and `EnvInv` lemmas |
  | `ConvergenceUpdater` | 1,050 | Updater subroutines (`PrepareEach`, `SwitchAll`, `RollbackAll`, `StopAll`, `SpawnTargets`, `ClaimHosts`, `ReleaseShared`, `GrowOn`, `PublishHosts`, `Settle`) |
  | `ConvergenceDaemonBase` | 342 | Daemon `TypeInv`, `StreamFromEnvGstEq`, `WakeSliceProp`, inactive/empty-plan steps |
  | `ConvergenceDaemonGen1` | 774 | Generation-mode updater phase-machine lemmas (`GenActiveInv`, `GenSwitchProp`, `GenRollBackProp`, `GenCommittedProp`, `GenProgressProp`) |
  | `ConvergenceDaemonGen` | 1,542 | Generation-mode `Wake` events and `StepApplyGen`, `StepDecideGen`, `StepWakeGen`, `StepRelaunchGen` |
  | `ConvergenceDaemonEpoch1` | 394 | Epoch-mode invariant (`EpochEnv`, `EpochActiveInv`) and claim/retirement safety lemmas |
  | `ConvergenceDaemonEpoch2` | 1,654 | Epoch-mode phase-machine lemmas (`EpochAbandonProp`, `EpochRollBackProp`, `EpochProgressRollbackProp`, `EpochCommittedProp`, `EpochSwitchProp`, `EpochProgressSwitchProp`, `EpochProgressProp`) |
  | `ConvergenceDaemonEpoch3` | 915 | Epoch-mode `Wake` event handling (`EpochOneEventProp`, `EpochEventsProp`) |
  | `ConvergenceDaemonEpoch` | 1,595 | `EpochSettleToIndInv` and `StepApplyEpoch`, `StepDecideEpoch`, `StepWakeEpoch`, `StepRelaunchEpoch` |
  | `ConvergenceDaemon` | 216 | Combined daemon steps (`StepApply`, `StepDecide`, `StepWake`, `StepRelaunchPrevious`) and E3 (`NextKeptEpoch`) |
  | `ConvergenceProof` | 119 | Top-level assembly (`Stutter`, `IndStep`, `Invariant`, `Safe`) |
  | **Total (18 modules)** | **15,682** | **0 failed obligations** |

- **Checked (TLC).** C2 (one batch runs one generation's graphs on every rank, on graphs the rank holds; no batch runs a generation after its rollback, no request computes on a rolled-back target; the earlier graphs are released only after the commit), C3 (every block a request reads holds what its key names; a request under way holds its page in its epoch's storage) and E1 to E4 hold in `MC_Generation` (8,346,294 distinct states), `MC_GenerationWake` (1,114,014), `MC_Epoch` (6,972,477), `MC_EpochFaults` (10,619,697), `MC_Shared` (1,532,635) and `MC_Replicas` (4,478,208), each property in the configurations `properties.toml` lists; C1 (`current` names only a stored, converged revision whose update neither rolled back nor was abandoned, and the deployment executes `current`'s stored package, after a crash too) holds in `MC_Revisions` (25,128) (`log.md` entries 7, 12, and 14, re-verified identically after the `Fold` rewrite and `Receive(l)` `IF ~Alive(l)` guard).
- **Each guard is needed.** Each hazard violates the property `suite.sh` states for it: `PerRankSwitch` `OneGeneration`, `RollbackPerRank` `NoNewAfterRollback` (and `OneGeneration` alone), `UninstalledSwitch` `HeldGraphs`, `ReleaseAtSwitch` `ReleasedAfterCommit` (and `HeldGraphs` alone), `EarlyRolledBack` `NoNewAfterRollback` in both forms, `RetireEarly`, `ShrinkHeld`, `Rebind` and `RoleFlush` `Holding` (and `Faithful` alone), `KeepPublishes` `Faithful`, `EarlyCurrent` and `PruneCurrent` `CurrentConverged`, `UncheckedConverge` `CurrentCommitted`, `StartNewest` `ServesCurrent`.
- **Not vacuous.** Every witness is violated: an update of each form commits and one rolls back after its switch; a batch runs the new generation, and one runs after a rollback ended; the target grows into memory the drain gave back; a migrated request continues on the target with the state it reached; the target maps the serving epoch's segments; a previous epoch is started again for a rollback; a replica switches role; the replica an update left serves after the commit; a revision becomes current, one is abandoned, and a later one becomes current after one ended.
- **Proved (Verus, in-place on shipped `core/src/updater/`, 391 verified, 0 errors, 0 `assume`/`admit`/`external_body`/`unsafe`/`serde`).** The shipped `evoserve-core` `Updater` (`core/src/updater/`) implements `Machine` (`inv`, `spec_step`, `take`, `next`) directly inside `verus! { ... }` with 1-to-1 `spec fn`s matching `Updater.tla` / `Convergence.tla` / `Revisions.tla`, proving `take` is a step of `spec_step` preserving `inv()` (one step of the abstract relation on the view, the output sequence only extended, every effect it appends awaited, and an end of nothing awaited refused with no other change) and all safety properties C1 (`CurrentConverged`, `CurrentCommitted`, `ServesCurrent`), C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`, `ReleasedAfterCommit`), C3 (`Faithful`, `Holding`), and E1–E4 (`RoleOnly`, `SwitchMovesNoBlock`, `KeptEpoch`, `OneAtATime`). Verified by `scripts/verus.sh` and single-command full-crate `tools/verification/scripts/verus_core.sh` (`log.md` entry 16).
- **Bidirectional TLA+ ↔ Rust & dual-side hazards (`suite.sh bidirectional rust-hazards`, 23/23 `ok`).** `tlc_drive.py` drives the shipped Verus-verified `core/src/updater/` with TLC-simulated behaviours across all 7 configs (`MC_Generation` 414 steps, `MC_GenerationWake` 275, `MC_Epoch` 311, `MC_EpochFaults` 214, `MC_Shared` 208, `MC_Replicas` 632, `MC_Revisions` 600; 709 daemon transitions cross-checked item-for-item via `steps.py`, 0 mismatches). `rust_hazards.py` confirms the unmutated baseline passes and every one of the 15 hazards (`PerRankSwitch`, `RollbackPerRank`, `UninstalledSwitch`, `ReleaseAtSwitch`, `EarlyRolledBack` gen/epoch, `RetireEarly`, `ShrinkHeld`, `Rebind`, `RoleFlush`, `KeepPublishes`, `EarlyCurrent`, `PruneCurrent`, `UncheckedConverge`, `StartNewest`) breaks its corresponding property on the Rust side just as in TLA+ (`log.md` entry 16).
- **Implementation against the model.** The updater (`core/src/updater/` + `backends/daemon/src/updates`, `backends/daemon/src/epoch.rs`) driven through every input sequence of seven configurations (`updates::enumeration`: a generation update over two hosts; an epoch update with the previous epoch parked, kept as weights and started again, across layouts with a target world on two hosts, beside a replica it leaves, with nodes refusing claims at any step and with a spawn refused): 315,958 transitions, every one a step of `Updater.tla` with its outputs (`log.md` entries 4 and 8, and entry 13 at `981b165e3f`, after the revisions' lock and the module set left). The traces of the update end-to-end cases (`tests/python/e2e/test_generation_update_http.py`, `test_relaunch_http.py`, `test_epoch_changes_http.py`, `test_live_updates_http.py`): 47 daemons' traces, 804 transitions (26 updates of both forms, ending in commits, rollbacks and an abandonment; relaunches, standby promotions, thresholds; 191 revisions), every one a step with its outputs, each trace one behaviour from its first record (entry 11). The enumeration found one defect of the code, the first traced run another, each fixed with its test (entries 4 and 10), and one of the trace's projection onto the model, which named an epoch's build configuration with the build its engines report (entry 13); `Revisions` found one of the design, restated (entry 5).
- **Not established.** Every effect's end is an input of its own (`Input::Done`, a node's reply or a program's end taken when it arrives), and a program update (`UpdateForm::Program`) swaps the replicas' host code; `Updater.tla` takes a node's reply within the input that sent the request and has no program form, so a transition that ends an effect, and every transition of a program update, is not a step of `Updater.tla`, and the alignment above (`steps.py`, `tlc_drive.py`) holds for the code it names. In the Verus view a program update is a generation update whose program effects in flight are a continuation, and a retention of closed epochs' weights (`Input::Retain`) is a stutter. The engine's bucket-by-bucket switch (`backends/engine/src/process/generation.rs`), the Storage Server's claims and retirement, and drain migration are modelled as the updater's environment; the `Convergence` TLAPS proof assumes `Len(Plan) \in {0, 1}` (one update plan per deployment run, as in every TLC configuration); the equivalence between `Updater.tla` and the Verus `spec fn`s in `core/src/updater/` is mechanically cross-checked by bidirectional TLC replay, enumeration, and dual-side hazards rather than by a formal TLA+↔Verus translation proof; liveness is not stated.
