# Configuration convergence's model

The model of how a deployment moves to its next package while it serves (`specs/updates.md`, `specs/configuration.md` §8): applying a package over several nodes, an update in its two forms (a generation inside the serving engines, switched bucket by bucket; an epoch started beside the serving one per replica, which then drains), its trial, commit and rollback, role switches, and the revisions of the deployment's state directory, each a stored package, under a leader that may crash. Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Updater.tla`: the leader daemon's side as one function of its state and one input (`Act`, `Step`, `Sent`, `Allowed`): the phase machine of `crates/daemon/src/updates/update.rs` in both forms, the updater of `updates/mod.rs`, the epoch records of `crates/daemon/src/epoch.rs`, and the revisions of `crates/daemon/src/package/revision.rs` as `crates/daemon/src/http/node.rs` drives them. `Convergence.tla`: that function composed with its environment: engines whose worlds span hosts (each rank takes its world's stream of batches and jobs in order, captures its buckets in the background), nodes that spawn, stop (a stop returns once the process is reaped) and claim an epoch's storage per host, device pages owned by the epochs' storage and cached under the key of their content, requests routed to the epoch their replica serves, replicas that follow the routed epoch and switch roles, and the operator. `Revisions.tla`: the state directory under a leader that crashes at any step, through `Updater.tla`'s revision steps. Each hazard is behaviour switched on by its name in `Hazards` |
| `properties/` | `ConvergenceSafety.tla`: C2 and C3 as invariants, and E1 to E4, the data plane's assumptions of convergence, as properties of the steps; `RevisionsSafety.tla`: C1; `ConvergenceWitness.tla`, `RevisionsWitness.tla`: behaviours the design must reach, each stated as never happening so that TLC reports it; `properties.toml` lists them |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`) |
| `scripts/` | `tlc.sh`, one configuration; `suite.sh`, every run with the verdict expected of it; `steps.py`, the implementation's transitions checked as steps of `Updater.tla` |
| `log.md` | Every run with the prediction written before it and its outcome |

The tools are TLC (`tla2tools.jar`, the build `TLA_TOOLS` holds, default `/workspace/dev/tools/tla`) under a JDK 21. A configuration runs from `configs/` with `model/` and `properties/` as TLC's library. TLC's states and logs go to `$TLC_LOGS`, by default `artifacts/verification/convergence/` under the repository, and the states are removed when a run ends.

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
tools/verification/convergence/scripts/suite.sh                     # every part
tools/verification/convergence/scripts/suite.sh hazards witnesses   # the quick parts
tools/verification/convergence/scripts/tlc.sh MC_Epoch
HAZARDS=RetireEarly tools/verification/convergence/scripts/tlc.sh MC_Epoch
ONLY="NoKeepRead" tools/verification/convergence/scripts/tlc.sh MC_Epoch

# The implementation against the model.
CONVERGENCE_TRANSITIONS=artifacts/verification/convergence/enumeration \
    cargo test -p daemon --lib -- updates::enumeration
tools/verification/convergence/scripts/steps.py enumeration artifacts/verification/convergence/enumeration
tools/verification/convergence/scripts/steps.py trace artifacts/verification/convergence/traces/*.jsonl
```

`TLC_WORKERS` and `TLC_HEAP` set TLC's workers and its Java heap (defaults 32 and 32g); `suite.sh` runs each part's runs side by side, its design part on about 108 workers and 216 GB together (`TLC_SCALE` multiplies them).

A daemon records its trace of convergence when `update_config.trace` names a directory (`docs/configuration.md`): every input its updater and its revisions act on, what it sent and the state it left (`crates/daemon/src/updates/trace.rs`). A run of the update end-to-end cases records theirs with `--serve-config` naming a file that states it.

## What is established

Terms. Checked: no violation in a complete search of a stated configuration. A run that times out or stops at a bound is INCONCLUSIVE. Nothing in this model is proved. `log.md` holds each claim's runs and figures.

- **Checked (TLC).** C2 (one batch runs one generation's graphs on every rank, on graphs the rank holds; no batch runs a generation after its rollback, no request computes on a rolled-back target; the earlier graphs are released only after the commit), C3 (every block a request reads holds what its key names; a request under way holds its page in its epoch's storage) and E1 to E4 hold in `MC_Generation` (8,346,294 distinct states), `MC_GenerationWake` (1,114,014), `MC_Epoch` (6,972,477), `MC_EpochFaults` (10,619,697), `MC_Shared` (1,532,635) and `MC_Replicas` (4,478,208), each property in the configurations `properties.toml` lists; C1 (`current` names only a stored, converged revision whose update neither rolled back nor was abandoned, and the deployment executes `current`'s stored package, after a crash too) holds in `MC_Revisions` (25,128) (`log.md` entries 7 and 12).
- **Each guard is needed.** Each hazard violates the property `suite.sh` states for it: `PerRankSwitch` `OneGeneration`, `RollbackPerRank` `NoNewAfterRollback` (and `OneGeneration` alone), `UninstalledSwitch` `HeldGraphs`, `ReleaseAtSwitch` `ReleasedAfterCommit` (and `HeldGraphs` alone), `EarlyRolledBack` `NoNewAfterRollback` in both forms, `RetireEarly`, `ShrinkHeld`, `Rebind` and `RoleFlush` `Holding` (and `Faithful` alone), `KeepPublishes` `Faithful`, `EarlyCurrent` and `PruneCurrent` `CurrentConverged`, `UncheckedConverge` `CurrentCommitted`, `StartNewest` `ServesCurrent`.
- **Not vacuous.** Every witness is violated: an update of each form commits and one rolls back after its switch; a batch runs the new generation, and one runs after a rollback ended; the target grows into memory the drain gave back; a migrated request continues on the target with the state it reached; the target maps the serving epoch's segments; a previous epoch is started again for a rollback; a replica switches role; the replica an update left serves after the commit; a revision becomes current, one is abandoned, and a later one becomes current after one ended.
- **Implementation against the model.** The updater (`crates/daemon/src/updates`, the epoch records of `crates/daemon/src/epoch.rs`) driven through every input sequence of seven configurations (`updates::enumeration`: a generation update over two hosts; an epoch update with the previous epoch parked, kept as weights and started again, across layouts with a target world on two hosts, beside a replica it leaves, with nodes refusing claims at any step and with a spawn refused): 315,958 transitions, every one a step of `Updater.tla` with its outputs (`log.md` entries 4 and 8, and entry 13 at `981b165e3f`, after the revisions' lock and the module set left). The traces of the update end-to-end cases (`tests/python/e2e/test_generation_update_http.py`, `test_relaunch_http.py`, `test_epoch_changes_http.py`, `test_live_updates_http.py`): 47 daemons' traces, 804 transitions (26 updates of both forms, ending in commits, rollbacks and an abandonment; relaunches, standby promotions, thresholds; 191 revisions), every one a step with its outputs, each trace one behaviour from its first record (entry 11). The enumeration found one defect of the code, the first traced run another, each fixed with its test (entries 4 and 10), and one of the trace's projection onto the model, which named an epoch's build configuration with the build its engines report (entry 13); `Revisions` found one of the design, restated (entry 5).
- **Not established.** That the implementation refines the model: the enumeration is bounded (seven configurations, at most nine inputs, one event per wake), the traces are of the runs made (on the tree of `97bcfadae` with this work's commits, since the head of the time served no checkpoint), and the system around the updater is modelled, not checked: the engine's switch bucket by bucket (`crates/engine/src/process/generation.rs`), the Storage Server's claims and retirement, the drain's migration and the blocks are the updater's environment here, stated as the model states them; liveness is not stated. Nothing is proved.
