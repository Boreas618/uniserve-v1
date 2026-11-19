# The Storage Server's device storage model

The model of the Storage Server's device storage and of its Transfer Server (`specs/storage.md`, `crates/storage-server`), and what checks the server against it. A deployment is claimed by its heads; a claim's epochs retain tensors per scope; read-only and exclusive tensors lie in storages, exclusive ones with one writer and standbys; a claim or a write shoots down the processes it supersedes; a quota per deployment and GPU counts every storage once, what each scope and epoch's processes reserve and what a lost process leaves for its relaunch, and the Transfer Server's reservations; the Transfer Server runs tasks by priority, which a cancellation, a deadline or its loss ends; a restart in place hands everything to a successor. Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `DeviceStorage.tla`, the design model and its environment: heads and worker processes that connect, start with any token their deployment was given or none, send any request in any order and die; a Transfer Server process that copies chunks of its tasks, may die or lose its connection at any step and is reaped. Each hazard is behaviour switched on by its name in `Hazards`: eight are the code as it was built before the model found it wrong (`EarlyEnd`, `ShrinkingLimit`, `UnadmittedReplace`, `StaleAccess`, `ForeignRead`, `KeptChildReservation`, `log.md` entry 1; `UnheldEpoch`, entry 2; `BlindPromote`, entry 3), five take a guard of the design away (`NoAdmission`, `UnfencedWriter`, `PriorityBlind`, `TrialVisible`, `BusyHandover`). `StorageTrace.tla`, a run of the server as one behaviour of the model from its first state |
| `properties/` | `StorageSafety.tla`: S1 to S6 as formulas over `DeviceStorage`, invariants and properties of steps (`Scoped`, `Retired`, `PriorityOrder`, `HandsOver`); `StorageFinality.tla`: S7 under `Fairness`; `StorageWitness.tla`: behaviours the design must reach, each stated as never happening so that TLC reports it; `properties.toml` lists them with their status |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`) |
| `scripts/` | `tlc.sh`, one configuration; `suite.sh`, every run with the verdict expected of it; `trace.py`, a run's trace checked against the model; `tests.sh`, the Storage Server's integration tests, each test's run checked |
| `log.md` | Every run with the prediction written before it and its outcome |

The tools are TLC (`tla2tools.jar` 1.8.0) under a JDK 21, in `TLA_TOOLS` (default `/workspace/dev/tools/tla`). A configuration runs from `configs/` with `model/` and `properties/` as TLC's library; TLC's states and logs go to `$TLC_LOGS`, by default `artifacts/verification/device-storage/` under the repository.

## Properties

| # | Name | Formulas | Statement |
| --- | --- | --- | --- |
| S1 | Quota | `QuotaBound` | Usage never exceeds a quota: per deployment and GPU, its storages (each once), the largest reservation of each item of each scope and epoch, and the Transfer Server's reservations add up to at most the smallest limit its epochs stated |
| S2 | Claim | `Scoped`, `OneWriter` | A claim's storage is reached only through its claim: every tensor a request maps, retains or puts, every task's region and every reservation goes to a process of its deployment's current claim; a tensor only to its own deployment, and one an epoch on trial keeps to that epoch alone; one live process writes an exclusive tensor |
| S3 | Handover | `HandsOver`, `ReservedLive` | A restart in place hands over everything: the handover changes nothing the server holds, and no reservation outlives the process that made it |
| S4 | Task end | `TaskEnd` | A task's completion is produced only after it stopped touching its blocks: no chunk of an ended task is in flight, and none starts after its end. The buffer pool model's A5 (`buffer-pool/`) |
| S5 | Retirement | `Retired` | An epoch's retirement releases its storage |
| S6 | Priority | `PriorityOrder` | The Transfer Server copies a chunk of a task of the highest priority among those with chunks to copy |
| S7 | Task finality | `TaskFinality` | Every task the server holds ends, at the latest once it is told to stop (a cancellation, its deadline, its owner's close) or its Transfer Server is lost, under weak fairness of the Transfer Server's own steps, of the server's reaping and settling of a lost Transfer Server, and of the end of a Transfer Server whose connection closed. The liveness the buffer pool model takes of a task (its P4) |

| Configuration | What it searches |
| --- | --- |
| `MC_Claims` | Two heads of one deployment claiming it in turn; two processes of one scope (two generations) putting, mapping, writing, standing by, promoting and releasing an exclusive tensor; epochs claimed, published, unclaimed, kept as their weights, retired and claimed again; a new head shooting the previous claim's processes down |
| `MC_Quota` | Two processes of one scope stating a limit, reserving, putting a read-only tensor's storages of one and two bytes (one in place of the other epoch's copy), ending in order or lost and leaving their reservations to a relaunch; the Transfer Server's reservation; two epochs, one on trial |
| `MC_Tasks` | One process's two tasks of two priorities over an exclusive tensor, one with a deadline; the Transfer Server copying, cancelled, dying, losing its connection, reaped and started again |
| `MC_Restart` | A process holding a tensor, reserving and copying; the Transfer Server reserving; a restart in place begun, given up or handed over at any step, the successor's Transfer Server started |
| `MC_Foreign` | Two deployments on one server, each claimed by its head, a process of each putting and mapping one read-only key on one GPU under quotas |
| `MC_Finality` | `MC_Tasks` under `FairSpec` with one Transfer Server and one restart in place, for S7, its liveness checked on the whole state graph |

## Running the checks

```bash
tools/verification/device-storage/scripts/suite.sh                    # every part
tools/verification/device-storage/scripts/suite.sh hazards witnesses  # the quick parts
tools/verification/device-storage/scripts/tlc.sh MC_Quota
HAZARDS=ShrinkingLimit tools/verification/device-storage/scripts/tlc.sh MC_Quota
LIVE=1 TLC_STATES=/local/disk tools/verification/device-storage/scripts/tlc.sh MC_Tasks   # S7 under FairSpec
tools/verification/device-storage/scripts/tests.sh                    # the server's tests against the model
tools/verification/device-storage/scripts/trace.py TRACE_DIR          # one run's trace
```

`TLC_WORKERS` and `TLC_HEAP` set TLC's workers and its Java heap; `suite.sh` runs the design's configurations side by side.

## What is established

Terms. Checked: no violation in a complete search of a stated configuration. A run that times out or stops at a bound is INCONCLUSIVE. Nothing in this model is proved. `log.md` holds each claim's runs and figures.

- **Checked (TLC).** S1 to S6 hold in `MC_Claims` (132,718,532 distinct states, depth 39), `MC_Tasks` (24,643,274, depth 33), `MC_Restart` (7,430,990, depth 32) and `MC_Foreign` (1,147,588), each searched completely (`log.md` entry 6). S7 holds in every configuration with a task, each with no symmetry and its liveness check over the whole state graph: `MC_Finality` (34,578,070 distinct states, depth 33, with S4 and S6; entry 7), and `MC_Tasks` (24,643,274) and `MC_Restart` (7,430,990) under `FairSpec` on their own constants (`tlc.sh` with `LIVE`, with S1 to S6; entry 8); `MC_Claims`, `MC_Quota` and `MC_Foreign` have no task. Not proved: a proof ranks each task's chunks through the Transfer Server's steps, its loss and the server's reaping with `ENABLED` over the whole model; S7 rests on a chunk the Transfer Server copies completing or failing, the transports' (`../README.md`, Composition, Liveness). `MC_Quota`, the quota's rules, completes with no violation (319,437,140 distinct states, depth 32, 3 h 33 min; `artifacts/verification/device-storage/suite7/`).
- **Each guard is needed.** Each hazard violates the property `suite.sh` states for it: `EarlyEnd` S4, `ShrinkingLimit`, `UnadmittedReplace` and `NoAdmission` S1, `StaleAccess`, `UnheldEpoch`, `BlindPromote`, `ForeignRead` and `TrialVisible` S2 (`Scoped`), `UnfencedWriter` S2 (`OneWriter`), `KeptChildReservation` S3, `PriorityBlind` S6, `BusyHandover` S7.
- **Not vacuous.** Every witness is violated: a new head's claim after a shoot-down, a promotion over a superseded writer, a quota filled to its limit, a task ended after its Transfer Server was lost, a cancelled task ended with chunks left, a lower-priority task waiting while a higher one copies, a handover with tensors retained.
- **Defects found.** The model found eight behaviours of the code that break S1 to S4, each fixed in `crates/storage-server` with its test (`log.md` entries 1 to 3), and two faults of its own, written back into it (entries 2 and 3).

## The implementation against the model

- **The server's trace.** With `storage_config.server_trace` the Storage Server records every event that changes what this model states of it, with its arguments, the outcome it decided, and its state after it in the model's terms (`crates/storage-server/src/trace.rs`); a restart in place's successor goes on in a file of its own from the state it resumed with.
- **What a property of steps reads.** `Scoped` is stated of what a step grants: a retainer a tensor gains must be borne by some process that may be granted it, so a grant of a retainer another process of the same scope and epoch already bears is the latter's; a get that finds nothing changes nothing and is no step.
- **A run as one behaviour (`trace.py`).** A run's records become the model's actions with the recorded arguments (`StorageTrace`): a worker's hello is its process's start and connection, a shoot-down's end its process's death and the end, the Transfer Server's reaping its death and the reaping; the last action of each record must reach the recorded state, and a request the server refused must have no action of the model enabled. TLC takes the run from the model's initial state, so every state is one the model reaches and every step one it takes; an altered record (a refused limit recorded as served) is not accepted.
- **The Storage Server's tests (`tests.sh`).** The crate's integration tests record their servers' traces, one directory per test, and every test's run is checked: of the 67 tests that run on a host, 55 runs are accepted and 12 hold what the model leaves out, each named (a host region's part, a process the server follows for a buffer pool session, a buffer pool's own task, a region of another host); none is rejected (`artifacts/verification/device-storage/tests/verdicts.txt`). The runs accepted cover claims and their refusal while a head is connected, shoot-downs of a previous claim's and a superseded writer's processes, retention by scope and epoch, unclaims, publication, rollback and keeping weights, standby and promotion, every quota rule (largest reservation per scope, a lost rank's reservation kept for its relaunch, withdrawal, retirement, a commit's handover of segments, a limit below the usage refused), and the Transfer Server's tasks: priorities, cancellation, a throttle, a crash and its successor.
- **A restart's trace.** `restart::a_restart_in_place_under_load_hands_everything_over` restarts a server in place while four workers map, reserve and copy through the Transfer Server; the predecessor's and the successor's records are accepted as one behaviour, the handover a step of the model that changes nothing the server holds.
- **Not established.** Nothing is proved: the properties are checked in bounded configurations, and an accepted run is one behaviour. Outside the model, and outside what a run's check covers: a host region's parts and the buffer pool's sessions, tasks and the processes the server follows for them (`buffer-pool/`), an epoch's weights moved to host storage and back, a storage packed with several tensors at once in the configurations (a run's puts of several tensors are taken as they are), host storage admission, regions of another host or of the NVLink fabric, the byte bounds of a task's spans, a shoot-down that fails, and the Transfer Server's copies themselves, which the model takes as chunks. A process's mapping of a storage the server released (a trial epoch's storage another epoch's put took the place of, a released storage the Transfer Server still copies) is not counted by a quota, and the model's S1 is about the quota's account.
