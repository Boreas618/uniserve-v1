# The context layer's design model

The model of the context layer of `specs/design.md` §6.2 to §6.4: the operations the base performs on the contexts a model declares, stated as actions over the blocks of the buffer pool, with the properties a declaration promises. It was written and checked before the layer was built (`specs/design.md` §10.4, §14.3 F12). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Contexts.tla`: requests with their records, the contexts a model declares (`append` or `overwrite`, with `window` and `content`), and the base's operations on them: `Admit` (map by key, the deepest position every context reaches; an overwritten value copied from its snapshot), `Pick` (add private positions for the tokens the schedule gave, drafts among them), `Forward` (the runner writes the step's positions and each overwritten value in place), `Commit` (keep what stood, drop the rest, publish filled blocks, take a snapshot at the deepest boundary committed, drop what left a window), `Preempt` (`Victim::Request`), `Reclaim` (`Victim::Block`), `Fault` (the steps under way lost to a package's trap or a lost engine), `Replace` (a package replaced by one whose declaration changed) and `Move` (a request changes groups and its blocks, snapshots and overwritten values go with it). The buffer pool below is abstracted to its contract: a block is free, private or shared, lies in one group's memory, and each group holds a bounded number. Each hazard is behaviour that breaks one rule, switched on by its name in `Hazards` |
| `properties/` | `ContextSafety.tla`: `Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded` as invariants and `HandoffKeeps`, `FaultKeeps` as action properties; `ContextWitness.tla`: behaviours the design must reach, each stated as never happening so that TLC reports it; `properties.toml` lists them |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`) |
| `scripts/` | `tlc.sh`, one configuration; `suite.sh`, every run with the verdict expected of it |
| `log.md` | Every run with the prediction written before it and its outcome |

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
| `Admit` | The scheduler's admission: the deepest boundary every class accepts (`crates/engine/src/scheduler/kv/tables.rs`, `lookup`, `admission_requests`), its live block of each overwritten context, a private block of the context's class at `LIVE` in its table, and a recurrent state restored from the checkpoint its prefix ends at into it (`first_call_asks`, `restored`, `holds_state`, the batch's `StateCopy`) |
| `Pick` | The blocks of a call's positions (`first_call_asks`, `units_asked`), allocated by the buffer pool (`Allocate`) |
| `Forward` | The runner's forward over the slot's tables, the live block of each overwritten context written in place (`crates/engine/src/runner/causal_lm.rs`, `columns::fill_state`) |
| `Commit` | `commit_filled` and `give_up_behind` (`tables.rs`): full blocks and the checkpoint the call kept published under their keys, what left a window released; a verification's accepted tokens alone advance the recurrent state: the live block is settled on the block of the state after its last accepted token (`speculation.rs`) |
| `Preempt` | `Victim::Request`: the request ends as migratable and is submitted again with its tokens (`crates/engine/src/scheduler/schedule.rs`, `preempt`) |
| `Reclaim` | `Victim::Block`: a block of the shortage's blocks, evicted by key only while no request holds it (`Kv::blocks`, `Kv::victim`, `crates/engine/src/scheduler/kv/cache.rs`) |
| `Fault` | A scheduling policy that traps is instantiated again and its requests keep their blocks (`policy_failed`); a lost engine ends its requests as migratable, which resume from what they committed |
| `Replace` | A generation or an epoch whose layout differs: its requests look their prefix up by the new keys (`crates/storage/src/key.rs` roots a key at the weights' and layout's seed) |
| `Move` | The handoff: `Lend` of the prefill's owner, `Import` of its pages and of its state's checkpoint into the decode's owner (`crates/engine/src/scheduler/kv/handoff.rs`, `crates/storage-server/src/sessions/imports.rs`) |

## Running the checks

```bash
tools/verification/context-layer/scripts/suite.sh                     # every part
tools/verification/context-layer/scripts/suite.sh hazards witnesses   # the quick parts
tools/verification/context-layer/scripts/tlc.sh MC_Hybrid
HAZARDS=KeepLive tools/verification/context-layer/scripts/tlc.sh MC_Hybrid
ONLY="NoSnapshotHit" tools/verification/context-layer/scripts/tlc.sh MC_Hybrid
```

The tools are TLC (`tla2tools.jar` 1.8.0) under a JDK 21, in `TLA_TOOLS` (default `/workspace/dev/tools/tla`). `TLC_WORKERS` and `TLC_HEAP` set TLC's workers and Java heap (defaults 32 and 32g); TLC's states and logs go to `$TLC_LOGS`, by default `artifacts/verification/context-layer/` under the repository, and the states are removed when a run ends. The whole suite takes about 11 minutes on 64 cores, `MC_Groups` the longest.

## What is established

Terms. Checked: no violation in a complete search of a stated configuration. Nothing in this model is proved. `log.md` holds each claim's runs and figures.

- **Checked (TLC).** Every invariant and both action properties hold in `MC_Text` (1,340,658 distinct states), `MC_Hybrid` (729,773), `MC_Groups` (58,727), `MC_Window` (41,125), `MC_Handoff` (9,636) and `MC_Content` (622) (`log.md` entry 6, the whole suite).
- **Each guard is needed.** Each hazard violates the property stated for it (entries 3 and 6).
- **Not vacuous.** Every witness is violated: a request maps another's blocks by prefix and by content alone, starts an overwritten value from a snapshot, has a draft rejected, deduplicates a filled block, keeps its positions over a lost step and commits after it, commits after its own change of group, and reaches its length; a block nobody holds is reclaimed; a window drops positions; the declaration changes.
- **Abstracted.** The buffer pool is its contract: P1 to P3 of `tools/verification/buffer-pool` (one holder of a private block, a block committed only after the batch that wrote it, conservation of units) are what the model takes as atomic allocation, release and copy; the stamps, deferred work, tiers, regions, trial and the transfer of a move are that model's. Snapshots are taken at the deepest boundary a step commits, one per step. A lost step's overwritten value is invalid as a whole and the request starts again from what it can map; a request whose contexts are all appended loses only the positions it was given.
- **Not established.** The implementation against this model: no trace of the context layer is checked against it. Liveness is not stated.
