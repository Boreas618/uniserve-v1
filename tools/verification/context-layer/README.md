# The context layer's design model

The model of the context layer: the operations the base performs on the contexts a model declares, stated over the positions of each request, with the properties a declaration promises. The layer speaks positions only. The buffer pool below it owns pages, frames, capacity and the identities of the blocks it names; the layer keeps, per request, which of its positions are private and which lie in a shared block it names by key, the reservations of its steps in flight, its publish rules and its keys. Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Contexts.tla`: requests with their records, the contexts a model declares (`append` or `overwrite`, with `window`, `content`, `ahead` — a step writes the context past its bound, a drafter's chain — and `after` — a position depends on the token after it), and the base's operations on them: `Admit` (map by key the deepest block boundary every context reaches, or nothing for a request of `SkipReading`, which skips reading the prefix cache; an overwritten value copied from its snapshot; past that boundary, when every context takes a tail, continue from the deepest tail every context holds, short of the record's last token, cloning it into a private block the request writes), `Pick` (reserve private positions for a step's bound past the committed positions and every step in flight, and each context's `ahead` past them: `Reserve` of at most `MaxBound` positions), `Import` (P/D disaggregation: a request of `Imports`, with no step in flight, reserves the positions through the depth a prefill host computed, within its record, as one step past the step bound; the prefill host computes it as its `Forward` and the ordinary `Commit` publishes what it filled under the layer's own keys), `Placed` (the pool placed the oldest reservation), `Short` (the pool could not place the reservations it was asked for: the steps not placed are dropped), `Forward` (the device computes the oldest placed step that has not run from its progress, writes the step's positions and its drafter's chain, and settles each overwritten value on the state after the positions that stood), `Commit` (the oldest step lands: record the tokens it committed, publish filled blocks under keys that cover `after` tokens, take a snapshot of each overwritten context the base lists at the deepest boundary committed (none when the kept positions cross no boundary: a decode step inside a block, or one whose drafts past the boundary were rejected), drop what left a window, release what no step in flight still reserves; a request of `NoWrite`, whose cache policy writes nothing, publishes nothing and takes no snapshot, its filled blocks staying its own), `Withdraw` (the newest step that has not run is dropped), `KeepTail` (a running request whose committed positions end inside a block, of a declaration whose every context takes a tail — appended, neither `content` nor `after` — publishes that partial block of each context under its tail key, `TailKey`, which names the prefix through its last committed position and is a leaf: no key chains from it, and its form is no block key's; the serving machine performs it before a request leaves as migratable), `Discard`, `Preempt` (`Victim::Request`), `Reclaim` (`Victim::Block`), `Learned` (the pool states a shared block it holds), `Store` (the pool's copy of a shared block to the host tier completed), `Load` (the pool loaded a block of the tier into a group: the only way a tier block counts there), `Demote` (`Reclaim` with the block's copy kept in the tier), `TierLearned` (the pool states that its host tier holds a block under a published key, one another scheduler stored; never a tail), `Fault(g)` (the steps in flight on group `g` are lost; a request of another group keeps its own), `Replace`, `Move`, `Forget` (an ended request's slot becomes reusable) and `AddRequest` (a request arrives in a reusable slot). Each hazard is behaviour that breaks one rule, switched on by its name in `Hazards`. `ContextsTrace.tla`: trace-alignment harness checking JSONL runs of `evoserve-core::Contexts` as behaviours of `Contexts` |
| `properties/` | `ContextSafety.tla`: the invariants and action properties below; `ContextWitness.tla`: behaviours the design must reach, each stated as never happening so that TLC reports it; `properties.toml` lists them |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`) |
| `proof/` | Unbounded TLAPS safety proof under `Assumptions == Design /\ Sizes`: `ContextInductive.tla` (`IndInv`, `Safety`), `ContextProof.tla` (initiation `InitInv`, safety implication `InvSafe`, shared arithmetic/set/sequence/key lemmas, and the per-request form `RInv` of `IndInv` with its frame lemmas `RInvFrame` and `OthersFrame`), `ContextStep1.tla` (`StepAdmit`, `StepPick`, `StepPlaced`, `StepForward`), `ContextStep2.tla` (`StepCommit`), `ContextStep3.tla` (`StepDiscard`, `StepPreempt`, `StepWithdraw`, `StepShort`, `StepForget`, `StepAddRequest`, `StepMove`, `StepReclaim`, `StepLearned`, `StepKeepTail`, `StepFault`, `StepReplace`), and `ContextStep.tla` (`Step` over `Inv == IndInv /\ TierKeyed /\ TailEver`, `LayerTailEver`, `Invariant`, `Safe`, `TierSafe`, `TailEverSafe`, `HandoffSafe`, `FaultSafe`, `RecordedSafe`, `WriteAroundSafe`) |
| `scripts/` | `tlc.sh`, one TLC configuration; `suite.sh`, the verification suite (`design`, `hazards`, `witnesses`, `verus`, `trace`, `bidirectional`, `rust-hazards`); `prove.sh`, the 5 TLAPS proof modules (using `z3-capped.sh`); `verus.sh`, in-place Verus verification of shipped `core/src/contexts/`; `trace.py`, Rust→TLC trace alignment of `evoserve-core::Contexts`; `tlc_drive.py`, TLC→Rust replay across the 13 design configurations; `rust_hazards.py`, the Rust-side baseline and the 31 hazards as mutations of the shipped code |
| `log.md` | Every run with its command, exact counts, log paths, and outcome |

| Property | States |
| --- | --- |
| C1 `Coherent` | Every position a running request reads holds what its record names: an appended position the content of its prefix (and of the token after it, with `after`), or with `content` of its own input; an overwritten value the value after the record's committed tokens |
| C2 `Retained` | A committed position of an appended context is never dropped while its request runs, unless its window passed it |
| C3 `Keyed` | A shared block's content is a function of its key; a key of a context declared `after` covers the tokens past its block |
| C4 `Snapshotted` | A snapshot is of a committed position |
| C5 `Isolated` | A position not private to a request holds nothing it wrote, a shared block a request holds is one its group knows, and every step's positions are reserved |
| C6 `Placement` | A step runs only over positions the pool placed |
| C7 `HandoffKeeps` | A request that changes groups keeps every position it holds: it computes nothing again |
| C8 `FaultKeeps` | A lost step costs a request only the positions it was given, unless it overwrote a value in place |
| C9 `Reserved` | Every position past a running request's committed ones through the bound of its steps in flight, and each appended context's `ahead` past them, is private to it |
| C10 `Published` | A shared block of a prefix, a snapshot or a tail holds positions some request committed: a step in flight, and the positions its `ahead` wrote, publish nothing |
| C11 `Recorded` | A request's record grows only by tokens the model samples |
| C12 `Released` | A request holds private positions only through its committed ones and the reservation of its steps in flight; one that is not running holds no step and no private position |
| C13 `Filled` | No private block of a running request that writes is filled by its committed positions: a commit publishes the blocks it fills; a request of `NoWrite` keeps them as its own |
| C14 `Windowed` | A running request holds no block of an appended context its window passed: a commit drops what leaves the window |
| C15 `SaltIsolated` | Every shared block a request holds is named under the request's own isolation key (its salt: an adapter's identity, a client's cache salt): requests of different salts share no block |
| C16 `TierKeyed` | A block the host tier holds holds what its key names, and a prefix or snapshot key there names tokens some request committed: a block loaded from the tier into a group is keyed there too |
| C17 `WriteAround` | A commit of a request of `NoWrite` publishes nothing: its group gains no shared block and no key is published |
| C18 `TailPrivate` | No request holds a tail by reference: a request that continues from a tail writes its private copy (the clone), so reclaiming, demoting or moving a tail never touches a request's positions |
| C19 `ShortHeld` | The private blocks of a running request at or past the lowest watermark of its unplaced reservations are exactly those they made private (`UnplacedOwn`), so a shortage releases only blocks the pool holds and drops, without a release, the blocks the pool gave up when it answered short (`ShortReleasesHeld`). Checked by TLC, not proved by TLAPS |

| Hazard | The rule it breaks | Violates |
| --- | --- | --- |
| `CommitAll` | Commit keeps only the positions that stood | `Coherent` |
| `KeepLive` | An overwritten value returns to the last committed position | `Coherent` |
| `SnapshotDraft` | A snapshot is taken at a committed boundary | `Snapshotted` |
| `ReclaimHeld` | Only a block nobody of its group holds is reclaimed | `Coherent` (also `Retained`, `Isolated`) |
| `WindowEarly` | A window drops only positions it no longer reads | `Retained` |
| `MapDeepest` | A request starts from the deepest position every context reaches | `Coherent` |
| `FaultKeep` | A value a lost step overwrote is invalid | `Coherent` |
| `Versionless` | A key carries the version of the code that wrote the block | `Keyed` |
| `PreemptStep` | A request is preempted only at a step boundary | `Isolated` |
| `MoveAppended` | Every context travels with a request that changes groups | `HandoffKeeps` |
| `FaultReleases` | A lost step releases only what it invalidated | `FaultKeeps` |
| `ReserveLanded` | A step reserves its bound past every step in flight at its bound | `Reserved` |
| `DiscardKeeps` | A request that ends releases what it and its steps in flight reserved | `Released` |
| `ForwardUnplaced` | A step runs only once the pool placed its reservation | `Placement` |
| `WithdrawRan` | Only a step that has not run is withdrawn | `Coherent` |
| `ShortPlaced` | A shortage drops only the steps the pool has not placed | `Coherent` |
| `ForgetRunning` | Only an ended request's slot is forgotten | `Released` |
| `AheadUnreserved` | A step reserves its contexts' `ahead` past its bound | `Isolated` (also `Reserved`) |
| `AheadKept` | A commit releases the landed step's `ahead` when no step stays | `Released` |
| `KeyShort` | A key of a context declared `after` covers the token after its block | `Keyed` (also `Coherent`) |
| `ShortReleasesUnplaced` | A shortage releases only the private blocks below the lowest watermark of the steps it drops, which the pool holds (`ShortReleased` releases every block past the kept reservation) | `ShortReleasesHeld` |
| `KeepFilled` | A commit publishes the private blocks the kept positions fill | `Filled` |
| `WindowLate` | A commit drops the blocks the window passed | `Windowed` |
| `Saltless` | A key carries the isolation key of the request that computes the block | `SaltIsolated` |
| `ReplaceInFlight` | A declaration changes only at a step boundary | `Released` |
| `LoadUncompleted` | A block of the host tier counts in a group only once its load completed (`AdmitHit`: admission takes a tier block as found) | `Coherent` (also `Isolated`) |
| `ImportStated` | What a request imports is named by the layer at its commit, never by the base (`ImportStated`: the base publishes the state after the d imported positions as the snapshot at the block boundary below d, E1 U08) | `Snapshotted` (also `Keyed`) |
| `TierPartial` | Admission starts from the deepest position every context reaches, overwritten contexts' snapshots included (`AdmitHit`: the appended contexts' depth taken for all) | `Isolated` |
| `PublishNoWrite` | A request of `NoWrite` publishes nothing it commits: its filled blocks stay its own and it takes no snapshot | `WriteAround` |
| `TailHeld` | Admission clones a tail into a private block of the request instead of mapping the tail (`Admit` maps `Ref(TailKey(...))`) | `Isolated` (also `TailPrivate`, `Coherent`) |
| `TailAhead` | A kept tail holds the committed positions of its block only (`KeepTail` keeps the block through the device's progress, positions steps computed that have not landed) | `Published` |

| Configuration | What it searches |
| --- | --- |
| `MC_Text` | Full attention: one appended context keyed by prefix; two requests whose prompts share a block; drafts, a lost step, a preemption, a change of declaration |
| `MC_Hybrid` | Qwen3.6: one appended and one overwritten context; the same requests, drafts and a lost step |
| `MC_Window` | A sliding-window context (one position, so a running request's window passes a block) beside one declared `content`; two requests of different prefixes; a lost step and a preemption |
| `MC_Content` | One context declared `content` alone; two requests of different prefixes whose blocks share inputs |
| `MC_Handoff` | The hybrid declaration, one request, two groups, up to two changes of group, a lost step |
| `MC_Groups` | The hybrid declaration, two requests whose prompts share a block, each on a group of its own, one change of group: the blocks a request brings meet those the other published there |
| `MC_Inputs` | A multimodal prompt: two requests whose prompts hold the rows of different inputs at the same positions (a row stands in the record as its identity, as the shipped keys cover the input's digest and the rows of each block), a context keyed by prefix and one keyed by content, a reused slot and a preemption. Hazard `RowsUnkeyed` (the configuration's `BlockKey <- InputBlockKey`) keys blocks by the placeholder tokens alone and violates `Keyed` and `Coherent` |
| `MC_Replace` | A change of declaration: the hybrid declaration, two requests whose prompts share a block, one step in flight, a preemption and a second version. A request that generated under the first version is admitted again under the second (witness `NoReplacedAdmitted`), where no block published under the first is found; `ReplaceInFlight` and `Versionless` are searched here |
| `MC_GroupFault` | A fault of one group: the hybrid declaration, two requests on groups of their own whose prompts share a block, one step in flight each and one lost step; the other group's request keeps its step in flight (witness `NoFaultSpared`) |
| `MC_Mtp` | Qwen3.6's multi-token prediction head: an appended context declared `ahead(1)` and `after(1)`; two requests that share their first block's tokens but not the token after it; drafts and a slot reused by the same prompt, which maps the blocks it published before |
| `MC_Tenants` | The hybrid declaration, two requests of the same prompt under different isolation keys, a slot reused by the first client, which maps the blocks and the snapshot it published before; neither client maps what the other published |

| `MC_Disagg` | P/D disaggregation with the hybrid declaration: the prefill host's request `r1` on `g1` and the decode host's `r2` on `g2`, of the same prompt and isolation key; `r2` (`Imports = {"r2"}`) imports what the prefill computed as one step past the step bound (`MaxBound = 1`), commits it and decodes; a lost step, the import's among them |
| `MC_SkipReading` | Full attention, two requests of the same prompt; `r2` (`SkipReading = {"r2"}`, as a request whose cache policy reads nothing or that scores its prompt) starts every admission at 0, its re-admission after a preemption included, its commits map the blocks `r1` published under the same keys, and `r1` maps what `r2` published |
| `MC_NoWrite` | The hybrid declaration, two requests of the same prompt; `r2` (`NoWrite = {"r2"}`, as a request whose cache policy writes nothing) maps what `r1` published, the snapshot included, and keeps every block it fills as its own, taking no snapshot; `r1` maps nothing of `r2`'s (witness `NoUnwritten`: `r2` reaches its length holding a block it filled) |
| `MC_Tail` | Tails: full attention beside a sliding window of one position, both keyed by prefix, blocks of two positions; two requests whose prompts share their first block and whose records continue the same tokens, one preemption, up to two steps in flight of one position each. A request that committed an odd number of positions keeps its partial last block as a tail of each context; it, once preempted, or the other request is admitted past its full blocks into a private copy of the tail (witnesses `NoTail`, `NoTailHit`) |
| `MC_Tier` | The hybrid declaration with a host tier of two blocks (`MaxTier = 2`): the first request publishes its first block and the snapshot after it, which the pool stores or demotes, or states that its tier holds as another scheduler stored them (`TierLearned`); the second request, whose prompt shares the block, maps them only once the pool loaded them back, and from the deepest position both contexts reach |

Every configuration names each request's isolation key (`Salt`); all but `MC_Tenants` give every request the same one. Every configuration but `MC_Tier` sets `MaxTier = 0`: the tier holds nothing and no tier action is enabled, so their state graphs are those of entry 15. Every configuration but `MC_Disagg` sets `Imports = {}`: no request imports, so their state graphs are those of entries 16, 17 and 19. Every configuration but `MC_SkipReading` sets `SkipReading = {}`: every request reads the prefix cache, so their state graphs are unchanged by entry 21. Every configuration but `MC_NoWrite` sets `NoWrite = {}`: every request writes, so their state graphs are unchanged by entry 22.

## The model's actions in the tree

| Action | Where the tree performs it |
| --- | --- |
| `Admit`, `Pick`, `Import`, `Placed`, `Short`, `Forward`, `Commit`, `Withdraw`, `Discard`, `Preempt`, `Reclaim`, `Learned`, `Store`, `Load`, `Demote`, `TierLearned`, `Fault`, `Replace`, `Move`, `Forget`, `AddRequest` | The inputs of `evoserve_core::contexts::Contexts` (`core/src/contexts/`), one verified operation each (`ops_*.rs`), with the 1-to-1 `spec fn` of each action in `spec.rs`. The serving machine composes it with the core `Requests` and `Scheduler`; a reservation (`Output::Picked`) is performed as a buffer-pool grow, answered by `Placed` or `Short`; an import's (`serving::Import`) as a grow the pool fills from the prefill host, answered by `Placed`, `Forward` and `Commit` (`Import::imported`) or `Short` (`Import::failed`); a host-tier store or demotion (`serving::Store`) is answered by `Store` or `Demote`, a load (`serving::Load`, `serving::Prefetch`) by `Load`; the blocks the pool's host tier holds for a continuation (`serving::List::listed`, its `tiered` blocks) are taken as `TierLearned` |

Keys are SHA-256 chain digests (`core/src/contexts/keys.rs`): a request's record is chained block by block once from the root of its isolation key (a `content` block's tokens and rows chained from the same root), each block with the digest and the rows of every input of the prompt that lies in it (`Placeholder`), and a key is the digest of the declaration's version, the context, its form, the chain value of the prefix it covers and the `after` tokens past it. The model's tokens are abstract: an input's row is a token of its own, its identity, which is what the shipped chain covers (`MC_Inputs`). The model's key carries the isolation key as its fifth component, which the shipped chain covers through its root (`MC_Tenants`). Named backend assumption H1: these digests do not collide. The model's keys are their token preimages; the shipped layer compares digests, and its proof keeps every shared block a request maps the block under the digest of the request's own key for it, which H1 makes the block of the request's own prefix.

## Running the checks

```bash
# Full verification suite (design + hazards + witnesses + verus + trace + bidirectional + rust-hazards)
EVOSERVE_TOOLS_DIR=/path/to/tools tools/verification/context-layer/scripts/suite.sh
tools/verification/context-layer/scripts/suite.sh hazards witnesses
tools/verification/context-layer/scripts/tlc.sh MC_Hybrid
HAZARDS=KeepLive tools/verification/context-layer/scripts/tlc.sh MC_Hybrid
ONLY="NoSnapshotHit" tools/verification/context-layer/scripts/tlc.sh MC_Hybrid

# TLAPS unbounded safety proofs (all 5 modules)
TLAPS_THREADS=16 tools/verification/context-layer/scripts/prove.sh

# In-place Verus unbounded proof of shipped `core/src/contexts/`
tools/verification/context-layer/scripts/verus.sh

# Rust -> TLC trace alignment (export evoserve-core::Contexts traces + TLC check pos & neg)
tools/verification/context-layer/scripts/trace.py

# TLC -> Rust replay across the 13 design configurations
tools/verification/context-layer/scripts/tlc_drive.py

# Rust-side baseline and the 31 hazards as mutations of the shipped code
tools/verification/context-layer/scripts/rust_hazards.py
```

The TLA+ tools are TLC (`tla2tools.jar`) under JDK 21 and TLAPS (`tlapm`) in `TLA_TOOLS` (resolved via `$TLA_TOOLS` or `${EVOSERVE_TOOLS_DIR:-../tools}/tla`). `TLC_WORKERS` and `TLC_HEAP` set TLC's workers and Java heap; TLC logs go to `$TLC_LOGS` (default `artifacts/verification/context-layer/`) and state directories are removed on exit. `TLAPS_THREADS` sets `tlapm` worker threads; per-module proof logs are written to `proof/<module>.log` with fingerprints cached in `proof/.tlacache/`. `verus.sh` runs Verus (`$VERUS` or `verus` on `PATH`, `--num-threads "${VERUS_THREADS:-8}"`) on shipped `core/src/lib.rs`, verifying every module of `core/src/contexts/`, and writes its log to `artifacts/verification/context-layer/verus-contexts.log`. `tlc_drive.py` and `rust_hazards.py` compile an isolated minimal `evoserve_core` crate (`collections`, `key`, `sha256`, `machine`, `contexts`) with `rustc --edition=2024 -C panic=abort` against cached `vstd`/`verus_builtin`/`verus_builtin_macros` artifacts.

## What is established

Terms. **Proved (TLAPS):** mathematically proved for all parameters satisfying `Assumptions == Design /\ Sizes` (any requests, groups, prompts and vocabulary, any finite set of contexts with any declarations that keep the declaration rules, and any block size, windows, `ahead`, lengths, bounds, versions, and drafts). **Proved (Verus):** statically verified by SMT over the unbounded shipped Rust state machine (`#![forbid(unsafe_code)]`). **Checked (TLC):** no violation in a complete exhaustive search of a stated finite configuration. `log.md` holds each run's commands, counts, and log paths.

- **Proved (TLAPS, 7,898/7,898 obligations, 0 failed).** Under `Assumptions == Design /\ Sizes`, `Spec => [](IndInv /\ TierKeyed)`, `Spec => []Safety` (C1–C6, C9, C10, C12–C15), `Spec => []TierKeyed` (C16), `Spec => HandoffKeeps`, `Spec => FaultKeeps`, `Spec => Recorded` and `Spec => WriteAround` (C17) (`log.md` entry 22): `ContextProof` 1,879, `ContextStep1` 2,052, `ContextStep2` 1,294, `ContextStep3` 1,702, `ContextStep` 971 (`log.md` entry 25). `Pick` and `Import` share `StepReserve`, the reservation of a step of any bound that fits the request's length.
- **Proved in place (Verus).** Every module of `core/src/contexts/` verifies with zero `assume`, `admit`, `external_body`, `unsafe` or `serde` (`log.md` entry 12). `Contexts` implements `Machine`: `take` performs, for every input, the 1-to-1 `spec fn` of its `Contexts.tla` action or changes nothing but its output queue, and preserves the inductive invariant `wf()` (`spec.rs`); `lemma_wf_implies_safety` (`safety.rs`) derives C1–C6, C9, C10, C12 and C15 from it (C15 for every shared cell a request holds: an appended block by its block key from `content_inv`, a snapshot of an overwritten context by its snapshot key at the depth it holds from `snap_inv`), `req_inv` states C13 and C14 (a request of `NoWrite` keeps the private blocks it filled, which its window still reads: `spec_filled_own`), `lemma_commit_writes_around` states C17, and each action's preservation lemma (`lemma_*_preserves` in `ops_*.rs`) ensures C7, C8 (where the action keeps it) and C11. `tier_inv` (C16) keeps every block of the host tier keyed and of a committed prefix, a block the pool states its tier holds (`TierLearned`) included; `Load` adds a block to a group only from the tier's own entry, never from a key the pool states. C1 holds the private positions to the content of the device's record and the shared blocks a request maps to the digest of its own key (H1). Exec state is linear in the tokens: committed prefixes and contents are ghost, a step keeps only the tokens past the record before it, and a slot whose request ended is reused.
- **Checked (TLC).** Every invariant and the action properties hold in complete searches of `MC_Content`, `MC_Handoff`, `MC_Window`, `MC_Groups`, `MC_Hybrid`, `MC_Mtp`, `MC_Tenants`, `MC_Inputs`, `MC_Replace`, `MC_GroupFault`, `MC_Tier`, `MC_Disagg`, `MC_SkipReading` and `MC_NoWrite`; the search of `MC_Text` found no violation in 295,776,498 distinct states but did not complete. All 31 hazards violate their stated property and all witnesses are reached (`log.md` entries 12, 15, 16, 17, 19, 20, 21, 22 and 26). C19 `ShortHeld` (`UnplacedOwn`, `ShortReleasesHeld`) is checked in the complete search of `MC_Mtp` alone (`log.md` entry 26): it is not part of `IndInv`, and TLAPS does not prove it.
- **Rust → TLC trace alignment (`core/tests/trace_alignment.rs` + `model/ContextsTrace.tla` + `scripts/trace.py`).** Runs of `evoserve-core::Contexts` are exported as JSONL traces of their executable state and checked step by step by TLC against the unmodified `Contexts.tla` actions, which track the ghost contents and check every invariant of the configurations, the action properties and `TraceAccepted`: 8/8 positive traces (the host tier's, `TierLearned` among its inputs, and an import's among them) are accepted and 11/11 tampered traces are rejected at the tampered input (`log.md` entry 25).
- **TLC → Rust replay (`scripts/tlc_drive.py`).** TLC `-simulate` behaviours of all 13 configurations it replays (2,000 each, depth 60) drive the shipped machine step by step, checking its outputs, its executable state (each model key mapped to its digest) and `Contexts::check()` at every step, with 0 mismatches (`log.md` entry 25).
- **Rust-side hazards (`scripts/rust_hazards.py`).** The unmutated machine passes its workloads and Verus; each of the 31 hazards is a verbatim mutation of the shipped guard that implements its rule, shown to break its property by a runtime workload or, for a property of the ghost contents, by Verus rejecting the mutated operation (`log.md` entry 22).
- **Abstracted.** The buffer pool is its contract: it places a reservation in the order asked or reports it short, keeps a shared block under its key until it is evicted by `Victim::Block`, and states only blocks a request published (`Learned` takes a key some request published). The host tier holds the copies whose store completed and the blocks the pool states it holds under keys some request published (`TierLearned`); a load is stated by the pool once its copy into the group completed (`Load`). A lost step's overwritten value is invalid as a whole and the request starts again from what it can map; a request whose contexts are all appended loses only the positions it was given. A step chooses one token past its last position, so `after` is `0` or `1`.
- **Scope.** Safety is proved unbounded in TLAPS for the model and in Verus for the shipped code, and cross-checked with Rust→TLC trace alignment, TLC→Rust replay and Rust-side hazard mutations; liveness is not part of this model.
