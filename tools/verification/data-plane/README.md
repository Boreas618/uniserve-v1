# The KV data plane's design model

The model of `specs/kv-data-plane.md`: the KV cache stack's data plane across replicas and nodes. Pages are addressed by content key on three tiers (a replica's device memory, its node's host tier, Mooncake Store); a page lies on the ranks of its replica's tensor-parallel layout, each rank holding its heads' slice, a host page in the region of one layout, and the store keeps an object per key and layout; a cluster directory summarises what each node holds and may lag it; a prefill-to-decode handoff moves a request's pages by push into pages the decode reserved, by a read of the prefill's device pages under a lease, or by a pull by key from the host tier or the store, a push or a read writing the decode's ranks one at a time from the source ranks that hold their heads (head-range resharding between two layouts) and failing at any time; its unkeyed items (the tail after the last full page, a hybrid model's live recurrent state) are pushed, read or computed by the decode, never pulled; the KV program's tiering moves copy pages between tiers on the directory's account; and the configuration's convergence switches roles and epochs at any step. Every part of the stack it abstracts is an assumption with its named check (`specs/kv-data-plane.md` §1 and §5). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `KvPlane.tla`, the design model and its environment: the convergence's role and epoch switches under the assumptions E1 to E4, Mooncake Store under M1, each node's buffer pool under B1 (`specs/kv-data-plane.md` §5). Each hazard is behaviour switched on by its name in `Hazards`: `StaleAddress`, `EarlyRelease`, `Unfenced`, `UnreservedPush`, `KeyedTail`, `SeedBlind`, `SeedlessKey`, `RoleFlush`, `SameRank`, `LayoutBlind`, `ReserveFirst`, `UnleasedHold` (`specs/kv-data-plane.md` §3). Apalache's type annotations are comments TLC ignores |
| `properties/` | `PlaneSafety.tla`: D1 to D7, D9 and G1 as formulas over `KvPlane` (D1 is the stack's core invariant: every content a request reads is what its key, or its live state, names); `PlaneFinality.tla`: D8 under weak fairness of each request's own steps; `PlaneWitness.tla`: behaviours the design must reach, each stated as never happening so that TLC reports it; `properties.toml` lists them |
| `proof/` | `PlaneInductive.tla`: the inductive invariant `IndInv` and the proof's assumptions `Design` and `Sizes`; `PlaneProof.tla` (initiation, safety from `IndInv`, the shared lemmas), `PlaneStep1.tla` to `PlaneStep6.tla` (the inductive step, action by action), `PlaneStep.tla` (its assembly, `Spec => []Safety` and `Spec => ConfigUntouched`) |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`), each also checking `IndInv` and `ASSUME Sizes`; `MC_Apalache.tla`, the constants and generated states for Apalache |
| `scripts/` | `tlc.sh`, one configuration; `suite.sh`, every run with the verdict expected of it; `prove.sh`, the TLAPS proof; `apalache.sh` and `apalache_step.sh`, Apalache |
| `log.md` | Every run with the prediction written before it and its outcome |

The tools are TLC (`tla2tools.jar` 1.8.0) under a JDK 21, Apalache 0.63.0 and TLAPS (`tlapm`) with z3, in `TLA_TOOLS` (default `/workspace/dev/tools/tla`). A configuration runs from `configs/` with `model/`, `properties/` and `proof/` as TLC's library; TLAPS proves a module in `proof/` with the other two folders on its include path. TLC's states and logs go to `$TLC_LOGS`, by default `artifacts/verification/data-plane/` under the repository, and the states are removed when a run ends.

| Configuration | What it searches |
| --- | --- |
| `MC_Handoff` | One request (a full page, a tail) from a prefill replica on one node to a decode replica on another: every path, the directory reported and lagging, three tiering moves, every eviction |
| `MC_Reuse` | Two requests of one prefix (a full page, a tail) through one prefill and one decode replica on one node: reuse of a cached page on either side, a request's pages taking pages another released or aborted, a pull from the store after one move puts the page there |
| `MC_Stale` | Two requests of two prefixes, full pages alone, one host page and two moves: the directory reports a page under one key while it comes to hold the other; the store's events lag |
| `MC_Switch` | Two requests of one prefix on two replicas on two nodes while up to two role or epoch switches happen at any step, over two seeds; the device tier alone |
| `MC_Reshard` | One request between a replica of two ranks (one head each) and one of one rank (both heads), both mixed, so the handoff reshards either way; a host page of each layout, two moves |
| `MC_Hybrid` | `MC_Handoff` with a hybrid model's live state beside the tail, three device pages per replica, two moves |
| `MC_Finality` | `MC_Handoff` without symmetry, under `FairSpec`, for D8 |
| `MC_FinalityReshard`, `MC_FinalityHybrid`, `MC_FinalityStale`, `MC_FinalityReuse`, `MC_FinalitySwitch` | A configuration of each other design configuration's features without symmetry, under `FairSpec`, for D8 (`log.md` entry 21) |
| `MC_FinalityRoom` | Two requests routed across two replicas of one page each, under `FairSpec`, for D8's room across replicas: it holds, and fails with `ReserveFirst` or `UnleasedHold` |
| `MC_Apalache` | The constants and generated states for Apalache (`ConstInit`, `ConstInitTwo`) |

## Running the checks

```bash
tools/verification/data-plane/scripts/suite.sh                     # every part
tools/verification/data-plane/scripts/suite.sh hazards witnesses   # the quick parts
tools/verification/data-plane/scripts/tlc.sh MC_Handoff
HAZARDS=StaleAddress tools/verification/data-plane/scripts/tlc.sh MC_Stale
ONLY="NoPullStore" tools/verification/data-plane/scripts/tlc.sh MC_Handoff
```

```bash
tools/verification/data-plane/scripts/prove.sh                     # the TLAPS proof, every module
tools/verification/data-plane/scripts/apalache.sh --init=IndInit --inv=Safety --length=0 --cinit=ConstInit
CINIT=ConstInitTwo tools/verification/data-plane/scripts/apalache_step.sh OUT
```

`TLC_WORKERS` and `TLC_HEAP` set TLC's workers and its Java heap (defaults 32 and 32g); `suite.sh` runs the design's configurations but `MC_Switch` side by side (72 workers), then `MC_Switch` alone, about 80 minutes on 96 workers and a 200 GB heap (`SWITCH_WORKERS`, `SWITCH_HEAP`); the hazards and witnesses each stop at their violation within seconds.

## What is established

Terms. Proved: safety of the design model, under the stated assumptions, by TLAPS with every obligation proved and none omitted. Checked: no violation in a complete search of a stated configuration. A run that times out or stops at a bound is INCONCLUSIVE. `log.md` holds each claim's runs and figures.

- **Proved (TLAPS), under `Design` (no hazard switched on), `Sizes` (`proof/PlaneInductive.tla`: the constants well typed, the model's names distinct, at least one rank, the pages of a request ending distinct prefixes) and the model's `ASSUME Cover` (every layout gives every head to a rank).** `Spec => []Safety`, where `Safety` is D1 to D7 and D9: `Init => IndInv` and `IndInv => Safety` (`PlaneProof`), the inductive step for every action (`PlaneStep1` to `PlaneStep6`) and its assembly (`PlaneStep`); and `Spec => ConfigUntouched`, G1 (`PlaneStep`). 3,813 obligations, every one proved (`log.md` entries 20 and 25).
- **Checked (Apalache), for the constants of `MC_Apalache` and collections of at most four elements.** `Init => IndInv`, `IndInv => Safety` and the non-vacuity of `IndInit` (a state with a copy in flight) for both `ConstInit` (two layouts, a request with a live state) and `ConstInitTwo` (two requests); the inductive step of `IndInv` for each group `Next1` to `Next17` for both (entry 19).
- **Checked (TLC).** `IndInv`, D1 to D7, D9 and G1 hold, and `ASSUME Sizes`, in `MC_Handoff` (994,647 distinct states), `MC_Reshard` (450,739), `MC_Hybrid` (1,027,237), `MC_Stale` (29,623,454), `MC_Reuse` (134,032,478) and `MC_Switch` (755,805,149) (entry 25).
- **D8, finality, checked and not proved,** under weak fairness of each request's own steps, of the moves' ends and of eviction (`PlaneFinality.tla`), in `MC_Finality` (3,972,475 distinct states), `MC_FinalityReshard` (1,801,005), `MC_FinalityHybrid` (117,307), `MC_FinalityReuse` (2,347,181), `MC_FinalityStale` (13,828,985) and `MC_FinalitySwitch` (18,893,465), configurations of the features of `MC_Handoff`, `MC_Reshard`, `MC_Hybrid`, `MC_Reuse`, `MC_Stale` and `MC_Switch`, and in `MC_FinalityRoom` (81,357), two requests routed across two replicas of one page each (entry 25). Room for a request's pages across replicas is the model's own: the decode reserves only once the prefill has computed, all its pages at once or none (`Reserve`), and the prefill holds its pages under the lend's lease, released at any time from the computation on, after which the handoff refuses a push or a read and the decode computes (`Release`, `Choose`); with either rule taken away (`ReserveFirst`, `UnleasedHold`) `MC_FinalityRoom` violates D8 (entries 23 and 25). The buffer pool implements both: an import reads only a standing lend and takes its blocks all at once or none, and a lend ends when its lease passes (`crates/storage-server/src/buffer_pool/lends.rs`; `imports_across_two_replicas_that_wait_on_each_other_s_lends_end_with_the_leases`). Within one replica's region, room is the scheduler's admission's (`KvScheduler` S6). Not checked in the design configurations themselves: liveness checking admits no symmetry, which multiplies their states by up to 72 (`MC_Switch` would have tens of billions). Not proved: a proof ranks every request's progress through every other request's and the environment's steps and shows each of its steps enabled while it waits, by `ENABLED` over the whole model; that proof is not written.
- **Each guard is needed.** Each hazard violates the property `suite.sh` states for it: `EarlyRelease` D4, `UnreservedPush` D3, `KeyedTail` D6, `Unfenced` D1, `StaleAddress` D2 or D1, `SeedBlind` D1, `SeedlessKey` D1, `RoleFlush` D3, D4 or D5, `SameRank` D9, `LayoutBlind` D2, `ReserveFirst` and `UnleasedHold` D8 (in `MC_FinalityRoom`); and, checked alone, the wrong content itself (D1) for `KeyedTail`, `EarlyRelease`, `UnreservedPush`, `RoleFlush` and `SameRank`.
- **Not vacuous.** Every witness is violated: each path delivers a page, a read delivers the tail, a pull the directory chose misses and is computed, a read whose lease expired is computed, a failed push is computed, a request reuses another's cached page, a handoff between replicas of two seeds decodes, a request decodes on a replica switched away from decoding, a push or read between two layouts delivers a page, a pull between two layouts misses, a hybrid model's live state is pushed, read and computed, and a handoff chosen after the prefill's lease passed decodes with the decode computing its pages.
- **The model's assumptions and their checks.** Every part of the stack the model abstracts is an assumption with the check that establishes it, a proof, another model or a named test (`specs/kv-data-plane.md` §1 and §5).
- **Not established.** That the implementation refines the model: no trace of a serving run is checked against it. `specs/kv-data-plane.md` §6 maps each variable and action to its code or its target place.
