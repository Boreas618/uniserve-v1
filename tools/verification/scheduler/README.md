# The scheduler's side

The model of the scheduler's side of the buffer pool (`specs/scheduler-design.md` §3.4 to §3.6, §4.4, §4.5) and what checks it: what the scheduler believes of the cache (`Kv::cache`, the eviction order and the head it installs), its capacity view (`available`), admission, the asks ahead of the running requests (`allocate_ahead`), a shortage and its victims (`preempt`), the policy's choice of a step's work over its view of each request (the `arrival` policy's prefill and token passes), the step's batch, the requests it posts with the completion queue's room, `Victims`, `List`, and what it offers the host tier. Nothing here needs a device.

Its neighbours are the buffer pool of `specs/buffer-pool.md` §11 (each request answered from the pool's own cache in the order taken, a stamped request deferred until `completed` reaches its stamp, R3), an executor with one batch in flight that stamps the requests handed to it with its last launched batch (A2) and maps every completion's positions (A1), and another queue pair of the same region (an epoch of the same layout, another data-parallel rank) that caches, pins, unpins and evicts blocks and takes units at any time, a bounded number of times. A block is one unit and a call computes one block.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `KvScheduler.tla`, the design model and its neighbours. The scheduler's loop is one action, `Step`, as `Scheduler::step` is one pass of one thread. Each hazard of the system as built is behaviour switched on by its name in `Hazards`: `ViewUnheld` (the policy is told a prompt chunk whose block is not held, the tree before this model), `NoResync` (a `Full` leaves the view as it was, the tree before this model), `TrustView` (an admission starts from the hit the view expected, not the one the answers stated), `PastEnd` (a call is formed past the blocks its request holds), `Unstamped` (a stamped request reaches the pool without its stamp), `StoreLoop` (a block whose store stored nothing is offered to the host again at once) |
| `properties/` | `SchedulerSafety.tla`: S1 to S6 over `KvScheduler`, and the witnesses; `SchedulerObservation.tla`: the step properties S2 and S3 over one step's observation, which the model's steps and the implementation's step traces share; `SchedulerTrace.tla`: step traces checked with those operators; `properties.toml` lists the properties |
| `configs/` | The configurations TLC searches (`MC_*.tla`, `MC_*.cfg`) |
| `scripts/` | `tlc.sh`, one configuration; `suite.sh`, every run with the verdict expected of it; `steps.py`, step traces against the model |
| `log.md` | Every run with the prediction written before it and its outcome |

The tools are TLC (`tla2tools.jar` 1.8.0) under a JDK 21, in `TLA_TOOLS` (default `/workspace/dev/tools/tla`). A configuration runs from `configs/` with `model/` and `properties/` as TLC's library. TLC's states and logs go to `$TLC_LOGS`, by default `artifacts/verification/scheduler/` under the repository, and the states are removed when a run ends.

| Configuration | What it searches |
| --- | --- |
| `MC_Step` | Two requests of one prefix in a region with room for both and no other queue pair: a prompt of three blocks whose third is asked one step ahead, a second request reusing the first's first block |
| `MC_Stale` | Two requests of one prefix in four units that the other queue pair shares, acting three times: blocks of the scheduler's order evicted, cached again or pinned behind its view, one preemption |
| `MC_Short` | Two requests that need more units than the region holds: asks that fall short, victims from the order and the request admitted last |
| `MC_Host` | A host tier of one unit: committed blocks offered to the host, stores that find no room or no device copy, offers again; the other queue pair evicts device blocks and host copies |
| `MC_Starve` | Four units held whole by a request prefilling three blocks and a request that holds both of its blocks and decodes, under a policy that names no request victim: the units come back only when the second request ends |
| `MC_Finality` | `MC_Stale` with one action of the other queue pair, under `FairSpec`, for S6 |
| `MC_StarveFinality` | `MC_Starve` under `FairSpec`, for S6 |

## Running the checks

```bash
tools/verification/scheduler/scripts/suite.sh                    # every part
tools/verification/scheduler/scripts/suite.sh hazards witnesses  # the quick parts
tools/verification/scheduler/scripts/tlc.sh MC_Stale
HAZARDS=ViewUnheld tools/verification/scheduler/scripts/tlc.sh MC_Starve
ONLY="NoStaleFull" tools/verification/scheduler/scripts/tlc.sh MC_Stale
```

The step traces of the implementation: the scheduler writes one record per step on `engine::scheduler::steps` at debug (`trace_view`, `crates/engine/src/scheduler/mod.rs`), with the running requests ready and with room when the step began choosing its work, whether its policy decided the step, the batches it formed, and per region its `available`, the buffer pool's word, whether its view is stale and the `Full` answers read. `steps.py` reads every trace of a log, an engine's (`uniserve --log-level debug`) or the integration suite's, and has TLC evaluate the model's step properties on every step.

```bash
RUST_LOG=engine::scheduler::steps=debug cargo test -p testkit --test scheduler -- --nocapture --test-threads=1 > suite.out
.venv/bin/python tools/verification/scheduler/scripts/steps.py suite.out --work artifacts/verification/scheduler/steps
```

## The properties

| Property | States | Formulas |
| --- | --- | --- |
| S1 A wrong belief costs reuse alone | Whatever the scheduler believes of the cache, every position a running request computed or reads holds its own private block or the shared block of its key; a block its call in flight writes is a private block the pool allocated to it, at a position the executor's table maps (A1, A4); the pool refuses no request it submits | `Reads`, `Writes`, `NoDefect` |
| S2 A request that is ready and has room is batched | A step that finds a running request ready for a call with room for it (its consumer's window, its group's queue and stage, the blocks the call writes held and writable), and whose policy decided the step, forms a batch | `ObsBatched`, `Batched` |
| S3 A `Full` answered against a stale view is followed by a view that agrees | A `Full` to a request asked within `available` leaves the region's view stale; a stale view counts no unit beyond the pool's word and installs the whole order; no request is answered `Full` twice with nothing changed at the pool by another queue pair in between | `ObsFullStale`, `ObsAgrees`, `FullStale`, `NoFullLoop` |
| S4 Stamps (A2) | Every `Commit`, `Release` and `Detach` reaches the pool with a stamp no earlier than the last batch launched when it was handed to the executor | `Stamps` |
| S5 Offers to the host | A block whose store stored nothing is offered again only once a store into the host region stored a block or the region's free units rose | `NoStoreLoop` |
| S6 Every request ends | Under weak fairness of the scheduler's loop, the pool and the executor, with the other queue pair acting a bounded number of times | `Progress` |

## What is established

Terms. Checked: no violation in a complete search of a stated configuration, or, for a step trace, every recorded step satisfies the step properties. Proved: nothing here is proved. A run that times out or stops at a bound is INCONCLUSIVE. `log.md` holds each claim's runs and figures.

- **Checked (TLC).** S1 to S5 hold in `MC_Step` (560,324 distinct states), `MC_Stale` (8,549,791), `MC_Short` (5,018), `MC_Host` (2,915,980) and `MC_Starve` (5,282), and S6 in `MC_Finality` (153,300) and `MC_StarveFinality` (5,282) (`log.md` entry 8). Each hazard violates the property stated for it: `ViewUnheld` S2 (`Batched`, 10 states) and S6 (`Progress`, 20 states, a lasso in which a request ready to decode is never batched again: the stall of `e10-graphs`), `NoResync` S3 (`NoFullLoop`, 13 states: the `Full` loop), `TrustView` and `PastEnd` S1 (`Reads`), `Unstamped` S4, `StoreLoop` S5; every witness is reached (a stale `Full`, a short `Pin`, a `Listing`, a `Duplicate`, a preemption, a host copy, every request's end).
- **Checked (the implementation's step traces).** The scheduler's integration suite (`cargo test -p testkit --test scheduler`, 212 cases) traced every step: 212 traces of 22,095 steps, every step satisfying S2 and S3 (`log.md` entry 6). Every pass of the suite's harness also checks the scheduler's side of A1 to A4 at its fake executor (`crates/testkit/tests/scheduler/harness.rs`, `FakeExecutor::violations`).
- **Found and fixed at their owners.** The two defects of `specs/tasks.md` T29, each reproduced by a hazard of the model and by a case of the integration suite that fails without its fix and passes with it:
  - *The stall of a target that formed no batch.* The policy's view stated every token call a request was ready for, whether or not its blocks were held; the `arrival` policy gives a step whose prefill window is open to the prompt chunks it is told of alone, so one running request whose next chunk waited for its blocks left every decoding request out of every step until the chunk's blocks arrived, and its budget of calls could be spent on decodes the step could not form while ready ones waited. The view now states a token call only while the step can form it (`Request::callable`, judged by `Scheduler::judge_calls` before the policy is asked; `view::view`), and a refill is offered apart, only while its draft blocks are held (`Arrival::refill_due`, `view::refill_writable`; the suite's step traces found the refill's case, `log.md` entry 5). `memory::a_prefill_waiting_for_its_blocks_leaves_the_step_to_the_requests_that_are_ready`: 0 decodes in 30 steps before, 30 after. In `e10-graphs` on `e0f8d33a6` the starvation bound's warnings show 32 requests ready to decode with their blocks held (`holds=Some(true)`, `short=None`) beside request 15, whose next prompt chunk's blocks it had asked for (`asked: 10`, `end: 5`) and which no `Allocate` of the pool's trace ever named; the prefill pass named that chunk alone for 30 s. Why that `Allocate` never reached the pool on `e0f8d33a6` is not established; on the tree as it is, a ready request is batched whatever another request waits for (S2), checked in the model and on every step of the suite.
  - *The `Full` loop.* A `Full` answered while the scheduler's `available` counted units of its eviction order beyond the installed head that the pool could not evict for this queue pair (blocks another queue pair pins or evicted) left the view unchanged, so the request asked again at the next step and was answered `Full` again for as long as those blocks stayed. A `Full` now leaves the region's view stale for the rest of the session: `available` is the pool's word alone and the whole order is installed (`Kv::judge_view`, `Kv::read_capacity`, `Kv::victims`); and `available` counts no unit of the installed head the order no longer holds (`Kv::left_head`), and, while the last `Victims` is unanswered, of the head the pool holds (`Kv::victims_answered`), two orders of events the model found (`log.md` entries 3 and 4). `memory::a_full_against_a_stale_view_is_asked_again_only_once_the_buffer_pools_word_shows_room`: 51 `Full` answers in 50 steps before, 1 after.
- **What the buffer pool model's executor assumes, guaranteed here.** The buffer pool model takes an executor that meets A1 to A4 (`../buffer-pool/README.md`, `specs/buffer-pool.md` §9, §17). The scheduler's part of A1 (a row's positions lie in the table its completions filled, and a completion of a forgotten owner is dropped), of A2 (every stamped request passes the executor's stamp before it is submitted) and of A4 (a row writes only private entries its `Allocated` gave, at or after `shared`) are guarantees of this model, S1's `Writes` and S4, checked in its configurations and on every step of the integration suite. A3, and the workers' half of A1, A2 and A4 (the table a worker writes, the stamp it takes, the entries its kernels address), are not modelled here: no model of the workers exists.
- **Not established.** That the implementation refines the model: the step traces are checked against the model's step properties, not as steps of `KvScheduler`, whose abstraction (one region, blocks of one unit, one call a block, the `arrival` policy's passes) the integration suite's deployments exceed. The model has one class and one group, no speculation, no media request, no handoff and no drain; the policy is the `arrival` policy's prefill and token passes, and S2 rests on a policy that names a call of a ready request whenever its view states one. Liveness (S6) is checked in two configurations, not proved.
