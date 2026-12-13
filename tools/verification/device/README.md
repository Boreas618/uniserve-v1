# The device interface model

The formal model of the interface between HLSE's verified core and its backends around device work: what a backend may report to the core about the device, and when an owner may release, unmap or give out again memory the device can still address. Every device operation is a *use* of one named range on one stream, with its access (read or write). A stream runs its items in the order they were issued: uses, *points* (a single record of a fresh event) and waits on another stream's point. The device passes a stream's items one by one and never passes a wait whose point it has not passed; a stream whose device met a sticky error passes nothing more. The host knows that a use ended only by *observing* a point that covers it. Index-addressed ranges (KV and state pages, reached through device tables) are protected by the buffer pool's stamps; directly addressed ranges (runner regions, weights, segments, workspaces) by leases.

The interface's rules are the preconditions of its actions:

| Rule | Action it guards | Statement |
| --- | --- | --- |
| completion | `Report(r, n)` | a rank reports batches ended only when every use of them on that rank was observed |
| order | `Issue(s, ...)` | a use of a range that a use on another stream touches, one of the two writing, is issued only once that use ended, is covered by a wait of the issuing stream, or belongs to a batch its rank reported ended |
| lease | `Issue`, `Return(l)`, `Unmap(x)` | a use of a direct range holds a live lease of the range's mapping; a lease returns only once every use that held it ended; an owner unmaps a range only while no lease of it is live |
| address | `Map(x)` | a range is mapped again only once it was unmapped |
| remap | `Remap(x)` | the owner of a mapped direct range replaces its backing in place (at unchanged addresses, contents carried over: a graph pool's suspend or restore, an expert weight rebind) only once every use of the range ended; its leases stay live |
| truth | `Observe(p)` | nothing but an observed point makes a use ended; a point is observed only once the device passed it |
| tables | `SetEntry`, `GiveBack`, `Grow`, `Pass` | a device-table entry names only a held arena unit; a step reads the entries written on its stream when it runs; a unit is given back only once no entry names it and every step issued while one did ended (the pool's stamps); a unit is mapped again only while no entry names it |
| contents | `Issue` | a use reads a range only once a write that fills it (every byte; a partial write fills nothing) was issued since the range was mapped (`Map`) or placed for a new holder (`Place`); the read names that write as its source |

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `DeviceTrace.tla`: a run of the Rust machine as one behaviour of `Device.tla` (each taken input the model's action, each refused input one the model cannot take). `Device.tla`: per stream its items and how many the device passed, the lost streams, every use, point and lease, what each stream waited for (`horizon`), what the host observed (`observed`), the batches each rank reported, each range's mapping and its number (`epoch`), last filling write (`written`) and the uses issued when its backing was last replaced in place (`remapped`), and the arena units, per-stream device-table entries (`EntryStream`, `tbl`, `dtbl`, `twrites`), unit stamps (`stamp`) and stale-entry fault bit (`fault`). Actions `Issue`, `Record`, `Wait`, `Pass`, `Lose`, `Observe`, `Report`, `Grant`, `Return`, `Map`, `Release`, `Unmap`, `Place`, `Remap`, `SetEntry`, `GiveBack`, `Grow`. Fifteen hazards switched on by name in `Hazards`, one per known defect class (below). `ResourceOwnership.tla`: formal model of the native GPU ownership spine (owned-at-birth VMM handles & transactional rollback, backing-coupled `Lender::keeping`, non-destructive `try_destroy`, and `Pending<T>` drop-parking via `reclaim::park`) with eight hazards and two reachability witnesses |
| `properties/` | `DeviceSafety.tla`: what the device does (`NoUnmappedUse`, `ReportCovers`, `NoRace`, `NoUninitRead`, `NoStaleEntry`, `NoWriteToReadOnlyAlias`, `GuardPageIsolation`) and the rules as state properties (`Truth`, `CompletionRule`, `LeaseRule`); `DeviceWitness.tla`: ten reachability witnesses; `properties.toml` |
| `configs/` | `MC_Order` (two streams of one rank and one page: completion, order, waits, moves, sticky loss), `MC_Contents` (two streams and one page placed up to twice: reads after writes, stale bytes), `MC_Lease` (two streams of one rank and one direct range: leases, unmaps and remapping with work in flight) with symmetry over the streams, `MC_Tables` (one stream, one unit, one entry, one regrowth: device tables, give-back, grow and stamps), `MC_DualArena` (one stream, one read-only range and one guard page: read-only reads, write refusal, and guard isolation), and `MC_Ownership` (two VMM chunks and two leases: transactional VMM rollback, `Lender::keeping`, `try_destroy`, and `Pending<T>` drop-parking) |
| `proof/` | `DeviceInductive.tla` & `DeviceStep.tla`: unbounded TLAPS safety proof of `Device.tla` (`THEOREM Safe == Spec => []Safety` across all 17 actions for arbitrary `Streams`, `Ranks`, `Ranges`, `Units`, `Entries`, and bounds `MaxBatch..MaxGrow`; 102 + 1,546 = 1,648 obligations, 0 failed); `ResourceOwnershipProof.tla`: unbounded TLAPS safety proof of `ResourceOwnership.tla` (`Spec => []Safety` for arbitrary finite non-empty `Chunks` and finite `Leases`; 308 obligations, 0 failed) |
| `scripts/` | `trace.py` (checks the inputs `device-verify` gave the Rust machine as behaviours of `Device.tla`), `tlc_drive.py` + `driver.rs` (bidirectional TLC → Rust replay for `DualPool.tla`); generic TLC, TLAPS, Verus, and suite runners live in [`../scripts/`](../scripts/) and read `model.toml` |

| Property | States |
| --- | --- |
| `NoUnmappedUse` | a use the device has not passed names a range that is mapped, by the mapping it was issued under, and whose backing was not replaced in place since it was issued: no unmapped, reissued or remapped address under work in flight |
| `ReportCovers` | every use of a batch a rank reported ended was passed by the device: a reported end is a device end |
| `NoRace` | of two uses on two streams that touch one range, one writing, the later passes only after the earlier |
| `NoStaleEntry` | the device never passed a step over a table entry naming a unit given back, or mapped again since the entry was written |
| `NoUninitRead` | a read the device passed has as its source a write of the same range under the same mapping or placement, which the device passed before it |
| `Truth`, `CompletionRule`, `LeaseRule` | the rules as properties of the state: what the host knows ended was passed; every use of a reported batch was observed; a use of a direct range that has not ended holds a live lease of its mapping, and a live lease's range is mapped by it |

| Hazard | Defect class | What the backend does | Violates |
| --- | --- | --- | --- |
| `UnawaitedMove` | a host event taken for a device end | reports a batch while its page move's copy is not observed (the page move of a batch with no rows or a failed batch) | `ReportCovers` |
| `UnawaitedWork` | a host event taken for a device end | reports a batch when the host function returned | `ReportCovers` |
| `FailedNotLost` | a host event taken for a device end | reports the work of a stream whose device met a sticky error as ended | `ReportCovers` |
| `EarlyReturn` | a release without the completions of every use | returns a lease before its holder's uses ended (a drop or a retire taken for an end) | `NoUnmappedUse` |
| `ReleaseOnMessage` | a release without the completions of every use | unmaps a range whose leases are live (a region released on a peer's commit or after a failed rollback) | `NoUnmappedUse` |
| `ReissueLive` | an address reissued while an old lease lives | maps a retiring range's address again for a new holder | `NoUnmappedUse` |
| `RemapUnobserved` | a backing replaced under work in flight | replaces a direct range's backing in place while a use of it is not observed ended (a graph pool suspended, or an expert weight rebound, while a replay that reads it runs) | `NoUnmappedUse` |
| `ReadUnwritten` | the contents rule left out | reads a range no write was issued for since it was mapped or placed | `NoUninitRead` |
| `PartialFill` | the contents rule left out | takes a partial write (a token's slots of a page) for one that fills the page, so a whole-page read after it is taken | `NoUninitRead` |
| `StaleContents` | the contents rule left out | takes the previous holder's write of a page as initialising it for the new one (a KV page placed over a freed FP32 state page, read as BF16 through masked attention) | `NoUninitRead` |
| `GiveBackUncleared` | the tables rule left out | gives a unit back while an entry still names it | `NoStaleEntry` |
| `UnmapEarly` | the tables rule left out | gives a unit back before the steps issued while an entry named it passed (the arena fault family: a give-back, then a step issued against the larger extent) | `NoStaleEntry` |
| `GrowReissue` | the tables rule left out | maps a unit again while an entry names it; alone it is no violation (the give-back rule already clears the entries), with `GiveBackUncleared` it violates | `NoStaleEntry` |
| `UnorderedReuse` | the order rule left out | issues a use on one stream unordered against a conflicting use on another (a host-tier load into a page a move still reads) | `NoRace` |

## The dual pool and its page relocation

`model/DualPool.tla` models the rank-local dual-arena pool of `core/src/dual_pool/` (`[ImmutableArena | GuardPage | MutableArena]` plus the parked handles): two-phase retires, owner-exact detach, restore, rehome, the expansion policy, and the page relocation by which a side gives back the peer-owned handles it maps. `Relocate` parks every borrowed handle and maps each side-owned handle above the new top a second time into a hole a borrowed handle left, so the handle's pages keep their bytes and change only their address; `Repoint` is the pool's move of those pages to the new slot (carried out without a copy), `ObserveAliasDrain` the observation that the launches issued against the old addresses returned after every repoint, and `Unalias` unmaps the old addresses. With `Traffic = TRUE` steps place pages (`PlacePage`, `ReleasePage`) and issue launches against the address their tables name (`Launch`, `LaunchEnd`), so the relocation's properties are about pages and launches. `MC_DualPool` and `MC_DualPoolLive` check every action with the expansion policy and no traffic; `MC_DualPoolRelocate` and `MC_DualPoolRelocateLive` check the pool's own actions with traffic over three handles (`PoolSpec`, `PoolLiveSpec`).

| Hazard | What the pool does | Violates |
| --- | --- | --- |
| `RelocateUndrained` | relocates while a borrowed slot still holds a page or a launch in flight | `NoPageLost`, `NoRebindUnderLaunch` |
| `UnaliasBeforeDrain` | unmaps an old address before its pages were repointed and its launches ended | `NoUnaliasUnderLaunch` |
| `MapOverAlias` | maps a handle into the relocating side while its old addresses are aliases | `NoMapOverAlias` |

The page-move defect is also modelled at the buffer pool's level, where a move's source returns under the carrying batch's stamp (`tools/verification/buffer-pool`, hazard `UnawaitedCopy` of `Arena.tla`, property `ReturnedAfterCopy`).

## Running the checks

```bash
tools/verification/scripts/suite.sh device                          # design, hazards, witnesses, verus
tools/verification/scripts/verus.sh device                          # in-place Verus proof of core/src/device/mod.rs
tools/verification/scripts/tlc.sh device MC_Order                   # one configuration
HAZARDS=UnawaitedMove ONLY="NoUnmappedUse ReportCovers NoRace" tools/verification/scripts/tlc.sh device MC_Order
```

The tools and the options of `tlc.sh` and `verus.sh` are those of [Running the checks](../README.md#running-the-checks); TLC's output and Verus's log go to `artifacts/verification/device/`.

## The memory trace and its check

A process that starts with `HLSE_MEMORY_TRACE` naming a directory writes its device operations there, one line each (`memory-<pid>-<start>.trace`, `platform::trace`): the uses each batch of each rank issues (forwards over a runner's region, holding the lease its graphs took of it; page moves, state restores and host-tier copies over pages), every point recorded on a stream and every observation of one (an event's record, synchronize and query, a stream's synchronize), waits of a stream on another's point, each rank's reports (`Sequences::ended`), leases granted and returned (a runner's graphs over their region), and maps, releases and unmaps (the graph pool's allocator and the VMM segments). An untraced process pays one load of a cached flag per hooked operation. Traced runs are GPU suites, end-to-end and live-matrix runs; serving does not trace.

A serving deployment checks its device operations live instead: with `worker_config.device_check` each engine process runs the ledger alone (no trace file) from its first device operation on, counts and keeps the operations the model refuses without failing them, and reports both through the observation store, where `hlse live-gate` judges the serving epoch ([`docs/admin.md`](../../../docs/admin.md#checking-the-device-interface)). `HLSE_DEVICE_LEDGER=1` runs the same ledger in a process and fails the refused operation, as the GPU suites do.

```bash
cargo build --release -p storage-server --features verification --bin device-verify
target/release/device-verify check TRACES --steps STEPS [--pool BUFFER_POOL_TRACES]
tools/verification/device/scripts/trace.py STEPS/*.steps
```

`device-verify check` replays every trace of a directory on a new `DeviceModel`, record by record, and prints `ok` or `FAIL` with the refusals by rule and the first records refused. The device's progress is not in a trace: before each observation the check passes the observed point's stream up to it (and a waited stream up to its waited point), as late as the observation allows, and before a unit grow it passes queued table-clear writes sitting at the head of streams whose host entries already cleared the unit. `--steps` writes each run's inputs (including `entry`, `giveback`, `grow`, and `issue`'s table-reading flag), refusals marked, and `trace.py` has TLC follow each as one behaviour of `Device.tla` (`DeviceTrace.tla`), holding every refused input to the model's own refusal and checking `NoUnmappedUse`, `ReportCovers`, `NoRace`, `NoUninitRead` and `NoStaleEntry` in every state. `--pool` joins the traces' reports with the `completed` words of the buffer pool traces under a directory (`storage_config.buffer_pool_trace`): a word above what every rank of its group had reported by then fails.

## What is established

- **Proved unboundedly in TLAPS (`../scripts/prove.sh device`, 1,956 obligations, 0 failed):** `DeviceInductive.tla` + `DeviceStep.tla` prove `Spec => []Safety` (`TypeOK /\ Rules /\ Device`) for `Device.tla` across all 17 actions for arbitrary unbounded `Streams`, `Ranks`, `Ranges`, `Units`, `Entries`, and bounds (`102 + 1,546 = 1,648` obligations, 0 failed). `ResourceOwnershipProof.tla` proves `Spec => []Safety` (`TypeOK /\ DriverHostStateSync /\ NoHandleLeak /\ NoDoubleUnmap /\ NoBackingUAF /\ NoPermanentLeak /\ InFlightLeased`) for `ResourceOwnership.tla` over arbitrary finite non-empty `Chunks` and finite `Leases` (`308` obligations, 0 failed).
- **Proved in place (Verus, unbounded, zero `assume`/`admit`/`external_body`/`unsafe`/`serde`):** `core/src/device/mod.rs` (`DeviceModel`) verifies in place under `tools/verification/scripts/verus_core.sh` against one `spec fn` per action of `Device.tla` (`spec_issue`, `spec_record`, `spec_wait`, `spec_pass`, `spec_lose`, `spec_observe`, `spec_report`, `spec_grant`, `spec_return`, `spec_map`, `spec_release`, `spec_unmap`, `spec_place`, `spec_remap`, `spec_set_entry`, `spec_give_back`, `spec_grow`, dispatched by `spec_device_next`): `Machine::take` keeps the inductive invariant and performs `spec_device_next`, a refused input leaving the state and stating the rule it broke. Executable state compacts out passed stream items (`FifoQueue`), ended uses (on `Observe`), returned leases and forgotten points (`DenseMap`, `forget_point`) and maintains O(1) per-unit entry reference counts while keeping the full `Device.tla` history as ghost state, proved equivalent to checks over all history. `lemma_inv_implies_device` proves that the invariant implies `NoUnmappedUse`, `ReportCovers`, `NoRace`, `NoUninitRead`, `NoStaleEntry`, `NoWriteToReadOnlyAlias` and `GuardPageIsolation`. The proof holds for any number of streams, ranks, ranges, units, entries, uses, points, table writes and leases; the Rust machine refuses an input that would take a count to `usize::MAX - 1`, the counterpart of the model's bounds `MaxUses`, `MaxPoints`, `MaxItems` and `MaxLeases`.
- **Checked (TLC, complete search with symmetry) & bidirectional replay:** every property above holds in `MC_DualArena` (19,016 distinct states), `MC_Tables` (903,072), `MC_Lease` (4,591,956), `MC_Contents` (5,011,074), `MC_Order` (150,951,633), `MC_DualPool` / `MC_DualPoolLive` (615,808), and `MC_Ownership` (1,404). All 37 TLC hazards and 16 non-vacuity witnesses (`suite.sh device hazards witnesses`) pass, and `scripts/tlc_drive.py` replays `DualPool.tla` behaviours directly against shipped `hlse_core::dual_pool`.
- **Live engine ledger & `--pool` join:** GPU regression suites run under live `HLSE_DEVICE_LEDGER=1`, and serving deployments validate device operations live with `worker_config.device_check` and `hlse live-gate`, or offline via `HLSE_MEMORY_TRACE` + `device-verify check --pool` + `scripts/trace.py`.

## Outside the model

- Whether a backend's operations follow the rules: the backends are not verified. The model is the specification their traces must meet.
- What a kernel does with an index it reads on the device: a page reached through a device table is named by the use that reads or writes it only when the backend names it.
- Native code behind FFI (a kernel's body, a library's workspace, NCCL's buffers), whose footprint the model takes from what the backend states.
- Driver semantics: that a recorded event covers the work issued before it on its stream, that a wait orders a stream after the point it waits, that a query or a synchronize that succeeded means the device passed the point.
- Time: a use is atomic in the model (it passes in one step), which a race between two uses ordered by neither a wait nor an observation exposes as two orders of their passes.
- Process boundaries: completions that cross to another process are messages; the model has one process's streams. The join with the buffer pool's trace checks the `completed` words against the reports by time and group, not the pool's releases against each use.
- Contents the trace does not follow: a read of a range the trace states no write or placement of before it (pages a forward wrote, memory written before the trace began) is preceded by a write the check adds on a stream of its own, counted as untracked contents; the contents rule binds only ranges the trace placed, mapped or wrote.
- Device tables in the trace: `entry` records state the host's writes of each table entry (`<arena>/<class>.<slot>.<position>`, the unit of its block's first page) on the runner's stream; forwards are steps that read every entry owned by their stream (`tables=1`); a give-back or grow of a unit is the VMM unmap or map of its segment (teardown unmaps carrying `drop=1` clear entries naming the unit before giving it back, still refusing if an in-flight table-reading step has not ended). `device-verify` replays these records as `SetEntry`, `GiveBack`, `Grow` and `Issue` inputs on `DeviceModel`, and `trace.py` checks them as behaviours of `Device.tla`. A step is taken to read every entry of its stream, which is more than a kernel reads.
- What the trace does not state: the plan entries' runs of a planning walk (in its planning region), a forward's uses of weights and of pages through the device tables, NCCL's buffers, and a page's extent (pages are named by their memory and first byte, regions by their first address). A use the trace does not state is not checked; a state the trace omits cannot make a refusal.
