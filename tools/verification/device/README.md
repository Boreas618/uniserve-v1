# The device interface model

The formal model of the interface between EvoServe's verified core and its backends around device work: what a backend may report to the core about the device, and when an owner may release, unmap or give out again memory the device can still address. Every device operation is a *use* of one named range on one stream, with its access (read or write). A stream runs its items in the order they were issued: uses, *points* (a single record of a fresh event) and waits on another stream's point. The device passes a stream's items one by one and never passes a wait whose point it has not passed; a stream whose device met a sticky error passes nothing more. The host knows that a use ended only by *observing* a point that covers it. Index-addressed ranges (KV and state pages, reached through device tables) are protected by the buffer pool's stamps; directly addressed ranges (runner regions, weights, segments, workspaces) by leases.

The interface's rules are the preconditions of its actions:

| Rule | Action it guards | Statement |
| --- | --- | --- |
| completion | `Report(r, n)` | a rank reports batches ended only when every use of them on that rank was observed |
| order | `Issue(s, ...)` | a use of a range that a use on another stream touches, one of the two writing, is issued only once that use ended, is covered by a wait of the issuing stream, or belongs to a batch its rank reported ended |
| lease | `Issue`, `Return(l)`, `Unmap(x)` | a use of a direct range holds a live lease of the range's mapping; a lease returns only once every use that held it ended; an owner unmaps a range only while no lease of it is live |
| address | `Map(x)` | a range is mapped again only once it was unmapped |
| truth | `Observe(p)` | nothing but an observed point makes a use ended; a point is observed only once the device passed it |

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Device.tla`: per stream its items and how many the device passed, the lost streams, every use, point and lease, what each stream waited for (`horizon`), what the host observed (`observed`), the batches each rank reported, and each range's mapping and its number (`epoch`). Actions `Issue`, `Record`, `Wait`, `Pass`, `Lose`, `Observe`, `Report`, `Grant`, `Return`, `Map`, `Release`, `Unmap`. Seven hazards switched on by name in `Hazards`, one per known defect class (below) |
| `properties/` | `DeviceSafety.tla`: what the device does (`NoUnmappedUse`, `ReportCovers`, `NoRace`) and the rules as state properties (`Truth`, `CompletionRule`, `LeaseRule`); `DeviceWitness.tla`: six reachability witnesses; `properties.toml` |
| `configs/` | `MC_Order` (two streams of one rank and one page: completion, order, waits, moves, sticky loss) and `MC_Lease` (two streams of one rank and one direct range: leases, unmaps and remapping with work in flight), with symmetry over the streams |
| `scripts/` | `tlc.sh`, `verus.sh` (verifies `core/src/device.rs` in place), `suite.sh` (`design`, `hazards`, `witnesses`, `verus`) |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States |
| --- | --- |
| `NoUnmappedUse` | a use the device has not passed names a range that is mapped, by the mapping it was issued under: no unmapped or reissued address under work in flight |
| `ReportCovers` | every use of a batch a rank reported ended was passed by the device: a reported end is a device end |
| `NoRace` | of two uses on two streams that touch one range, one writing, the later passes only after the earlier |
| `Truth`, `CompletionRule`, `LeaseRule` | the rules as properties of the state: what the host knows ended was passed; every use of a reported batch was observed; a use of a direct range that has not ended holds a live lease of its mapping, and a live lease's range is mapped by it |

| Hazard | Defect class | What the backend does | Violates |
| --- | --- | --- | --- |
| `UnawaitedMove` | a host event taken for a device end | reports a batch while its page move's copy is not observed (the page move of a batch with no rows or a failed batch) | `ReportCovers` |
| `UnawaitedWork` | a host event taken for a device end | reports a batch when the host function returned | `ReportCovers` |
| `FailedNotLost` | a host event taken for a device end | reports the work of a stream whose device met a sticky error as ended | `ReportCovers` |
| `EarlyReturn` | a release without the completions of every use | returns a lease before its holder's uses ended (a drop or a retire taken for an end) | `NoUnmappedUse` |
| `ReleaseOnMessage` | a release without the completions of every use | unmaps a range whose leases are live (a region released on a peer's commit or after a failed rollback) | `NoUnmappedUse` |
| `ReissueLive` | an address reissued while an old lease lives | maps a retiring range's address again for a new holder | `NoUnmappedUse` |
| `UnorderedReuse` | the order rule left out | issues a use on one stream unordered against a conflicting use on another (a host-tier load into a page a move still reads) | `NoRace` |

The page-move defect is also modelled at the buffer pool's level, where a move's source returns under the carrying batch's stamp (`tools/verification/buffer-pool`, hazard `UnawaitedCopy` of `Arena.tla`, property `ReturnedAfterCopy`).

## Running the checks

```bash
tools/verification/device/scripts/suite.sh                          # design, hazards, witnesses, verus
tools/verification/device/scripts/verus.sh                          # in-place Verus proof of core/src/device.rs
tools/verification/device/scripts/tlc.sh MC_Order                   # one configuration
HAZARDS=UnawaitedMove ONLY="NoUnmappedUse ReportCovers NoRace" tools/verification/device/scripts/tlc.sh MC_Order
```

The tools and the options of `tlc.sh` and `verus.sh` are those of [Running the checks](../README.md#running-the-checks); TLC's output and Verus's log go to `artifacts/verification/device/`.

## What is established

- **Proved in place (Verus, unbounded, zero `assume`/`admit`/`external_body`/`unsafe`/`serde`):** `core/src/device.rs` (`DeviceModel`) verifies in place under `tools/verification/scripts/verus_core.sh` against one `spec fn` per action of `Device.tla` (`spec_issue`, `spec_record`, `spec_wait`, `spec_pass`, `spec_lose`, `spec_observe`, `spec_report`, `spec_grant`, `spec_return`, `spec_map`, `spec_release`, `spec_unmap`, dispatched by `spec_device_next`): `Machine::take` keeps the inductive invariant and performs `spec_device_next`, a refused input leaving the state and stating the rule it broke. `lemma_inv_implies_device` proves that the invariant implies `NoUnmappedUse`, `ReportCovers` and `NoRace`. The proof holds for any number of streams, ranks, ranges, uses, points and leases; the Rust machine refuses an input that would take a count to `usize::MAX - 1`, the counterpart of the model's bounds `MaxUses`, `MaxPoints`, `MaxItems` and `MaxLeases`.
- **Checked (TLC, complete search with symmetry):** every property above holds in `MC_Order` (141,714,737 distinct states) and `MC_Lease` (2,893,588) (`log.md` entry 2).
- **Each rule is needed:** each of the seven hazards violates the property of what the device does that the table names, with the invariants reduced to those three properties (`log.md` entry 3).
- **Not vacuous:** each witness is violated: a reported batch with a page move, a range remapped after a lease of it, two conflicting uses ordered by a wait, a page reused by another stream after the batch that used it was reported, a lease returned, a stream lost with work it never passed (`log.md` entry 3).

## Outside the model

- Whether a backend's operations follow the rules: the backends are not verified. The model is the specification their traces must meet.
- What a kernel does with an index it reads on the device: a page reached through a device table is named by the use that reads or writes it only when the backend names it.
- Native code behind FFI (a kernel's body, a library's workspace, NCCL's buffers), whose footprint the model takes from what the backend states.
- Driver semantics: that a recorded event covers the work issued before it on its stream, that a wait orders a stream after the point it waits, that a query or a synchronize that succeeded means the device passed the point.
- Time: a use is atomic in the model (it passes in one step), which a race between two uses ordered by neither a wait nor an observation exposes as two orders of their passes.
- Process boundaries: completions that cross to another process are messages; the model has one process's streams.
