# The slab allocator's cells

An executable Verus model of the cell layer of the slab allocator (`packages/allocators/src/slab/mod.rs`): the cell and run of a page size, the runs and classes of one arena's `Mirror`, the slot a page takes, the room `placeable` and `room` answer, and the compaction that empties one-cell runs with its moves in flight until `release` ends them. The model is written separately from `slab/mod.rs` in the same names and fields, and Verus proves its invariants S1 to S7. Nothing here verifies the shipped Rust: `slab/mod.rs` is not compiled by Verus, and the model is the allocator's algorithm restated where Verus can check it. Nothing here needs a device.

## Layout

| Path | What it holds |
| --- | --- |
| `proof/lib.rs` | The crate root of the model |
| `proof/span.rs` | `span_of` and `cell_of`: the run of a page size and the cell of an arena (S2) |
| `proof/windows.rs` | `wins`, the count of windows of free cells that `placeable` makes, and what taking the lowest window does to it |
| `proof/mirror.rs` | `Run`, `Cell`, `Class`, `Flight`, `Mirror`, `Page` and `Move`; the invariant `wf` (S1, S3, S4); `make`, `unmake`, `mark`, `fullest`, `first_free`, `slot`, `placeable`, `room`, `pages_in`, `close`, `compact`, `ended` and `release` with their contracts (S5, S6, S7) |
| `scripts/verify.sh` | The audit and the proof (below) |

## Running the check

`verify.sh` first searches `proof/` for every trust escape that `../scripts/verus_core.sh` rejects (`assume`, `admit`, `assume_specification`, `external_body`, `external_fn_specification`, `external_type_specification`, `verifier::external`, `unsafe`) and for `verifier::rlimit`, and fails on any. It then runs Verus (found as `../scripts/env.sh` finds it: `$VERUS`, `PATH`, `$VERUS_HOME` or the tools directory beside the repository) on `proof/lib.rs` with the options of `verus_check`, every z3 process capped at `$Z3_MEMORY_MB` MiB (default 12000) of memory as `../scripts/z3-capped.sh` caps it, and writes Verus's output to `$VERUS_LOGS/verify.log` (default `artifacts/verification/slab-cells/`). It passes only when Verus exits zero and the log states at least one function verified and zero errors (`verus_verified`). Every function verifies within Verus's default resource limit.

```bash
tools/verification/slab-cells/scripts/verify.sh
```

The last run: 177 verified, 0 errors.

## What is established

Proved of the model, for every state the model's operations reach from an arena whose invariant holds. Each item names the theorem or the contract that states it.

| Invariant | What the model proves | Where |
| --- | --- | --- |
| S1: live pages are disjoint and inside the arena | Two distinct used slots hold byte ranges that do not overlap, and each lies within `cells × unit` bytes; an offset names one used slot | `Mirror::theorem_disjoint`, `lemma_decode`, `lemma_off_unique` |
| S2: waste and search bound | `span_of` returns the first span from `ceil(size / unit)` within the next 64 whose bytes `size` divides to within 1/64, or the least span when none does, and its bytes lie within `size + 65 · unit`; `cell_of` returns whole slabs that hold every page slot, which every slot divides to within 1/64, found by the search of at most `least · 64` slabs, where `least` is the largest slot's run | `span_of`, `cell_of`, `lemma_small_fits`, `lemma_cell_holds` |
| S3: slot discipline | Each run's `used` has `slots` entries and `live` counts the used ones, every run belongs to the class of its size, page bytes, span and slots, and each class's span is `span_spec` of its size; `slot` takes a vacant slot of an open run of the page's size and page bytes outside the cells it must skip, the fullest such run first (ties to the highest first cell), or makes a run in the lowest free window, changing no cell outside that run; `mark` refuses a slot that a move in flight names | `wf` (`runs_ok`, `classes_ok`, `layout_ok`), `slot` (`slot_some`, `took`), `fullest`, `first_free`, `mark`, `make`, `unmake` |
| S4: indexes and counts | `unused` is the number of free cells, `closing` the cells of closed runs, each class's `vacant` the vacant slots of its open runs; every move in flight has live slots at both ends at the offsets it records, no two share a source or a destination (the inverse maps `moving` and `arriving` as one list), and a run's `closing` is the number of moves whose source it holds | `wf` (`counts_ok`, `flights_ok`), kept by every operation |
| S5: room is reliable | `placeable` answers `min(enough, room_of)`, where `room_of` is the vacant slots of the size's open runs plus the slots of the disjoint free windows of its span; `theorem_placeable` takes that many slots by `slot` and every one succeeds; `slot` succeeds whenever `room_of ≥ 1` and nothing is skipped; in `compact`, once a candidate's class has `vacant ≥ slots`, `pages_in` lists all its pages and `slot` finds a slot for each (both failures are proved unreachable), every run `compact` closes has `closing == live`, and when fewer runs than the budget were closed every other one-cell class has `vacant < slots`; `room` answers the moves' room by `others` | `placeable`, `room`, `theorem_placeable`, `slot`, `compact`, `lemma_compact_done` |
| S6: moves are legal; `ended` and `release` | Every move `compact` returns takes a live page of a closed one-cell run to a slot vacant before the call, in another run of the same slot size and page bytes, at the offsets it records, and is recorded as a flight; `close` counts each move in its source's run and takes a run's vacant slots out of its class on its first; `ended` takes one flight out, lowers its run's `closing` by one and, at zero, gives its vacant slots back to its class and its cells back to the open runs; `release` ends the one flight with an end at the page, vacates the page's slot, leaves every other slot as it was, and frees the run's cells exactly when the page was its last | `move_ok`, `compact`, `close`, `ended` (`opened_one`), `release` |
| S7: termination and work | Every loop has a `decreases` clause, which Verus checks; `compact` judges at most one candidate per cell and calls `slot` exactly once per move it returns (a ghost count kept as a loop invariant) | every loop; `compact` |

## Correspondence with `lib.rs`

The model keeps `lib.rs`'s names: the types `Run` (`size`, `bytes`, `class`, `span`, `slots`, `used`, `live`, `closing`), `Cell` (`Free`, `Head`, `Tail { head }`), `Class` (`size`, `bytes`, `span`, `slots`, `vacant`) and `Mirror` (`cells`, `end`, `unused`, `classes`, `unit`, `closing`), and the functions `span_of`, `cell_of`, `Run::new`, `Run::taken`, `Run::set`, `Run::vacant`, `Mirror::run_at`, `run`, `class_of`, `make`, `unmake`, `mark`, `first_free`, `slot`, `placeable`, `room`, `Class::compactable`, `pages_in`, `close`, `compact`, `ended` and `release`, each taking the same steps in the same order as its namesake, with these differences:

- `Run::used` is a `Vec<bool>` where `lib.rs` packs the slots into `u64` words.
- `Open`'s tree of maxima is a linear scan, `fullest`, which states the run the tree's root names (the fullest open run with a vacant slot outside the skipped cells, ties to the highest first cell); the free bitset is a scan of the cells, `first_free`, which returns the lowest free window. The model's work per call is therefore not that of `lib.rs`'s indexes; S7 bounds the calls, not their cost.
- The moves in flight, which `lib.rs` records at both runs (`Run::moves`, each by the slot there and the other end's offset, with `Run::arriving` counting those that arrive), are one list `flights` of `Flight`, each with both offsets, which states the inverse relation of the two runs' records by its distinct sources and destinations.
- `Flight`, `Move` and `Page` carry ghost fields naming the run and slot of each end; `Move` records the destination's offset where `lib.rs` records a `Location::Page`.
- A skip range is two `usize`s; `slot` takes no trial record.
- `compact` takes its candidates in order of first cell, where `lib.rs` sorts them by live pages; its proofs hold for any order.
- `ended` takes the index of the flight and removes it, where `lib.rs`'s `release` removes the records at both runs (`end_move`) and `ended` takes the source run's first cell; `ended` finds the run before removing the flight.
- `release` omits the pinned pages and the final `trim`; it requires the page to be live, where `lib.rs` returns early for a page of no run or a vacant slot.
- `room` adds the classes' compactable runs saturating at `u64::MAX`, where `lib.rs` adds them with `Iterator::sum`; the closed cells and the product with the slots saturate in both.
- The model takes `end == cells.len()` (no bound), at most 2^24 cells, at most 2^56 bytes, page slots of at most 1 TiB, and runs of at most 2^32 slots.
- Not modelled: `Held` cells and `adopt`, `pin` and `unpin`, `resize`, `cover` and `trim`, `set_free`, `short`, `Windows`, `Trial`, `undo`, `fits`, `empty_window`, `stuck`, `migrate`, and the `Slabs` layer that names arenas.

## What is not established

That `lib.rs` refines the model: the correspondence above is by reading, not by proof or by a trace check. Anything of the parts not modelled, among them a migration's windows, held pages, pinned pages, a bound below the cells and the resize of an arena. That `lib.rs`'s indexes answer as the model's scans do. Liveness: that every closed run is opened again depends on the base ending each move.

## Findings in `lib.rs`

Each was found while stating the model, whose preconditions exclude it, and `lib.rs` now prevents it; the model was not changed, so the first two remain outside what it proves.

- A bound counted unusable room. Under a bound (`end < cells.len()`), `Class::vacant` counted the vacant slots of runs at or past `end`, which `Open::fullest` excludes, so `placeable`, `room` and `compact`'s `vacant ≥ slots` counted slots `slot` would not use, and `compact` could close a run with only some of its pages moving. `lib.rs` now counts a run among its class's open runs only while it lies before `end` and no move leaves it (`Mirror::counted`), and `resize` recounts the runs the end crosses. The model still takes `end == cells.len()`.
- A chain of moves broke the record of moves in flight. `compact` in a later call could close a run that held the destination `X` of a move `A → X` still in flight and add `X → Y`, after which the release of `X` ended the wrong move and left `A`'s run closed. `lib.rs` now counts in each run the moves arriving in it (`Run::arriving`) and neither compacts nor empties a run while any does, so a page that a move in flight names is never the source of another; this is the model's `releasable` precondition.
- `Run::new` computed `slots` with `as u32`, which truncates a run of more than 2^32 slots; it now saturates, which only leaves bytes of such a run unused. No page size the allocator serves reaches it, and the model requires that the count fits.
