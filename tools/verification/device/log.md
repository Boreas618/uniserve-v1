# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. TLC 1.8.0 under JDK 21 from `$EVOSERVE_TOOLS_DIR/tla`; logs under `artifacts/verification/device/`.

## 1. Design configuration `MC_Device` (`tlc.sh MC_Device`), 2026-12-02

- **Model:** `Device.tla` with two streams of one rank, one direct range and one page, batches up to 2, 3 uses, 2 points, 4 items per stream, 2 leases, 2 mappings of the direct range, symmetry over the streams.
- **Prediction:** a complete search with no violation of `TypeOK`, `Truth`, `CompletionRule`, `LeaseRule`, `NoUnmappedUse`, `ReportCovers` or `NoRace`, under 20 million distinct states and 10 minutes on 16 workers.
- **Outcome:** not as predicted. Stopped by hand after 10 minutes at 616,561,123 states generated and 213,324,393 distinct, with 139,104,264 states on the queue and the queue still growing; no violation up to then. The configuration couples the order rule (several uses of one page across streams, waits, points) with the lease rule (grants, remapping) and the issue action's choice of rank, batch, range, access, move flag and lease, and the product is far past a complete search. Replaced by two configurations that each keep one of the two halves whole (entry 2); `MC_Device` is removed.

## 2. Design configurations `MC_Order` and `MC_Lease` (`tlc.sh`), 2026-12-02

- **Model:** `MC_Order`: two streams of one rank and one page, no direct range; batches up to 2, 3 uses, 2 points, 4 items per stream (completion, order, waits, moves, sticky loss). `MC_Lease`: two streams of one rank and one direct range, no page; batch up to 1, 2 uses, 1 point, 3 items per stream, 2 leases, 2 mappings (lease, address and unmap rules with work in flight). Symmetry over the streams in both.
- **Prediction:** both complete with no violation of `TypeOK`, `Truth`, `CompletionRule`, `LeaseRule`, `NoUnmappedUse`, `ReportCovers` or `NoRace`, each under 20 million distinct states and 15 minutes on 16 workers.
- **Outcome:** both complete with no violation, `MC_Order` past the predicted size. `MC_Order` (rank-0): 673,520,923 states generated, 141,714,737 distinct, depth 22, 8 min 35 s. `MC_Lease` (rank-4): 12,923,983 generated, 2,893,588 distinct, depth 27, 12 s.

## 3. Hazards and witnesses (`suite.sh hazards witnesses`), 2026-12-02

- **Hazards** (each switched on alone, invariants reduced to `TypeOK` and the three device properties `NoUnmappedUse`, `ReportCovers`, `NoRace`, so a violation shows what the device does, not only that a rule was skipped). Prediction: each is violated, by the property named:
  - a host event taken for a device end: `UnawaitedMove` (a batch reported while its page move's copy is not observed), `UnawaitedWork` (a report on the host's return), `FailedNotLost` (a report over work of a lost stream) violate `ReportCovers` in `MC_Order`;
  - a release without the completions of every use: `EarlyReturn` (a lease returned before its holder's uses ended) and `ReleaseOnMessage` (an unmap with a live lease) violate `NoUnmappedUse` in `MC_Lease`;
  - an address reissued while an old lease lives: `ReissueLive` (a retiring range mapped again) violates `NoUnmappedUse` in `MC_Lease`;
  - the order rule left out: `UnorderedReuse` violates `NoRace` in `MC_Order`.
- **Witnesses** (each must be violated in the design): `NoMoveReported`, `NoOrderedByWait`, `NoReuseByStamp`, `NoLostWork` in `MC_Order`; `NoRemap`, `NoReturn` in `MC_Lease`.
- **Outcome:** as predicted, 13/13 `ok` (rank-0, `artifacts/verification/device/suite/suite.txt`): `UnawaitedMove`, `UnawaitedWork` violate `ReportCovers` in 3 states, `FailedNotLost` in 4; `UnorderedReuse` violates `NoRace` in 4; `EarlyReturn` violates `NoUnmappedUse` in 7, `ReleaseOnMessage` and `ReissueLive` in 6. Every witness is violated (`NoMoveReported` 7 states, `NoOrderedByWait` 5, `NoReuseByStamp` 5, `NoLostWork` 3, `NoRemap` 6, `NoReturn` 4).

## 4. In-place Verus proof of `DeviceModel` (`verus.sh`, `verus_core.sh`), 2026-12-02

- **Target:** `core/src/device.rs`, one `spec fn` per action of `Device.tla`, `Machine::take` keeping `inv` and performing `spec_device_next`, and `lemma_inv_implies_device` (`NoUnmappedUse`, `ReportCovers`, `NoRace` from `inv`).
- **Prediction:** this entry was written after the runs; no prediction was recorded before them.
- **Outcome:** the first version, with one invariant over the whole machine, exceeded Verus's resource limit in the lemmas of `Issue`, `Record`, `Wait` and `Pass`. The invariant was split into opaque predicates, each a function of the variables it reads, so a step that leaves those variables keeps the predicate without unfolding it, and each lemma reveals only the predicates it re-establishes. A count bound (`bounded`: every count below `usize::MAX`, with a `Capacity` refusal at `usize::MAX - 1`) was added so the positions stored as `usize` equal the lengths they are taken from. `verus.sh` (module `device`, rank-3): `55 verified, 0 errors`. `verus_core.sh` (whole crate with its audits, rank-4): `4264 verified, 0 errors`.
