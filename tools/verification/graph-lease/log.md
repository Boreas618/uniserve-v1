# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. Runs execute with TLC under the shared runner of `../scripts/env.sh`; logs live under `artifacts/verification/graph-lease/`.

## 1. GraphLease design, hazards, witnesses and liveness (`suite.sh`), 2026-12-02

- **Model:** `GraphLease.tla` under `MC_GraphLease` (two ranges, two graphs, at most two replays, each range's addresses mapped again at most once).
- **Prediction:**
  - The design completes exhaustively with `TypeOK` and `NoUnmappedUse` holding, in under 100,000 distinct states.
  - The three hazards violate `NoUnmappedUse`: `MissingLease` (a range the nodes address is not leased, so its owner's release unmaps it under a live graph), `EarlyDrop` (a dropped graph's leases return before the point behind its last replay, so the owner unmaps a range a queued replay uses) and `IgnoreLeases` (the owner unmaps on its own release, whatever holds the range).
  - The three witnesses are violated: `NoRetiringWhileLeased`, `NoDropBeforeLastReplay`, `NoRemapAfterGraph`.
  - `RetiredReleased` holds under `FairSpec`.
- **Outcome:** As predicted, all eight runs `ok` (`suite.sh`, logs in `artifacts/ownership/graph-lease/tlc/`):
  - Design: complete, 109,915 states generated, 39,992 distinct, `TypeOK` and `NoUnmappedUse` hold.
  - Hazards (3/3): `MissingLease` violates `NoUnmappedUse` in 4 states, `IgnoreLeases` in 4, `EarlyDrop` in 7.
  - Witnesses (3/3 violated): `NoRetiringWhileLeased` in 3 states, `NoDropBeforeLastReplay` in 4, `NoRemapAfterGraph` in 5.
  - Liveness: `RetiredReleased` holds under `FairSpec` without symmetry (2 branches over 79,984 states of the behaviour graph).
