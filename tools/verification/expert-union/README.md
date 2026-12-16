# ExpertUnion Five-Tuple Step-Alignment Verification

Formal TLA+ specification and exhaustive TLC model checking of the `ExpertUnion` collective step-alignment protocol (`core/src/expert_union.rs`, aligning `(generation, function_id, eager, capacity, parts)` across all `N` ranks per round).

## Files

- `model/ExpertUnion.tla`: TLA+ specification of lockstep per-round five-tuple proposals, deterministic lexicographic winner election (`(generation, function_id, eager)`), deferral of heterogeneous active ranks as `live = 0` joiners, and barrier quiescence (`all tokens = 0`).
- `configs/MC_ExpertUnion.cfg`: 3-rank exhaustive safety + liveness configuration (`Ranks = {0, 1, 2}`, `MaxTokens = 2`, `Gens = {1, 2}`, `Funcs = {1, 2}`, `MaxRounds = 3`).

## Verified Properties

- **EU1 (`UnanimousCollective`)**: Every rank observes the exact same resolved step `(generation, function_id, eager, capacity, parts)`.
- **EU2 (`CapacityBounded`)**: Every launched round satisfies `1 <= capacity <= MaxTokens`, `generation \in Gens`, and `function_id \in Funcs`.
- **EU3 (`BarrierQuiescence`)**: A round resolves `Quiescent` iff every rank proposed `tokens = 0`.
- **EU4 (`ProgressPerRound`)**: Every non-quiescent round executes at least one active rank (`1 <= executedCount <= activeCount`).
- **EU5 (`EventuallyDrained`)**: Under `FairSpec`, every initially queued heterogeneous batch across all ranks eventually drains (`<>AllDrained`).

## TLC Result (`MC_ExpertUnion.cfg`)

- **Verdict**: `Model checking completed. No error has been found.` (safety + temporal liveness)
- **States**: `903,039` generated, `533,612` distinct (`35,937` initial states), depth `13`, `0` left on queue (`17s`, 8 workers).
