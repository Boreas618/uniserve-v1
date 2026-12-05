# Predictions

Each entry states the prediction made before the run it names; the outcome is added beneath it. Runs execute with TLC 2026.11.06 under JDK 21; TLC's logs live under `artifacts/verification/request-events/`.

## 1. The migration lost with its `recv` future, 2026-12-05

- **Model:** `RequestEvents.tla` with `DropPendingOnAbandon`, which restores `dd0dbec143`: `next_event` takes the pending migration out of `RequestEvents` (`pending.take()`) and counts it before carrying it out, so only the `recv` future holds it, and an exec hands the engine stream over past its migratable event.
- **Prediction:** a keep-alive expiry that drops the `recv` future during a drain's continuation ends the response with no terminal event (E2_EndsWithTerminal in `MC_Abandon`), and an exec in the same state leaves the request never ending (E7 in `MC_Exec`): the next image takes over a finished journal at its end, which replays nothing and never closes.
- **Outcome:** as predicted. With the three hazards that together restore `dd0dbec143` (this one, `ResetPositionsOnExec` and `ResetCountOnExec`), `MC_Abandon` violates E2_EndsWithTerminal in a 10-state behaviour and `MC_Exec` violates E7 under `FairSpec` in a 6-state behaviour; with this hazard alone (`suite.sh hazards`), the same properties in 10 states each. The daemon tests `a_migration_whose_receive_is_dropped_goes_on_at_the_next_receive` and `an_exec_after_a_handoff_step_continues_on_the_decode_replica` fail at `dd0dbec143` (the response ends without a terminal event; the request hangs) and pass with the fix, which keeps the migration pending until its continuation is submitted and hands it over in `Continuity`. With the hazard removed (and the two below still on, their properties left out), every configuration completes with E7 holding: `MC_Drain` 719, `MC_Migrate` 51,878, `MC_Exec` 1,084,908 and `MC_Abandon` 424,410 distinct states.

## 2. Prompt scores repeated after an exec, 2026-12-05

- **Model:** `ResetPositionsOnExec`: the next image's stream starts the prompt positions received and repeated at 0, as at `dd0dbec143`.
- **Prediction:** a request that scores its prompt, crosses an exec in its prefill and then migrates receives a prompt score twice (E1_ScoresExact in `MC_Exec`).
- **Outcome:** as predicted, in a 19-state behaviour. The daemon test `an_exec_in_a_scoring_prefill_repeats_no_prompt_score` fails without the fix (the positions received before the exec repeat) and passes with it. With the hazard removed (`ResetCountOnExec` still on, E6 left out), `MC_Drain` 719, `MC_Migrate` 51,878, `MC_Exec` 1,039,496 and `MC_Abandon` 404,108 distinct states complete with every other property and E7 holding.
- **Finding:** the first `MC_Abandon` run under `FairSpec` reported E7 violated, ending in stuttering with a fifth life running. With the migration kept pending, a keep-alive expiry cancels the continuation it dropped and the next receive submits another, so `MC_Abandon` reaches five lives. Its `LifeBound` was 4, so fairness covered no fifth life: a model artifact, not a defect. `TypeOK` now checks `Len(lives) \in 1..LifeBound`; with the bound 4, `MC_Abandon` violates `TypeOK`, and with 5 it completes. The first fix's `MC_Abandon` figure was checked again with the bound 5 and stands (424,410 distinct states, E7 holding).

## 3. The migration budget reset by an exec, 2026-12-05

- **Model:** `ResetCountOnExec`: the next image's stream counts no migration survived, as at `dd0dbec143`.
- **Prediction:** a request that survived its one counted migration before an exec survives another after it (E6_MigrationBudget in `MC_Exec`).
- **Outcome:** as predicted, in a 12-state behaviour. The daemon test `an_exec_keeps_the_migrations_a_request_survived` fails without the fix (the request finishes after a second failed transfer) and passes with it (the second fails it: "failed 2 times").

## 4. The fixed design: configurations, liveness, hazards and witnesses, 2026-12-05

- **Model:** `Hazards = {}`.
- **Prediction:** all four configurations complete with `TypeOK`, E1 to E6, `E4_PositionMonotone` and E7 under `FairSpec` holding; every hazard violates its target property; every witness is violated.
- **Outcome:** the configurations complete with every property holding (`LIVE=1`, safety and E7 in one search): `MC_Drain` 1,167 generated / 719 distinct (depth 28), `MC_Migrate` 70,541 / 51,878 (depth 44), `MC_Abandon` 550,808 / 380,510 (depth 48), `MC_Exec` 1,349,831 / 961,842 (depth 51). Witnesses: 12/12 violated. Hazards: 11/11 violate their targets, with two corrections after the first suite run:
  1. `HoldWithoutRecord` (a hold handed over without the record) violated nothing: `MigStart` refuses a request with no record or no hold, as `migrate`'s `let (Some(record), Some(hold))` does, so removing the hold half alone is masked by the record half. It became `MigrateWithoutRecord`, which removes that guard as a whole; it violates E5_AdoptedStays in `MC_Exec` in 6 states.
  2. The suite expected `DropPendingOnAbandon` under `FairSpec` to report "Temporal"; TLC names the property, so the expectation is now E7_RequestEnds, which it violates in 10 states.

## 5. The safety properties at every size (TLAPS), 2026-12-05

- **Model:** `Hazards = {}`, under `Sizes` (the constants' types). `MaxCommit` is stated as the greatest position among 0 and what the events commit, in place of a recursion over the sequence, which TLAPS's backends cannot unfold; it denotes the same value.
- **Prediction:** `IndInv` and `FullInv` are inductive, `Spec => []Safety /\ E4_PositionMonotone` is proved with 0 failed obligations, and the TLC suite gives the figures of entry 4 on the restated `MaxCommit`.
- **Outcome:** as predicted. `scripts/prove.sh` proves all six modules: `RequestEventsProof` 74, `RequestEventsStep` 1,383, `RequestEventsEngines` 1,099, `RequestEventsConsumer` 641, `RequestEventsTake` 776 and `RequestEventsFull` 227 obligations, 4,200 in all, 0 failed; the theorems are `Invariant` and `Safe` (`IndInv`: E2_NoMigratable, E2_OneTerminal, E3, E6), `FullInvariant` (`Spec => []FullInv`), `PositionMonotone` and `AllSafety`. `suite.sh` passes every check with the state counts of entry 4 (`MC_Drain` 719, `MC_Migrate` 51,878, `MC_Abandon` 380,510, `MC_Exec` 961,842 distinct states, safety and E7), 11/11 hazards and 12/12 witnesses; `DropPendingOnAbandon` under `FairSpec` now reports its E7 violation in a 5-state behaviour, the shortest TLC's liveness search found this time, against 10 in entry 4.
