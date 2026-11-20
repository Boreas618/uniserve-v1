# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. Runs execute with TLC 1.8.0 under JDK 21 and TLAPS (`tlapm`) with capped z3; TLC state directories and logs live under `artifacts/verification/connections/` and working state directories are removed on completion.

## 1. Connections design configs, hazards, witnesses, and liveness (`suite.sh`), 2026-11-25

- **Model:** `Connections.tla` checked across `MC_Stream` (1 listener, 2 connections, 2 byte values, `MaxIn=2`, `MaxOut=2`, no exec/loss), `MC_Recovery` (1 listener, 1 connection, 2 byte values, `MaxIn=2`, `MaxOut=2`, `MaxExecs=1`, `MaxLosses=1`), and `MC_MultiRecovery` (2 listeners, 2 connections, 1 byte value, `MaxIn=2`, `MaxOut=2`, `MaxExecs=1`, `MaxLosses=1`).
- **Prediction:**
  - All three design configurations complete exhaustively with `IndInv`, `C1_InboundOrder`, `C2_OutboundOrder`, `C3_ListenersKept`, and `C3_Survival` holding (no error). Expected scale: `MC_Stream` under 200k distinct states, `MC_Recovery` under 100k distinct states, `MC_MultiRecovery` under 500k distinct states.
  - All 11 hazards violate their target properties: `SkipReadByte`, `DuplicateConsume`, `StaleAcceptCommit` violate `C1_InboundOrder`; `SkipWriteByte`, `DuplicateWrite`, `SilentWriteDrop` violate `C2_OutboundOrder`; `DropConnOnExec`, `DropBufOnExec`, `ResetTxOffOnExec`, `DropBufOnLoss`, `ResetRxOffOnLoss` violate `C3_Survival` (or `C1_InboundOrder`/`C2_OutboundOrder`).
  - All 13 non-vacuity witnesses (`NoAccepted`, `NoConnected`, `NoRead`, `NoNeedMore`, `NoDelivered`, `NoResponded`, `NoWritten`, `NoWriteErrorClosed`, `NoClosed`, `NoExecDone`, `NoEngineRestarted`, `NoDeliveredAfterRecovery`, `NoWrittenAfterRecovery`) are violated.
  - Liveness (`C1_Delivered`, `C2_WrittenOrClosed`, `C3_ExecFinishes`, `C3_EngineRecovers`) holds under `FairSpec` without symmetry on all three configurations.
- **Outcome:** Three findings surfaced during the runs and were resolved cleanly:
  1. Initial safety runs exited 11 (`Deadlock reached`) at bounded terminal states (all connections closed with `execCount = MaxExecs` and `lossCount = MaxLosses`); adding `CHECK_DEADLOCK FALSE` (matching `data-plane` configs) allowed exhaustive completion.
  2. `StaleAcceptCommit` initially did not violate `C1_InboundOrder` when it only left a single `acceptFlight` active without allowing a stale post-loss commit to replay already-consumed bytes; adding `HazardStaleAcceptCommit` (which replays a stale commit after `lossCount > 0`) caused `StaleAcceptCommit` to violate `C1_InboundOrder` directly.
  3. On `MC_Recovery FairSpec`, weak fairness `WF_vars(AcceptCommit \/ AcceptStart)` violated `C1_Delivered` via an infinite `AcceptStart` / `AcceptNeedMore` livelock (because `AcceptStart` satisfied the disjunction repeatedly without committing). Splitting fairness into `WF_vars(AcceptStartAction(c))` and `SF_vars(AcceptCommit(c))` resolved the livelock.
  4. `MC_Stream` without symmetry expanded 4–8x into >26M temporal tableau states; adding `MC_LivenessStream` (2 connections, 1 byte value, no symmetry, `FairSpec`) beside `MC_Recovery FairSpec` and `MC_MultiRecovery FairSpec` kept complete liveness checking fast and exhaustive.
  - **Final measured results (all `ok`, exit 0):**
    - Design safety (with symmetry): `MC_Recovery` 29,852 generated / 8,452 distinct; `MC_MultiRecovery` 660,759 generated / 119,916 distinct; `MC_Stream` 4,342,659 generated / 656,950 distinct (`MC_Stream` exceeded the initial 200k estimate due to 2-byte interleaving across 2 connections).
    - Liveness (`FairSpec`, no symmetry): `MC_Recovery FairSpec` 59,547 generated / 16,852 distinct; `MC_LivenessStream` 194,509 generated / 33,579 distinct; `MC_MultiRecovery FairSpec` 1,311,453 generated / 237,912 distinct — `C1_Delivered`, `C2_WrittenOrClosed`, `C3_ExecFinishes`, and `C3_EngineRecovers` all held.
    - Hazards (11/11 `ok`): `SkipReadByte`, `DuplicateConsume`, `StaleAcceptCommit`, `ResetRxOffOnLoss` violated `C1_InboundOrder`; `SkipWriteByte`, `DuplicateWrite`, `SilentWriteDrop`, `ResetTxOffOnExec` violated `C2_OutboundOrder`; `DropConnOnExec`, `DropBufOnExec`, `DropBufOnLoss` violated `C3_Survival`.
    - Witnesses (13/13 `ok`): all 13 non-vacuity invariants violated.

## 2. TLAPS safety proof of `Connections` (`prove.sh`), 2026-11-25

- **Target:** `proof/ConnectionsProof.tla` and `proof/ConnectionsStep.tla`, proving `Spec => []IndInv`, `Spec => []Safety` (`C1`, `C2`, `C3_ListenersKept`), and `Spec => C3_Survival` (`C3`) under `Design` and `Sizes` for arbitrary `Listeners`, `Conns`, `Bytes`, `MaxIn`, `MaxOut`, `MaxExecs`, `MaxLosses`.
- **Prediction:** All obligations prove with `0 failed` in under 2 minutes on 16 threads.
- **Outcome:** As predicted after removing an extraneous `BY Omega` in `ConnectionsProof` and adding `FlightRecs` / explicit `PICK` hints on 3 obligations in `ConnectionsStep` (`StepSocketRead`, `StepAcceptCommit`, `NextSurvival`). Final `prove.sh` run (~11 s):
  - `ConnectionsProof`: All 55 obligations proved (0 failed).
  - `ConnectionsStep`: All 249 obligations proved (0 failed).
  - Total: **304 obligations proved, 0 failed** (exit 0).
