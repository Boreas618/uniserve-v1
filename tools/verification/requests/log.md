# Predictions

Each entry is written before the run it names and is not edited afterwards; the outcome is added beneath it. Runs execute with TLC 1.8.0 under JDK 21 and TLAPS (`tlapm`) with capped z3; TLC state directories and logs live under `artifacts/verification/requests/` and working state directories are removed on completion.

## 1. Requests design configs, hazards, witnesses, and liveness (`suite.sh`), 2026-11-25

- **Model:** `Requests.tla` checked across `MC_Decode` (1 request, 2 ranks, 2 tokens, 1 seed, `PromptLen=2`, `MaxGen=2`, `MaxLosses=0`), `MC_Loss` (same with `MaxLosses=1`), and `MC_MultiReq` (2 requests, 2 ranks, 1 token, 2 seeds, `PromptLen=1`, `MaxGen=2`, `MaxLosses=1`).
- **Prediction:**
  - All three design configurations complete exhaustively with `IndInv`, `Q1_TokenFromCompletedStep`, `Q2_TokensAppendOnly`, `Q3_PositionCommitted`, and `Q4_ResumableAfterLoss` holding (no error). Expected scale: `MC_Decode` under 20k distinct states, `MC_Loss` under 100k distinct states, `MC_MultiReq` under 500k distinct states.
  - All 9 hazards violate their target properties: `PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken` violate `Q1_TokenFromCompletedStep`; `OverwriteToken` violates `Q2_TokensAppendOnly`; `RecordBeforeContext` violates `Q3_PositionCommitted`; `DropSeedOnLoss`, `DropBlocksOnLoss`, `KeepStepOnLoss`, `TruncateTokensOnLoss` violate `Q4_ResumableAfterLoss` (or `Q2`/`Q3`).
  - All 13 non-vacuity witnesses (`NoAdmitted`, `NoMounted`, `NoLaunched`, `NoRankDone`, `NoCtxCommitted`, `NoPosCommitted`, `NoTokenCommitted`, `NoRequestDone`, `NoEngineLost`, `NoEngineRestarted`, `NoResumedAfterLoss`, `NoTokenAfterLoss`, `NoDoneAfterLoss`) are violated.
  - Liveness (`RequestsFinish`, `EngineRecovers`) holds under `FairSpec` without symmetry on all three configurations.
- **Outcome:** As predicted for every property, hazard, witness, and liveness check (28/28 `ok`, exit 0, ~24 s total). One initial parse error in `Next` (binding `pSeq` and `k` in the same `\E` quantifier as `q` instead of nested `\E q \in Requests : \E ...`) was fixed before the run completed.
  - Design safety (with symmetry): `MC_Decode` 127 states generated / 103 distinct; `MC_Loss` 571 generated / 403 distinct; `MC_MultiReq` 7,327 generated / 3,052 distinct — all completed with `IndInv`, Q1, Q2, Q3, and Q4 holding.
  - Liveness (`FairSpec`, no symmetry): `MC_Decode` 285 generated / 241 distinct; `MC_Loss` 1,279 generated / 919 distinct; `MC_MultiReq` 36,799 generated / 15,387 distinct — `RequestsFinish` and `EngineRecovers` held in every configuration.
  - Hazards: `PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken` violated `Q1_TokenFromCompletedStep`; `OverwriteToken` and `TruncateTokensOnLoss` violated `Q2_TokensAppendOnly`; `RecordBeforeContext` and `DropBlocksOnLoss` violated `Q3_PositionCommitted`; `DropSeedOnLoss` and `KeepStepOnLoss` violated `Q4_ResumableAfterLoss`.
  - Witnesses: all 13 non-vacuity invariants violated.

## 2. TLAPS safety proof of `Requests` (`prove.sh`), 2026-11-25

- **Target:** `proof/RequestsProof.tla` and `proof/RequestsStep.tla`, proving `Spec => []IndInv`, `Spec => []Safety` (`Q1`, `Q3`, `Q4`), and `Spec => Q2_TokensAppendOnly` (`Q2`) under `Design` and `Sizes` for arbitrary `Requests`, non-empty `Ranks`, `Tokens`, `Seeds`, `PromptLen`, `MaxGen`, and `MaxLosses`.
- **Prediction:** All obligations prove with `0 failed` in under 2 minutes on 16 threads.
- **Outcome:** As predicted after adding missing `StepRecs` and `TypeOK` definition hints on 6 obligations in `StepRankFinish`, `StepContextCommit`, and `StepRecordCommitPosOnly` (the first run proved 17/17 in `RequestsProof` and 247/253 in `RequestsStep`). Final `prove.sh` run:
  - `RequestsProof`: All 17 obligations proved (0 failed).
  - `RequestsStep`: All 253 obligations proved (0 failed).
  - Total: **270 obligations proved, 0 failed** (exit 0).
