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

## 3. Implementation trace alignment (`trace.py`), 2026-11-25

- **Scope:** End-to-end trace alignment of `crates/core/src/requests.rs` (`Requests`) against `model/Requests.tla` via `model/RequestsTrace.tla` and `scripts/trace.py`, driven by `crates/core/tests/trace_alignment.rs` (`export_requests_traces` and `shared_harness_replay_and_mutation_across_core_machines`).
- **Decisions:**
  - Map `RequestId` (`q`) and `seed` (`s`) to string model identifiers (`"q1"`, `"s42"`, ...) so TLC can compare them homogeneously with `NONE == "none"` across `seed \in Seeds \cup {NONE}` and `step[q].req \in Requests \cup {NONE}` while keeping `Tokens` and `Ranks` as integers.
  - Check the full 13-variable `View` after every accepted or refused transition, with `Output::Rejected` verified via `~ENABLED` of the corresponding `Requests.tla` action.
- **Command:** `.venv/bin/python tools/verification/requests/scripts/trace.py`
- **Outcome:**
  - **Positive traces (3/3 accepted, 114 steps total, checking `TypeOK`, `Safety` Q1/Q3/Q4, `Q2_TokensAppendOnly`, and `Accepted`):**
    - `pos_chunked_prefill_and_decode`: ACCEPTED (37 steps, depth 38).
    - `pos_engine_loss_two_phase`: ACCEPTED (41 steps, depth 42).
    - `pos_multi_req_isolation`: ACCEPTED (36 steps, depth 37).
  - **Negative tampered traces (4/4 explicitly rejected by TLC at exact violated step):**
    - `neg_partial_rank_commit`: REJECTED at step 10 (`ContextCommit`).
    - `neg_truncate_tokens_on_loss`: REJECTED at step 12 (`LoseEngine`).
    - `neg_record_before_context`: REJECTED at step 13 (`RecordCommitPosOnly`).
    - `neg_unlaunched_token`: REJECTED at step 37 (`RecordCommitToken`).
  - **Artifacts:** `artifacts/verification/requests/trace-alignment/summary.json` and per-scenario TLC logs under `artifacts/verification/requests/trace-alignment/runs/*/TraceRun.log`.

## 4. In-place Verus proof (`crates/core/src/requests.rs`), TLC → Rust replay, and Rust-side hazards, 2026-11-25

- **Proof target:** Shipped `crates/core/src/requests.rs` directly (zero `assume`, `admit`, `external_body`, `external_fn_specification`, `verifier::external`, `unsafe`, or `serde`).
- **Prediction:** Verus verifies `requests` with 0 errors against 1-to-1 `Requests.tla` `spec fn` actions and Q1–Q4 invariants; TLC `-simulate` behaviours drive shipped `Requests` with 0 output/state mismatches; all 9 Rust-side hazards break their exact target properties.
- **Commands:**
  - `tools/verification/requests/scripts/verus.sh`
  - `tools/verification/requests/scripts/suite.sh bidirectional rust-hazards`
- **Outcome:**
  - **In-place Verus (`crates/core/src/requests.rs`):** **81 verified, 0 errors**, zero escapes.
  - **TLC → Rust bidirectional replay (`tools/verification/tlc_drive.py requests`):**
    - `MC_Decode`: 20 traces, 315 steps, 8 actions, **0 mismatches**.
    - `MC_Loss`: 30 traces, 601 steps, 10/10 actions, **0 mismatches**.
    - `MC_MultiReq`: 30 traces, 937 steps, 9 actions, **0 mismatches**.
  - **Rust-side hazards (`tools/verification/rust_hazards.py requests`):** baseline PASS; **9/9** surgical guard mutations on shipped `crates/core/src/requests.rs` broke their exact target properties (`PartialRankCommit` → `Q1_TokenFromCompletedStep`, `UnlaunchedToken` → `Q1_TokenFromCompletedStep`, `WrongRequestToken` → `Q1_TokenFromCompletedStep`, `OverwriteToken` → `Q2_TokensAppendOnly`, `RecordBeforeContext` → `Q3_PositionCommitted`, `DropSeedOnLoss` → `Q4_ResumableAfterLoss`, `DropBlocksOnLoss` → `Q3_PositionCommitted`, `KeepStepOnLoss` → `Q4_ResumableAfterLoss`, `TruncateTokensOnLoss` → `Q2_TokensAppendOnly`).
