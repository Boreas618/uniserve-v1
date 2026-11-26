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

- **Scope:** End-to-end trace alignment of `core/src/requests.rs` (`Requests`) against `model/Requests.tla` via `model/RequestsTrace.tla` and `scripts/trace.py`, driven by `core/tests/trace_alignment.rs` (`export_requests_traces` and `shared_harness_replay_and_mutation_across_core_machines`).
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

## 4. In-place Verus proof (`core/src/requests.rs`), TLC → Rust replay, and Rust-side hazards, 2026-11-25

- **Proof target:** Shipped `core/src/requests.rs` directly (zero `assume`, `admit`, `external_body`, `external_fn_specification`, `verifier::external`, `unsafe`, or `serde`).
- **Prediction:** Verus verifies `requests` with 0 errors against 1-to-1 `Requests.tla` `spec fn` actions and Q1–Q4 invariants; TLC `-simulate` behaviours drive shipped `Requests` with 0 output/state mismatches; all 9 Rust-side hazards break their exact target properties.
- **Commands:**
  - `tools/verification/requests/scripts/verus.sh`
  - `tools/verification/requests/scripts/suite.sh bidirectional rust-hazards`
- **Outcome:**
  - **In-place Verus (`core/src/requests.rs`):** **81 verified, 0 errors**, zero escapes.
  - **TLC → Rust bidirectional replay (`tools/verification/tlc_drive.py requests`):**
    - `MC_Decode`: 20 traces, 315 steps, 8 actions, **0 mismatches**.
    - `MC_Loss`: 30 traces, 601 steps, 10/10 actions, **0 mismatches**.
    - `MC_MultiReq`: 30 traces, 937 steps, 9 actions, **0 mismatches**.
  - **Rust-side hazards (`tools/verification/rust_hazards.py requests`):** baseline PASS; **9/9** surgical guard mutations on shipped `core/src/requests.rs` broke their exact target properties (`PartialRankCommit` → `Q1_TokenFromCompletedStep`, `UnlaunchedToken` → `Q1_TokenFromCompletedStep`, `WrongRequestToken` → `Q1_TokenFromCompletedStep`, `OverwriteToken` → `Q2_TokensAppendOnly`, `RecordBeforeContext` → `Q3_PositionCommitted`, `DropSeedOnLoss` → `Q4_ResumableAfterLoss`, `DropBlocksOnLoss` → `Q3_PositionCommitted`, `KeepStepOnLoss` → `Q4_ResumableAfterLoss`, `TruncateTokensOnLoss` → `Q2_TokensAppendOnly`).

## 5. Stop facts, cached prefixes, discard and forgetting (Q5), 2026-11-30

- **Model:** `Requests.tla` gains the stop facts a request is admitted with (`stopOf`, chosen from `StopChoices`; `StopAt`), `RecordCommitToken` ending the record at a token that meets one, `Mapped` (a cached prefix committed with no step), `Discard`, and `Forget` (an ended record leaves; its id may be admitted again). Q2's action property is restated over records that exist before and after the step; Q5 is added (`Q5_RunningMeetsNoStop`, `Q5_EndsOnce`), with hazards `IgnoreStop` and `ForgetRunning` and witnesses `NoStopped`, `NoMapped`, `NoDiscarded`, `NoForgotten`. The configurations take three stop-fact choices symmetric in the tokens. `core/src/requests.rs` gains `Stop` in `Admit`, `Mapped`, `Forget`, the stop of a multi-token commit at its first stopping token, and `spec_take`, the per-input step relation with its outputs.
- **Prediction:** TLC: the three configurations complete with Q1–Q5 holding, at most twice entry 1's distinct states times the three stop choices; every old hazard violates its property, `IgnoreStop` violates `Q5_RunningMeetsNoStop` and `ForgetRunning` `Q5_EndsOnce`; all 17 witnesses are reached; liveness holds. TLAPS proves every obligation. Verus verifies `requests` with 0 errors.
- **Outcome:**
  - TLC (`suite.sh design hazards witnesses liveness`): `MC_Decode` 212 distinct states, `MC_Loss` 890, `MC_MultiReq` 14,441, no violation; under `FairSpec` 474, 1,954 and 69,522; all 17 witnesses violated. Ten of eleven hazards violate their stated property; `RecordBeforeContext` reports Q1 first (a token recorded before its step's ranks all finished), and with only Q3 checked violates Q3 at the same depth (5 states), so its expectation names Q1 or Q3.
  - TLAPS (`prove.sh`): `RequestsProof` 17/17, `RequestsStep` 379/379 obligations proved, 0 failed.
  - Verus (`verus.sh`): 114 verified, 0 errors.
  - Not run: `suite.sh trace bidirectional rust-hazards`. On `main` (`667bd8cc9`) they already fail to compile against `core/src/requests.rs` (`rust_hazards.py requests`: 19 errors, `tlc_drive.py requests`: 9 errors, e.g. `Input::Launch` has no field `count`, no variant `RecordCommitToken`), and the model they align with keeps one step in flight and one token per commit.

## 6. Preemption (`Preempt`), 2026-11-30

- **Model:** `Requests.tla` gains `Preempt(q)` (a mounted running record with no step in flight is unmounted, and its record and durable positions return to `0`: its contexts gave up every position), bounded by `MaxPreempts` through the counter `preempts`; `Mount` after a preemption tags `Remounted` and a token after it `TokenAfterPreempt`. Hazard `PreemptKeepsPos` leaves `recPos` where it was; witnesses `NoPreempted`, `NoRemounted`, `NoTokenAfterPreempt`; configuration `MC_Preempt` (`MC_Decode` with `MaxPreempts = 2`); the other configurations set `MaxPreempts = 0`. `core/src/requests.rs` gains `Input::Preempt`, `Output::Preempted`, `spec_preempt` and its guard.
- **Prediction:** TLC: the three configurations keep their state counts (no preemption), `MC_Preempt` completes with Q1–Q5; `PreemptKeepsPos` violates Q3 (the record claims more than its durable blocks hold); the three new witnesses are reached; liveness holds in all four. TLAPS proves every obligation with one new step lemma. Verus verifies `requests` with 0 errors.
- **Commands:** each TLC run of `suite.sh design hazards witnesses liveness`, run one at a time (at most 16 workers), logs in `artifacts/ownership/core-serving-ext/tlc-requests/`; `prove.sh`; `verus.sh`.
- **Outcome:**
  - TLC: `MC_Decode` 212, `MC_Loss` 890, `MC_MultiReq` 14,441, `MC_Preempt` 1,174 distinct states, no violation; under `FairSpec` 474, 1,954, 69,522 and 2,660, no violation; all 12 hazards violate their stated property (`PreemptKeepsPos` → `Q3_PositionCommitted`); all 20 witnesses violated.
  - TLAPS: `RequestsProof` 17/17, `RequestsStep` 394/394 obligations proved, 0 failed.
  - Verus (`--verify-only-module requests`): 120 verified, 0 errors.
  - Not run: `suite.sh trace bidirectional rust-hazards` (they do not compile against the multi-step `core/src/requests.rs`, entry 5).

## 7. A record's steps lost with their group (`Lose`), 2026-11-30

- **Model:** `Requests.tla` gains `Lose(q)`: a mounted running record's steps in flight are dropped with the group computing them while the engine lives on; the record is unmounted and keeps its tokens, `recPos` and `durablePos`, and `Mount` mounts it again at `recPos`. It is counted with the engine's losses (`lossCount < MaxLosses`), so `MC_Loss` and `MC_MultiReq` (one loss each) search it. Hazard `LoseDropsBlocks` (the record loses the durable blocks of the positions it committed); witness `NoLost`. `core/src/requests.rs` gains `Input::Lose`, `Output::Lost`, `spec_lose` and its guard (the count saturates at `u64::MAX` instead of refusing, so a live engine always takes it).
- **Prediction:** none recorded before the runs.
- **Outcome:**
  - TLAPS (`prove.sh`): `RequestsProof` 17/17, `RequestsStep` 421/421 obligations proved.
  - TLC (`suite.sh design hazards witnesses liveness`): `MC_Decode` 212, `MC_Loss` 1,319, `MC_MultiReq` 22,897, `MC_Preempt` 1,174 distinct states, no violation; under `FairSpec` 474, 2,939, 111,251 and 2,660, no violation; all 13 hazards violate their stated property (`LoseDropsBlocks` -> `Q3_PositionCommitted`); all 21 witnesses violated.
  - Verus (`--verify-module requests`): verified, 0 errors.
  - Logs: `artifacts/ownership/core-replace-fault/tlc/requests/`, `artifacts/ownership/core-replace-fault/tlaps/lose-requests.out`.
  - Not run: `suite.sh trace bidirectional rust-hazards` (they do not compile against the multi-step `core/src/requests.rs`, entry 5).

## 8. Multiple steps in flight, launch bounds, context commits and record commits of several tokens, 2026-12-01

- **Model:** `Requests.tla` is brought to the `Requests` machine of `core/src/requests.rs` as it stands since multi-in-flight steps (`a693c01d0` and after), action by action with its `spec fn`s. The single step `step[q]` becomes the queue `steps[q]` (`ActiveStep`: generation, reserved `bound`, finished ranks, context commit, `committed` positions), at most `MaxInFlight` long. `Launch(q, b)` appends a step reserving `b \in 1..MaxBound` positions; it no longer requires the step to fit inside the record (a step may reserve drafted positions past it). `RankFinish(q, r)` finishes the oldest step that awaits `r`. `ContextCommit(q, c)` commits `c \in 1..bound` positions of the oldest uncommitted step once every rank finished it. `RecordCommitPosOnly` and `RecordCommitToken` are replaced by `RecordCommitTokens(q, toks)` (the record consumes the oldest committed step, advances by its committed positions and appends `toks`, one sampled token per position at or past its end) and `RecordStop(q, toks, j)` (`spec_record_stop`: the `j`-th token is the first that meets a stop fact; the record keeps the tokens up to it, reaches the position before it and ends). `RecordFinish` consumes a committed oldest step that reaches the record's end and clears the context position as the implementation does. `StopFact` is `spec_stop_fact`. `MaxGen` now bounds the stop choices (`Sizes`: every choice's `max <= MaxGen`) instead of guarding the record commit, which the implementation does not have. `Next` quantifies a cached prefix over `1 .. PromptLen + MaxGen` and a commit's tokens over sequences of at most `MaxBound` tokens, so that TLC names every action with its arguments for the TLC → Rust driver.
- **Properties kept:** Q1–Q5 keep their statements over the queue. Q3 adds `ctxCommitted <= durablePos` for a mounted record (Verus `q3_position_committed` states it) and requires `recPos = ctxCommitted` when the queue is empty or its oldest step's context commit is pending; Q4 requires an empty queue after engine loss. No property is dropped: every behaviour they constrain still exists. `StepInv` becomes the multi-step invariant of `spec_step_inv` (`ctxCommitted = recPos + CommittedSum(steps)`, context commits a prefix of the queue, each committed step finished by every rank with `committed \in 1..bound`, `Len(steps) <= MaxInFlight`).
- **Hazards and witnesses:** the thirteen hazards keep their names and targets (`RecordBeforeContext` consumes the oldest step by its reserved bound before its context commit); `CommitOutOfOrder` (a step commits in its context behind an uncommitted one) is added and violates Q3. Witnesses `NoPipelined` (two steps of a request in flight) and `NoSpeculativeCommit` (one commit appends two tokens) are added; one stop choice of `MC_Decode`, `MC_Loss` and `MC_Preempt` becomes "the length bound ends it at the third token" so that a commit of two tokens that end nothing is reachable. `MC_MultiReq` reserves one position per step (`MaxBound = 1`): with two it holds 6,735,042 distinct states, and isolation needs no drafted positions.
- **Proof:** `RequestsSums.tla` (new) proves the prefix sums of committed positions (`FiniteNatInductiveDef`) and how a launch, a context commit, a rank, and a record commit change them; it extends `NaturalsInduction` without `SequenceTheorems`, whose local instance of `NaturalsInduction` makes the recursive-definition theorem name a second copy of its operators. `RequestsStep.tla` proves every action, including `RecordStop`.
- **Cross-checks:** `core/tests/trace_alignment.rs` exports each record's stop facts and the step queue, uses stop facts within TLC's integers (`max_tokens: 64`), and adds `pos_pipelined_speculative_stop` (two steps in flight, a cached prefix, a commit of two drafted positions, a stop at the first of two sampled tokens, forgetting and admission again, a discard, `Lose`, `Preempt`, refusals). `trace.py` and `RequestsTrace.tla` map `RecordCommitTokens` to `RecordCommitTokens` or `RecordStop`. `tlc_drive.py`'s requests driver is rewritten against `Input::Launch { bound }`, `ContextCommit { committed }`, `RecordCommitTokens`, `Mapped`, `Discard`, `Forget`, `Preempt` and `Lose`, takes the configuration's constants from its module (`config_constants`), compares stop facts, the step queue and token provenance, and also replays `MC_Preempt`. `rust_hazards.py`'s requests harness and mutations are rewritten for the current code: 14 hazards, including `IgnoreStop`, `ForgetRunning`, `PreemptKeepsPos`, `LoseDropsBlocks` and `CommitOutOfOrder`.
- **Prediction:** none recorded before the runs.
- **Commands:** on rank-3, one TLC JVM at a time: `tlc.sh` of each configuration (`TLC_WORKERS=16 TLC_HEAP=16g`), the hazard and witness lists of `suite.sh` each with `TLC_WORKERS=4 TLC_HEAP=4g`, `LIVE=1 tlc.sh` of each configuration (`TLC_HEAP=32g`); `TLAPS_THREADS=8 Z3_MEMORY_MB=8000 scripts/prove.sh`; `suite.sh trace bidirectional rust-hazards`; `tools/verification/scripts/verus_core.sh` (`VERUS_THREADS=16`). Logs: `artifacts/ownership/verif-requests/` (`tlc/final/`, `suite/`, `verus/`, `trace-alignment/`).
- **Outcome:**
  - TLC (safety, symmetry): `MC_Decode` 3,028, `MC_Loss` 26,579, `MC_MultiReq` 250,775, `MC_Preempt` 17,158 distinct states, no violation. The constant quantifier bounds of `Next` give the same generated and distinct states as the form quantifying over `1 .. TotalLen(q)` and `[1 .. Sampled(q) -> Tokens]`, which TLC names only as `Next` and `RecordNext`.
  - TLC (liveness, `FairSpec`, no symmetry): 7,854, 70,663, 1,503,475 and 44,768 distinct states; `RequestsFinish` and `EngineRecovers` hold.
  - Hazards: 14/14 violate their stated property (`RecordBeforeContext` → `Q3_PositionCommitted`, `CommitOutOfOrder` → `Q3_PositionCommitted`). Witnesses: 23/23 violated. The first witness run left `NoSpeculativeCommit` unreached: with every stop choice ending a record at its second token, a commit of two tokens always stops; the third choice's bound was raised to three tokens.
  - TLAPS: `RequestsSums` 169/169, `RequestsProof` 23/23, `RequestsStep` 1,032/1,032 obligations proved, 0 failed.
  - `suite.sh trace bidirectional rust-hazards`: Rust → TLC 4/4 positive traces accepted (161 steps), 4/4 tampered traces rejected; TLC → Rust `MC_Decode` 20 traces / 700 steps, `MC_Loss` 30 / 1,200, `MC_MultiReq` 30 / 1,200, `MC_Preempt` 20 / 700, all 15 actions, 0 mismatches; Rust baseline holds and 14/14 Rust-side hazards break their stated property. The first Rust-side run reported `PartialRankCommit` as Q4: the harness mapped `Requests::check`'s "(Q1/Q3)" to Q4 by an exact "(Q1)" match; it now matches the property's number.
  - Verus (`verus_core.sh`, whole crate, `core/src` unchanged): 3,915 verified, 0 errors.

## 9. Every module parsed by SANY; Q2's and Q5's temporal steps restated (`RequestsStep`, `prove.sh`), 2026-12-01

- **Finding:** SANY, the TLA+ tools' standard front end, rejected `RequestsStep`, which `tlapm` accepted and proved: step `<1>3` of `AppendOnly` and of `EndsOnce` stated `[](IndInv /\ [Next]_vars) => [][A]_vars`, `[]` applied to an action not of the form `[A]_v`, which is not a TLA formula.
- **Change:** each step states `[]IndInv /\ [][Next]_vars => [][A]_vars` (`A` is `AppendOnlyAction`, `EndsOnceAction`), the two facts `<1>1` and `<1>2` establish, still by `NextAppendOnly` or `NextEndsOnce` and `PTL`. `tools/verification/scripts/sany.sh` (also `just verify-tla`) parses every module of every model with SANY, failing a module on an error or on a symbol two of its imports declare differently (warnings 4800 and 4801); every `prove.sh` now parses a module this way before proving it and fails it unproved when it does not parse. No model module changed, so the TLC drivers are not rerun.
- **Run:** `sany.sh requests`; `prove.sh RequestsStep` (rank-4, 16 threads, stretch 6, logs under `artifacts/verification/sany/requests/`).
- **Outcome:** all 13 modules parsed. `RequestsStep` all 1,032 obligations proved, none failed; tlapm took each obligation whose fingerprint an earlier run had proved from the cache it seeded `proof/.tlacache` with, and proved the rest.
