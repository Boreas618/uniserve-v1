# The Requests machine design model

The formal model of `specs/core.md` §2.2 and §6.2 (`Requests`, in the state-holding daemon): request admission (`Admit`), mounting onto an active engine from the daemon's record and durable blocks (`Mount`), scheduler step launch (`Launch`), per-rank execution (`RankFinish`), two-phase commit from context/durable blocks (`ContextCommit`) to the daemon's request record (`RecordCommitPosOnly`, `RecordCommitToken`, `RecordFinish`), and engine loss and recovery (`LoseEngine`, `RestartEngine`). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Requests.tla`: daemon-held durable request records (`rstate`, `prompt`, `seed`, `recTokens`, `recPos`, `durablePos`, `tokenOrigin`) beside volatile engine state (`engineAlive`, `engineGen`, `mounted`, `ctxCommitted`, `step`). Nine hazards switched on by name in `Hazards`: `PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken`, `OverwriteToken`, `RecordBeforeContext`, `DropSeedOnLoss`, `DropBlocksOnLoss`, `KeepStepOnLoss`, `TruncateTokensOnLoss`. `RequestsTrace.tla`: trace-alignment harness checking JSONL runs of `uniserve-core::Requests` as behaviours of `Requests` |
| `properties/` | `RequestsSafety.tla`: Q1 (`Q1_TokenFromCompletedStep`), Q2 (`Q2_TokensAppendOnly`), Q3 (`Q3_PositionCommitted`), and Q4 (`Q4_ResumableAfterLoss`); `RequestsLiveness.tla`: `RequestsFinish` and `EngineRecovers` under `FairSpec`; `RequestsWitness.tla`: 13 reachability witnesses; `properties.toml` |
| `proof/` | `RequestsInductive.tla` (`IndInv`, `Design`, `Sizes`), `RequestsProof.tla` (initiation, sequence lemmas, safety implication), `RequestsStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => Q2_TokensAppendOnly`) |
| `configs/` | `MC_Decode`, `MC_Loss`, and `MC_MultiReq` (`.tla` and `.cfg`), each checking `IndInv`, Q1–Q4, and `ASSUME Sizes` |
| `scripts/` | `tlc.sh`, `prove.sh`, `verus.sh` (verifies shipped `crates/core/src/requests.rs` in place), `suite.sh` (`design`, `hazards`, `witnesses`, `liveness`, `verus`, `trace`, `bidirectional`, `rust-hazards`), `trace.py`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| Q1 (`Q1_TokenFromCompletedStep`) | A token enters a request's record only from a step launched by the scheduler for that request that completed on every rank | Proved (TLAPS + in-place Verus on `crates/core/src/requests.rs`) |
| Q2 (`Q2_TokensAppendOnly`) | Committed tokens in a request's record grow only by appending at the end | Proved (TLAPS + in-place Verus on `crates/core/src/requests.rs`) |
| Q3 (`Q3_PositionCommitted`) | The position the record claims is committed in its context and durable blocks (and equals `ctxCommitted` outside a pending commit) | Proved (TLAPS + in-place Verus on `crates/core/src/requests.rs`) |
| Q4 (`Q4_ResumableAfterLoss`) | After engine loss, every running request's record keeps its prompt, seed, committed tokens, and committed position with no dangling volatile step | Proved (TLAPS + in-place Verus on `crates/core/src/requests.rs`); progress (`RequestsFinish`, `EngineRecovers`) checked (TLC) |

| Configuration | What it searches |
| --- | --- |
| `MC_Decode` | One request (`PromptLen = 2`, `MaxGen = 2`), two ranks, two tokens, one seed, no engine loss: multi-chunk prefill, all-rank barrier, token emission, and completion |
| `MC_Loss` | `MC_Decode` with up to one engine loss at any point (including between `ContextCommit` and `RecordCommit`) and replacement engine remount and continuation |
| `MC_MultiReq` | Two concurrent requests (`PromptLen = 1`, `MaxGen = 2`), two ranks, two seeds, up to one engine loss: cross-request isolation and simultaneous recovery |

## Running the checks

```bash
tools/verification/requests/scripts/verus.sh                     # in-place Verus proof of crates/core/src/requests.rs
tools/verification/requests/scripts/suite.sh                     # design, hazards, witnesses, liveness, verus, trace, bidirectional, rust-hazards
tools/verification/requests/scripts/prove.sh                     # TLAPS proof (270 obligations)
tools/verification/requests/scripts/trace.py                     # export & TLC-check uniserve-core traces (pos + neg)
tools/verification/requests/scripts/tlc.sh MC_Loss               # one configuration
HAZARDS=PartialRankCommit tools/verification/requests/scripts/tlc.sh MC_Decode
LIVE=1 tools/verification/requests/scripts/tlc.sh MC_MultiReq    # FairSpec, no symmetry
```

TLC uses `tla2tools.jar` under JDK 21, TLAPS uses `tlapm` with `z3-capped.sh` from `TLA_TOOLS` (default `/workspace/dev/tools/tla`), and Verus uses `/workspace/dev/tools/verus/verus-arm64-linux/verus` (`0.2026.11.22`). Working states and logs are written under `artifacts/verification/requests/` and working state directories are removed on completion.

## What is established

- **Proved in place (Verus, unbounded, zero `assume`/`admit`/`external_body`/`unsafe`/`serde`):** the shipped `crates/core/src/requests.rs` verifies **81 verified, 0 errors** directly on the shipped crate (`log.md` entry 4):
  - 1-to-1 `spec fn` actions matching `Requests.tla` (`spec_admit`, `spec_mount`, `spec_launch`, `spec_rank_finish`, `spec_context_commit`, `spec_record_commit_pos_only`, `spec_record_commit_token`, `spec_record_finish`, `spec_lose_engine`, `spec_restart_engine`, `spec_next`).
  - `Machine::take` requires `old(self).inv()` and ensures `final(self).inv() && Self::spec_step(*old(self), *final(self), input)`, proving inductive preservation of Q1–Q4 directly on the shipped implementation.
- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`Ranks # {}`, `PromptLen[q] >= 1`, `MaxGen >= 1`, `MaxLosses \in Nat`, sentinel `NONE` distinct from domain values):** `Spec => []IndInv`, `Spec => []Safety` (Q1, Q3, Q4), and `Spec => Q2_TokensAppendOnly` (Q2) across `RequestsProof` (17 obligations) and `RequestsStep` (253 obligations) — **270 obligations proved, 0 failed** (`log.md` entry 2).
- **Checked (TLC, safety with symmetry):** `IndInv`, Q1, Q2, Q3, Q4, and `ASSUME Sizes` hold exhaustively in `MC_Decode` (103 distinct states), `MC_Loss` (403), and `MC_MultiReq` (3,052) (`log.md` entry 1).
- **Checked (TLC, liveness without symmetry):** `RequestsFinish` and `EngineRecovers` hold under `FairSpec` in `MC_Decode` (241 distinct states), `MC_Loss` (919), and `MC_MultiReq` (15,387) (`log.md` entry 1).
- **Each guard is needed (dual-side, TLA+ and shipped Rust):** all 9 hazards violate their target properties on **both** the TLA+ side (`suite.sh hazards`) and the shipped Rust side (`suite.sh rust-hazards` mutating `crates/core/src/requests.rs` in temporary copies): `PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken` violate Q1; `OverwriteToken`, `TruncateTokensOnLoss` violate Q2; `RecordBeforeContext`, `DropBlocksOnLoss` violate Q3; `DropSeedOnLoss`, `KeepStepOnLoss` violate Q4 (`log.md` entry 4).
- **Not vacuous:** all 13 reachability witnesses are violated, including post-loss remount (`NoResumedAfterLoss`), post-loss token commit (`NoTokenAfterLoss`), and post-loss completion (`NoDoneAfterLoss`).
- **Bidirectional implementation cross-check (`suite.sh trace bidirectional`):**
  - **Rust → TLC (`crates/core/tests/trace_alignment.rs` + `model/RequestsTrace.tla` + `scripts/trace.py`):** 3/3 positive traces (114 steps) accepted by TLC and 4/4 tampered negative traces rejected at the exact violated step (`log.md` entry 3).
  - **TLC → Rust (`tools/verification/tlc_drive.py requests`):** genuine TLC `-simulate` behaviours across `MC_Decode` (20 traces, 315 steps, 8 actions), `MC_Loss` (30 traces, 601 steps, 10/10 actions), and `MC_MultiReq` (30 traces, 937 steps, 9 actions) drive the shipped `uniserve_core::Requests` machine with **0 output or state mismatches** across 1,853 steps (`log.md` entry 4).
- **Scope:** safety (`Q1`–`Q4`) is proved unbounded in both TLAPS and in-place Verus directly on `crates/core/src/requests.rs`, liveness is checked by TLC without symmetry, and both directions of TLA+ ↔ Rust cross-checking plus dual-side hazards run in `suite.sh`.
