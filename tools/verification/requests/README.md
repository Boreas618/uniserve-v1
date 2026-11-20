# The Requests machine design model

The formal model of `specs/core.md` §2.2 and §6.2 (`Requests`, in the state-holding daemon): request admission (`Admit`), mounting onto an active engine from the daemon's record and durable blocks (`Mount`), scheduler step launch (`Launch`), per-rank execution (`RankFinish`), two-phase commit from context/durable blocks (`ContextCommit`) to the daemon's request record (`RecordCommitPosOnly`, `RecordCommitToken`, `RecordFinish`), and engine loss and recovery (`LoseEngine`, `RestartEngine`). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Requests.tla`: daemon-held durable request records (`rstate`, `prompt`, `seed`, `recTokens`, `recPos`, `durablePos`, `tokenOrigin`) beside volatile engine state (`engineAlive`, `engineGen`, `mounted`, `ctxCommitted`, `step`). Nine hazards switched on by name in `Hazards`: `PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken`, `OverwriteToken`, `RecordBeforeContext`, `DropSeedOnLoss`, `DropBlocksOnLoss`, `KeepStepOnLoss`, `TruncateTokensOnLoss` |
| `properties/` | `RequestsSafety.tla`: Q1 (`Q1_TokenFromCompletedStep`), Q2 (`Q2_TokensAppendOnly`), Q3 (`Q3_PositionCommitted`), and Q4 (`Q4_ResumableAfterLoss`); `RequestsLiveness.tla`: `RequestsFinish` and `EngineRecovers` under `FairSpec`; `RequestsWitness.tla`: 13 reachability witnesses; `properties.toml` |
| `proof/` | `RequestsInductive.tla` (`IndInv`, `Design`, `Sizes`), `RequestsProof.tla` (initiation, sequence lemmas, safety implication), `RequestsStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => Q2_TokensAppendOnly`) |
| `configs/` | `MC_Decode`, `MC_Loss`, and `MC_MultiReq` (`.tla` and `.cfg`), each checking `IndInv`, Q1–Q4, and `ASSUME Sizes` |
| `scripts/` | `tlc.sh`, `prove.sh`, `suite.sh`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| Q1 (`Q1_TokenFromCompletedStep`) | A token enters a request's record only from a step launched by the scheduler for that request that completed on every rank | Proved (TLAPS) |
| Q2 (`Q2_TokensAppendOnly`) | Committed tokens in a request's record grow only by appending at the end | Proved (TLAPS) |
| Q3 (`Q3_PositionCommitted`) | The position the record claims is committed in its context and durable blocks (and equals `ctxCommitted` outside a pending commit) | Proved (TLAPS) |
| Q4 (`Q4_ResumableAfterLoss`) | After engine loss, every running request's record keeps its prompt, seed, committed tokens, and committed position with no dangling volatile step | Proved (TLAPS); progress (`RequestsFinish`, `EngineRecovers`) checked (TLC) |

| Configuration | What it searches |
| --- | --- |
| `MC_Decode` | One request (`PromptLen = 2`, `MaxGen = 2`), two ranks, two tokens, one seed, no engine loss: multi-chunk prefill, all-rank barrier, token emission, and completion |
| `MC_Loss` | `MC_Decode` with up to one engine loss at any point (including between `ContextCommit` and `RecordCommit`) and replacement engine remount and continuation |
| `MC_MultiReq` | Two concurrent requests (`PromptLen = 1`, `MaxGen = 2`), two ranks, two seeds, up to one engine loss: cross-request isolation and simultaneous recovery |

## Running the checks

```bash
tools/verification/requests/scripts/suite.sh                     # design, hazards, witnesses, liveness
tools/verification/requests/scripts/prove.sh                     # TLAPS proof (270 obligations)
tools/verification/requests/scripts/tlc.sh MC_Loss               # one configuration
HAZARDS=PartialRankCommit tools/verification/requests/scripts/tlc.sh MC_Decode
LIVE=1 tools/verification/requests/scripts/tlc.sh MC_MultiReq    # FairSpec, no symmetry
```

TLC uses `tla2tools.jar` under JDK 21 and TLAPS uses `tlapm` with `z3-capped.sh` from `TLA_TOOLS` (default `/workspace/dev/tools/tla`). Working states and logs are written under `artifacts/verification/requests/` and working state directories are removed on completion.

## What is established

- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`Ranks # {}`, `PromptLen[q] >= 1`, `MaxGen >= 1`, `MaxLosses \in Nat`, sentinel `NONE` distinct from domain values):** `Spec => []IndInv`, `Spec => []Safety` (Q1, Q3, Q4), and `Spec => Q2_TokensAppendOnly` (Q2) across `RequestsProof` (17 obligations) and `RequestsStep` (253 obligations) — **270 obligations proved, 0 failed** (`log.md` entry 2).
- **Checked (TLC, safety with symmetry):** `IndInv`, Q1, Q2, Q3, Q4, and `ASSUME Sizes` hold exhaustively in `MC_Decode` (103 distinct states), `MC_Loss` (403), and `MC_MultiReq` (3,052) (`log.md` entry 1).
- **Checked (TLC, liveness without symmetry):** `RequestsFinish` and `EngineRecovers` hold under `FairSpec` in `MC_Decode` (241 distinct states), `MC_Loss` (919), and `MC_MultiReq` (15,387) (`log.md` entry 1).
- **Each guard is needed:** all 9 hazards violate their target properties (`PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken` violate Q1; `OverwriteToken`, `TruncateTokensOnLoss` violate Q2; `RecordBeforeContext`, `DropBlocksOnLoss` violate Q3; `DropSeedOnLoss`, `KeepStepOnLoss` violate Q4).
- **Not vacuous:** all 13 reachability witnesses are violated, including post-loss remount (`NoResumedAfterLoss`), post-loss token commit (`NoTokenAfterLoss`), and post-loss completion (`NoDoneAfterLoss`).
- **Not established:** liveness is checked by TLC rather than proved by TLAPS; Rust implementation trace alignment is deferred until the `Requests` machine lands in `uniserve-core` (C3).
