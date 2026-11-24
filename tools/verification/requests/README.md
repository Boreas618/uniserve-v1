# The Requests machine design model

The formal model of the daemon's request records ([The request interface](../../docs/architecture.md#the-request-interface), [Failure handling](../../docs/architecture.md#failure-handling); `Requests`, in the state-holding daemon): request admission with the stop facts its protocol package stated (`Admit`), mounting onto an active engine from the daemon's record and durable blocks (`Mount`), a cached prefix of the record committed with no step (`Mapped`), scheduler step launch (`Launch`), per-rank execution (`RankFinish`), two-phase commit from context/durable blocks (`ContextCommit`) to the daemon's request record (`RecordCommitPosOnly`, `RecordCommitToken`, which ends the record at a token that meets a stop fact, `RecordFinish`), discard (`Discard`), the leaving of an ended record (`Forget`), preemption of an idle mounted record, which then reaches no position until it is mounted again (`Preempt`), the loss of a record's steps in flight with the group computing them while the engine lives on, the record unmounted and keeping the positions it committed (`Lose`), and engine loss and recovery (`LoseEngine`, `RestartEngine`). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Requests.tla`: daemon-held durable request records (`rstate`, `prompt`, `seed`, `stopOf`, `recTokens`, `recPos`, `durablePos`, `tokenOrigin`) beside volatile engine state (`engineAlive`, `engineGen`, `mounted`, `ctxCommitted`, `step`, `preempts`). Thirteen hazards switched on by name in `Hazards`: `PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken`, `OverwriteToken`, `RecordBeforeContext`, `DropSeedOnLoss`, `DropBlocksOnLoss`, `KeepStepOnLoss`, `TruncateTokensOnLoss`, `IgnoreStop` (a token that meets a stop fact ends nothing), `ForgetRunning` (a running record is forgotten), `PreemptKeepsPos` (a preempted record still claims the positions its contexts gave up), `LoseDropsBlocks` (a record whose steps were lost loses the durable blocks of the positions it committed). `RequestsTrace.tla`: trace-alignment harness checking JSONL runs of `evoserve-core::Requests` as behaviours of `Requests` |
| `properties/` | `RequestsSafety.tla`: Q1 (`Q1_TokenFromCompletedStep`), Q2 (`Q2_TokensAppendOnly`), Q3 (`Q3_PositionCommitted`), Q4 (`Q4_ResumableAfterLoss`) and Q5 (`Q5_RunningMeetsNoStop`, `Q5_EndsOnce`); `RequestsLiveness.tla`: `RequestsFinish` and `EngineRecovers` under `FairSpec`; `RequestsWitness.tla`: 20 reachability witnesses; `properties.toml` |
| `proof/` | `RequestsInductive.tla` (`IndInv`, `Design`, `Sizes`), `RequestsProof.tla` (initiation, sequence lemmas, safety implication), `RequestsStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => Q2_TokensAppendOnly`, `Spec => Q5_EndsOnce`) |
| `configs/` | `MC_Decode`, `MC_Loss`, `MC_MultiReq` and `MC_Preempt` (`.tla` and `.cfg`), each checking `IndInv`, Q1–Q5, and `ASSUME Sizes`, with three stop-fact choices symmetric in the tokens |
| `scripts/` | `tlc.sh`, `prove.sh`, `verus.sh` (verifies shipped `core/src/requests.rs` in place), `suite.sh` (`design`, `hazards`, `witnesses`, `liveness`, `verus`, `trace`, `bidirectional`, `rust-hazards`), `trace.py`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| Q1 (`Q1_TokenFromCompletedStep`) | A token enters a request's record only from a step launched by the scheduler for that request that completed on every rank | Proved (TLAPS + in-place Verus on `core/src/requests.rs`) |
| Q2 (`Q2_TokensAppendOnly`) | While a record exists, its prompt, seed and stop facts are immutable and its committed tokens grow only by appending at the end | Proved (TLAPS + in-place Verus on `core/src/requests.rs`) |
| Q3 (`Q3_PositionCommitted`) | The position the record claims is committed in its context and durable blocks (and equals `ctxCommitted` outside a pending commit) | Proved (TLAPS + in-place Verus on `core/src/requests.rs`) |
| Q4 (`Q4_ResumableAfterLoss`) | After engine loss, every running request's record keeps its prompt, seed, committed tokens, and committed position with no dangling volatile step | Proved (TLAPS + in-place Verus on `core/src/requests.rs`); progress (`RequestsFinish`, `EngineRecovers`) checked (TLC) |
| Q5 (`Q5_RunningMeetsNoStop`, `Q5_EndsOnce`) | A record ends exactly once, by a stop fact, by `Discard`, or by its final step: a running record holds no committed token that meets a stop fact, an ended record never runs again, and only an ended record is forgotten | Proved (TLAPS + in-place Verus on `core/src/requests.rs`) |

| Configuration | What it searches |
| --- | --- |
| `MC_Decode` | One request (`PromptLen = 2`, `MaxGen = 2`), two ranks, two tokens, one seed, no engine loss: multi-chunk prefill, a cached prefix, all-rank barrier, token emission, stops by an end-of-sequence token and by the length bound, discard, forgetting and admission again |
| `MC_Loss` | `MC_Decode` with up to one loss at any point (including between `ContextCommit` and `RecordCommit`): of the engine, with replacement engine remount and continuation, or of the record's steps (`Lose`), with remount at the committed position |
| `MC_MultiReq` | Two concurrent requests (`PromptLen = 1`, `MaxGen = 2`), two ranks, two seeds, up to one engine loss: cross-request isolation and simultaneous recovery |
| `MC_Preempt` | `MC_Decode` with up to two preemptions: a record mounted again at a mapped prefix computes the rest again and commits tokens past it |

## Running the checks

```bash
tools/verification/requests/scripts/verus.sh                     # in-place Verus proof of core/src/requests.rs
tools/verification/requests/scripts/suite.sh                     # design, hazards, witnesses, liveness, verus, trace, bidirectional, rust-hazards
tools/verification/requests/scripts/prove.sh                     # TLAPS proof (438 obligations)
tools/verification/requests/scripts/tlc.sh MC_Loss               # one configuration
HAZARDS=IgnoreStop tools/verification/requests/scripts/tlc.sh MC_Decode
LIVE=1 tools/verification/requests/scripts/tlc.sh MC_MultiReq    # FairSpec, no symmetry
```

The tools, their discovery and the options of `tlc.sh`, `prove.sh` and `verus.sh` are those of [Running the checks](../README.md#running-the-checks) (Verus `0.2026.11.22`); TLC's output and Verus's log go to `artifacts/verification/requests/`.

## What is established

- **Proved in place (Verus, unbounded, zero `assume`/`admit`/`external_body`/`unsafe`/`serde`):** the shipped `core/src/requests.rs` verifies **114 verified, 0 errors** (`log.md` entry 5):
  - `spec fn` actions matching `Requests.tla` (`spec_admit`, `spec_mount`, `spec_mapped`, `spec_launch`, `spec_rank_finish`, `spec_context_commit`, `spec_record_commit_tokens`, `spec_record_stop`, `spec_record_finish`, `spec_discard`, `spec_forget`, `spec_preempt`, `spec_lose`, `spec_lose_engine`, `spec_restart_engine`, `spec_next`).
  - `Machine::spec_step` is `spec_take`: for every input, the action it names when its guard holds, with the outputs it queues, and otherwise a refusal (`spec_refused`) that changes nothing but one `Rejected` output. `take` preserves Q1–Q5 and performs `spec_take`; `lemma_requests_next_preserves_inv` proves Q2 and Q5's action property for every action.
- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`Ranks # {}`, `PromptLen[q] >= 1`, `MaxGen >= 1`, `MaxLosses \in Nat`, `MaxPreempts \in Nat`, `StopChoices \subseteq StopRecs`, sentinel `NONE` distinct from domain values):** `Spec => []IndInv`, `Spec => []Safety` (Q1, Q3, Q4, Q5), `Spec => Q2_TokensAppendOnly` and `Spec => Q5_EndsOnce` across `RequestsProof` (17 obligations) and `RequestsStep` (421 obligations) — **438 obligations proved, 0 failed** (`log.md` entry 7).
- **Checked (TLC, safety with symmetry):** `IndInv`, Q1–Q5, and `ASSUME Sizes` hold exhaustively in `MC_Decode` (212 distinct states), `MC_Loss` (1,319), `MC_MultiReq` (22,897) and `MC_Preempt` (1,174) (`log.md` entry 7).
- **Checked (TLC, liveness without symmetry):** `RequestsFinish` and `EngineRecovers` hold under `FairSpec` in `MC_Decode` (474 distinct states), `MC_Loss` (2,939), `MC_MultiReq` (111,251) and `MC_Preempt` (2,660) (`log.md` entry 7).
- **Each guard is needed (TLA+):** all 13 hazards violate their target properties (`suite.sh hazards`): `PartialRankCommit`, `UnlaunchedToken`, `WrongRequestToken` violate Q1; `OverwriteToken`, `TruncateTokensOnLoss` violate Q2; `RecordBeforeContext` violates Q1 and Q3 (a record taken before its context commit, at the same depth); `DropBlocksOnLoss` violates Q3; `DropSeedOnLoss`, `KeepStepOnLoss` violate Q4; `IgnoreStop` violates `Q5_RunningMeetsNoStop`; `ForgetRunning` violates `Q5_EndsOnce`; `PreemptKeepsPos` and `LoseDropsBlocks` violate Q3.
- **Not vacuous:** all 21 reachability witnesses are violated, including post-loss completion (`NoDoneAfterLoss`), a stop (`NoStopped`), a cached prefix (`NoMapped`), a discard (`NoDiscarded`) and a forgotten record (`NoForgotten`), a preemption (`NoPreempted`), a record mounted again after one (`NoRemounted`), a token committed after it (`NoTokenAfterPreempt`), and the loss of a record's steps (`NoLost`).
- **Not established now: the Rust ↔ TLC drivers.** `suite.sh trace` (`core/tests/trace_alignment.rs`, `model/RequestsTrace.tla`, `scripts/trace.py`), `suite.sh bidirectional` (`tools/verification/tlc_drive.py requests`) and `suite.sh rust-hazards` (`tools/verification/rust_hazards.py requests`) drive the single-step-in-flight model of this directory and an earlier `Requests` API (`Launch { count }`, `RecordCommitToken`): they do not compile against the multi-step-in-flight `core/src/requests.rs` (`log.md` entry 5), and the model does not represent several steps in flight or several tokens per commit. The equivalence of `Requests.tla` and the Verus `spec fn`s rests on their 1-to-1 action correspondence.
