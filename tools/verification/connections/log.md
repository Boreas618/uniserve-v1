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

## 3. Implementation trace alignment (`trace.py`), 2026-11-25

- **Scope:** End-to-end trace alignment of `core/src/connections.rs` (`Connections`) against `model/Connections.tla` via `model/ConnectionsTrace.tla` and `scripts/trace.py`, driven by `core/tests/trace_alignment.rs` (`export_connections_traces` and `shared_harness_replay_and_mutation_across_core_machines`).
- **Decisions:**
  - Expand multi-byte `Input::Read` and `Input::Respond` events into per-byte `SocketRead(c, b)` and `HandlerRespond(c, b)` model steps with byte alphabet encoded as integers, checking the full 14-variable `View'` on the final action of every event.
  - Refine pipelined partial `Input::AcceptCommit` (`consumed < flight.len`) into the 3-step `Connections.tla` sequence `AcceptNeedMore(c) -> AcceptStart(c, consumed) -> AcceptCommit(c)`, reaching the exact post-commit state while preserving full `AcceptCommit` (`consumed == flight.len`) as a single step.
  - Exercise both in-place `DaemonExecStart`/`DaemonExecFinish` (preserving active `accept_flight`) and `Connections::snapshot()` + `Connections::restore()` (at clean accept boundary) in `pos_exec_and_engine_loss`.
- **Command:** `.venv/bin/python tools/verification/connections/scripts/trace.py`
- **Outcome:**
  - **Positive traces (3/3 accepted, 83 events / 114 model actions, checking `TypeOK`, `Safety` C1–C3, `C3_Survival`, and `Accepted`):**
    - `pos_stream_framing`: ACCEPTED (26 events, 42 model actions, depth 43).
    - `pos_exec_and_engine_loss`: ACCEPTED (34 events, 44 model actions, depth 45).
    - `pos_multi_conn_interleaved`: ACCEPTED (23 events, 28 model actions, depth 29).
  - **Negative tampered traces (4/4 explicitly rejected by TLC at exact violated step):**
    - `neg_drop_conn_on_exec`: REJECTED at model action 13 (`DaemonExecStart`, event 6).
    - `neg_duplicate_consume`: REJECTED at model action 22 (`AcceptCommit`, event 13).
    - `neg_stale_gen_commit`: REJECTED at model action 33 (`AcceptCommit`, event 24).
    - `neg_silent_write_drop`: REJECTED at model action 42 (`WriteError`, event 26).
  - **Artifacts:** `artifacts/verification/connections/trace-alignment/summary.json` and per-scenario TLC logs under `artifacts/verification/connections/trace-alignment/runs/*/TraceRun.log`.

## 4. In-place Verus proof (`core/src/connections.rs`), TLC → Rust replay, and Rust-side hazards, 2026-11-25

- **Proof target:** Shipped `core/src/connections.rs` directly (zero `assume`, `admit`, `external_body`, `external_fn_specification`, `verifier::external`, `unsafe`, or `serde`).
- **Prediction:** Verus verifies `connections` with 0 errors against 1-to-1 `Connections.tla` `spec fn` actions and C1–C3 invariants; TLC `-simulate` behaviours drive shipped `Connections` with 0 output/state mismatches; all 11 Rust-side hazards break their exact target properties.
- **Commands:**
  - `tools/verification/connections/scripts/verus.sh`
  - `tools/verification/connections/scripts/suite.sh bidirectional rust-hazards hazards`
- **Outcome:**
  - **In-place Verus (`core/src/connections.rs`):** verified with **0 errors**, zero escapes (`connections` + `scheduler` combined verified **227 verified, 0 errors**).
  - **TLC → Rust bidirectional replay (`scripts/tlc_drive.py`):**
    - `MC_Stream`: 25 traces, 211 steps, 10 actions, **0 mismatches**.
    - `MC_Recovery`: 30 traces, 244 steps, 14/14 actions, **0 mismatches**.
    - `MC_MultiRecovery`: 30 traces, 339 steps, 14/14 actions, **0 mismatches**.
  - **Rust-side hazards (`scripts/rust_hazards.py`):** baseline PASS; **11/11** surgical guard mutations on shipped `core/src/connections.rs` broke their exact target properties (`SkipReadByte` → `C1_InboundOrder`, `DuplicateConsume` → `C1_InboundOrder`, `SkipWriteByte` → `C2_OutboundOrder`, `DuplicateWrite` → `C2_OutboundOrder`, `SilentWriteDrop` → `C2_OutboundOrder`, `DropConnOnExec` → `C3_Survival`, `DropBufOnExec` → `C3_Survival`, `ResetTxOffOnExec` → `C3_Survival`, `DropBufOnLoss` → `C3_Survival`, `ResetRxOffOnLoss` → `C3_Survival`, `StaleAcceptCommit` → `C1_InboundOrder`).
  - **TLA+ hazards (`suite.sh hazards`):** **11/11** `ok`.

## 5. `DaemonExecCancel`, the machine's permits, and restore equality, 2026-11-30

- **Change:** `Connections.tla` gains `DaemonExecCancel` (an exec whose handover began does not replace the image, which goes on with the machine it handed over, its intake still stopped); `ConnectionsStep.tla` proves its step and survival case; the trace harness and `tlc_drive.py` map it to `Input::DaemonExecCancel`. The shipped machine's effect-permitting outputs (`Grant`, `Accepted`, `Dial`, `Call`, `Delivered`, `Write`, `Close`, `Handover`) and the responses they make (`Grant::accepted`, `Call::commit`, `Write::wrote`, `Handover::failed`, `Resumed::finished`, ...) are private-field types, so the TLC → Rust driver and the Rust hazard harness build recorded inputs and outputs through `connections::recorded` (verification builds only) and compile the core subset with `feature = "verification"`; `SocketWrite` answers the write handed at the committed offset.
- **Prediction:** TLAPS proves every `ConnectionsStep` obligation; TLC finds no violation in `MC_Recovery`; the TLC → Rust replay finds no mismatch and reaches `DaemonExecCancel`; the Rust hazard baseline passes and all 11 hazards break their properties.
- **Commands:** `EVOSERVE_TOOLS_DIR=/workspace/dev/tools scripts/prove.sh ConnectionsStep`; `scripts/tlc.sh MC_Recovery`; `python3 scripts/tlc_drive.py`; `python3 scripts/rust_hazards.py`.
- **Outcome:**
  - **TLAPS:** `ConnectionsStep`: all 284 obligations proved (`ConnectionsProof` unchanged, 55).
  - **TLC:** `MC_Recovery`: model checking completed, no error, 31,510 distinct states (182,215 generated, depth 18).
  - **TLC → Rust:** `MC_Stream` 25 traces / 621 steps / 14 actions, `MC_Recovery` 30 / 784 / 19 (with `DaemonExecCancel`), `MC_MultiRecovery` 30 / 860 / 19, **0 mismatches**.
  - **Rust-side hazards:** baseline PASS; **11/11** hazards break their target properties.
  - **Not rerun:** `MC_Stream` and `MC_MultiRecovery` exhaustive TLC, liveness configurations, witnesses and TLA+ hazards (`suite.sh design liveness witnesses hazards`), and the Rust → TLC trace export (`trace.py`).

## 6. A dial's outcome (`Connect`, `Establish`, `DialFailed`) and C4 over dials, 2026-11-30

- **Change:** `Connections.tla` counts the dials the machine asked for and the OS backend has not settled (`dialing`): `Connect` asks a dial while the intake is open (no connection slot yet, as `Take`), `Establish(c)` opens the dialed connection `c` and settles the dial (as `Accept`), `DialFailed` settles a dial that failed (refused, unreachable, timed out) and opens nothing (as `Untake`); `DaemonExecStart` holds only once no dial is outstanding, and `C4_HandoverHoldsTaken` states `execing => (~intakeOpen /\ taking = 0 /\ dialing = 0)`. Hazard `ExecWhileDialing` drops that guard; witness `NoDialFailed` reaches a failed dial. `ConnectionsStep.tla` proves the three actions' steps and survival cases (the `AcceptCommit` and `HandlerRespond` cases restructured to state the variables they leave). The shipped machine gains `Input::Connect { address }` (answered by a `Dial` permit), `Dial::established` (`Input::Establish`, answered by an `Established` permit) and `Dial::failed` (`Input::DialFailed`), the faults `NoDial` and `TooManyDials`, and `spec_connect`, `spec_establish`, `spec_dial_failed`; the trace harness, `trace.py`, `tlc_drive.py` and `rust_hazards.py` map the three actions and state `dialing`. The Rust harnesses copy the core subset `handles.rs` now needs (`handles/`, `ledger/`, `decision.rs`).
- **Prediction:** Verus verifies `connections` with 0 errors; TLAPS proves every obligation; TLC finds no violation in the three safety configurations and the three liveness runs; `ExecWhileDialing` violates C4 on both sides; every witness is reached; the Rust→TLC traces are accepted and the tampered ones rejected; the TLC→Rust replay finds no mismatch and reaches the three new actions.
- **Commands:** `scripts/verus.sh`; `scripts/prove.sh`; the parts of `suite.sh` run one configuration at a time at 16 TLC workers; `scripts/trace.py --export`; `scripts/tlc_drive.py --deps-dir <target>/debug/deps`; `scripts/rust_hazards.py --deps-dir <target>/debug/deps`.
- **Outcome:**
  - **Verus:** `connections`: 137 verified, 0 errors.
  - **TLAPS:** `ConnectionsProof` 55 and `ConnectionsStep` 298 obligations proved (a first `ConnectionsStep` run failed 2 obligations, the `AcceptCommit` type step and the `HandlerRespond` survival case, which the restructuring above proves).
  - **TLC (safety):** `MC_Recovery` 49,834, `MC_MultiRecovery` 1,400,284 and `MC_Stream` 9,901,274 distinct states, no error.
  - **TLA+ hazards:** 12/12 violate their target properties (`ExecWhileDialing` → `C4_HandoverHoldsTaken` after `Connect`, `StopIntake`, `DaemonExecStart`). **Witnesses:** 14/14 reached.
  - **Rust → TLC:** 3/3 positive traces (98 events, 129 model actions) accepted, 4/4 negative rejected.
  - **TLC → Rust:** `MC_Stream` 25 traces / 692 steps / 16 actions, `MC_Recovery` 30 / 857 / 21, `MC_MultiRecovery` 30 / 949 / 21 (with `Connect`, `Establish`, `DialFailed`), 0 mismatches.
  - **Rust-side hazards:** baseline passes; 12/12 break their target properties (`ExecWhileDialing` → `C4_HandoverHoldsTaken`).

## 7. A handler's peek offset: small reads handed once per frame (C5), 2026-12-01

- **Gap:** a request whose bytes arrive in reads much smaller than its framing unit (a chunked body of tiny chunks, whose `NeedBytes` hint can name only the end of the arriving chunk) cost one call a read, each over the whole unread prefix: `AcceptStart` cloned `rx_buf[rx_off..rx_off + len]` into every `Call`, and `AcceptNeedMore` forgot what the handler had been handed, so the bytes copied out of the machine grew quadratically with the reads. Nothing stated or checked what a handler holds between calls: the machine allowed a call over exactly the bytes its handler had just answered `NeedMore` for (a call handing nothing new), a zero-length segment was not distinguishable from a zero-length call, and the daemon's gate on further calls (`LiveConnection::awaited`) lived outside the verified machine.
- **Change:** `Connections.tla` gains the engine variable `peekOff` (the unread bytes a handler peeked in calls that answered `NeedMore`, as Linux `SO_PEEK_OFF`) and the observable `peeked` (the frame a handler holds from the calls it was handed). `AcceptStart(c, n)` requires `n > peekOff[c]` and hands only the segment `rxBuf[c][rxOff + peekOff + 1 .. rxOff + n]`, which the handler appends to the first `peekOff[c]` bytes it holds; `AcceptNeedMore` sets `peekOff[c]` to the call's length; `AcceptCommit(c, k)` (now any `k \in 1..len`, so a pipelined partial commit is one action instead of the three-step refinement of entry 3), `CloseConn`, `WriteError` and `LoseEngine` end the peek. `ConnectionsSafety.tla` states C5: `C5_PeekedPrefix` (the frame a handler holds is the unread prefix from `rxOff`, and `peekOff <= Len(peeked)`) and `C5_NewBytes` (a call in flight offers more than its handler peeked); `IndInv` adds both and `PeekInv` (a call in flight's handler holds exactly its frame); `ConnectionsProof.tla` adds `PeekSegment`; `C1_Delivered` now ends in delivery, a close, or the byte peeked by a handler that awaits more bytes (no call is made over bytes a handler answered `NeedMore` for, so such a frame waits for the next read). Hazards `ResendPeeked` (segment from `rxOff`), `EmptyPeek` (`n = peekOff` allowed), `KeepPeekOffOnCommit`, `KeepPeekOffOnLoss`; witness `NoSegment` (a call after `NeedMore`). The shipped machine: `AcceptFlight::peek_off`; the flight table keeps an answered call's entry with `peek_off == len` (no call in flight), so loss, commit and close end the peek with the entry; `Call::peek_off`, `Connections::peek_off`, `spec_peek_off`, `spec_c5_peeked_prefix`, `spec_c5_new_bytes`, `spec_peek_frame`, `spec_handed_frame` and `ConnectionsModel::peeked`, with `lemma_peek_step_at` proving C5 across every input; `restore` starts every frame afresh (the next image's backend holds none). The daemon (`drive_accept`) assembles each call's frame from the segments (`LiveConnection::peeked`) and makes no call when its handler peeked every unread byte. The trace harness, `trace.py`, `tlc_drive.py` and `rust_hazards.py` state `peekOff` and `peeked`; scenario `pos_small_reads` and negatives `neg_resend_peeked`, `neg_call_over_peeked`.
- **Prediction:** Verus verifies `connections` with 0 errors and `verus_core.sh` passes its audits; TLAPS proves every obligation of both modules; TLC finds no violation in the three safety configurations and the three liveness runs; the four new hazards violate C5 on both sides and the twelve earlier ones their earlier properties; all 15 witnesses are reached; 4/4 positive Rust → TLC traces accepted and 6/6 negative rejected; the TLC → Rust replay finds no mismatch.
- **Commands:** `scripts/verus.sh`; `tools/verification/scripts/verus_core.sh`; `scripts/prove.sh` (8 threads, z3 capped at 8 GB); the TLC parts of `suite.sh` (design, hazards, witnesses, liveness) one TLC process at a time; `scripts/trace.py --export`; `scripts/tlc_drive.py`; `scripts/rust_hazards.py`; `cargo test -p evoserve-core`; `cargo test -p daemon --lib -- connections::`.
- **Outcome:**
  - **Verus:** `connections`: 141 verified, 0 errors (137 before); `verus_core.sh`: audits pass, the crate 3,919 verified, 0 errors.
  - **TLAPS:** `ConnectionsProof` 91 and `ConnectionsStep` 452 obligations proved. A first `ConnectionsStep` run failed 4 obligations (the flat `StepAcceptNeedMore`, `StepWriteError`, `StepCloseConn` and the `AcceptCommit` type step), a second 2 (`StepWriteError`'s and `StepAcceptNeedMore`'s combined non-C5 conjuncts); splitting each into the actions' effects and one step per conjunct proves them.
  - **TLC (safety, one TLC at a time, 16 workers):** `MC_Recovery` 62,552, `MC_MultiRecovery` 2,147,146 and `MC_Stream` 18,354,608 distinct states, no error.
  - **TLC (liveness):** `MC_LivenessStream` 885,778, `MC_Recovery FairSpec` 124,782, `MC_MultiRecovery FairSpec` 4,266,634 distinct states, no error.
  - **TLA+ hazards:** 16/16 violate their target properties (`ResendPeeked` → `C5_PeekedPrefix` in 9 states, `EmptyPeek` → `C5_NewBytes` in 10, `KeepPeekOffOnCommit` → `C5_PeekedPrefix` in 7, `KeepPeekOffOnLoss` → `C5_PeekedPrefix` in 7). **Witnesses:** 15/15 reached (`NoSegment` in 9 states).
  - **Rust → TLC:** 4/4 positive traces (128 events, 156 model actions) accepted, 6/6 negative rejected (`neg_resend_peeked` at `AcceptStart`, event 10; `neg_call_over_peeked` at `AcceptStart`, event 12).
  - **TLC → Rust:** `MC_Stream` 25 traces / 657 steps / 15 actions (this seed's behaviours reach no `AcceptCommit` there; `MC_Recovery` and `MC_MultiRecovery` do), `MC_Recovery` 30 / 859 / 21, `MC_MultiRecovery` 30 / 905 / 21, 0 mismatches.
  - **Rust-side hazards:** baseline passes; 16/16 break their target properties.
  - **Tests:** `cargo test -p evoserve-core` passes (`c5_small_reads_hand_each_byte_once` among the 205 unit tests); `cargo test -p daemon --lib -- connections::` 22 passed, and `a_request_read_a_byte_at_a_time_is_handed_whole_on_every_call` passed.

## 8. Every module parsed by SANY; `C3_Survival`'s temporal step restated (`ConnectionsStep`, `prove.sh`), 2026-12-01

- **Finding:** SANY, the TLA+ tools' standard front end, rejected `ConnectionsStep`, which `tlapm` accepted and proved: step `<1>3` of `Survival` stated `[](IndInv /\ [Next]_vars) => [][SurvivalAction]_vars`, `[]` applied to an action not of the form `[A]_v`, which is not a TLA formula.
- **Change:** the step states `[]IndInv /\ [][Next]_vars => [][SurvivalAction]_vars`, the two facts `<1>1` and `<1>2` establish, still by `NextSurvival` and `PTL`. `tools/verification/scripts/sany.sh` (also `just verify-tla`) parses every module of every model with SANY, failing a module on an error or on a symbol two of its imports declare differently (warnings 4800 and 4801); every `prove.sh` now parses a module this way before proving it and fails it unproved when it does not parse. No model module changed, so the TLC drivers are not rerun.
- **Run:** `sany.sh connections`; `prove.sh ConnectionsStep` (rank-4, 16 threads, stretch 6, logs under `artifacts/verification/sany/connections/`).
- **Outcome:** all 12 modules parsed. `ConnectionsStep` all 452 obligations proved, none failed; tlapm took each obligation whose fingerprint an earlier run had proved from the cache it seeded `proof/.tlacache` with, and proved the rest.
