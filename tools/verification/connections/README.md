# The Connections machine design model

The formal model of `specs/core.md` §3.6 and §6.2 (`Connections`, in the state-holding daemon): listener and outbound connection lifecycle (`Accept`, the dials a package asks for and their outcomes `Connect`, `Establish`, `DialFailed`, and `CloseConn`), reading socket bytes into daemon-owned shared-memory receive buffers (`SocketRead`), engine-side `Handler::accept` mapping and consumption offset commits (`AcceptStart`, `AcceptNeedMore`, `AcceptCommit`), `Handler::respond` outbound buffering and OS socket writes or write-error closure (`HandlerRespond`, `SocketWrite`, `WriteError`), the listeners' intake (`Take`, `Untake`, `StopIntake`, `ResumeIntake`), daemon `exec` handover (`DaemonExecStart`, then `DaemonExecFinish` in the next image or `DaemonExecCancel` in the image an exec did not replace), and engine loss and recovery (`LoseEngine`, `RestartEngine`). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Connections.tla`: daemon durable state (`listeners`, `cstate`, `rxBuf`, `rxOff`, `txBuf`, `txOff`, `execing`, `execCount`, the intake's `intakeOpen`, `taking` and `dialing`) beside volatile engine state (`engineAlive`, `engineGen`, `lossCount`, `acceptFlight`) and observable byte streams (`delivered`, `written`). Twelve hazards switched on by name in `Hazards`: `SkipReadByte`, `DuplicateConsume`, `StaleAcceptCommit`, `SkipWriteByte`, `DuplicateWrite`, `SilentWriteDrop`, `DropConnOnExec`, `DropBufOnExec`, `ResetTxOffOnExec`, `DropBufOnLoss`, `ResetRxOffOnLoss`, `ExecWhileDialing`. `ConnectionsTrace.tla`: trace-alignment harness checking JSONL runs of `evoserve-core::Connections` as behaviours of `Connections` |
| `properties/` | `ConnectionsSafety.tla`: C1 (`C1_InboundOrder`), C2 (`C2_OutboundOrder`), and C3 (`C3_ListenersKept`, `C3_Survival`); `ConnectionsLiveness.tla`: `C1_Delivered`, `C2_WrittenOrClosed`, `C3_ExecFinishes`, `C3_EngineRecovers` under `FairSpec`; `ConnectionsWitness.tla`: 14 reachability witnesses; `properties.toml` |
| `proof/` | `ConnectionsInductive.tla` (`IndInv`, `Design`, `Sizes`), `ConnectionsProof.tla` (sequence concatenation/prefix lemmas, initiation, safety implication), `ConnectionsStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => C3_Survival`) |
| `configs/` | `MC_Stream`, `MC_Recovery`, `MC_MultiRecovery` (safety with symmetry) and `MC_LivenessStream` (no symmetry, `FairSpec`), each checking `IndInv`, C1–C3, and `ASSUME Sizes` |
| `scripts/` | `tlc.sh`, `prove.sh`, `verus.sh` (verifies shipped `core/src/connections.rs` in place), `tlc_drive.py` (TLC → Rust bidirectional replay), `rust_hazards.py` (12/12 Rust-side hazards), `suite.sh` (`design`, `hazards`, `witnesses`, `liveness`, `verus`, `trace`, `bidirectional`, `rust-hazards`), `trace.py`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| C1 (`C1_InboundOrder`, `C1_Delivered`) | Every byte read on a connection is delivered to `Handler::accept` in exact order at most once (safety) and eventually delivered unless closed (liveness) | Safety proved (TLAPS + in-place Verus on `core/src/connections.rs`); liveness checked (TLC) |
| C2 (`C2_OutboundOrder`, `C2_WrittenOrClosed`) | Every byte returned by `Handler::respond` is written out on the socket in exact order at most once (safety) and eventually written out or else the connection is closed (liveness) | Safety proved (TLAPS + in-place Verus on `core/src/connections.rs`); liveness checked (TLC) |
| C3 (`C3_ListenersKept`, `C3_Survival`, `C3_ExecFinishes`, `C3_EngineRecovers`) | Daemon `exec` and engine loss preserve every listener, every open connection, and every received/queued byte and offset; exec finishes and lost engines restart | Safety proved (TLAPS + in-place Verus on `core/src/connections.rs`); liveness checked (TLC) |
| C4 (`C4_HandoverHoldsTaken`) | The OS backend takes a connection from a listener's backlog only under a take the machine granted (`Take`, settled by `Accept` or `Untake`), and dials an address only under a dial the machine asked for (`Connect`, settled by the dialed connection's `Establish` or the dial's `DialFailed`); an exec's first transition stops the intake (`StopIntake`), after which no take or dial is granted, and `DaemonExecStart` holds only once no take and no dial is outstanding, so every connection the kernel handed the image, accepted or dialed, is in the handover, a failed dial is a stated outcome, and every later client waits in the backlog of the listener the next image inherits | Safety proved (TLAPS + in-place Verus on `core/src/connections.rs`, `lemma_conn_exec_holds_every_taken_connection`); checked by TLC and the Rust trace alignment |

| Configuration | What it searches |
| --- | --- |
| `MC_Stream` | One listener, two connections, two byte values (`MaxIn = 2`, `MaxOut = 2`), no exec/loss: full bidirectional byte framing, partial reads/writes, `NeedMore`, write errors, and closes |
| `MC_Recovery` | One listener, one connection, two byte values (`MaxIn = 2`, `MaxOut = 2`), `MaxExecs = 1`, `MaxLosses = 1`: daemon `exec` and engine loss at every point in the byte stream lifecycle |
| `MC_MultiRecovery` | Two listeners, two connections, one byte value (`MaxIn = 2`, `MaxOut = 2`), `MaxExecs = 1`, `MaxLosses = 1`: concurrent connections surviving daemon `exec` and engine loss |
| `MC_LivenessStream` | `MC_Stream` with one byte value and no symmetry under `FairSpec` for multi-connection liveness checking |

## Running the checks

```bash
tools/verification/connections/scripts/verus.sh                     # in-place Verus proof of core/src/connections.rs
tools/verification/connections/scripts/suite.sh                     # design, hazards, witnesses, liveness, verus, trace, bidirectional, rust-hazards
tools/verification/connections/scripts/prove.sh                     # TLAPS proof (339 obligations)
tools/verification/connections/scripts/trace.py                     # export & TLC-check evoserve-core traces (pos + neg)
tools/verification/connections/scripts/tlc_drive.py                 # TLC -> Rust bidirectional replay
tools/verification/connections/scripts/rust_hazards.py              # 11/11 Rust-side hazards on shipped connections.rs
tools/verification/connections/scripts/tlc.sh MC_Recovery           # one configuration
HAZARDS=DropConnOnExec tools/verification/connections/scripts/tlc.sh MC_Recovery
LIVE=1 tools/verification/connections/scripts/tlc.sh MC_Recovery    # FairSpec, no symmetry
```

TLC uses `tla2tools.jar` under JDK 21, TLAPS uses `tlapm` with `z3-capped.sh` from `TLA_TOOLS` (resolved via `$TLA_TOOLS` or `${EVOSERVE_TOOLS_DIR:-../tools}/tla`), and Verus uses `$VERUS` (or `verus` on `PATH`) (`0.2026.11.22`). Working states and logs live under `artifacts/verification/connections/` and working state directories are removed on completion.

## What is established

- **Proved in place (Verus, unbounded, zero `assume`/`admit`/`external_body`/`unsafe`/`serde`):** the shipped `core/src/connections.rs` verifies in place against 1-to-1 `Connections.tla` `spec fn` actions (`spec_accept`, `spec_connect`, `spec_establish`, `spec_dial_failed`, `spec_socket_read`, `spec_accept_start`, `spec_accept_need_more`, `spec_accept_commit`, `spec_handler_respond`, `spec_socket_write`, `spec_write_error`, `spec_close_conn`, `spec_daemon_exec_start`, `spec_daemon_exec_finish`, `spec_daemon_exec_cancel`, `spec_lose_engine`, `spec_restart_engine`, `spec_stutter_fault`, `spec_next`), proving `Machine::take` preserves `inv()` and refines `spec_next`, plus C1 (`C1_InboundOrder`), C2 (`C2_OutboundOrder`), and C3 (`C3_ListenersKept`, `C3_Survival`) (`log.md` entry 4).
- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`MaxIn, MaxOut, MaxExecs, MaxLosses \in Nat`):** `Spec => []IndInv`, `Spec => []Safety` (`C1_InboundOrder`, `C2_OutboundOrder`, `C3_ListenersKept`), and `Spec => C3_Survival` across `ConnectionsProof` (55 obligations) and `ConnectionsStep` (298 obligations, `log.md` entry 6) — **353 obligations proved, 0 failed**.
- **Checked (TLC, safety with symmetry):** `IndInv`, C1, C2, C3, and `ASSUME Sizes` hold exhaustively in `MC_Recovery` (49,834 distinct states), `MC_MultiRecovery` (1,400,284), and `MC_Stream` (9,901,274) (`log.md` entry 6).
- **Checked (TLC, liveness without symmetry):** `C1_Delivered`, `C2_WrittenOrClosed`, `C3_ExecFinishes`, and `C3_EngineRecovers` hold under `FairSpec` (`WF` on `DaemonExecFinish`, `RestartEngine`, `AcceptStartAction`, `WriteProgress` and `SF` on `AcceptCommit` so repeated `NeedMore` answers cannot starve complete buffered bytes) in `MC_Recovery FairSpec` (16,852 distinct states), `MC_LivenessStream` (33,579), and `MC_MultiRecovery FairSpec` (237,912) (`log.md` entry 1).
- **Each guard is needed (dual-side, TLA+ and shipped Rust):** all 12 hazards violate their target properties on **both** the TLA+ side (`suite.sh hazards`) and the shipped Rust side (`suite.sh rust-hazards` mutating `core/src/connections.rs` in temporary copies): `SkipReadByte`, `DuplicateConsume`, `StaleAcceptCommit`, `ResetRxOffOnLoss` violate C1/C3; `SkipWriteByte`, `DuplicateWrite`, `SilentWriteDrop`, `ResetTxOffOnExec` violate C2/C3; `DropConnOnExec`, `DropBufOnExec`, `DropBufOnLoss` violate C3; `ExecWhileDialing` violates C4 (`log.md` entries 4 and 6).
- **Not vacuous:** all 14 reachability witnesses are violated, including a failed dial (`NoDialFailed`), including post-recovery delivery (`NoDeliveredAfterRecovery`) and post-recovery socket writes (`NoWrittenAfterRecovery`).
- **Bidirectional implementation cross-check (`suite.sh trace bidirectional`):**
  - **Rust → TLC (`core/tests/trace_alignment.rs` + `model/ConnectionsTrace.tla` + `scripts/trace.py`):** 3/3 positive traces (98 events, 129 model actions) accepted by TLC and 4/4 tampered negative traces rejected at the exact violated action (`log.md` entry 6).
  - **TLC → Rust (`scripts/tlc_drive.py`):** genuine TLC `-simulate` behaviours across `MC_Stream` (25 traces, 692 steps, 16 actions), `MC_Recovery` (30 traces, 857 steps, 21 actions), and `MC_MultiRecovery` (30 traces, 949 steps, 21 actions) drive the shipped `evoserve_core::Connections` with **0 output or state mismatches** across 2,498 steps (`log.md` entry 6).
- **Scope:** safety (`C1`–`C3`) is proved unbounded in both TLAPS and in-place Verus directly on `core/src/connections.rs`, liveness is checked by TLC without symmetry, and both directions of TLA+ ↔ Rust cross-checking plus dual-side hazards run in `suite.sh`.
