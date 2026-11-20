# The Connections machine design model

The formal model of `specs/core.md` §3.6 and §6.2 (`Connections`, in the state-holding daemon): listener and outbound connection lifecycle (`Accept`, `Connect`, `CloseConn`), reading socket bytes into daemon-owned shared-memory receive buffers (`SocketRead`), engine-side `Handler::accept` mapping and consumption offset commits (`AcceptStart`, `AcceptNeedMore`, `AcceptCommit`), `Handler::respond` outbound buffering and OS socket writes or write-error closure (`HandlerRespond`, `SocketWrite`, `WriteError`), daemon `exec` handover (`DaemonExecStart`, `DaemonExecFinish`), and engine loss and recovery (`LoseEngine`, `RestartEngine`). Nothing here needs a device.

## Layout

| Folder | What it holds |
| --- | --- |
| `model/` | `Connections.tla`: daemon durable state (`listeners`, `cstate`, `rxBuf`, `rxOff`, `txBuf`, `txOff`, `execing`, `execCount`) beside volatile engine state (`engineAlive`, `engineGen`, `lossCount`, `acceptFlight`) and observable byte streams (`delivered`, `written`). Eleven hazards switched on by name in `Hazards`: `SkipReadByte`, `DuplicateConsume`, `StaleAcceptCommit`, `SkipWriteByte`, `DuplicateWrite`, `SilentWriteDrop`, `DropConnOnExec`, `DropBufOnExec`, `ResetTxOffOnExec`, `DropBufOnLoss`, `ResetRxOffOnLoss` |
| `properties/` | `ConnectionsSafety.tla`: C1 (`C1_InboundOrder`), C2 (`C2_OutboundOrder`), and C3 (`C3_ListenersKept`, `C3_Survival`); `ConnectionsLiveness.tla`: `C1_Delivered`, `C2_WrittenOrClosed`, `C3_ExecFinishes`, `C3_EngineRecovers` under `FairSpec`; `ConnectionsWitness.tla`: 13 reachability witnesses; `properties.toml` |
| `proof/` | `ConnectionsInductive.tla` (`IndInv`, `Design`, `Sizes`), `ConnectionsProof.tla` (sequence concatenation/prefix lemmas, initiation, safety implication), `ConnectionsStep.tla` (inductive step for every action, `Spec => []Safety`, `Spec => C3_Survival`) |
| `configs/` | `MC_Stream`, `MC_Recovery`, `MC_MultiRecovery` (safety with symmetry) and `MC_LivenessStream` (no symmetry, `FairSpec`), each checking `IndInv`, C1–C3, and `ASSUME Sizes` |
| `scripts/` | `tlc.sh`, `prove.sh`, `suite.sh`, `z3-capped.sh` |
| `log.md` | Every run with its prediction written beforehand and its recorded outcome |

| Property | States | Established |
| --- | --- | --- |
| C1 (`C1_InboundOrder`, `C1_Delivered`) | Every byte read on a connection is delivered to `Handler::accept` in exact order at most once (safety) and eventually delivered unless closed (liveness) | Safety proved (TLAPS); liveness checked (TLC) |
| C2 (`C2_OutboundOrder`, `C2_WrittenOrClosed`) | Every byte returned by `Handler::respond` is written out on the socket in exact order at most once (safety) and eventually written out or else the connection is closed (liveness) | Safety proved (TLAPS); liveness checked (TLC) |
| C3 (`C3_ListenersKept`, `C3_Survival`, `C3_ExecFinishes`, `C3_EngineRecovers`) | Daemon `exec` and engine loss preserve every listener, every open connection, and every received/queued byte and offset; exec finishes and lost engines restart | Safety proved (TLAPS); liveness checked (TLC) |

| Configuration | What it searches |
| --- | --- |
| `MC_Stream` | One listener, two connections, two byte values (`MaxIn = 2`, `MaxOut = 2`), no exec/loss: full bidirectional byte framing, partial reads/writes, `NeedMore`, write errors, and closes |
| `MC_Recovery` | One listener, one connection, two byte values (`MaxIn = 2`, `MaxOut = 2`), `MaxExecs = 1`, `MaxLosses = 1`: daemon `exec` and engine loss at every point in the byte stream lifecycle |
| `MC_MultiRecovery` | Two listeners, two connections, one byte value (`MaxIn = 2`, `MaxOut = 2`), `MaxExecs = 1`, `MaxLosses = 1`: concurrent connections surviving daemon `exec` and engine loss |
| `MC_LivenessStream` | `MC_Stream` with one byte value and no symmetry under `FairSpec` for multi-connection liveness checking |

## Running the checks

```bash
tools/verification/connections/scripts/suite.sh                     # design, hazards, witnesses, liveness
tools/verification/connections/scripts/prove.sh                     # TLAPS proof (304 obligations)
tools/verification/connections/scripts/tlc.sh MC_Recovery           # one configuration
HAZARDS=DropConnOnExec tools/verification/connections/scripts/tlc.sh MC_Recovery
LIVE=1 tools/verification/connections/scripts/tlc.sh MC_Recovery    # FairSpec, no symmetry
```

TLC uses `tla2tools.jar` under JDK 21 and TLAPS uses `tlapm` with `z3-capped.sh` from `TLA_TOOLS` (default `/workspace/dev/tools/tla`). Working states and logs live under `artifacts/verification/connections/` and working state directories are removed on completion.

## What is established

- **Proved (TLAPS), under `Design` (`Hazards = {}`) and `Sizes` (`MaxIn, MaxOut, MaxExecs, MaxLosses \in Nat`):** `Spec => []IndInv`, `Spec => []Safety` (`C1_InboundOrder`, `C2_OutboundOrder`, `C3_ListenersKept`), and `Spec => C3_Survival` across `ConnectionsProof` (55 obligations) and `ConnectionsStep` (249 obligations) — **304 obligations proved, 0 failed** (`log.md` entry 2).
- **Checked (TLC, safety with symmetry):** `IndInv`, C1, C2, C3, and `ASSUME Sizes` hold exhaustively in `MC_Recovery` (8,452 distinct states), `MC_MultiRecovery` (119,916), and `MC_Stream` (656,950) (`log.md` entry 1).
- **Checked (TLC, liveness without symmetry):** `C1_Delivered`, `C2_WrittenOrClosed`, `C3_ExecFinishes`, and `C3_EngineRecovers` hold under `FairSpec` (`WF` on `DaemonExecFinish`, `RestartEngine`, `AcceptStartAction`, `WriteProgress` and `SF` on `AcceptCommit` so repeated `NeedMore` answers cannot starve complete buffered bytes) in `MC_Recovery FairSpec` (16,852 distinct states), `MC_LivenessStream` (33,579), and `MC_MultiRecovery FairSpec` (237,912) (`log.md` entry 1).
- **Each guard is needed:** all 11 hazards violate their target properties (`SkipReadByte`, `DuplicateConsume`, `StaleAcceptCommit`, `ResetRxOffOnLoss` violate C1; `SkipWriteByte`, `DuplicateWrite`, `SilentWriteDrop`, `ResetTxOffOnExec` violate C2; `DropConnOnExec`, `DropBufOnExec`, `DropBufOnLoss` violate C3).
- **Not vacuous:** all 13 reachability witnesses are violated, including post-recovery delivery (`NoDeliveredAfterRecovery`) and post-recovery socket writes (`NoWrittenAfterRecovery`).
- **Not established:** liveness is checked by TLC rather than proved by TLAPS; Rust implementation trace alignment is deferred until the `Connections` machine lands in `uniserve-core` (C6).
