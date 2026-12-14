---------------------------- MODULE Connections -----------------------------
(***************************************************************************)
(* The design model of HLSE's Connections machine                      *)
(* (docs/architecture.md, The request interface).                          *)
(*                                                                         *)
(* Connections lives in the state-holding daemon: it owns listener and     *)
(* connection file descriptors and shared-memory receive/send buffers.     *)
(* The engine maps those buffers to run `Handler::accept` (returning       *)
(* consumed byte counts back to Connections) and `Handler::respond`        *)
(* (appending outbound bytes to the daemon's send buffer). Neither daemon  *)
(* `exec` nor engine loss drops open connections or received bytes.        *)
(*                                                                         *)
(* A handler that answers NeedMore keeps the bytes it peeked (peekOff, as  *)
(* Linux SO_PEEK_OFF): the next call offers more bytes than it peeked and  *)
(* hands only the segment past them, so a request arriving in many small  *)
(* reads is handed over once in all, not once a read (C5).                 *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Listeners,  \* listening sockets
    Conns,      \* connection slots
    Bytes,      \* byte alphabet
    MaxIn,      \* bound on received bytes per connection (Nat in TLAPS)
    MaxOut,     \* bound on responded bytes per connection (Nat in TLAPS)
    MaxExecs,   \* bound on daemon execs (Nat in TLAPS)
    MaxLosses,  \* bound on engine losses (Nat in TLAPS)
    Hazards     \* active hazard names ({} for the design)

NONE == "none"
ConnStates == {"unused", "open", "closed"}

MakeFlight(g, off, n) == [active |-> TRUE, gen |-> g, off |-> off, len |-> n]
NoFlight == [active |-> FALSE, gen |-> 0, off |-> 0, len |-> 0]
FlightRecs == [active : BOOLEAN, gen : Nat, off : Nat, len : Nat]

VARIABLES
    \* Daemon-held durable state (preserved across daemon exec and engine loss).
    listeners,     \* SUBSET Listeners: active listening sockets
    cstate,        \* [Conns -> ConnStates]
    rxBuf,         \* [Conns -> Seq(Bytes)]: daemon shm receive buffer
    rxOff,         \* [Conns -> Nat]: committed Handler::accept offset into rxBuf
    txBuf,         \* [Conns -> Seq(Bytes)]: daemon shm send buffer
    txOff,         \* [Conns -> Nat]: committed socket write offset into txBuf
    execing,       \* BOOLEAN: daemon is in the middle of exec handover
    execCount,     \* Nat: execs started so far
    intakeOpen,    \* BOOLEAN: takes from the listeners' backlogs are granted (C4)
    taking,        \* Nat: granted takes not yet settled by Accept or Untake (C4)
    dialing,       \* Nat: dials asked (Connect) not yet settled by Establish or DialFailed (C4)

    \* Engine state (lost on LoseEngine, recreated on RestartEngine).
    engineAlive,   \* BOOLEAN
    engineGen,     \* Nat: generation of the current engine
    lossCount,     \* Nat: engine losses so far
    acceptFlight,  \* [Conns -> FlightRecs]: in-flight Handler::accept call
    peekOff,       \* [Conns -> Nat]: unread bytes the handler peeked in calls that answered NeedMore

    \* Observable byte streams and non-vacuity witness tag.
    delivered,     \* [Conns -> Seq(Bytes)]: bytes committed to Handler::accept
    written,       \* [Conns -> Seq(Bytes)]: bytes written out to OS socket
    peeked,        \* [Conns -> Seq(Bytes)]: the frame the handler holds, from the calls it was handed
    lastEvent      \* STRING: tag of most recent notable event

daemonVars == <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen, taking,
                dialing>>
engineVars == <<engineAlive, engineGen, lossCount, acceptFlight, peekOff>>
obsVars == <<delivered, written, peeked, lastEvent>>
vars == <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen, taking,
          dialing, engineAlive, engineGen, lossCount, acceptFlight, peekOff,
          delivered, written, peeked, lastEvent>>

Init ==
    /\ listeners = Listeners
    /\ cstate = [c \in Conns |-> "unused"]
    /\ rxBuf = [c \in Conns |-> <<>>]
    /\ rxOff = [c \in Conns |-> 0]
    /\ txBuf = [c \in Conns |-> <<>>]
    /\ txOff = [c \in Conns |-> 0]
    /\ execing = FALSE
    /\ execCount = 0
    /\ intakeOpen = TRUE
    /\ taking = 0
    /\ dialing = 0
    /\ engineAlive = TRUE
    /\ engineGen = 0
    /\ lossCount = 0
    /\ acceptFlight = [c \in Conns |-> NoFlight]
    /\ peekOff = [c \in Conns |-> 0]
    /\ delivered = [c \in Conns |-> <<>>]
    /\ written = [c \in Conns |-> <<>>]
    /\ peeked = [c \in Conns |-> <<>>]
    /\ lastEvent = NONE

(***************************************************************************)
(* Connection lifecycle and inbound byte stream (C1).                      *)
(***************************************************************************)

\* C4: the backend takes a connection from a backlog only under a granted take; a take
\* reserves one of the unused connection slots.
Take(l) ==
    /\ ~execing
    /\ intakeOpen
    /\ l \in listeners
    /\ taking < Cardinality({c \in Conns : cstate[c] = "unused"})
    /\ taking' = taking + 1
    /\ lastEvent' = NONE
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount,
                   intakeOpen, dialing, engineVars, delivered, written, peeked>>

Untake(l) ==
    /\ taking > 0
    /\ taking' = taking - 1
    /\ lastEvent' = NONE
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount,
                   intakeOpen, dialing, engineVars, delivered, written, peeked>>

\* The exec's first transition: no take is granted from here on.
StopIntake ==
    /\ ~execing
    /\ intakeOpen' = FALSE
    /\ lastEvent' = NONE
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, taking, dialing,
                   engineVars, delivered, written, peeked>>

ResumeIntake ==
    /\ ~execing
    /\ intakeOpen' = TRUE
    /\ lastEvent' = NONE
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, taking, dialing,
                   engineVars, delivered, written, peeked>>

Accept(l, c) ==
    /\ ~execing
    /\ l \in listeners
    /\ cstate[c] = "unused"
    /\ taking > 0
    /\ taking' = taking - 1
    /\ cstate' = [cstate EXCEPT ![c] = "open"]
    /\ lastEvent' = "Accepted"
    /\ UNCHANGED <<listeners, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen,
                   dialing, engineVars, delivered, written, peeked>>

\* C4: the backend dials only under a dial the machine asked for (`Connect`, a package's dial
\* the daemon's allowlist admitted), which the dialed connection's `Establish` or the dial's
\* `DialFailed` settles; a dial reserves one of the unused connection slots.
Connect ==
    /\ ~execing
    /\ intakeOpen
    /\ dialing < Cardinality({c \in Conns : cstate[c] = "unused"})
    /\ dialing' = dialing + 1
    /\ lastEvent' = NONE
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen,
                   taking, engineVars, delivered, written, peeked>>

\* A dial the machine asked for reached its peer: connection c opens, served like an accepted one.
Establish(c) ==
    /\ ~execing
    /\ cstate[c] = "unused"
    /\ dialing > 0
    /\ dialing' = dialing - 1
    /\ cstate' = [cstate EXCEPT ![c] = "open"]
    /\ lastEvent' = "Connected"
    /\ UNCHANGED <<listeners, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen, taking,
                   engineVars, delivered, written, peeked>>

\* A dial the machine asked for failed (refused, unreachable, timed out): the dial settles and
\* no connection opens, so the package that asked is answered with the failure.
DialFailed ==
    /\ dialing > 0
    /\ dialing' = dialing - 1
    /\ lastEvent' = "DialFailed"
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen,
                   taking, engineVars, delivered, written, peeked>>

SocketRead(c, b) ==
    /\ ~execing
    /\ cstate[c] = "open"
    /\ Len(rxBuf[c]) < MaxIn
    /\ rxBuf' = [rxBuf EXCEPT ![c] = Append(@, b)]
    /\ lastEvent' = "Read"
    /\ UNCHANGED <<listeners, cstate, rxOff, txBuf, txOff, execing, execCount, intakeOpen, taking, dialing,
                   engineVars, delivered, written, peeked>>

\* What a handler keeps of the frame it holds when a call states the peek offset: its first
\* peekOff[c] bytes (all it holds, should it hold fewer).
Kept(c) == IF peekOff[c] <= Len(peeked[c]) THEN peekOff[c] ELSE Len(peeked[c])

\* C5: a call offers the first n unread bytes, more than the handler peeked, and hands only
\* the segment past its peek offset, which the handler appends to the bytes it kept.
AcceptStart(c, n) ==
    /\ ~execing
    /\ engineAlive
    /\ cstate[c] = "open"
    /\ ~acceptFlight[c].active
    /\ n \in 1..MaxIn
    /\ n > peekOff[c] \/ ("EmptyPeek" \in Hazards /\ n = peekOff[c])
    /\ rxOff[c] + n <= Len(rxBuf[c])
    /\ LET from == IF "ResendPeeked" \in Hazards THEN 0 ELSE peekOff[c]
       IN peeked' = [peeked EXCEPT ![c] = SubSeq(@, 1, Kept(c))
                                          \o SubSeq(rxBuf[c], rxOff[c] + from + 1, rxOff[c] + n)]
    /\ acceptFlight' = [acceptFlight EXCEPT ![c] = MakeFlight(engineGen, rxOff[c], n)]
    /\ lastEvent' = IF peekOff[c] > 0 THEN "Segment" ELSE NONE
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, peekOff, delivered, written>>

\* The handler needs more bytes: it keeps the call's bytes, which the next call continues.
AcceptNeedMore(c) ==
    /\ ~execing
    /\ engineAlive
    /\ acceptFlight[c].active
    /\ peekOff' = [peekOff EXCEPT ![c] = acceptFlight[c].len]
    /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
    /\ lastEvent' = "NeedMore"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, delivered, written, peeked>>

\* An in-flight call was abandoned before deciding (e.g. cancelled while draining for daemon exec):
\* clear the in-flight call without advancing peekOff so unread bytes remain eligible for retry.
AcceptAbandon(c) ==
    /\ ~execing
    /\ engineAlive
    /\ acceptFlight[c].active
    /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
    /\ lastEvent' = "Abandon"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, peekOff, delivered, written, peeked>>

\* The handler consumed k bytes from the front of the call's frame (a request; the bytes after
\* it may start the next, pipelined one) and drops the frame: the commit ends the peek.
AcceptCommit(c, k) ==
    /\ ~execing
    /\ cstate[c] = "open"
    /\ acceptFlight[c].active
    /\ (engineAlive /\ acceptFlight[c].gen = engineGen /\ acceptFlight[c].off = rxOff[c])
       \/ "StaleAcceptCommit" \in Hazards
    /\ k \in 1..acceptFlight[c].len
    /\ LET off == acceptFlight[c].off
           chunk == SubSeq(rxBuf[c], off + 1, off + k)
       IN
       /\ off + k <= Len(rxBuf[c])
       /\ IF "SkipReadByte" \in Hazards
          THEN /\ rxOff' = [rxOff EXCEPT ![c] = off + k]
               /\ UNCHANGED delivered
               /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
          ELSE IF "DuplicateConsume" \in Hazards
          THEN /\ UNCHANGED rxOff
               /\ delivered' = [delivered EXCEPT ![c] = @ \o chunk]
               /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
          ELSE /\ rxOff' = [rxOff EXCEPT ![c] = off + k]
               /\ delivered' = [delivered EXCEPT ![c] = @ \o chunk]
               /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
       /\ lastEvent' = IF execCount > 0 \/ lossCount > 0
                       THEN "DeliveredAfterRecovery"
                       ELSE "Delivered"
    /\ peekOff' = [peekOff EXCEPT ![c] = IF "KeepPeekOffOnCommit" \in Hazards
                                         THEN acceptFlight[c].len ELSE 0]
    /\ peeked' = [peeked EXCEPT ![c] = <<>>]
    /\ UNCHANGED <<listeners, cstate, rxBuf, txBuf, txOff, execing, execCount, intakeOpen, taking, dialing,
                   engineAlive, engineGen, lossCount, written>>

(***************************************************************************)
(* Outbound byte stream and closing (C2).                                  *)
(***************************************************************************)

HandlerRespond(c, b) ==
    /\ ~execing
    /\ engineAlive
    /\ cstate[c] = "open"
    /\ Len(txBuf[c]) < MaxOut
    /\ txBuf' = [txBuf EXCEPT ![c] = Append(@, b)]
    /\ lastEvent' = "Responded"
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txOff, execing, execCount, intakeOpen, taking, dialing,
                   engineVars, delivered, written, peeked>>

SocketWrite(c, k) ==
    /\ ~execing
    /\ cstate[c] = "open"
    /\ k \in 1..MaxOut
    /\ txOff[c] + k <= Len(txBuf[c])
    /\ LET chunk == SubSeq(txBuf[c], txOff[c] + 1, txOff[c] + k) IN
       /\ IF "SkipWriteByte" \in Hazards
          THEN /\ txOff' = [txOff EXCEPT ![c] = txOff[c] + k]
               /\ UNCHANGED written
          ELSE IF "DuplicateWrite" \in Hazards
          THEN /\ UNCHANGED txOff
               /\ written' = [written EXCEPT ![c] = @ \o chunk]
          ELSE /\ txOff' = [txOff EXCEPT ![c] = txOff[c] + k]
               /\ written' = [written EXCEPT ![c] = @ \o chunk]
       /\ lastEvent' = IF execCount > 0 \/ lossCount > 0
                       THEN "WrittenAfterRecovery"
                       ELSE "Written"
       /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, execing, execCount, intakeOpen, taking, dialing,
                      engineVars, delivered, peeked>>

WriteError(c) ==
    /\ ~execing
    /\ cstate[c] = "open"
    /\ txOff[c] < Len(txBuf[c])
    /\ IF "SilentWriteDrop" \in Hazards
       THEN /\ txOff' = [txOff EXCEPT ![c] = Len(txBuf[c])]
            /\ UNCHANGED <<cstate, acceptFlight, peekOff, peeked>>
       ELSE /\ cstate' = [cstate EXCEPT ![c] = "closed"]
            /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
            /\ peekOff' = [peekOff EXCEPT ![c] = 0]
            /\ peeked' = [peeked EXCEPT ![c] = <<>>]
            /\ UNCHANGED txOff
    /\ lastEvent' = "WriteErrorClosed"
    /\ UNCHANGED <<listeners, rxBuf, rxOff, txBuf, execing, execCount, intakeOpen, taking, dialing,
                   engineAlive, engineGen, lossCount, delivered, written>>

CloseConn(c) ==
    /\ ~execing
    /\ cstate[c] = "open"
    /\ cstate' = [cstate EXCEPT ![c] = "closed"]
    /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
    /\ peekOff' = [peekOff EXCEPT ![c] = 0]
    /\ peeked' = [peeked EXCEPT ![c] = <<>>]
    /\ lastEvent' = "Closed"
    /\ UNCHANGED <<listeners, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen, taking, dialing,
                   engineAlive, engineGen, lossCount, delivered, written>>

(***************************************************************************)
(* Daemon exec and engine loss/recovery (C3).                              *)
(***************************************************************************)

DaemonExecStart ==
    /\ ~execing
    /\ ~intakeOpen
    /\ taking = 0
    /\ dialing = 0 \/ "ExecWhileDialing" \in Hazards
    /\ (\A c \in Conns : ~acceptFlight[c].active) \/ "ExecWhileAcceptInFlight" \in Hazards
    /\ execCount < MaxExecs
    /\ execing' = TRUE
    /\ execCount' = execCount + 1
    /\ IF "DropConnOnExec" \in Hazards /\ \E c \in Conns : cstate[c] = "open"
       THEN \E c \in Conns :
              /\ cstate[c] = "open"
              /\ cstate' = [cstate EXCEPT ![c] = "closed"]
              /\ UNCHANGED <<listeners, rxBuf, rxOff, txBuf, txOff>>
       ELSE IF "DropBufOnExec" \in Hazards /\ \E c \in Conns : Len(rxBuf[c]) > 0
       THEN \E c \in Conns :
              /\ Len(rxBuf[c]) > 0
              /\ rxBuf' = [rxBuf EXCEPT ![c] = <<>>]
              /\ rxOff' = [rxOff EXCEPT ![c] = 0]
              /\ UNCHANGED <<listeners, cstate, txBuf, txOff>>
       ELSE IF "ResetTxOffOnExec" \in Hazards /\ \E c \in Conns : txOff[c] > 0
       THEN \E c \in Conns :
              /\ txOff[c] > 0
              /\ txOff' = [txOff EXCEPT ![c] = 0]
              /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf>>
       ELSE UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff>>
    /\ IF "ExecWhileAcceptInFlight" \in Hazards
       THEN UNCHANGED <<peekOff, peeked>>
       ELSE /\ peekOff' = [c \in Conns |-> 0]
            /\ peeked' = [c \in Conns |-> <<>>]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<intakeOpen, taking, dialing, engineAlive, engineGen, lossCount, acceptFlight,
                   delivered, written>>

DaemonExecFinish ==
    /\ execing
    /\ execing' = FALSE
    /\ intakeOpen' = TRUE
    /\ lastEvent' = "ExecDone"
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execCount, taking, dialing,
                   engineVars, delivered, written, peeked>>

\* An exec whose handover began did not replace the image, which goes on with the machine it
\* handed over; its intake stays stopped until ResumeIntake gives the listeners back.
DaemonExecCancel ==
    /\ execing
    /\ execing' = FALSE
    /\ lastEvent' = "ExecCancelled"
    /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execCount, intakeOpen, taking, dialing,
                   engineVars, delivered, written, peeked>>

LoseEngine ==
    /\ engineAlive
    /\ lossCount < MaxLosses
    /\ engineAlive' = FALSE
    /\ lossCount' = lossCount + 1
    /\ IF "StaleAcceptCommit" \in Hazards
       THEN UNCHANGED acceptFlight
       ELSE acceptFlight' = [c \in Conns |-> NoFlight]
    \* The lost engine's handlers held every peeked frame.
    /\ IF "KeepPeekOffOnLoss" \in Hazards
       THEN UNCHANGED peekOff
       ELSE peekOff' = [c \in Conns |-> 0]
    /\ peeked' = [c \in Conns |-> <<>>]
    /\ IF "DropBufOnLoss" \in Hazards /\ \E c \in Conns : Len(rxBuf[c]) > 0
       THEN \E c \in Conns :
              /\ Len(rxBuf[c]) > 0
              /\ rxBuf' = [rxBuf EXCEPT ![c] = <<>>]
              /\ rxOff' = [rxOff EXCEPT ![c] = 0]
              /\ UNCHANGED <<listeners, cstate, txBuf, txOff, execing, execCount, intakeOpen, taking, dialing>>
       ELSE IF "ResetRxOffOnLoss" \in Hazards /\ \E c \in Conns : rxOff[c] > 0
       THEN \E c \in Conns :
              /\ rxOff[c] > 0
              /\ rxOff' = [rxOff EXCEPT ![c] = 0]
              /\ UNCHANGED <<listeners, cstate, rxBuf, txBuf, txOff, execing, execCount, intakeOpen, taking, dialing>>
       ELSE UNCHANGED daemonVars
    /\ lastEvent' = NONE
    /\ UNCHANGED <<engineGen, delivered, written>>

RestartEngine ==
    /\ ~engineAlive
    /\ engineAlive' = TRUE
    /\ engineGen' = engineGen + 1
    /\ lastEvent' = "EngineRestarted"
    /\ UNCHANGED <<daemonVars, lossCount, acceptFlight, peekOff, delivered, written, peeked>>

\* Hazard `StaleAcceptCommit`: a stale commit from a lost engine re-delivers already-consumed bytes.
HazardStaleAcceptCommit(c) ==
    /\ "StaleAcceptCommit" \in Hazards
    /\ ~execing
    /\ lossCount > 0
    /\ cstate[c] = "open"
    /\ rxOff[c] > 0
    /\ delivered' = [delivered EXCEPT ![c] = @ \o SubSeq(rxBuf[c], 1, 1)]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<daemonVars, engineVars, written, peeked>>

Next ==
    \/ \E l \in Listeners : Take(l)
    \/ \E l \in Listeners : Untake(l)
    \/ StopIntake
    \/ ResumeIntake
    \/ \E l \in Listeners, c \in Conns : Accept(l, c)
    \/ Connect
    \/ \E c \in Conns : Establish(c)
    \/ DialFailed
    \/ \E c \in Conns, b \in Bytes : SocketRead(c, b)
    \/ \E c \in Conns, n \in 1..MaxIn : AcceptStart(c, n)
    \/ \E c \in Conns : AcceptNeedMore(c)
    \/ \E c \in Conns : AcceptAbandon(c)
    \/ \E c \in Conns, k \in 1..MaxIn : AcceptCommit(c, k)
    \/ \E c \in Conns, b \in Bytes : HandlerRespond(c, b)
    \/ \E c \in Conns, k \in 1..MaxOut : SocketWrite(c, k)
    \/ \E c \in Conns : WriteError(c)
    \/ \E c \in Conns : CloseConn(c)
    \/ DaemonExecStart
    \/ DaemonExecFinish
    \/ DaemonExecCancel
    \/ LoseEngine
    \/ RestartEngine
    \/ \E c \in Conns : HazardStaleAcceptCommit(c)

Spec == Init /\ [][Next]_vars
=============================================================================
