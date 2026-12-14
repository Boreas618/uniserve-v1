--------------------------- MODULE ConnectionsTrace --------------------------
(***************************************************************************)
(* A run of `hlse-core`'s `Connections` machine checked as one         *)
(* behaviour of `Connections` (`model/Connections.tla`) from its initial   *)
(* state.                                                                  *)
(*                                                                         *)
(* Multi-byte `Read` and `Respond` inputs expand to per-byte `SocketRead`  *)
(* and `HandlerRespond` steps; an `AcceptCommit` of `consumed` bytes is    *)
(* `AcceptCommit(c, consumed)`; the handler's frame (`peeked`) is what the *)
(* run's calls handed it; every refused input (`Output::Fault`) is checked *)
(* as `Same` with the corresponding model action disabled.                 *)
(***************************************************************************)
EXTENDS Connections, ConnectionsSafety, Sequences, TLC

CONSTANTS
    RunAt(_),   \* the run's i-th action record: [act, check, view, ...args]
    RunLength,  \* number of actions in the trace
    Start       \* initial machine state as `View` states it

VARIABLE k      \* index of the next action in `Run` (1 .. RunLength + 1)

View ==
    [listeners |-> listeners,
     cstate |-> cstate,
     rxBuf |-> rxBuf,
     rxOff |-> rxOff,
     txBuf |-> txBuf,
     txOff |-> txOff,
     execing |-> execing,
     execCount |-> execCount,
     intakeOpen |-> intakeOpen,
     taking |-> taking,
     dialing |-> dialing,
     engineAlive |-> engineAlive,
     engineGen |-> engineGen,
     lossCount |-> lossCount,
     acceptFlight |-> acceptFlight,
     peekOff |-> peekOff,
     delivered |-> delivered,
     written |-> written,
     peeked |-> peeked]

TraceInit == Init /\ k = 1 /\ View = Start

Same == UNCHANGED vars

Act(m) ==
    CASE m.act = "Take" -> Take(m.l)
      [] m.act = "TakeRefused" ->
            (IF m.l \notin Listeners THEN TRUE ELSE ~ENABLED Take(m.l)) /\ Same
      [] m.act = "Untake" -> Untake(m.l)
      [] m.act = "UntakeRefused" ->
            (IF m.l \notin Listeners THEN TRUE ELSE ~ENABLED Untake(m.l)) /\ Same
      [] m.act = "StopIntake" -> StopIntake
      [] m.act = "StopIntakeRefused" -> ~ENABLED StopIntake /\ Same
      [] m.act = "ResumeIntake" -> ResumeIntake
      [] m.act = "ResumeIntakeRefused" -> ~ENABLED ResumeIntake /\ Same
      [] m.act = "Accept" -> Accept(m.l, m.c)
      [] m.act = "AcceptRefused" ->
            (IF m.l \notin Listeners \/ m.c \notin Conns THEN TRUE
             ELSE ~ENABLED Accept(m.l, m.c)) /\ Same
      [] m.act = "Connect" -> Connect
      [] m.act = "ConnectRefused" -> ~ENABLED Connect /\ Same
      [] m.act = "Establish" -> Establish(m.c)
      [] m.act = "EstablishRefused" ->
            (IF m.c \notin Conns THEN TRUE ELSE ~ENABLED Establish(m.c)) /\ Same
      [] m.act = "DialFailed" -> DialFailed
      [] m.act = "DialFailedRefused" -> ~ENABLED DialFailed /\ Same
      [] m.act = "SocketRead" -> SocketRead(m.c, m.b)
      [] m.act = "ReadRefused" ->
            (IF m.c \notin Conns THEN TRUE
             ELSE \A b \in Bytes : ~ENABLED SocketRead(m.c, b)) /\ Same
      [] m.act = "AcceptStart" -> AcceptStart(m.c, m.n)
      [] m.act = "AcceptStartRefused" ->
            (IF m.c \notin Conns \/ m.n <= 0 \/ m.n > MaxIn THEN TRUE
             ELSE ~ENABLED AcceptStart(m.c, m.n)) /\ Same
      [] m.act = "AcceptNeedMore" -> AcceptNeedMore(m.c)
      [] m.act = "AcceptNeedMoreRefused" ->
            (IF m.c \notin Conns \/ m.gen # engineGen THEN TRUE
             ELSE ~ENABLED AcceptNeedMore(m.c)) /\ Same
      [] m.act = "AcceptAbandon" -> AcceptAbandon(m.c)
      [] m.act = "AcceptAbandonRefused" ->
            (IF m.c \notin Conns \/ m.gen # engineGen THEN TRUE
             ELSE ~ENABLED AcceptAbandon(m.c)) /\ Same
      [] m.act = "AcceptCommit" -> AcceptCommit(m.c, m.consumed)
      [] m.act = "AcceptCommitRefused" ->
            (IF m.c \notin Conns
                \/ m.gen # engineGen
                \/ m.consumed <= 0
                \/ m.consumed > MaxIn
             THEN TRUE
             ELSE ~ENABLED AcceptCommit(m.c, m.consumed)) /\ Same
      [] m.act = "HandlerRespond" -> HandlerRespond(m.c, m.b)
      [] m.act = "RespondRefused" ->
            (IF m.c \notin Conns \/ m.gen # engineGen THEN TRUE
             ELSE \A b \in Bytes : ~ENABLED HandlerRespond(m.c, b)) /\ Same
      [] m.act = "SocketWrite" -> SocketWrite(m.c, m.cnt)
      [] m.act = "WrittenRefused" ->
            (IF m.c \notin Conns \/ m.cnt <= 0 \/ m.cnt > MaxOut THEN TRUE
             ELSE ~ENABLED SocketWrite(m.c, m.cnt)) /\ Same
      [] m.act = "WriteError" -> WriteError(m.c)
      [] m.act = "WriteErrorRefused" ->
            (IF m.c \notin Conns THEN TRUE ELSE ~ENABLED WriteError(m.c)) /\ Same
      [] m.act = "CloseConn" -> CloseConn(m.c)
      [] m.act = "CloseRefused" ->
            (IF m.c \notin Conns THEN TRUE ELSE ~ENABLED CloseConn(m.c)) /\ Same
      [] m.act = "DaemonExecStart" -> DaemonExecStart
      [] m.act = "DaemonExecStartRefused" -> ~ENABLED DaemonExecStart /\ Same
      [] m.act = "DaemonExecFinish" -> DaemonExecFinish
      [] m.act = "DaemonExecFinishRefused" -> ~ENABLED DaemonExecFinish /\ Same
      [] m.act = "DaemonExecCancel" -> DaemonExecCancel
      [] m.act = "DaemonExecCancelRefused" -> ~ENABLED DaemonExecCancel /\ Same
      [] m.act = "LoseEngine" -> LoseEngine
      [] m.act = "LoseEngineRefused" -> ~ENABLED LoseEngine /\ Same
      [] m.act = "RestartEngine" -> RestartEngine
      [] m.act = "RestartEngineRefused" -> ~ENABLED RestartEngine /\ Same
      [] m.act = "Same" -> Same

TraceNext ==
    /\ k <= RunLength
    /\ Act(RunAt(k))
    /\ RunAt(k).check => View' = RunAt(k).view
    /\ k' = k + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, k>>

Accepted == TLCGet("stats").diameter = RunLength + 1
=============================================================================
