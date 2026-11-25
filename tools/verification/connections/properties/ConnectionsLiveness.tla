------------------------ MODULE ConnectionsLiveness -------------------------
(***************************************************************************)
(* Liveness properties for C1, C2, and C3 of Connections under weak        *)
(* fairness of recovery, handler accept, and socket writes (no symmetry).  *)
(***************************************************************************)
EXTENDS ConnectionsSafety

\* Starting an accept call (weakly fair) and committing it (strongly fair so
\* repeated NeedMore responses cannot starve complete buffered bytes).
AcceptStartAction(c) == \E n \in 1..MaxIn : AcceptStart(c, n)
AcceptCommitAction(c) == \E k \in 1..MaxIn : AcceptCommit(c, k)

\* Progress step for outbound socket write of connection c.
WriteProgress(c) == \E k \in 1..MaxOut : SocketWrite(c, k)

FairSpec ==
    /\ Spec
    /\ WF_vars(DaemonExecFinish)
    /\ WF_vars(RestartEngine)
    /\ \A c \in Conns : WF_vars(AcceptStartAction(c))
    /\ \A c \in Conns : SF_vars(AcceptCommitAction(c))
    /\ \A c \in Conns : WF_vars(WriteProgress(c))

\* C1 (liveness): every received byte on an open connection reaches the handler: it is
\* delivered, or the handler peeked it and answered that its frame needs more bytes (no call is
\* made over bytes a handler already answered NeedMore for, so such a frame waits for the next
\* read), unless the connection is closed.
C1_Delivered ==
    \A c \in Conns : \A k \in 1..MaxIn :
        (cstate[c] = "open" /\ k <= Len(rxBuf[c]))
            ~> (k <= Len(delivered[c]) \/ cstate[c] = "closed"
                \/ (k <= rxOff[c] + peekOff[c] /\ ~acceptFlight[c].active))

\* C2 (liveness): every byte returned by the handler is written out to the socket,
\* or else the connection is closed.
C2_WrittenOrClosed ==
    \A c \in Conns : \A k \in 1..MaxOut :
        (cstate[c] = "open" /\ k <= Len(txBuf[c])) ~> (k <= Len(written[c]) \/ cstate[c] = "closed")

\* C3 (liveness): daemon exec finishes and a lost engine restarts.
C3_ExecFinishes == execing ~> ~execing
C3_EngineRecovers == ~engineAlive ~> engineAlive
=============================================================================
