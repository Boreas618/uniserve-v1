------------------------- MODULE ConnectionsSafety --------------------------
(***************************************************************************)
(* Safety properties C1 to C3 of Connections.                              *)
(*                                                                         *)
(* - C1: every byte read on a connection is delivered to the handler in    *)
(*   order, at most once (liveness gives exactly once unless closed).      *)
(* - C2: every byte returned by the handler is written out in order, at    *)
(*   most once (liveness gives exactly once or connection closed).         *)
(* - C3: daemon exec and engine loss preserve every listener, every open   *)
(*   connection, and every already-received or queued byte.                *)
(* - C4: an exec holds every connection the backend took from a backlog    *)
(*   or dialed: no take or dial is outstanding across it.                  *)
(* - C5: the bytes a handler holds of its frame are exactly the unread     *)
(*   prefix (no byte handed twice, none skipped) and every call hands it   *)
(*   at least one byte it has not peeked.                                  *)
(***************************************************************************)
EXTENDS Connections

TypeOK ==
    /\ listeners \subseteq Listeners
    /\ cstate \in [Conns -> ConnStates]
    /\ rxBuf \in [Conns -> Seq(Bytes)]
    /\ rxOff \in [Conns -> Nat]
    /\ txBuf \in [Conns -> Seq(Bytes)]
    /\ txOff \in [Conns -> Nat]
    /\ execing \in BOOLEAN
    /\ execCount \in Nat
    /\ intakeOpen \in BOOLEAN
    /\ taking \in Nat
    /\ dialing \in Nat
    /\ engineAlive \in BOOLEAN
    /\ engineGen \in Nat
    /\ lossCount \in Nat
    /\ acceptFlight \in [Conns -> FlightRecs]
    /\ peekOff \in [Conns -> Nat]
    /\ delivered \in [Conns -> Seq(Bytes)]
    /\ written \in [Conns -> Seq(Bytes)]
    /\ peeked \in [Conns -> Seq(Bytes)]

\* C1 (safety): delivered bytes are the exact prefix of rxBuf of length rxOff.
C1_InboundOrder ==
    \A c \in Conns :
        /\ rxOff[c] <= Len(rxBuf[c])
        /\ Len(delivered[c]) = rxOff[c]
        /\ \A i \in 1..Len(delivered[c]) : delivered[c][i] = rxBuf[c][i]

\* C2 (safety): written bytes are the exact prefix of txBuf of length txOff.
C2_OutboundOrder ==
    \A c \in Conns :
        /\ txOff[c] <= Len(txBuf[c])
        /\ Len(written[c]) = txOff[c]
        /\ \A i \in 1..Len(written[c]) : written[c][i] = txBuf[c][i]

\* C3 (state): listeners are never dropped.
C3_ListenersKept == listeners = Listeners

\* C4 (state): while an exec hands the machine over, no take from a listener's backlog, no dial,
\* and no handler accept call or peeked frame is active: every connection the backend took or
\* dialed is a connection of the handover, and snapshot/restore matches in-place handover verbatim.
C4_HandoverHoldsTaken ==
    execing => (~intakeOpen /\ taking = 0 /\ dialing = 0
                /\ \A c \in Conns : ~acceptFlight[c].active /\ peekOff[c] = 0)

\* C5 (state): the frame a handler holds is exactly the unread bytes from the committed offset,
\* so the segment a call hands continues it, and the machine counts as peeked no byte the
\* handler does not hold.
C5_PeekedPrefix ==
    \A c \in Conns :
        /\ peekOff[c] <= Len(peeked[c])
        /\ rxOff[c] + Len(peeked[c]) <= Len(rxBuf[c])
        /\ \A i \in 1..Len(peeked[c]) : peeked[c][i] = rxBuf[c][rxOff[c] + i]

\* C5 (state): a call in flight offers more bytes than its handler peeked, so it hands at least
\* one byte new to it: a request that arrives in many small reads costs one call per new segment,
\* never a call over bytes the handler already answered NeedMore for.
C5_NewBytes ==
    \A c \in Conns : acceptFlight[c].active => peekOff[c] < acceptFlight[c].len

Safety == C1_InboundOrder /\ C2_OutboundOrder /\ C3_ListenersKept /\ C4_HandoverHoldsTaken
          /\ C5_PeekedPrefix /\ C5_NewBytes

\* Prefix relation over sequences.
IsPrefix(s, t) ==
    /\ Len(s) <= Len(t)
    /\ \A i \in 1..Len(s) : t[i] = s[i]

\* C3 (action): daemon exec and engine loss/restart lose no open connection,
\* no listener, and no received/queued bytes; rxBuf and txBuf never shrink.
SurvivalAction ==
    /\ (execing' # execing \/ engineAlive' # engineAlive) =>
           /\ listeners' = listeners
           /\ cstate' = cstate
           /\ rxBuf' = rxBuf
           /\ rxOff' = rxOff
           /\ txBuf' = txBuf
           /\ txOff' = txOff
    /\ \A c \in Conns : IsPrefix(rxBuf[c], rxBuf'[c]) /\ IsPrefix(txBuf[c], txBuf'[c])

C3_Survival == [][SurvivalAction]_vars
=============================================================================
