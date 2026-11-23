------------------------- MODULE ConnectionsSafety --------------------------
(***************************************************************************)
(* Safety properties C1 to C3 of Connections (specs/core.md §6.2).         *)
(*                                                                         *)
(* - C1: every byte read on a connection is delivered to the handler in    *)
(*   order, at most once (liveness gives exactly once unless closed).      *)
(* - C2: every byte returned by the handler is written out in order, at    *)
(*   most once (liveness gives exactly once or connection closed).         *)
(* - C3: daemon exec and engine loss preserve every listener, every open   *)
(*   connection, and every already-received or queued byte.                *)
(* - C4: an exec holds every connection the backend took from a backlog    *)
(*   or dialed: no take or dial is outstanding across it.                  *)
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
    /\ delivered \in [Conns -> Seq(Bytes)]
    /\ written \in [Conns -> Seq(Bytes)]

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

\* C4 (state): while an exec hands the machine over, no take from a listener's backlog and no
\* dial is granted or outstanding: every connection the backend took or dialed is a connection
\* of the handover, and no dial's outcome is left for an image that did not ask for it.
C4_HandoverHoldsTaken == execing => (~intakeOpen /\ taking = 0 /\ dialing = 0)

Safety == C1_InboundOrder /\ C2_OutboundOrder /\ C3_ListenersKept /\ C4_HandoverHoldsTaken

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
