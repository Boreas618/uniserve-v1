------------------------ MODULE ConnectionsInductive ------------------------
(***************************************************************************)
(* Inductive invariant `IndInv` of Connections (Design: Hazards = {}).     *)
(* Implies C1, C2, and C3_ListenersKept; C3_Survival is proved as an       *)
(* action property on every step of Next.                                  *)
(***************************************************************************)
EXTENDS ConnectionsSafety

Design == Hazards = {}

Sizes ==
    /\ MaxIn \in Nat
    /\ MaxOut \in Nat
    /\ MaxExecs \in Nat
    /\ MaxLosses \in Nat

FlightInv ==
    \A c \in Conns :
        acceptFlight[c].active =>
            /\ engineAlive
            /\ cstate[c] = "open"
            /\ acceptFlight[c].gen = engineGen
            /\ acceptFlight[c].off = rxOff[c]
            /\ acceptFlight[c].len >= 1
            /\ acceptFlight[c].off + acceptFlight[c].len <= Len(rxBuf[c])

IndInv ==
    /\ TypeOK
    /\ C1_InboundOrder
    /\ C2_OutboundOrder
    /\ C3_ListenersKept
    /\ C4_HandoverHoldsTaken
    /\ FlightInv
=============================================================================
