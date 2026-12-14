--------------------------- MODULE ConnectionsStep --------------------------
(***************************************************************************)
(* Inductive step of Connections for every action of Next, plus assembly:  *)
(*   THEOREM Invariant == Spec => []IndInv                                 *)
(*   THEOREM Safe      == Spec => []Safety  (C1, C2, C3_ListenersKept, C4) *)
(*   THEOREM Survival  == Spec => C3_Survival   (C3)                       *)
(***************************************************************************)
EXTENDS ConnectionsProof

USE Assumptions DEF Design

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv, vars

LEMMA StepTake ==
  ASSUME IndInv, NEW l \in Listeners, Take(l)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
         C4_HandoverHoldsTaken, FlightInv, C5_PeekedPrefix, C5_NewBytes, PeekInv, Take, engineVars

LEMMA StepUntake ==
  ASSUME IndInv, NEW l \in Listeners, Untake(l)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
         C4_HandoverHoldsTaken, FlightInv, C5_PeekedPrefix, C5_NewBytes, PeekInv, Untake, engineVars

LEMMA StepIntake ==
  ASSUME IndInv, StopIntake \/ ResumeIntake
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
         C4_HandoverHoldsTaken, FlightInv, C5_PeekedPrefix, C5_NewBytes, PeekInv, StopIntake, ResumeIntake, engineVars

LEMMA StepAccept ==
  ASSUME IndInv, NEW l \in Listeners, NEW c \in Conns, Accept(l, c)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv,
         Accept, ConnStates, engineVars

LEMMA StepConnect ==
  ASSUME IndInv, Connect
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv,
         Connect, engineVars

LEMMA StepEstablish ==
  ASSUME IndInv, NEW c \in Conns, Establish(c)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv,
         Establish, ConnStates, engineVars

LEMMA StepDialFailed ==
  ASSUME IndInv, DialFailed
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv,
         DialFailed, engineVars

LEMMA StepSocketRead ==
  ASSUME IndInv, NEW c \in Conns, NEW b \in Bytes, SocketRead(c, b)
  PROVE  IndInv'
  <1>1. Append(rxBuf[c], b) \in Seq(Bytes) /\ Len(Append(rxBuf[c], b)) = Len(rxBuf[c]) + 1
        /\ IsPrefix(rxBuf[c], Append(rxBuf[c], b))
    BY PrefixAppend DEF IndInv, TypeOK
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, SocketRead, engineVars
  <1>3. C1_InboundOrder'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ rxOff'[d] <= Len(rxBuf'[d])
                        /\ Len(delivered'[d]) = rxOff'[d]
                        /\ \A i \in 1..Len(delivered'[d]) : delivered'[d][i] = rxBuf'[d][i]
      BY DEF C1_InboundOrder
    <2>1. CASE d = c
      BY <1>1, <2>1 DEF IndInv, TypeOK, C1_InboundOrder, SocketRead, IsPrefix
    <2>2. CASE d # c
      BY <2>2 DEF IndInv, TypeOK, C1_InboundOrder, SocketRead
    <2> QED
      BY <2>1, <2>2
  <1>4. C2_OutboundOrder' /\ C3_ListenersKept'
    BY DEF IndInv, C2_OutboundOrder, C3_ListenersKept, SocketRead
  <1>5. FlightInv'
    <2> SUFFICES ASSUME NEW d \in Conns, acceptFlight'[d].active
                 PROVE  /\ engineAlive'
                        /\ cstate'[d] = "open"
                        /\ acceptFlight'[d].gen = engineGen'
                        /\ acceptFlight'[d].off = rxOff'[d]
                        /\ acceptFlight'[d].len >= 1
                        /\ acceptFlight'[d].off + acceptFlight'[d].len <= Len(rxBuf'[d])
      BY DEF FlightInv
    <2>1. acceptFlight[d].off \in Nat /\ acceptFlight[d].len \in Nat /\ Len(rxBuf[d]) \in Nat
      BY DEF IndInv, TypeOK, FlightRecs
    <2>2. CASE d = c
      BY <1>1, <2>1, <2>2 DEF IndInv, TypeOK, FlightInv, SocketRead, engineVars
    <2>3. CASE d # c
      BY <2>3 DEF IndInv, TypeOK, FlightInv, SocketRead, engineVars
    <2> QED
      BY <2>2, <2>3
  <1>9. C4_HandoverHoldsTaken'
    BY DEF IndInv, C4_HandoverHoldsTaken, SocketRead, engineVars, daemonVars
  <1>6. C5_PeekedPrefix'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ peekOff'[d] <= Len(peeked'[d])
                        /\ rxOff'[d] + Len(peeked'[d]) <= Len(rxBuf'[d])
                        /\ \A i \in 1..Len(peeked'[d]) : peeked'[d][i] = rxBuf'[d][rxOff'[d] + i]
      BY DEF C5_PeekedPrefix
    <2>1. CASE d = c
      <3>1. /\ rxOff[c] \in Nat /\ peeked[c] \in Seq(Bytes)
            /\ rxOff[c] + Len(peeked[c]) <= Len(rxBuf[c])
            /\ \A i \in 1..Len(peeked[c]) : peeked[c][i] = rxBuf[c][rxOff[c] + i]
        BY DEF IndInv, TypeOK, C5_PeekedPrefix
      <3>2. \A i \in 1..Len(rxBuf[c]) : Append(rxBuf[c], b)[i] = rxBuf[c][i]
        BY AppendProperties DEF IndInv, TypeOK
      <3> QED
        BY <1>1, <2>1, <3>1, <3>2 DEF IndInv, TypeOK, C5_PeekedPrefix, SocketRead, engineVars
    <2>2. CASE d # c
      BY <2>2 DEF IndInv, TypeOK, C5_PeekedPrefix, SocketRead, engineVars
    <2> QED
      BY <2>1, <2>2
  <1>7. C5_NewBytes' /\ PeekInv'
    BY DEF IndInv, C5_NewBytes, PeekInv, SocketRead, engineVars
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>9 DEF IndInv

LEMMA StepAcceptStart ==
  ASSUME IndInv, NEW c \in Conns, NEW n \in 1..MaxIn, AcceptStart(c, n)
  PROVE  IndInv'
  <1> DEFINE p == peekOff[c]
             off == rxOff[c]
             frame == SubSeq(peeked[c], 1, p) \o SubSeq(rxBuf[c], off + p + 1, off + n)
  <1>0. /\ p \in Nat /\ off \in Nat /\ n \in Nat
        /\ rxBuf[c] \in Seq(Bytes) /\ peeked[c] \in Seq(Bytes)
        /\ p <= Len(peeked[c]) /\ p < n /\ off + n <= Len(rxBuf[c])
        /\ \A i \in 1..Len(peeked[c]) : peeked[c][i] = rxBuf[c][off + i]
    BY DEF IndInv, TypeOK, C5_PeekedPrefix, AcceptStart
  <1>1. MakeFlight(engineGen, rxOff[c], n) \in FlightRecs
    BY DEF IndInv, TypeOK, MakeFlight, FlightRecs
  <1>5. /\ frame \in Seq(Bytes) /\ Len(frame) = n
        /\ \A i \in 1..n : frame[i] = rxBuf[c][off + i]
    BY <1>0, PeekSegment
  <1>6. /\ Kept(c) = p
        /\ peeked' = [peeked EXCEPT ![c] = frame]
        /\ acceptFlight' = [acceptFlight EXCEPT ![c] = MakeFlight(engineGen, rxOff[c], n)]
        /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen,
                       taking, dialing, engineAlive, engineGen, lossCount, peekOff, delivered, written>>
    BY <1>0 DEF AcceptStart, Kept, daemonVars
  <1>2. TypeOK'
    BY <1>1, <1>5, <1>6 DEF IndInv, TypeOK
  <1>3. C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept'
    BY <1>6 DEF IndInv, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept
  <1>4. FlightInv'
    BY <1>6 DEF IndInv, TypeOK, FlightInv, AcceptStart, MakeFlight, daemonVars
  <1>7. C5_PeekedPrefix'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ peekOff'[d] <= Len(peeked'[d])
                        /\ rxOff'[d] + Len(peeked'[d]) <= Len(rxBuf'[d])
                        /\ \A i \in 1..Len(peeked'[d]) : peeked'[d][i] = rxBuf'[d][rxOff'[d] + i]
      BY DEF C5_PeekedPrefix
    <2>1. CASE d = c
      BY <1>0, <1>5, <1>6, <2>1 DEF IndInv, TypeOK
    <2>2. CASE d # c
      BY <1>6, <2>2 DEF IndInv, TypeOK, C5_PeekedPrefix
    <2> QED
      BY <2>1, <2>2
  <1>8. C5_NewBytes' /\ PeekInv'
    BY <1>0, <1>5, <1>6 DEF IndInv, TypeOK, C5_NewBytes, PeekInv, MakeFlight
  <1>9. C4_HandoverHoldsTaken'
    BY <1>6 DEF IndInv, C4_HandoverHoldsTaken, AcceptStart
  <1> QED
    BY <1>2, <1>3, <1>4, <1>7, <1>8, <1>9 DEF IndInv

LEMMA StepAcceptNeedMore ==
  ASSUME IndInv, NEW c \in Conns, AcceptNeedMore(c)
  PROVE  IndInv'
  <1>1. /\ peekOff' = [peekOff EXCEPT ![c] = acceptFlight[c].len]
        /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
        /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen,
                       taking, dialing, engineAlive, engineGen, lossCount, delivered, written, peeked>>
    BY DEF AcceptNeedMore, daemonVars
  <1>2. acceptFlight[c].len \in Nat /\ Len(peeked[c]) = acceptFlight[c].len
    BY DEF AcceptNeedMore, IndInv, TypeOK, FlightRecs, PeekInv
  <1>3. TypeOK'
    BY <1>1, <1>2 DEF IndInv, TypeOK, NoFlight, FlightRecs
  <1>4. C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept' /\ C4_HandoverHoldsTaken'
    BY <1>1 DEF IndInv, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken,
                AcceptNeedMore
  <1>7. FlightInv'
    BY <1>1 DEF IndInv, TypeOK, FlightInv, NoFlight, FlightRecs
  <1>5. C5_PeekedPrefix'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ peekOff'[d] <= Len(peeked'[d])
                        /\ rxOff'[d] + Len(peeked'[d]) <= Len(rxBuf'[d])
                        /\ \A i \in 1..Len(peeked'[d]) : peeked'[d][i] = rxBuf'[d][rxOff'[d] + i]
      BY DEF C5_PeekedPrefix
    <2>1. CASE d = c
      BY <1>1, <1>2, <2>1 DEF IndInv, TypeOK, C5_PeekedPrefix
    <2>2. CASE d # c
      BY <1>1, <2>2 DEF IndInv, TypeOK, C5_PeekedPrefix
    <2> QED
      BY <2>1, <2>2
  <1>6. C5_NewBytes' /\ PeekInv'
    BY <1>1 DEF IndInv, TypeOK, C5_NewBytes, PeekInv, NoFlight
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepAcceptAbandon ==
  ASSUME IndInv, NEW c \in Conns, AcceptAbandon(c)
  PROVE  IndInv'
  <1>1. /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
        /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen,
                       taking, dialing, engineAlive, engineGen, lossCount, peekOff, delivered, written,
                       peeked>>
    BY DEF AcceptAbandon, daemonVars
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, NoFlight, FlightRecs
  <1>3. C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept' /\ C4_HandoverHoldsTaken'
    BY <1>1 DEF IndInv, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken,
                AcceptAbandon
  <1>4. FlightInv'
    BY <1>1 DEF IndInv, TypeOK, FlightInv, NoFlight, FlightRecs
  <1>5. C5_PeekedPrefix'
    BY <1>1 DEF IndInv, TypeOK, C5_PeekedPrefix
  <1>6. C5_NewBytes' /\ PeekInv'
    BY <1>1 DEF IndInv, TypeOK, C5_NewBytes, PeekInv, NoFlight
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepAcceptCommit ==
  ASSUME IndInv, NEW c \in Conns, NEW k \in 1..MaxIn, AcceptCommit(c, k)
  PROVE  IndInv'
  <1> DEFINE off == acceptFlight[c].off
             n == k
             chunk == SubSeq(rxBuf[c], off + 1, off + n)
             newDel == delivered[c] \o chunk
  <1>1. off = rxOff[c] /\ off \in Nat /\ n \in Nat /\ off + n <= Len(rxBuf[c])
    BY DEF IndInv, TypeOK, FlightInv, FlightRecs, AcceptCommit
  <1>0. /\ rxBuf[c] \in Seq(Bytes) /\ delivered[c] \in Seq(Bytes)
        /\ Len(delivered[c]) = rxOff[c]
        /\ \A i \in 1..Len(delivered[c]) : delivered[c][i] = rxBuf[c][i]
    BY DEF IndInv, TypeOK, C1_InboundOrder
  <1>2. newDel \in Seq(Bytes) /\ Len(newDel) = off + n
        /\ \A i \in 1..(off + n) : newDel[i] = rxBuf[c][i]
    BY <1>0, <1>1, ConcatSubSeq
  <1>8. intakeOpen' = intakeOpen /\ taking' = taking /\ dialing' = dialing
    BY DEF AcceptCommit
  <1>10. /\ UNCHANGED <<listeners, cstate, rxBuf, txBuf, txOff, execing, execCount,
                       engineAlive, engineGen, lossCount, written>>
         /\ rxOff' = [rxOff EXCEPT ![c] = off + n]
         /\ delivered' = [delivered EXCEPT ![c] = newDel]
         /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
         /\ peekOff' = [peekOff EXCEPT ![c] = 0]
         /\ peeked' = [peeked EXCEPT ![c] = <<>>]
    BY DEF AcceptCommit
  <1>3. TypeOK'
    <2>1. rxOff' \in [Conns -> Nat] /\ delivered' \in [Conns -> Seq(Bytes)]
      BY <1>1, <1>2, <1>10 DEF IndInv, TypeOK
    <2>2. acceptFlight' \in [Conns -> FlightRecs]
      BY <1>10 DEF IndInv, TypeOK, NoFlight, FlightRecs
    <2>3. peekOff' \in [Conns -> Nat] /\ peeked' \in [Conns -> Seq(Bytes)]
      BY <1>10 DEF IndInv, TypeOK
    <2> QED
      BY <1>8, <1>10, <2>1, <2>2, <2>3 DEF IndInv, TypeOK
  <1>4. C1_InboundOrder'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ rxOff'[d] <= Len(rxBuf'[d])
                        /\ Len(delivered'[d]) = rxOff'[d]
                        /\ \A i \in 1..Len(delivered'[d]) : delivered'[d][i] = rxBuf'[d][i]
      BY DEF C1_InboundOrder
    <2>1. CASE d = c
      BY <1>1, <1>2, <2>1 DEF IndInv, TypeOK, AcceptCommit
    <2>2. CASE d # c
      BY <2>2 DEF IndInv, TypeOK, C1_InboundOrder, AcceptCommit
    <2> QED
      BY <2>1, <2>2
  <1>5. C2_OutboundOrder' /\ C3_ListenersKept'
    BY DEF IndInv, C2_OutboundOrder, C3_ListenersKept, AcceptCommit
  <1>6. FlightInv'
    BY <1>10 DEF IndInv, TypeOK, FlightInv, NoFlight
  <1>7. C5_PeekedPrefix'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ peekOff'[d] <= Len(peeked'[d])
                        /\ rxOff'[d] + Len(peeked'[d]) <= Len(rxBuf'[d])
                        /\ \A i \in 1..Len(peeked'[d]) : peeked'[d][i] = rxBuf'[d][rxOff'[d] + i]
      BY DEF C5_PeekedPrefix
    <2>1. CASE d = c
      BY <1>1, <1>10, <2>1 DEF IndInv, TypeOK
    <2>2. CASE d # c
      BY <1>10, <2>2 DEF IndInv, TypeOK, C5_PeekedPrefix
    <2> QED
      BY <2>1, <2>2
  <1>11. C5_NewBytes' /\ PeekInv'
    BY <1>10 DEF IndInv, TypeOK, C5_NewBytes, PeekInv, NoFlight
  <1>9. C4_HandoverHoldsTaken'
    BY DEF IndInv, C4_HandoverHoldsTaken, AcceptCommit, engineVars, daemonVars
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7, <1>9, <1>11 DEF IndInv

LEMMA StepHandlerRespond ==
  ASSUME IndInv, NEW c \in Conns, NEW b \in Bytes, HandlerRespond(c, b)
  PROVE  IndInv'
  <1>1. Append(txBuf[c], b) \in Seq(Bytes) /\ Len(Append(txBuf[c], b)) = Len(txBuf[c]) + 1
        /\ IsPrefix(txBuf[c], Append(txBuf[c], b))
    BY PrefixAppend DEF IndInv, TypeOK
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, HandlerRespond, engineVars
  <1>3. C1_InboundOrder' /\ C3_ListenersKept' /\ FlightInv'
    BY DEF IndInv, C1_InboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv, HandlerRespond, engineVars
  <1>4. C2_OutboundOrder'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ txOff'[d] <= Len(txBuf'[d])
                        /\ Len(written'[d]) = txOff'[d]
                        /\ \A i \in 1..Len(written'[d]) : written'[d][i] = txBuf'[d][i]
      BY DEF C2_OutboundOrder
    <2>1. CASE d = c
      BY <1>1, <2>1 DEF IndInv, TypeOK, C2_OutboundOrder, HandlerRespond, IsPrefix
    <2>2. CASE d # c
      BY <2>2 DEF IndInv, TypeOK, C2_OutboundOrder, HandlerRespond
    <2> QED
      BY <2>1, <2>2
  <1>9. C4_HandoverHoldsTaken'
    BY DEF IndInv, C4_HandoverHoldsTaken, HandlerRespond, engineVars, daemonVars
  <1>5. C5_PeekedPrefix' /\ C5_NewBytes' /\ PeekInv'
    BY DEF IndInv, C5_PeekedPrefix, C5_NewBytes, PeekInv, HandlerRespond, engineVars
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>9 DEF IndInv

LEMMA StepSocketWrite ==
  ASSUME IndInv, NEW c \in Conns, NEW k \in 1..MaxOut, SocketWrite(c, k)
  PROVE  IndInv'
  <1> DEFINE off == txOff[c]
             chunk == SubSeq(txBuf[c], off + 1, off + k)
             newW == written[c] \o chunk
  <1>1. off \in Nat /\ k \in Nat /\ off + k <= Len(txBuf[c])
    BY DEF IndInv, TypeOK, SocketWrite
  <1>2. newW \in Seq(Bytes) /\ Len(newW) = off + k
        /\ \A i \in 1..(off + k) : newW[i] = txBuf[c][i]
    BY <1>1, ConcatSubSeq DEF IndInv, TypeOK, C2_OutboundOrder
  <1>3. TypeOK'
    BY <1>1, <1>2 DEF IndInv, TypeOK, SocketWrite, engineVars
  <1>4. C1_InboundOrder' /\ C3_ListenersKept' /\ FlightInv'
    BY DEF IndInv, C1_InboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv, SocketWrite, engineVars
  <1>5. C2_OutboundOrder'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ txOff'[d] <= Len(txBuf'[d])
                        /\ Len(written'[d]) = txOff'[d]
                        /\ \A i \in 1..Len(written'[d]) : written'[d][i] = txBuf'[d][i]
      BY DEF C2_OutboundOrder
    <2>1. CASE d = c
      BY <1>1, <1>2, <2>1 DEF IndInv, TypeOK, SocketWrite
    <2>2. CASE d # c
      BY <2>2 DEF IndInv, TypeOK, C2_OutboundOrder, SocketWrite
    <2> QED
      BY <2>1, <2>2
  <1>9. C4_HandoverHoldsTaken'
    BY DEF IndInv, C4_HandoverHoldsTaken, SocketWrite, engineVars, daemonVars
  <1>6. C5_PeekedPrefix' /\ C5_NewBytes' /\ PeekInv'
    BY DEF IndInv, C5_PeekedPrefix, C5_NewBytes, PeekInv, SocketWrite, engineVars
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>9 DEF IndInv

LEMMA StepWriteError ==
  ASSUME IndInv, NEW c \in Conns, WriteError(c)
  PROVE  IndInv'
  <1>1. /\ cstate' = [cstate EXCEPT ![c] = "closed"]
        /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
        /\ peekOff' = [peekOff EXCEPT ![c] = 0]
        /\ peeked' = [peeked EXCEPT ![c] = <<>>]
        /\ UNCHANGED <<listeners, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen, taking,
                       dialing, engineAlive, engineGen, lossCount, delivered, written>>
    BY DEF WriteError
  <1>5. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, ConnStates, NoFlight, FlightRecs
  <1>6. C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept' /\ C4_HandoverHoldsTaken'
    BY <1>1 DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, NoFlight
  <1>7. FlightInv'
    BY <1>1 DEF IndInv, TypeOK, FlightInv, NoFlight, FlightRecs
  <1>2. TypeOK' /\ C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept'
        /\ C4_HandoverHoldsTaken' /\ FlightInv'
    BY <1>5, <1>6, <1>7
  <1>3. C5_PeekedPrefix'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ peekOff'[d] <= Len(peeked'[d])
                        /\ rxOff'[d] + Len(peeked'[d]) <= Len(rxBuf'[d])
                        /\ \A i \in 1..Len(peeked'[d]) : peeked'[d][i] = rxBuf'[d][rxOff'[d] + i]
      BY DEF C5_PeekedPrefix
    <2>1. CASE d = c
      BY <1>1, <2>1 DEF IndInv, TypeOK, C1_InboundOrder
    <2>2. CASE d # c
      BY <1>1, <2>2 DEF IndInv, TypeOK, C5_PeekedPrefix
    <2> QED
      BY <2>1, <2>2
  <1>4. C5_NewBytes' /\ PeekInv'
    BY <1>1 DEF IndInv, TypeOK, C5_NewBytes, PeekInv, NoFlight
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepCloseConn ==
  ASSUME IndInv, NEW c \in Conns, CloseConn(c)
  PROVE  IndInv'
  <1>1. /\ cstate' = [cstate EXCEPT ![c] = "closed"]
        /\ acceptFlight' = [acceptFlight EXCEPT ![c] = NoFlight]
        /\ peekOff' = [peekOff EXCEPT ![c] = 0]
        /\ peeked' = [peeked EXCEPT ![c] = <<>>]
        /\ UNCHANGED <<listeners, rxBuf, rxOff, txBuf, txOff, execing, execCount, intakeOpen, taking,
                       dialing, engineAlive, engineGen, lossCount, delivered, written>>
    BY DEF CloseConn
  <1>5. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, ConnStates, NoFlight, FlightRecs
  <1>6. C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept' /\ C4_HandoverHoldsTaken'
    BY <1>1 DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, NoFlight
  <1>7. FlightInv'
    BY <1>1 DEF IndInv, TypeOK, FlightInv, NoFlight, FlightRecs
  <1>2. TypeOK' /\ C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept'
        /\ C4_HandoverHoldsTaken' /\ FlightInv'
    BY <1>5, <1>6, <1>7
  <1>3. C5_PeekedPrefix'
    <2> SUFFICES ASSUME NEW d \in Conns
                 PROVE  /\ peekOff'[d] <= Len(peeked'[d])
                        /\ rxOff'[d] + Len(peeked'[d]) <= Len(rxBuf'[d])
                        /\ \A i \in 1..Len(peeked'[d]) : peeked'[d][i] = rxBuf'[d][rxOff'[d] + i]
      BY DEF C5_PeekedPrefix
    <2>1. CASE d = c
      BY <1>1, <2>1 DEF IndInv, TypeOK, C1_InboundOrder
    <2>2. CASE d # c
      BY <1>1, <2>2 DEF IndInv, TypeOK, C5_PeekedPrefix
    <2> QED
      BY <2>1, <2>2
  <1>4. C5_NewBytes' /\ PeekInv'
    BY <1>1 DEF IndInv, TypeOK, C5_NewBytes, PeekInv, NoFlight
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepDaemonExecStart ==
  ASSUME IndInv, DaemonExecStart
  PROVE  IndInv'
  <1>1. /\ execing' = TRUE
        /\ execCount' = execCount + 1
        /\ peekOff' = [c \in Conns |-> 0]
        /\ peeked' = [c \in Conns |-> <<>>]
        /\ \A c \in Conns : ~acceptFlight[c].active
        /\ UNCHANGED <<listeners, cstate, rxBuf, rxOff, txBuf, txOff, intakeOpen, taking,
                       dialing, engineAlive, engineGen, lossCount, acceptFlight, delivered, written>>
    BY DEF DaemonExecStart
  <1>2. TypeOK' /\ C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept'
        /\ C4_HandoverHoldsTaken' /\ FlightInv'
    BY <1>1 DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
                C4_HandoverHoldsTaken, FlightInv, DaemonExecStart
  <1>3. C5_PeekedPrefix' /\ C5_NewBytes' /\ PeekInv'
    BY <1>1 DEF IndInv, TypeOK, C1_InboundOrder, C5_PeekedPrefix, C5_NewBytes, PeekInv
  <1> QED
    BY <1>2, <1>3 DEF IndInv

LEMMA StepDaemonExecFinish ==
  ASSUME IndInv, DaemonExecFinish
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv,
         DaemonExecFinish, engineVars

LEMMA StepDaemonExecCancel ==
  ASSUME IndInv, DaemonExecCancel
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv,
         DaemonExecCancel, engineVars

LEMMA StepLoseEngine ==
  ASSUME IndInv, LoseEngine
  PROVE  IndInv'
  <1>1. /\ engineAlive' = FALSE
        /\ lossCount' = lossCount + 1
        /\ acceptFlight' = [c \in Conns |-> NoFlight]
        /\ peekOff' = [c \in Conns |-> 0]
        /\ peeked' = [c \in Conns |-> <<>>]
        /\ UNCHANGED <<daemonVars, engineGen, delivered, written>>
    BY DEF Assumptions, Design, LoseEngine
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, daemonVars, NoFlight, FlightRecs
  <1>3. C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept' /\ C4_HandoverHoldsTaken'
    BY <1>1 DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
                C4_HandoverHoldsTaken, daemonVars, NoFlight
  <1>4. FlightInv' /\ C5_NewBytes' /\ PeekInv'
    BY <1>1 DEF IndInv, TypeOK, FlightInv, C5_NewBytes, PeekInv, NoFlight
  <1>5. C5_PeekedPrefix'
    BY <1>1 DEF IndInv, TypeOK, C1_InboundOrder, C5_PeekedPrefix, daemonVars
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepRestartEngine ==
  ASSUME IndInv, RestartEngine
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         C5_PeekedPrefix, C5_NewBytes, PeekInv,
         RestartEngine, daemonVars

LEMMA StepHazardStale ==
  ASSUME IndInv, NEW c \in Conns, HazardStaleAcceptCommit(c)
  PROVE  IndInv'
  BY DEF HazardStaleAcceptCommit

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE \E l \in Listeners, c \in Conns : Accept(l, c)
    BY <1>1, StepAccept
  <1>2. CASE Connect \/ (\E c \in Conns : Establish(c)) \/ DialFailed
    BY <1>2, StepConnect, StepEstablish, StepDialFailed
  <1>3. CASE \E c \in Conns, b \in Bytes : SocketRead(c, b)
    BY <1>3, StepSocketRead
  <1>4. CASE \E c \in Conns, n \in 1..MaxIn : AcceptStart(c, n)
    BY <1>4, StepAcceptStart
  <1>5. CASE \E c \in Conns : AcceptNeedMore(c)
    BY <1>5, StepAcceptNeedMore
  <1>17. CASE \E c \in Conns : AcceptAbandon(c)
    BY <1>17, StepAcceptAbandon
  <1>6. CASE \E c \in Conns, k \in 1..MaxIn : AcceptCommit(c, k)
    BY <1>6, StepAcceptCommit
  <1>7. CASE \E c \in Conns, b \in Bytes : HandlerRespond(c, b)
    BY <1>7, StepHandlerRespond
  <1>8. CASE \E c \in Conns, k \in 1..MaxOut : SocketWrite(c, k)
    BY <1>8, StepSocketWrite
  <1>9. CASE \E c \in Conns : WriteError(c)
    BY <1>9, StepWriteError
  <1>10. CASE \E c \in Conns : CloseConn(c)
    BY <1>10, StepCloseConn
  <1>11. CASE DaemonExecStart \/ DaemonExecFinish \/ DaemonExecCancel \/ LoseEngine \/ RestartEngine
    BY <1>11, StepDaemonExecStart, StepDaemonExecFinish, StepDaemonExecCancel, StepLoseEngine,
       StepRestartEngine
  <1>12. CASE \E c \in Conns : HazardStaleAcceptCommit(c)
    BY <1>12, StepHazardStale
  <1>13. CASE UNCHANGED vars
    BY <1>13, Stutter
  <1>14. CASE \E l \in Listeners : Take(l)
    BY <1>14, StepTake
  <1>15. CASE \E l \in Listeners : Untake(l)
    BY <1>15, StepUntake
  <1>16. CASE StopIntake \/ ResumeIntake
    BY <1>16, StepIntake
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13,
       <1>14, <1>15, <1>16, <1>17 DEF Next

THEOREM Invariant == Spec => []IndInv
  BY InitInv, Step, PTL DEF Spec

THEOREM Safe == Spec => []Safety
  BY Invariant, InvSafe, PTL

(***************************************************************************)
(* C3: Survival across daemon exec and engine loss/restart.                *)
(***************************************************************************)

LEMMA NextSurvival ==
  ASSUME IndInv, [Next]_vars
  PROVE  SurvivalAction
  <1>1. CASE \E l \in Listeners, c \in Conns : Accept(l, c)
    BY <1>1, PrefixSelf DEF IndInv, TypeOK, Accept, engineVars, SurvivalAction
  <1>2. CASE Connect \/ (\E c \in Conns : Establish(c)) \/ DialFailed
    BY <1>2, PrefixSelf DEF IndInv, TypeOK, Connect, Establish, DialFailed, engineVars, SurvivalAction
  <1>3. CASE \E c \in Conns, b \in Bytes : SocketRead(c, b)
    <2> PICK c \in Conns, b \in Bytes : SocketRead(c, b)
      BY <1>3
    <2>1. IsPrefix(rxBuf[c], Append(rxBuf[c], b))
      BY PrefixAppend DEF IndInv, TypeOK
    <2> QED
      BY <2>1, PrefixSelf DEF IndInv, TypeOK, SocketRead, engineVars, SurvivalAction
  <1>4. CASE \E c \in Conns, n \in 1..MaxIn : AcceptStart(c, n)
    BY <1>4, PrefixSelf DEF IndInv, TypeOK, AcceptStart, daemonVars, SurvivalAction
  <1>5. CASE \E c \in Conns : AcceptNeedMore(c)
    BY <1>5, PrefixSelf DEF IndInv, TypeOK, AcceptNeedMore, daemonVars, SurvivalAction
  <1>17. CASE \E c \in Conns : AcceptAbandon(c)
    BY <1>17, PrefixSelf DEF IndInv, TypeOK, AcceptAbandon, daemonVars, SurvivalAction
  <1>6. CASE \E c \in Conns, k \in 1..MaxIn : AcceptCommit(c, k)
    <2> PICK c \in Conns, k \in 1..MaxIn : AcceptCommit(c, k)
      BY <1>6
    <2>1. execing' = execing /\ engineAlive' = engineAlive /\ rxBuf' = rxBuf /\ txBuf' = txBuf
      BY DEF AcceptCommit
    <2> QED
      BY <2>1, PrefixSelf DEF IndInv, TypeOK, SurvivalAction
  <1>7. CASE \E c \in Conns, b \in Bytes : HandlerRespond(c, b)
    <2> PICK c \in Conns, b \in Bytes : HandlerRespond(c, b)
      BY <1>7
    <2>1. IsPrefix(txBuf[c], Append(txBuf[c], b))
      BY PrefixAppend DEF IndInv, TypeOK
    <2>2. /\ execing' = execing /\ engineAlive' = engineAlive /\ rxBuf' = rxBuf
          /\ txBuf' = [txBuf EXCEPT ![c] = Append(txBuf[c], b)]
      BY DEF HandlerRespond, engineVars
    <2> QED
      BY <2>1, <2>2, PrefixSelf DEF IndInv, TypeOK, SurvivalAction
  <1>8. CASE \E c \in Conns, k \in 1..MaxOut : SocketWrite(c, k)
    BY <1>8, PrefixSelf DEF IndInv, TypeOK, SocketWrite, engineVars, SurvivalAction
  <1>9. CASE \E c \in Conns : WriteError(c)
    BY <1>9, PrefixSelf DEF IndInv, TypeOK, WriteError, SurvivalAction
  <1>10. CASE \E c \in Conns : CloseConn(c)
    BY <1>10, PrefixSelf DEF IndInv, TypeOK, CloseConn, SurvivalAction
  <1>11. CASE DaemonExecStart \/ DaemonExecFinish \/ DaemonExecCancel \/ LoseEngine \/ RestartEngine
    BY <1>11, PrefixSelf DEF IndInv, TypeOK, DaemonExecStart, DaemonExecFinish, DaemonExecCancel,
                             LoseEngine, RestartEngine, daemonVars, engineVars, SurvivalAction
  <1>12. CASE \E c \in Conns : HazardStaleAcceptCommit(c)
    BY <1>12 DEF HazardStaleAcceptCommit
  <1>13. CASE UNCHANGED vars
    BY <1>13, PrefixSelf DEF IndInv, TypeOK, vars, SurvivalAction
  <1>14. CASE (\E l \in Listeners : Take(l) \/ Untake(l)) \/ StopIntake \/ ResumeIntake
    BY <1>14, PrefixSelf DEF IndInv, TypeOK, Take, Untake, StopIntake, ResumeIntake,
                             engineVars, SurvivalAction
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13,
       <1>14, <1>17 DEF Next

THEOREM Survival == Spec => C3_Survival
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. []IndInv /\ [][Next]_vars => [][SurvivalAction]_vars
    BY NextSurvival, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF C3_Survival
=============================================================================
