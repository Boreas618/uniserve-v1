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
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv, vars

LEMMA StepTake ==
  ASSUME IndInv, NEW l \in Listeners, Take(l)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
         C4_HandoverHoldsTaken, FlightInv, Take, engineVars

LEMMA StepUntake ==
  ASSUME IndInv, NEW l \in Listeners, Untake(l)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
         C4_HandoverHoldsTaken, FlightInv, Untake, engineVars

LEMMA StepIntake ==
  ASSUME IndInv, StopIntake \/ ResumeIntake
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept,
         C4_HandoverHoldsTaken, FlightInv, StopIntake, ResumeIntake, engineVars

LEMMA StepAccept ==
  ASSUME IndInv, NEW l \in Listeners, NEW c \in Conns, Accept(l, c)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         Accept, ConnStates, engineVars

LEMMA StepConnect ==
  ASSUME IndInv, Connect
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         Connect, engineVars

LEMMA StepEstablish ==
  ASSUME IndInv, NEW c \in Conns, Establish(c)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         Establish, ConnStates, engineVars

LEMMA StepDialFailed ==
  ASSUME IndInv, DialFailed
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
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
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>9 DEF IndInv

LEMMA StepAcceptStart ==
  ASSUME IndInv, NEW c \in Conns, NEW n \in 1..MaxIn, AcceptStart(c, n)
  PROVE  IndInv'
  <1>1. MakeFlight(engineGen, rxOff[c], n) \in FlightRecs
    BY DEF IndInv, TypeOK, MakeFlight, FlightRecs
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, AcceptStart, daemonVars
  <1>3. C1_InboundOrder' /\ C2_OutboundOrder' /\ C3_ListenersKept'
    BY DEF IndInv, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, AcceptStart, daemonVars
  <1>4. FlightInv'
    BY DEF IndInv, TypeOK, FlightInv, AcceptStart, MakeFlight, daemonVars
  <1>9. C4_HandoverHoldsTaken'
    BY DEF IndInv, C4_HandoverHoldsTaken, AcceptStart, engineVars, daemonVars
  <1> QED
    BY <1>2, <1>3, <1>4, <1>9 DEF IndInv

LEMMA StepAcceptNeedMore ==
  ASSUME IndInv, NEW c \in Conns, AcceptNeedMore(c)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         AcceptNeedMore, NoFlight, FlightRecs, daemonVars

LEMMA StepAcceptCommit ==
  ASSUME IndInv, NEW c \in Conns, AcceptCommit(c)
  PROVE  IndInv'
  <1> DEFINE off == acceptFlight[c].off
             n == acceptFlight[c].len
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
    BY DEF AcceptCommit
  <1>3. TypeOK'
    BY <1>1, <1>2, <1>8, <1>10 DEF IndInv, TypeOK, NoFlight, FlightRecs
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
    BY DEF IndInv, TypeOK, FlightInv, AcceptCommit, NoFlight
  <1>9. C4_HandoverHoldsTaken'
    BY DEF IndInv, C4_HandoverHoldsTaken, AcceptCommit, engineVars, daemonVars
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>9 DEF IndInv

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
  <1> QED
    BY <1>2, <1>3, <1>4, <1>9 DEF IndInv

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
  <1> QED
    BY <1>3, <1>4, <1>5, <1>9 DEF IndInv

LEMMA StepWriteError ==
  ASSUME IndInv, NEW c \in Conns, WriteError(c)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         WriteError, ConnStates, NoFlight, FlightRecs

LEMMA StepCloseConn ==
  ASSUME IndInv, NEW c \in Conns, CloseConn(c)
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         CloseConn, ConnStates, NoFlight, FlightRecs

LEMMA StepDaemonExecStart ==
  ASSUME IndInv, DaemonExecStart
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         DaemonExecStart, engineVars

LEMMA StepDaemonExecFinish ==
  ASSUME IndInv, DaemonExecFinish
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         DaemonExecFinish, engineVars

LEMMA StepDaemonExecCancel ==
  ASSUME IndInv, DaemonExecCancel
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         DaemonExecCancel, engineVars

LEMMA StepLoseEngine ==
  ASSUME IndInv, LoseEngine
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
         LoseEngine, daemonVars, NoFlight, FlightRecs

LEMMA StepRestartEngine ==
  ASSUME IndInv, RestartEngine
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, C1_InboundOrder, C2_OutboundOrder, C3_ListenersKept, C4_HandoverHoldsTaken, FlightInv,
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
  <1>6. CASE \E c \in Conns : AcceptCommit(c)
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
       <1>14, <1>15, <1>16 DEF Next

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
  <1>6. CASE \E c \in Conns : AcceptCommit(c)
    <2> PICK c \in Conns : AcceptCommit(c)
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
       <1>14 DEF Next

THEOREM Survival == Spec => C3_Survival
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. [](IndInv /\ [Next]_vars) => [][SurvivalAction]_vars
    BY NextSurvival, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF C3_Survival
=============================================================================
