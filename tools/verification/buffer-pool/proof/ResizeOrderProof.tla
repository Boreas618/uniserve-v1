------------------------- MODULE ResizeOrderProof --------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `ResizeOrder` (`pages.rs::resize` +     *)
(* `machine.rs::next`):                                                    *)
(*     Spec => []ResizeBeforeUpcall                                        *)
(* under `Design` (`Hazards = {}`) and arbitrary `MaxSize \in Nat` (>= 1)  *)
(* and `Demands`.                                                          *)
(***************************************************************************)
EXTENDS ResizeOrderProps, SequenceTheorems, TLAPS

ASSUME ResizeAssumptions ==
    /\ Hazards = {}
    /\ MaxSize \in Nat
    /\ MaxSize >= 1
    /\ "none" \notin Demands

LEMMA AllMsgsTag ==
  \A m \in AllMsgs :
    /\ m.t \in {"resized", "upcall"}
    /\ m.size \in 0..MaxSize
  BY DEF AllMsgs

LEMMA SizeAfterPrefix ==
  ASSUME NEW initSz \in 0..MaxSize,
         NEW q1 \in Seq(AllMsgs), NEW q2 \in Seq(AllMsgs),
         NEW k \in 0..Len(q1), k <= Len(q2),
         NEW s \in 0..MaxSize,
         \A j \in 1..k : q1[j] = q2[j],
         SizeAfter(initSz, q1, k, s)
  PROVE  SizeAfter(initSz, q2, k, s)
  BY DEF SizeAfter

LEMMA SizeAfterTail ==
  ASSUME NEW initSz \in 0..MaxSize,
         NEW q \in Seq(AllMsgs), q # <<>>,
         NEW k \in 0..Len(Tail(q)),
         NEW s \in 0..MaxSize,
         SizeAfter(initSz, q, k + 1, s)
  PROVE  LET nextSz == IF Head(q).t = "resized" THEN Head(q).size ELSE initSz
         IN  SizeAfter(nextSz, Tail(q), k, s)
  <1> DEFINE nextSz == IF Head(q).t = "resized" THEN Head(q).size ELSE initSz
  <1>0. Len(q) \in Nat /\ Len(q) >= 1 /\ Tail(q) \in Seq(AllMsgs) /\ Len(Tail(q)) = Len(q) - 1
        /\ Head(q) = q[1] /\ \A j \in 1..Len(Tail(q)) : Tail(q)[j] = q[j + 1]
    BY HeadTailProperties, LenProperties
  <1>1. CASE (\A j \in 1..(k + 1) : q[j].t # "resized") /\ s = initSz
    <2>1. Head(q).t # "resized" /\ nextSz = initSz BY <1>0, <1>1 DEF nextSz
    <2>2. \A j \in 1..k : Tail(q)[j].t # "resized" BY <1>0, <1>1
    <2> QED BY <1>1, <2>1, <2>2 DEF SizeAfter
  <1>2. CASE \E j \in 1..(k + 1) :
               q[j].t = "resized" /\ q[j].size = s /\ \A r \in (j + 1)..(k + 1) : q[r].t # "resized"
    <2> PICK j \in 1..(k + 1) :
          q[j].t = "resized" /\ q[j].size = s /\ \A r \in (j + 1)..(k + 1) : q[r].t # "resized"
      BY <1>2
    <2>1. CASE j = 1
      <3>1. nextSz = s BY <1>0, <2>1 DEF nextSz
      <3>2. \A m \in 1..k : Tail(q)[m].t # "resized"
        <4> SUFFICES ASSUME NEW m \in 1..k PROVE Tail(q)[m].t # "resized" OBVIOUS
        <4>1. m + 1 \in 2..(k + 1) /\ Tail(q)[m] = q[m + 1] BY <1>0
        <4> QED BY <2>1, <4>1
      <3> QED BY <3>1, <3>2 DEF SizeAfter
    <2>2. CASE j > 1
      <3>1. j - 1 \in 1..k /\ Tail(q)[j - 1] = q[j] BY <1>0, <2>2
      <3>2. \A r \in ((j - 1) + 1)..k : Tail(q)[r].t # "resized"
        <4> SUFFICES ASSUME NEW r \in j..k PROVE Tail(q)[r].t # "resized" OBVIOUS
        <4>1. r + 1 \in (j + 1)..(k + 1) /\ Tail(q)[r] = q[r + 1] BY <1>0
        <4> QED BY <4>1
      <3> QED BY <3>1, <3>2 DEF SizeAfter
    <2> QED BY <2>1, <2>2
  <1> QED BY <1>1, <1>2 DEF SizeAfter

THEOREM InitInv == Init => ResizeOrderInv
  BY ResizeAssumptions, EmptySeq
  DEF Init, ResizeOrderInv, TypeOK, ResizeBeforeUpcall, SizeAfter

THEOREM StepInv == ResizeOrderInv /\ [Next]_vars => ResizeOrderInv'
  <1> SUFFICES ASSUME ResizeOrderInv, [Next]_vars PROVE ResizeOrderInv' OBVIOUS
  <1>1. CASE UNCHANGED vars
    BY <1>1 DEF vars, ResizeOrderInv, TypeOK, ResizeBeforeUpcall, SizeAfter
  <1>2. CASE \E d \in Demands : ParkDemand(d)
    BY <1>2 DEF ParkDemand, ResizeOrderInv, TypeOK, ResizeBeforeUpcall, SizeAfter
  <1>3. CASE \E n \in 1..MaxSize : ResizeGrow(n)
    <2> PICK n \in 1..MaxSize : ResizeGrow(n) BY <1>3
    <2>1. ~On("UpcallBeforeResized") BY ResizeAssumptions DEF On
    <2>2. ResizedMsg(n) \in AllMsgs BY ResizeAssumptions DEF AllMsgs, ResizedMsg
    <2>3. Len(outQ) \in Nat /\ outQ' \in Seq(AllMsgs) /\ Len(outQ') = Len(outQ) + 1
          /\ (\A j \in 1..Len(outQ) : outQ'[j] = outQ[j])
          /\ outQ'[Len(outQ) + 1] = ResizedMsg(n)
          /\ ~deferredResized'
      BY <2>1, <2>2, AppendProperties, LenProperties DEF ResizeGrow, ResizeOrderInv, TypeOK
    <2>4. TypeOK' BY <2>3, ResizeAssumptions DEF ResizeGrow, ResizeOrderInv, TypeOK
    <2>5. \A i \in 1..Len(outQ') :
            outQ'[i].t = "upcall" =>
               \E s \in 0..MaxSize : SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
      <3> SUFFICES ASSUME NEW i \in 1..Len(outQ'), outQ'[i].t = "upcall"
                   PROVE  \E s \in 0..MaxSize :
                            SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
        OBVIOUS
      <3>1. i <= Len(outQ) BY <2>3 DEF ResizedMsg
      <3>2. outQ[i] = outQ'[i] BY <2>3, <3>1
      <3>3. PICK s \in 0..MaxSize :
              SizeAfter(allocatorSize, outQ, i - 1, s) /\ s >= outQ[i].size
        BY <3>1, <3>2 DEF ResizeOrderInv, ResizeBeforeUpcall
      <3>4. SizeAfter(allocatorSize, outQ', i - 1, s)
        BY <2>3, <3>1, <3>3, SizeAfterPrefix DEF ResizeOrderInv, TypeOK
      <3> QED BY <3>2, <3>3, <3>4 DEF ResizeGrow
    <2>6. SizeAfter(allocatorSize', outQ', Len(outQ'), poolSize')
      BY <2>3 DEF ResizeGrow, ResizedMsg, SizeAfter
    <2> QED BY <2>3, <2>4, <2>5, <2>6 DEF ResizeGrow, ResizeOrderInv, ResizeBeforeUpcall
  <1>4. CASE \E d \in Demands : EmitRetry(d)
    <2> PICK d \in Demands : EmitRetry(d) BY <1>4
    <2>1. UpcallMsg(d, poolSize) \in AllMsgs
      BY DEF AllMsgs, UpcallMsg, ResizeOrderInv, TypeOK
    <2>2. Len(outQ) \in Nat /\ outQ' \in Seq(AllMsgs) /\ Len(outQ') = Len(outQ) + 1
          /\ (\A j \in 1..Len(outQ) : outQ'[j] = outQ[j])
          /\ outQ'[Len(outQ) + 1] = UpcallMsg(d, poolSize)
      BY <2>1, AppendProperties, LenProperties DEF EmitRetry, ResizeOrderInv, TypeOK
    <2>3. TypeOK' BY <2>2 DEF EmitRetry, ResizeOrderInv, TypeOK
    <2>4. \A i \in 1..Len(outQ') :
            outQ'[i].t = "upcall" =>
               \E s \in 0..MaxSize : SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
      <3> SUFFICES ASSUME NEW i \in 1..Len(outQ'), outQ'[i].t = "upcall"
                   PROVE  \E s \in 0..MaxSize :
                            SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
        OBVIOUS
      <3>1. CASE i <= Len(outQ)
        <4>1. outQ[i] = outQ'[i] BY <2>2, <3>1
        <4>2. PICK s \in 0..MaxSize :
                SizeAfter(allocatorSize, outQ, i - 1, s) /\ s >= outQ[i].size
          BY <3>1, <4>1 DEF ResizeOrderInv, ResizeBeforeUpcall
        <4>3. SizeAfter(allocatorSize, outQ', i - 1, s)
          BY <2>2, <3>1, <4>2, SizeAfterPrefix DEF ResizeOrderInv, TypeOK
        <4> QED BY <4>1, <4>2, <4>3 DEF EmitRetry
      <3>2. CASE i = Len(outQ) + 1
        <4>1. SizeAfter(allocatorSize, outQ', Len(outQ), poolSize)
          BY <2>2, SizeAfterPrefix DEF ResizeOrderInv, TypeOK
        <4>2. outQ'[i].size = poolSize BY <2>2, <3>2 DEF UpcallMsg
        <4> QED BY <2>2, <3>2, <4>1, <4>2 DEF EmitRetry, ResizeOrderInv, TypeOK
      <3> QED BY <2>2, <3>1, <3>2
    <2>5. SizeAfter(allocatorSize', outQ', Len(outQ'), poolSize')
      <3>1. SizeAfter(allocatorSize, outQ', Len(outQ), poolSize)
        BY <2>2, SizeAfterPrefix DEF ResizeOrderInv, TypeOK
      <3>2. outQ'[Len(outQ) + 1].t # "resized" BY <2>2 DEF UpcallMsg
      <3> QED BY <2>2, <3>1, <3>2 DEF EmitRetry, SizeAfter
    <2> QED BY <2>3, <2>4, <2>5 DEF EmitRetry, ResizeOrderInv, ResizeBeforeUpcall
  <1>5. CASE FlushDeferredResized
    BY <1>5 DEF FlushDeferredResized, ResizeOrderInv
  <1>6. CASE \E n \in 1..MaxSize : ResizeGrowQuiet(n)
    <2> PICK n \in 1..MaxSize : ResizeGrowQuiet(n) BY <1>6
    <2>1. ResizedMsg(n) \in AllMsgs BY ResizeAssumptions DEF AllMsgs, ResizedMsg
    <2>2. Len(outQ) \in Nat /\ outQ' \in Seq(AllMsgs) /\ Len(outQ') = Len(outQ) + 1
          /\ (\A j \in 1..Len(outQ) : outQ'[j] = outQ[j])
          /\ outQ'[Len(outQ) + 1] = ResizedMsg(n)
      BY <2>1, AppendProperties, LenProperties DEF ResizeGrowQuiet, ResizeOrderInv, TypeOK
    <2>3. TypeOK' BY <2>2, ResizeAssumptions DEF ResizeGrowQuiet, ResizeOrderInv, TypeOK
    <2>4. \A i \in 1..Len(outQ') :
            outQ'[i].t = "upcall" =>
               \E s \in 0..MaxSize : SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
      <3> SUFFICES ASSUME NEW i \in 1..Len(outQ'), outQ'[i].t = "upcall"
                   PROVE  \E s \in 0..MaxSize :
                            SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
        OBVIOUS
      <3>1. i <= Len(outQ) BY <2>2 DEF ResizedMsg
      <3>2. outQ[i] = outQ'[i] BY <2>2, <3>1
      <3>3. PICK s \in 0..MaxSize :
              SizeAfter(allocatorSize, outQ, i - 1, s) /\ s >= outQ[i].size
        BY <3>1, <3>2 DEF ResizeOrderInv, ResizeBeforeUpcall
      <3>4. SizeAfter(allocatorSize, outQ', i - 1, s)
        BY <2>2, <3>1, <3>3, SizeAfterPrefix DEF ResizeOrderInv, TypeOK
      <3> QED BY <3>2, <3>3, <3>4 DEF ResizeGrowQuiet
    <2>5. SizeAfter(allocatorSize', outQ', Len(outQ'), poolSize')
      BY <2>2 DEF ResizeGrowQuiet, ResizedMsg, SizeAfter
    <2> QED BY <2>3, <2>4, <2>5 DEF ResizeGrowQuiet, ResizeOrderInv, ResizeBeforeUpcall
  <1>7. CASE \E n \in 0..MaxSize : ResizeShrink(n)
    <2> PICK n \in 0..MaxSize : ResizeShrink(n) BY <1>7
    <2>1. ResizedMsg(n) \in AllMsgs BY ResizeAssumptions DEF AllMsgs, ResizedMsg
    <2>2. outQ' = <<ResizedMsg(n)>> /\ outQ' \in Seq(AllMsgs) /\ Len(outQ') = 1
          /\ outQ'[1] = ResizedMsg(n)
      BY <2>1, AppendProperties DEF ResizeShrink
    <2>3. TypeOK' BY <2>2, ResizeAssumptions DEF ResizeShrink, ResizeOrderInv, TypeOK
    <2>4. ResizeBeforeUpcall'
      BY <2>2 DEF ResizeShrink, ResizeOrderInv, ResizeBeforeUpcall, ResizedMsg
    <2>5. SizeAfter(allocatorSize', outQ', Len(outQ'), poolSize')
      BY <2>2 DEF ResizeShrink, ResizedMsg, SizeAfter
    <2> QED BY <2>3, <2>4, <2>5 DEF ResizeShrink, ResizeOrderInv
  <1>8. CASE Deliver
    <2>1. Head(outQ) \in AllMsgs /\ Tail(outQ) \in Seq(AllMsgs)
          /\ Len(outQ) \in Nat /\ Len(outQ) >= 1 /\ Len(Tail(outQ)) = Len(outQ) - 1
          /\ Head(outQ) = outQ[1] /\ \A j \in 1..Len(Tail(outQ)) : Tail(outQ)[j] = outQ[j + 1]
      BY <1>8, HeadTailProperties, LenProperties DEF Deliver, ResizeOrderInv, TypeOK
    <2>2. allocatorSize' = IF Head(outQ).t = "resized" THEN Head(outQ).size ELSE allocatorSize
      BY <1>8 DEF Deliver
    <2>3. TypeOK'
      BY <1>8, <2>1, <2>2, AllMsgsTag DEF Deliver, ResizeOrderInv, TypeOK
    <2>4. ~sawUpcallBeforeResized'
      <3>1. CASE Head(outQ).t = "resized"
        BY <1>8, <3>1 DEF Deliver, ResizeOrderInv, ResizeBeforeUpcall
      <3>2. CASE Head(outQ).t # "resized"
        <4>1. outQ[1].t = "upcall" /\ outQ[1].size \in 0..MaxSize BY <2>1, <3>2, AllMsgsTag
        <4>2. PICK s \in 0..MaxSize :
                SizeAfter(allocatorSize, outQ, 0, s) /\ s >= outQ[1].size
          BY <2>1, <4>1 DEF ResizeOrderInv, ResizeBeforeUpcall
        <4>3. s = allocatorSize BY <4>2 DEF SizeAfter
        <4>4. ~(allocatorSize < outQ[1].size) BY <4>1, <4>2, <4>3 DEF ResizeOrderInv, TypeOK
        <4> QED BY <1>8, <2>1, <3>2, <4>4 DEF Deliver, ResizeOrderInv, ResizeBeforeUpcall
      <3> QED BY <3>1, <3>2
    <2>5. \A i \in 1..Len(outQ') :
            outQ'[i].t = "upcall" =>
               \E s \in 0..MaxSize : SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
      <3> SUFFICES ASSUME NEW i \in 1..Len(outQ'), outQ'[i].t = "upcall"
                   PROVE  \E s \in 0..MaxSize :
                            SizeAfter(allocatorSize', outQ', i - 1, s) /\ s >= outQ'[i].size
        OBVIOUS
      <3>1. i - 1 \in 0..Len(Tail(outQ)) /\ i + 1 \in 1..Len(outQ) /\ outQ'[i] = outQ[i + 1]
        BY <1>8, <2>1 DEF Deliver
      <3>2. PICK s \in 0..MaxSize :
              SizeAfter(allocatorSize, outQ, i, s) /\ s >= outQ[i + 1].size
        BY <3>1 DEF ResizeOrderInv, ResizeBeforeUpcall
      <3>3. SizeAfter(allocatorSize', Tail(outQ), i - 1, s)
        BY <1>8, <2>1, <2>2, <3>1, <3>2, SizeAfterTail DEF Deliver, ResizeOrderInv, TypeOK
      <3> QED BY <1>8, <3>1, <3>2, <3>3 DEF Deliver
    <2>6. SizeAfter(allocatorSize', outQ', Len(outQ'), poolSize')
      <3>1. Len(Tail(outQ)) \in 0..Len(Tail(outQ)) /\ Len(Tail(outQ)) + 1 = Len(outQ)
        BY <2>1
      <3>2. SizeAfter(allocatorSize', Tail(outQ), Len(Tail(outQ)), poolSize)
        BY <1>8, <2>1, <2>2, <3>1, SizeAfterTail DEF Deliver, ResizeOrderInv, TypeOK
      <3> QED BY <1>8, <3>2 DEF Deliver
    <2> QED BY <1>8, <2>3, <2>4, <2>5, <2>6 DEF Deliver, ResizeOrderInv, ResizeBeforeUpcall
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF Next

THEOREM ResizeOrderSafe == Spec => []ResizeBeforeUpcall
  <1>1. Spec => []ResizeOrderInv BY InitInv, StepInv, PTL DEF Spec
  <1>2. ResizeOrderInv => ResizeBeforeUpcall BY DEF ResizeOrderInv
  <1> QED BY <1>1, <1>2, PTL

=============================================================================
