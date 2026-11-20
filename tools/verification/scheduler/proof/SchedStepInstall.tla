-------------------------- MODULE SchedStepInstall --------------------------
(***************************************************************************)
(* Stages 7 and 8 of `Step`: `Install` (restoring `StaleInvAt`),           *)
(* `Reoffer` (host store re-offers), `PostAll` (posting held requests      *)
(* into `sq`/`out`), and the complete `StepStep` theorem.                  *)
(***************************************************************************)
EXTENDS SchedStepChoose

-----------------------------------------------------------------------------
(* Sequence helpers for `Install`, `Reoffer`, and `PostAll`.               *)

LEMMA FilterNoVictims ==
  ASSUME NEW q \in Seq(AllReqs), \A i \in 2..Len(q) : q[i].t # "victims"
  PROVE  FilterSeq(q, LAMBDA y : y.t # "victims") =
           IF q # <<>> /\ q[1].t = "victims" THEN Tail(q) ELSE q
  <1> DEFINE T(y) == y.t # "victims"
             StepF(acc, i) == IF T(q[i]) THEN Append(acc, q[i]) ELSE acc
             drop1 == q # <<>> /\ q[1].t = "victims"
             Q(k) == k <= Len(q) =>
               Fold(k, <<>>, StepF) = IF drop1 THEN SubSeq(q, 2, k) ELSE SubSeq(q, 1, k)
  <1>1. Len(q) \in Nat BY LenProperties
  <1>2. Q(0)
    <2>1. Fold(0, <<>>, StepF) = <<>> BY ONLY FoldZero, Isa
    <2>2. SubSeq(q, 2, 0) = <<>> /\ SubSeq(q, 1, 0) = <<>> BY ONLY SubSeqEmpty
    <2> QED BY ONLY <2>1, <2>2, Isa DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(q)
                 PROVE  Fold(k + 1, <<>>, StepF) =
                          IF drop1 THEN SubSeq(q, 2, k + 1) ELSE SubSeq(q, 1, k + 1)
      BY Zenon DEF Q
    <2> DEFINE v == Fold(k, <<>>, StepF)
               v1 == Fold(k + 1, <<>>, StepF)
    <2>0. k <= Len(q) /\ k + 1 \in 1..Len(q) /\ q[k + 1] \in AllReqs
      BY ONLY <1>1, q \in Seq(AllReqs), k \in Nat, k + 1 <= Len(q), ElementOfSeq
    <2>a. v1 = StepF(v, k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep, Isa
    <2>1. v = IF drop1 THEN SubSeq(q, 2, k) ELSE SubSeq(q, 1, k)
      BY ONLY <2>0, Q(k), Isa DEF Q
    <2>b. HIDE DEF StepF, v, v1, Q
    <2>2. CASE k = 0
      <3>1. v = <<>> BY ONLY <2>1, <2>2, SubSeqEmpty
      <3>2. CASE drop1
        <4>1. v1 = <<>> BY ONLY <2>a, <2>2, <3>1, <3>2 DEF StepF, T
        <4>2. SubSeq(q, 2, 1) = <<>> BY ONLY SubSeqEmpty
        <4> QED BY ONLY <2>2, <3>2, <4>1, <4>2 DEF v1
      <3>3. CASE ~drop1
        <4>1. q # <<>> /\ T(q[1]) BY ONLY <1>1, <2>0, <2>2, <3>3, EmptySeq DEF T
        <4>2. v1 = <<q[1]>> BY ONLY <2>a, <2>2, <3>1, <4>1, EmptySeq, AppendProperties DEF StepF
        <4>3. SubSeq(q, 1, 1) = <<q[1]>>
          <5>1. 1 \in Int /\ 1 >= 1 /\ 1 <= Len(q) /\ 1 <= 1 /\ 1 - 1 + 1 = 1 /\ 1 + 1 - 1 = 1
            BY ONLY <1>1, <2>0, <2>2
          <5>2. SubSeq(q, 1, 1) \in Seq(AllReqs) /\ Len(SubSeq(q, 1, 1)) = 1 /\ SubSeq(q, 1, 1)[1] = q[1]
            BY ONLY q \in Seq(AllReqs), <5>1, SubSeqProp
          <5>3. <<q[1]>> \in Seq(AllReqs) /\ Len(<<q[1]>>) = 1 /\ <<q[1]>>[1] = q[1]
            BY ONLY <2>0, <2>2, EmptySeq, AppendProperties
          <5> QED BY ONLY <5>2, <5>3, SeqEqual
        <4> QED BY ONLY <2>2, <3>3, <4>2, <4>3 DEF v1
      <3> QED BY ONLY <3>2, <3>3
    <2>3. CASE k >= 1
      <3>1. T(q[k + 1]) BY ONLY <1>1, <2>0, <2>3, k \in Nat, \A i \in 2..Len(q) : q[i].t # "victims" DEF T
      <3>2. v1 = Append(v, q[k + 1]) BY ONLY <2>a, <3>1 DEF StepF
      <3>3. CASE drop1
        <4>1. Append(SubSeq(q, 2, k), q[k + 1]) = SubSeq(q, 2, k + 1)
          <5>1. SubSeq(q, 2, k) \in Seq(AllReqs) /\ Len(SubSeq(q, 2, k)) = k - 1
                /\ \A j \in 1..(k - 1) : SubSeq(q, 2, k)[j] = q[1 + j]
            <6>1. CASE k = 1 BY ONLY <1>1, <6>1, SubSeqEmpty, EmptySeq
            <6>2. CASE k >= 2
              <7>1. 2 \in Int /\ k \in Int /\ 2 >= 1 /\ k <= Len(q)
                    /\ 2 <= k /\ k - 2 + 1 = k - 1 /\ \A j \in 1..(k - 1) : 2 + j - 1 = 1 + j
                BY ONLY <1>1, <2>0, <6>2, k \in Nat
              <7> QED BY ONLY q \in Seq(AllReqs), <7>1, SubSeqProp
            <6> QED BY ONLY <2>3, <6>1, <6>2, k \in Nat
          <5>2. SubSeq(q, 2, k + 1) \in Seq(AllReqs) /\ Len(SubSeq(q, 2, k + 1)) = k
                /\ \A j \in 1..k : SubSeq(q, 2, k + 1)[j] = q[1 + j]
            <6>1. 2 \in Int /\ k + 1 \in Int /\ 2 >= 1 /\ k + 1 <= Len(q)
                  /\ 2 <= k + 1 /\ (k + 1) - 2 + 1 = k /\ \A j \in 1..k : 2 + j - 1 = 1 + j
              BY ONLY <1>1, <2>0, <2>3, k \in Nat, k + 1 <= Len(q)
            <6> QED BY ONLY q \in Seq(AllReqs), <6>1, SubSeqProp
          <5>3a. Append(SubSeq(q, 2, k), q[k + 1]) \in Seq(AllReqs)
                 /\ Len(Append(SubSeq(q, 2, k), q[k + 1])) = (k - 1) + 1
                 /\ (\A j \in 1..(k - 1) : Append(SubSeq(q, 2, k), q[k + 1])[j] = SubSeq(q, 2, k)[j])
                 /\ Append(SubSeq(q, 2, k), q[k + 1])[(k - 1) + 1] = q[k + 1]
            BY ONLY <2>0, <2>3, <5>1, k \in Nat, AppendProperties
          <5>3. Append(SubSeq(q, 2, k), q[k + 1]) \in Seq(AllReqs)
                /\ Len(Append(SubSeq(q, 2, k), q[k + 1])) = k
                /\ \A j \in 1..k : Append(SubSeq(q, 2, k), q[k + 1])[j] = q[1 + j]
            BY ONLY <2>3, <5>1, <5>3a, k \in Nat
          <5> QED BY ONLY <5>2, <5>3, SeqEqual
        <4> QED BY ONLY <2>1, <3>2, <3>3, <4>1 DEF v1
      <3>4. CASE ~drop1
        <4>1. Append(SubSeq(q, 1, k), q[k + 1]) = SubSeq(q, 1, k + 1)
          <5>1. 1 \in Int /\ k \in Int /\ 1 >= 1 /\ k <= Len(q)
                /\ 1 <= k /\ k - 1 + 1 = k /\ \A j \in 1..k : 1 + j - 1 = j
            BY ONLY <1>1, <2>0, <2>3, k \in Nat
          <5>2. 1 \in Int /\ k + 1 \in Int /\ 1 >= 1 /\ k + 1 <= Len(q)
                /\ 1 <= k + 1 /\ (k + 1) - 1 + 1 = k + 1 /\ \A j \in 1..(k + 1) : 1 + j - 1 = j
            BY ONLY <1>1, <2>0, <2>3, k \in Nat, k + 1 <= Len(q)
          <5>3. SubSeq(q, 1, k) \in Seq(AllReqs) /\ Len(SubSeq(q, 1, k)) = k
                /\ \A j \in 1..k : SubSeq(q, 1, k)[j] = q[j]
            BY ONLY q \in Seq(AllReqs), <5>1, SubSeqProp
          <5>4. SubSeq(q, 1, k + 1) \in Seq(AllReqs) /\ Len(SubSeq(q, 1, k + 1)) = k + 1
                /\ \A j \in 1..(k + 1) : SubSeq(q, 1, k + 1)[j] = q[j]
            BY ONLY q \in Seq(AllReqs), <5>2, SubSeqProp
          <5>5a. Append(SubSeq(q, 1, k), q[k + 1]) \in Seq(AllReqs)
                 /\ Len(Append(SubSeq(q, 1, k), q[k + 1])) = k + 1
                 /\ (\A j \in 1..k : Append(SubSeq(q, 1, k), q[k + 1])[j] = SubSeq(q, 1, k)[j])
                 /\ Append(SubSeq(q, 1, k), q[k + 1])[k + 1] = q[k + 1]
            BY ONLY <2>0, <2>3, <5>3, k \in Nat, AppendProperties
          <5>5. Append(SubSeq(q, 1, k), q[k + 1]) \in Seq(AllReqs)
                /\ Len(Append(SubSeq(q, 1, k), q[k + 1])) = k + 1
                /\ \A j \in 1..(k + 1) : Append(SubSeq(q, 1, k), q[k + 1])[j] = q[j]
            BY ONLY <2>3, <5>3, <5>5a, k \in Nat
          <5> QED BY ONLY <5>4, <5>5, SeqEqual
        <4> QED BY ONLY <2>1, <3>2, <3>4, <4>1 DEF v1
      <3> QED BY ONLY <3>3, <3>4
    <2> QED BY ONLY <2>2, <2>3, k \in Nat
  <1>4. HIDE DEF Q
  <1>5. \A k \in Nat : Q(k) BY ONLY <1>2, <1>3, NatInduction, Isa
  <1>6. Fold(Len(q), <<>>, StepF) = FilterSeq(q, T)
    <2>1. \A i \in 1..Len(q) : \A acc : StepF(acc, i) = IF T(q[i]) THEN Append(acc, q[i]) ELSE acc
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF FilterSeq
  <1>7. drop1 => SubSeq(q, 2, Len(q)) = Tail(q)
    <2> SUFFICES ASSUME drop1 PROVE SubSeq(q, 2, Len(q)) = Tail(q) OBVIOUS
    <2>1. Len(q) >= 1 /\ Tail(q) \in Seq(AllReqs) /\ Len(Tail(q)) = Len(q) - 1
          /\ \A j \in 1..(Len(q) - 1) : Tail(q)[j] = q[j + 1]
      BY ONLY <1>1, q \in Seq(AllReqs), drop1, HeadTailProperties
    <2>2. CASE Len(q) = 1 BY ONLY <2>1, <2>2, SubSeqEmpty, EmptySeq, SeqEqual
    <2>3. CASE Len(q) >= 2
      <3>1. 2 \in Int /\ Len(q) \in Int /\ 2 >= 1 /\ Len(q) <= Len(q)
            /\ 2 <= Len(q) /\ Len(q) - 2 + 1 = Len(q) - 1 /\ \A j \in 1..(Len(q) - 1) : 2 + j - 1 = j + 1
        BY ONLY <1>1, <2>3
      <3> QED BY ONLY q \in Seq(AllReqs), <1>1, <2>1, <3>1, SubSeqProp, SeqEqual
    <2> QED BY ONLY <1>1, <2>1, <2>2, <2>3
  <1>8. SubSeq(q, 1, Len(q)) = q BY ONLY q \in Seq(AllReqs), SubSeqFull
  <1>9. HIDE DEF StepF
  <1>10. FilterSeq(q, T) = FilterSeq(q, LAMBDA y : y.t # "victims") BY ONLY Isa DEF T
  <1>11. Q(Len(q)) BY ONLY <1>1, <1>5, Zenon
  <1>12. Fold(Len(q), <<>>, StepF) = IF drop1 THEN SubSeq(q, 2, Len(q)) ELSE SubSeq(q, 1, Len(q))
    <2>1. Len(q) <= Len(q) BY ONLY <1>1
    <2> QED BY ONLY <1>11, <2>1, Zenon DEF Q
  <1> QED BY ONLY <1>6, <1>7, <1>8, <1>10, <1>12, Zenon DEF drop1

LEMMA LastVictimsNoVictims ==
  ASSUME NEW q \in Seq(AllReqs), NEW init, \A i \in 1..Len(q) : q[i].t # "victims"
  PROVE  LastVictims(init, q) = init
  <1> DEFINE P(s0) == (\A i \in 1..Len(s0) : s0[i].t # "victims") => LastVictims(init, s0) = init
  <1>1. P(<<>>) BY LastVictimsEmpty DEF P
  <1>2. \A s0 \in Seq(AllReqs), e \in AllReqs : P(s0) => P(Append(s0, e))
    <2> SUFFICES ASSUME NEW s0 \in Seq(AllReqs), NEW e \in AllReqs, P(s0),
                        \A i \in 1..Len(Append(s0, e)) : Append(s0, e)[i].t # "victims"
                 PROVE  LastVictims(init, Append(s0, e)) = init
      BY DEF P
    <2>1. Len(s0) \in Nat /\ Len(Append(s0, e)) = Len(s0) + 1
          /\ (\A i \in 1..Len(s0) : Append(s0, e)[i] = s0[i])
          /\ Append(s0, e)[Len(s0) + 1] = e
      BY LenProperties, AppendProperties
    <2>2. e.t # "victims" /\ \A i \in 1..Len(s0) : s0[i].t # "victims" BY <2>1
    <2> QED BY <2>2, LastVictimsAppend DEF P
  <1>3. HIDE DEF P
  <1>4. \A s0 \in Seq(AllReqs) : P(s0) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1> QED BY <1>4 DEF P

LEMMA OwnerAppendNonReq ==
  ASSUME NEW sOld, NEW sNew, NEW pp, NEW xx, NEW sqq, NEW qNew,
         sqq \in Seq(AllReqs), sOld.held \in Seq(AllReqs),
         qNew \in AllReqs, qNew.t \notin {"alloc", "pin", "commit", "release", "detach"},
         sNew.held = Append(sOld.held, qNew),
         sNew.st = sOld.st, sNew.comp = sOld.comp, sNew.asked = sOld.asked,
         sNew.exp = sOld.exp, sNew.hit = sOld.hit, sNew.shr = sOld.shr, sNew.know = sOld.know,
         sNew.infl = sOld.infl, sNew.short = sOld.short, sNew.pend = sOld.pend,
         sNew.adm = sOld.adm, sNew.det = sOld.det,
         OwnerInvAt(sOld, pp, xx, sqq, <<>>)
  PROVE  OwnerInvAt(sNew, pp, xx, sqq, <<>>)
  <1> DEFINE pipe == sqq \o sOld.held
             pipe2 == sqq \o sNew.held
  <1>1. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipe, qNew)
        /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
        /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = qNew
        /\ Elems(pipe2) = Elems(pipe) \cup {qNew}
    <2>1. pipe2 = Append(pipe, qNew) BY ONLY sqq \in Seq(AllReqs), sOld.held \in Seq(AllReqs), qNew \in AllReqs, sNew.held = Append(sOld.held, qNew), ConcatAppendAssoc DEF pipe, pipe2
    <2>2. pipe \in Seq(AllReqs) BY ONLY sqq \in Seq(AllReqs), sOld.held \in Seq(AllReqs), ConcatProperties DEF pipe
    <2> QED BY ONLY <2>1, <2>2, qNew \in AllReqs, AppendProperties, LenProperties, ElemsAppend
  <1>2. \A r \in Req :
          /\ End(sNew, r) = End(sOld, r) /\ ~HasReq(qNew, r)
          /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
          /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
          /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
    <2> SUFFICES ASSUME NEW r \in Req PROVE
          /\ End(sNew, r) = End(sOld, r) /\ ~HasReq(qNew, r)
          /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
          /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
          /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r) OBVIOUS
    <2>0. End(sNew, r) = End(sOld, r) /\ ~HasReq(qNew, r)
      <3>1. sNew.know[r] = sOld.know[r] BY ONLY sNew.know = sOld.know
      <3>2. End(sNew, r) = End(sOld, r) BY ONLY <3>1, EndCong
      <3>3. ~HasReq(qNew, r) BY ONLY qNew.t \notin {"alloc", "pin", "commit", "release", "detach"} DEF HasReq
      <3> QED BY ONLY <3>2, <3>3
    <2> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
    <2>1. SumSeq(Append(pipe, qNew), F) = SumSeq(pipe, F) + F(qNew) /\ SumSeq(pipe, F) \in Nat
      <3>0a. pipe \in Seq(AllReqs) BY ONLY <1>1
      <3>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
      <3>2. HIDE DEF F, pipe
      <3> QED BY ONLY <3>0a, qNew \in AllReqs, <3>1, SumSeqAppend, SumSeqNat, Isa
    <2>2. CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
      <3>1. F(qNew) = 0 BY ONLY qNew.t \notin {"alloc", "pin", "commit", "release", "detach"} DEF F
      <3>2. CountAllocPinReq(pipe2, r) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r) = SumSeq(pipe, F)
        BY ONLY Isa DEF CountAllocPinReq, F
      <3> QED BY ONLY <1>1, <2>1, <3>1, <3>2, Isa
    <2>3. AllocPipePos(pipe2, r) = AllocPipePos(pipe, r) /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
      <3>0. HIDE DEF F
      <3>1. {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r}
            = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r}
            /\ {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r}
            = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r}
        BY ONLY <1>1, qNew.t \notin {"alloc", "pin", "commit", "release", "detach"}
      <3> QED BY ONLY <1>1, <3>1 DEF AllocPipePos, PinPipePos
    <2> QED BY ONLY <2>0, <2>2, <2>3
  <1>3. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"alloc", "pin", "commit", "detach"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
    BY ONLY <1>1, qNew.t \notin {"alloc", "pin", "commit", "release", "detach"}
  <1>4. \A r \in Req : PipeAllocValid(pp, pipe2, r) /\ CommitUnique(pp, xx, pipe2, r)
    <2>0. \A r \in Req : PipeAllocValid(pp, pipe, r) /\ CommitUnique(pp, xx, pipe, r)
      BY ONLY OwnerInvAt(sOld, pp, xx, sqq, <<>>), Zenon DEF OwnerInvAt, pipe
    <2> QED BY ONLY <2>0, <1>1, <1>3, qNew.t \notin {"alloc", "pin", "commit", "release", "detach"} DEF PipeAllocValid, CommitUnique, HasReq
  <1>5. \A r \in Req : sNew.st[r] \in {"wait", "done"} => ReqIdleInv(sNew, pp, xx, pipe2, <<>>, r)
    <2> SUFFICES ASSUME NEW r \in Req, sNew.st[r] \in {"wait", "done"}
                 PROVE  ReqIdleInv(sNew, pp, xx, pipe2, <<>>, r) OBVIOUS
    <2>0. ReqIdleInv(sOld, pp, xx, pipe, <<>>, r)
      BY ONLY OwnerInvAt(sOld, pp, xx, sqq, <<>>), r \in Req, sNew.st[r] \in {"wait", "done"}, sNew.st = sOld.st, Zenon DEF OwnerInvAt, pipe
    <2>1. CASE ~sOld.det[r]
      <3>0. ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
        BY ONLY <2>0, <2>1, Zenon DEF ReqIdleInv
      <3>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : HasReq(q, r)
        BY ONLY <3>0, <1>1, <1>2, r \in Req
      <3> QED BY ONLY <2>0, <2>1, <3>1, sNew.comp = sOld.comp, sNew.asked = sOld.asked, sNew.exp = sOld.exp,
                      sNew.hit = sOld.hit, sNew.shr = sOld.shr, sNew.know = sOld.know, sNew.infl = sOld.infl,
                      sNew.pend = sOld.pend, sNew.det = sOld.det, Zenon DEF ReqIdleInv
    <2>2. CASE sOld.det[r]
      <3>0. DetachLoc(pp, xx, pipe, <<>>, r) /\ ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r
        BY ONLY <2>0, <2>2, Zenon DEF ReqIdleInv
      <3>1. DetachLoc(pp, xx, pipe2, <<>>, r) /\ ~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r
        BY ONLY <3>0, <1>1, <1>2, <1>3, r \in Req, qNew.t \notin {"alloc", "pin", "commit", "release", "detach"} DEF DetachLoc
      <3> QED BY ONLY <2>0, <2>2, <3>1, sNew.comp = sOld.comp, sNew.asked = sOld.asked, sNew.exp = sOld.exp,
                      sNew.hit = sOld.hit, sNew.shr = sOld.shr, sNew.know = sOld.know, sNew.infl = sOld.infl,
                      sNew.pend = sOld.pend, sNew.det = sOld.det, Zenon DEF ReqIdleInv
    <2> QED BY ONLY <2>1, <2>2
  <1>6. \A r \in Req : sNew.st[r] = "adm" => ReqAdmInv(sNew, pp, xx, pipe2, <<>>, r)
    <2> SUFFICES ASSUME NEW r \in Req, sNew.st[r] = "adm"
                 PROVE  ReqAdmInv(sNew, pp, xx, pipe2, <<>>, r) OBVIOUS
    <2>0. ReqAdmInv(sOld, pp, xx, pipe, <<>>, r)
      BY ONLY OwnerInvAt(sOld, pp, xx, sqq, <<>>), r \in Req, sNew.st[r] = "adm", sNew.st = sOld.st, Zenon DEF OwnerInvAt, pipe
    <2>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
          /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = sOld.exp[r])
          /\ ((\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r))
          /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                 (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
                 /\ (\A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j))
      <3>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
            /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = sOld.exp[r])
            /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                   \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
        BY ONLY <2>0, Zenon DEF ReqAdmInv
      <3> QED BY ONLY <3>0, <1>1, <1>3, qNew.t \notin {"alloc", "pin", "commit", "release", "detach"}
    <2> QED BY ONLY <2>0, <2>1, <1>2, r \in Req,
                    sNew.comp = sOld.comp, sNew.asked = sOld.asked, sNew.exp = sOld.exp,
                    sNew.hit = sOld.hit, sNew.shr = sOld.shr, sNew.know = sOld.know,
                    sNew.infl = sOld.infl, sNew.pend = sOld.pend, sNew.det = sOld.det, Zenon DEF ReqAdmInv
  <1>7. \A r \in Req : sNew.st[r] \in {"run", "drop"} => ReqRunInv(sNew, pp, xx, pipe2, <<>>, r)
    <2> SUFFICES ASSUME NEW r \in Req, sNew.st[r] \in {"run", "drop"}
                 PROVE  ReqRunInv(sNew, pp, xx, pipe2, <<>>, r) OBVIOUS
    <2>0. ReqRunInv(sOld, pp, xx, pipe, <<>>, r)
      BY ONLY OwnerInvAt(sOld, pp, xx, sqq, <<>>), r \in Req, sNew.st[r] \in {"run", "drop"}, sNew.st = sOld.st, Zenon DEF OwnerInvAt, pipe
    <2>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "detach" /\ q.r = r)
          /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r)
          /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < sOld.shr[r])
          /\ (\A q \in Elems(pipe2) : q.t = "alloc" /\ q.r = r => q.at = End(sOld, r) /\ q.n >= 1 /\ q.at + q.n = sOld.asked[r])
      <3>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r)
            /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
            /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < sOld.shr[r])
            /\ (\A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r => q.at = End(sOld, r) /\ q.n >= 1 /\ q.at + q.n = sOld.asked[r])
        BY ONLY <2>0, Zenon DEF ReqRunInv
      <3> QED BY ONLY <3>0, <1>1, qNew.t \notin {"alloc", "pin", "commit", "release", "detach"}
    <2> QED BY ONLY <2>0, <2>1, <1>2, r \in Req,
                    sNew.comp = sOld.comp, sNew.asked = sOld.asked, sNew.shr = sOld.shr,
                    sNew.know = sOld.know, sNew.det = sOld.det, Zenon DEF ReqRunInv
  <1> QED BY ONLY OwnerInvAt(sOld, pp, xx, sqq, <<>>),
                  sNew.st = sOld.st, sNew.comp = sOld.comp, sNew.shr = sOld.shr,
                  sNew.know = sOld.know, sNew.infl = sOld.infl,
                  <1>4, <1>5, <1>6, <1>7, Zenon DEF OwnerInvAt, pipe2

LEMMA StaleAppendNonReq ==
  ASSUME NEW sOld, NEW sNew, NEW pp, NEW sqq, NEW hh, NEW qNew,
         sqq \in Seq(AllReqs), sOld.held \in Seq(AllReqs),
         qNew \in AllReqs, qNew.t \notin {"alloc", "pin", "victims"},
         sNew.held = Append(sOld.held, qNew),
         sNew.vLive = sOld.vLive, sNew.vInst = sOld.vInst, sNew.vOrd = sOld.vOrd,
         sNew.vC = sOld.vC, sNew.vPin = sOld.vPin,
         sNew.st = sOld.st, sNew.exp = sOld.exp, sNew.know = sOld.know, sNew.stale = sOld.stale,
         StaleInvAt(sOld, pp, sqq, <<>>, hh)
  PROVE  StaleInvAt(sNew, pp, sqq, <<>>, hh) /\ \A i \in 2..Len(sNew.held) : sNew.held[i].t # "victims"
  <1> DEFINE pipe == sqq \o sOld.held
             pipe2 == sqq \o sNew.held
  <1>1. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipe, qNew)
        /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
        /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = qNew
        /\ Elems(pipe2) = Elems(pipe) \cup {qNew}
    <2>1. pipe2 = Append(pipe, qNew) BY ONLY sqq \in Seq(AllReqs), sOld.held \in Seq(AllReqs), qNew \in AllReqs, sNew.held = Append(sOld.held, qNew), ConcatAppendAssoc DEF pipe, pipe2
    <2>2. pipe \in Seq(AllReqs) BY ONLY sqq \in Seq(AllReqs), sOld.held \in Seq(AllReqs), ConcatProperties DEF pipe
    <2> QED BY ONLY <2>1, <2>2, qNew \in AllReqs, AppendProperties, LenProperties, ElemsAppend
  <1>2. LastVictims(pp.inst, pipe2) = sNew.vInst
        /\ (\A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m))
        /\ (\A i \in 2..Len(sNew.held) : sNew.held[i].t # "victims")
    <2>1. LastVictims(pp.inst, pipe) = sOld.vInst /\ (\A i \in 2..Len(sOld.held) : sOld.held[i].t # "victims")
      BY ONLY StaleInvAt(sOld, pp, sqq, <<>>, hh), Zenon DEF StaleInvAt, pipe
    <2>2. LastVictims(pp.inst, pipe2) = sNew.vInst
      BY ONLY <1>1, <2>1, qNew \in AllReqs, qNew.t \notin {"alloc", "pin", "victims"}, sNew.vInst = sOld.vInst, LastVictimsAppend
    <2>3. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
      BY ONLY <1>1, qNew \in AllReqs, SubSeqAppendPrefix
    <2>4. \A i \in 2..Len(sNew.held) : sNew.held[i].t # "victims"
      <3>1. Len(sOld.held) \in Nat /\ Len(sNew.held) = Len(sOld.held) + 1
            /\ (\A j \in 1..Len(sOld.held) : sNew.held[j] = sOld.held[j])
            /\ sNew.held[Len(sOld.held) + 1] = qNew
        BY ONLY sOld.held \in Seq(AllReqs), qNew \in AllReqs, sNew.held = Append(sOld.held, qNew), AppendProperties, LenProperties
      <3> QED BY ONLY <2>1, <3>1, qNew.t \notin {"alloc", "pin", "victims"}
    <2> QED BY ONLY <2>2, <2>3, <2>4
  <1>3. \A idx \in 1..Len(pipe2) :
          pipe2[idx].t = "alloc" /\ FreshAt(sNew, hh, pipe2[idx].r) =>
             LET H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1)) IN
             /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
             /\ \A j \in 1..(idx - 1) :
                   pipe2[j].t = "pin" =>
                      \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
             /\ (idx > Len(sqq) =>
                    /\ H = sNew.vOrd
                    /\ \A j \in 1..Len(<<>>), k \in pp.cached :
                          AnsDropsKey(<<>>[j], k) =>
                             \E j2 \in (j + 1)..Len(<<>>) :
                                /\ <<>>[j2].t = "committed"
                                /\ <<>>[j2].q.k = k
                                /\ (k \in Evictable(pp) => sNew.st[<<>>[j2].q.r] \in {"wait", "done"}))
    <2>0. \A idx \in 1..Len(pipe) :
            pipe[idx].t = "alloc" /\ FreshAt(sOld, hh, pipe[idx].r) =>
               LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
               /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                  <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
               /\ \A j \in 1..(idx - 1) :
                     pipe[j].t = "pin" =>
                        \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
               /\ (idx > Len(sqq) =>
                      /\ H = sOld.vOrd
                      /\ \A j \in 1..Len(<<>>), k \in pp.cached :
                            AnsDropsKey(<<>>[j], k) =>
                               \E j2 \in (j + 1)..Len(<<>>) :
                                  /\ <<>>[j2].t = "committed"
                                  /\ <<>>[j2].q.k = k
                                  /\ (k \in Evictable(pp) => sOld.st[<<>>[j2].q.r] \in {"wait", "done"}))
      BY ONLY StaleInvAt(sOld, pp, sqq, <<>>, hh), Zenon DEF StaleInvAt, pipe
    <2> SUFFICES ASSUME NEW idx \in 1..Len(pipe2), pipe2[idx].t = "alloc", FreshAt(sNew, hh, pipe2[idx].r)
                 PROVE  LET H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1)) IN
                        /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                           <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                        /\ \A j \in 1..(idx - 1) :
                              pipe2[j].t = "pin" =>
                                 \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                        /\ (idx > Len(sqq) =>
                               /\ H = sNew.vOrd
                               /\ \A j \in 1..Len(<<>>), k \in pp.cached :
                                     AnsDropsKey(<<>>[j], k) =>
                                        \E j2 \in (j + 1)..Len(<<>>) :
                                           /\ <<>>[j2].t = "committed"
                                           /\ <<>>[j2].q.k = k
                                           /\ (k \in Evictable(pp) => sNew.st[<<>>[j2].q.r] \in {"wait", "done"}))
      OBVIOUS
    <2>1. idx \in 1..Len(pipe) /\ idx - 1 \in 0..Len(pipe) /\ pipe[idx] = pipe2[idx]
          /\ (\A j \in 1..(idx - 1) : pipe2[j] = pipe[j])
      BY ONLY <1>1, idx \in 1..Len(pipe2), pipe2[idx].t = "alloc", qNew.t \notin {"alloc", "pin", "victims"}
    <2>2. SubSeq(pipe2, 1, idx - 1) = SubSeq(pipe, 1, idx - 1) /\ SubSeq(pipe2, 1, idx) = SubSeq(pipe, 1, idx)
      BY ONLY <1>2, <2>1
    <2>3. FreshAt(sOld, hh, pipe[idx].r)
      BY ONLY sNew.st = sOld.st, <2>1, FreshAt(sNew, hh, pipe2[idx].r) DEF FreshAt
    <2> QED BY ONLY <2>0, <2>1, <2>2, <2>3, pipe2[idx].t = "alloc", sNew.vOrd = sOld.vOrd, sNew.st = sOld.st
  <1>4. /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
        /\ (\A q \in Elems(pipe2) :
              q.t = "pin" => \A j \in 0..(q.n - 1) :
                 q.r \in sNew.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(sNew.vOrd))
    <2>0. /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A q \in Elems(pipe) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in sOld.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(sOld.vOrd))
      BY ONLY StaleInvAt(sOld, pp, sqq, <<>>, hh), Zenon DEF StaleInvAt, pipe
    <2> QED BY ONLY <2>0, <1>1, qNew.t \notin {"alloc", "pin", "victims"}, sNew.vPin = sOld.vPin, sNew.vOrd = sOld.vOrd
  <1>5. /\ (\A c \in Elems(<<>>) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
        /\ (\A c \in Elems(<<>>) : c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
               c.q.r \in sNew.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(sNew.vOrd))
        /\ (\A c \in Elems(<<>>) : c.t = "committed" /\ sNew.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
        /\ (\A c \in Elems(<<>>) : c.t = "full" => ~FreshAt(sNew, hh, c.q.r))
    BY ONLY ElemsEmpty
  <1>6. /\ LastDoneVictims(sNew.vLive, <<>>) = pp.inst
        /\ Elems(sNew.vOrd) \subseteq sNew.vC
        /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
        /\ (\A k \in Elems(sNew.vOrd) : \A r \in sNew.vPin[k] : r \in pp.pins[k])
        /\ (\A r \in Req : sNew.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin sNew.vPin[k])
        /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
        /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
        /\ ((\E r \in Req : hh.fullAt[r] > 0) => sNew.stale)
        /\ (\A r \in Req : sNew.st[r] = "adm" /\ sNew.exp[r] \in sNew.know[r] => hh.fullAt[r] = 0)
    <2>0. /\ LastDoneVictims(sOld.vLive, <<>>) = pp.inst
          /\ Elems(sOld.vOrd) \subseteq sOld.vC
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A k \in Elems(sOld.vOrd) : \A r \in sOld.vPin[k] : r \in pp.pins[k])
          /\ (\A r \in Req : sOld.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin sOld.vPin[k])
          /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
          /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
          /\ ((\E r \in Req : hh.fullAt[r] > 0) => sOld.stale)
          /\ (\A r \in Req : sOld.st[r] = "adm" /\ sOld.exp[r] \in sOld.know[r] => hh.fullAt[r] = 0)
      BY ONLY StaleInvAt(sOld, pp, sqq, <<>>, hh), Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>0, sNew.vLive = sOld.vLive, sNew.vOrd = sOld.vOrd, sNew.vC = sOld.vC,
                    sNew.vPin = sOld.vPin, sNew.st = sOld.st, sNew.exp = sOld.exp,
                    sNew.know = sOld.know, sNew.stale = sOld.stale, Zenon
  <1> QED BY ONLY <1>2, <1>3, <1>4, <1>5, <1>6, Zenon DEF StaleInvAt, pipe2

-----------------------------------------------------------------------------
(* Stage 7a: `Install(ss)` restores full `SchedIndInvAt` (with `cq = <<>>`) *)
(* and preserves `stores = pp.hstores /\ wH = pp.hfree`.                   *)

THEOREM InstallPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh,
         SchedChooseInvAt(ss, pp, xx, sqq, hh)
  PROVE  LET s1 == Install(ss)
         IN  /\ SchedIndInvAt(s1, pp, xx, sqq, <<>>, hh)
             /\ s1.stores = pp.hstores
             /\ s1.wH = pp.hfree
             /\ \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE taking == SumSeq(ss.held, LAMBDA q : IF q.t = "alloc" THEN q.n ELSE 0)
             cover == IF ss.stale THEN Len(ss.vOrd) ELSE Max(Reserve, taking)
             head == SubSeq(ss.vOrd, 1, Min(cover, Len(ss.vOrd)))
             vQ == VictimsReq(head)
             body == FilterSeq(ss.held, LAMBDA q : q.t # "victims")
             held1 == IF head # ss.vInst THEN <<vQ>> \o body ELSE ss.held
             pending == SumSeq(ss.out, LAMBDA q : IF q.t = "commit" THEN 1 ELSE 0)
             asked == \E i \in 1..Len(held1 \o ss.out) : (held1 \o ss.out)[i].t = "list"
             list == ss.wE > Len(ss.vOrd) + pending /\ ~asked
             sMid == [ss EXCEPT !.vInst = head, !.held = held1]
             s1 == Install(ss)
             pipe == sqq \o ss.held
             pipe1 == sqq \o held1
  <1>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, <<>>, hh)
        /\ StampInvAt(ss, pp, xx, sqq) /\ ObsInvAt(ss, hh)
        /\ OutInvAt(ss, pp, sqq, <<>>) /\ StoreInvAt(ss, pp, sqq, <<>>, hh)
        /\ OwnerInvAt(ss, pp, xx, sqq, <<>>) /\ StaleChooseAt(ss, pp, sqq, hh)
        /\ ss.stores = pp.hstores /\ ss.wH = pp.hfree
    BY DEF SchedChooseInvAt
  <1>a. /\ head \in Seq(Keys) /\ DistinctSeq(head)
        /\ (ss.stale => head = ss.vOrd)
        /\ vQ \in VictimsReqs /\ vQ \in AllReqs /\ vQ.t = "victims" /\ vQ.keys = head /\ AllocN(vQ) = 0
        /\ ListReq \in ListReqs /\ ListReq \in AllReqs /\ ListReq.t = "list" /\ AllocN(ListReq) = 0
    <2>1. ss.held \in Seq(AllReqs) /\ ss.vOrd \in Seq(Keys) /\ DistinctSeq(ss.vOrd) /\ Len(ss.vOrd) \in Nat
      BY <1>0, LenProperties DEF SchedTypeInvAt, SchedCacheType, SchedCtrlType
    <2>2. taking \in Nat
      <3>0. SumSeq(ss.held, AllocN) \in Nat
        <4>1. HIDE DEF AllocN
        <4> QED BY ONLY <2>1, AllocNNat, SumSeqNat, Isa
      <3>1. taking = SumSeq(ss.held, AllocN) BY ONLY Isa DEF taking, AllocN
      <3> QED BY ONLY <3>0, <3>1, Isa
    <2>h. HIDE DEF taking, pending, body, held1, list, sMid, s1, pipe1
    <2>3. Min(cover, Len(ss.vOrd)) \in 0..Len(ss.vOrd) BY <2>1, <2>2 DEF cover, Max, Min
    <2>4. head \in Seq(Keys) /\ DistinctSeq(head)
      <3> DEFINE m == Min(cover, Len(ss.vOrd))
      <3>1. CASE m = 0 BY ONLY <2>1, <3>1, SubSeqEmpty, EmptySeq DEF head, DistinctSeq
      <3>2. CASE m >= 1
        <4>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(ss.vOrd)
              /\ 1 <= m /\ m - 1 + 1 = m /\ \A j \in 1..m : 1 + j - 1 = j
          BY ONLY <2>1, <2>3, <3>2
        <4>2. head \in Seq(Keys) /\ Len(head) = m /\ \A j \in 1..m : head[j] = ss.vOrd[j]
          BY ONLY <2>1, <4>1, SubSeqProp DEF head
        <4> QED BY ONLY <2>1, <2>3, <4>2 DEF DistinctSeq
      <3> QED BY ONLY <2>3, <3>1, <3>2
    <2>5. ss.stale => head = ss.vOrd
      BY ONLY <2>1, SubSeqFull DEF head, cover, Min
    <2> QED BY ONLY <2>4, <2>5 DEF vQ, VictimsReq, VictimsReqs, ListReq, ListReqs, AllReqs, AllocN
  <1>a_body. /\ body = IF ss.held # <<>> /\ ss.held[1].t = "victims" THEN Tail(ss.held) ELSE ss.held
             /\ body \in Seq(AllReqs)
             /\ \A i \in 1..Len(body) : body[i].t # "victims"
    <2>1. ss.held \in Seq(AllReqs) /\ \A i \in 2..Len(ss.held) : ss.held[i].t # "victims"
      <3>1. ss.held \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType
      <3>2. \A i \in 2..Len(ss.held) : ss.held[i].t # "victims" BY ONLY <1>0, Zenon DEF StaleChooseAt
      <3> QED BY ONLY <3>1, <3>2
    <2>2. body = IF ss.held # <<>> /\ ss.held[1].t = "victims" THEN Tail(ss.held) ELSE ss.held
      BY ONLY <2>1, FilterNoVictims DEF body
    <2> QED BY ONLY <2>1, <2>2, HeadTailProperties, LenProperties
  <1>a_s1. /\ (~list => s1 = sMid)
           /\ (list => s1 = [ss EXCEPT !.vInst = head, !.held = Append(held1, ListReq)])
    <2>1. s1 = [ss EXCEPT !.vInst = head, !.held = IF list THEN Append(held1, ListReq) ELSE held1]
      BY ONLY Zenon DEF s1, Install, taking, cover, head, body, held1, pending, asked, list, vQ
    <2> QED BY ONLY <2>1, Zenon DEF sMid
  <1>h_pre. HIDE DEF taking, cover, head, body, pending, asked, list
  <1>m1. sMid.st = ss.st /\ sMid.comp = ss.comp /\ sMid.asked = ss.asked /\ sMid.exp = ss.exp
         /\ sMid.hit = ss.hit /\ sMid.shr = ss.shr /\ sMid.know = ss.know /\ SchedPosShape(sMid)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>m2. sMid.infl = ss.infl /\ sMid.short = ss.short /\ sMid.pend = ss.pend
         /\ sMid.adm = ss.adm /\ sMid.det = ss.det /\ SchedRunShape(sMid)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>m3. sMid.vC = ss.vC /\ sMid.vPin = ss.vPin /\ sMid.vOrd = ss.vOrd /\ sMid.vInst = head
         /\ sMid.vLive = ss.vLive /\ sMid.vH = ss.vH /\ sMid.refused = ss.refused /\ sMid.stores = ss.stores
         /\ SchedCacheShape(sMid)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>m4. sMid.wA = ss.wA /\ sMid.wE = ss.wE /\ sMid.wH = ss.wH
         /\ sMid.avail = ss.avail /\ sMid.seen = ss.seen /\ sMid.stale = ss.stale /\ SchedCapShape(sMid)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>m5. sMid.held = held1 /\ sMid.out = ss.out /\ sMid.preempts = ss.preempts
         /\ sMid.sched = ss.sched /\ sMid.idle = ss.idle /\ SchedCtrlShape(sMid)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>h_op. HIDE DEF sMid, s1
  <1>b. \* Step 1 (`sMid`): replacing/prepending `vQ` establishes `SchedIndInvAt(sMid, pp, xx, sqq, <<>>, hh)`.
        /\ SchedIndInvAt(sMid, pp, xx, sqq, <<>>, hh)
        /\ \A i \in 2..Len(held1) : held1[i].t # "victims"
    <2>1. \* Exact characterization of `body`: either `Tail(ss.held)` (if `ss.held[1].t = "victims"`) or `ss.held`.
          /\ body = IF ss.held # <<>> /\ ss.held[1].t = "victims" THEN Tail(ss.held) ELSE ss.held
          /\ body \in Seq(AllReqs)
          /\ \A i \in 1..Len(body) : body[i].t # "victims"
      BY ONLY <1>a_body
    <2>2. \* Shift mapping between `pipe` and `pipe1`: `delta` is 0 (if `head = ss.vInst` or `ss.held[1].t = "victims"`) or 1.
          LET drop1 == ss.held # <<>> /\ ss.held[1].t = "victims"
              chg == head # ss.vInst
              delta == IF chg /\ ~drop1 THEN 1 ELSE 0
          IN  /\ held1 \in Seq(AllReqs) /\ pipe \in Seq(AllReqs) /\ pipe1 \in Seq(AllReqs)
              /\ Len(sqq) \in Nat /\ Len(pipe) \in Nat /\ Len(pipe1) = Len(pipe) + delta
              /\ Len(sqq) <= Len(pipe) /\ Len(sqq) <= Len(pipe1)
              /\ (\A i \in 1..Len(sqq) : pipe1[i] = sqq[i] /\ pipe[i] = sqq[i])
              /\ (\A i \in 2..Len(held1) : held1[i].t # "victims")
              /\ (chg => held1[1] = vQ /\ Len(held1) = 1 + Len(body) /\ (\A i \in 1..Len(body) : held1[i + 1] = body[i]))
              /\ \A i \in 1..Len(pipe1) :
                    pipe1[i].t # "victims" =>
                       /\ (i <= Len(sqq) => pipe1[i] = pipe[i])
                       /\ (i > Len(sqq) => i - delta \in (Len(sqq) + 1)..Len(pipe) /\ pipe1[i] = pipe[i - delta]
                                           /\ SumSeq(SubSeq(pipe1, 1, i), AllocN) = SumSeq(SubSeq(pipe, 1, i - delta), AllocN))
              /\ \A i \in 1..Len(pipe) :
                    pipe[i].t # "victims" =>
                       /\ (i <= Len(sqq) => pipe1[i] = pipe[i])
                       /\ (i > Len(sqq) => i + delta \in (Len(sqq) + 1)..Len(pipe1) /\ pipe1[i + delta] = pipe[i])
      <3> DEFINE drop1 == ss.held # <<>> /\ ss.held[1].t = "victims"
                 chg == head # ss.vInst
                 delta == IF chg /\ ~drop1 THEN 1 ELSE 0
      <3>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ pipe \in Seq(AllReqs)
            /\ Len(sqq) \in Nat /\ Len(ss.held) \in Nat /\ Len(pipe) = Len(sqq) + Len(ss.held)
        BY <1>0, ConcatProperties, LenProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
      <3>2. CASE ~chg
        <4>0. \A i \in 2..Len(ss.held) : ss.held[i].t # "victims" BY ONLY <1>0, Zenon DEF StaleChooseAt
        <4>1. held1 = ss.held /\ pipe1 = pipe /\ delta = 0 BY <3>2
        <4> QED BY <3>1, <3>2, <4>0, <4>1, ConcatProperties
      <3>3. CASE chg
        <4>1. <<vQ>> = Append(<<>>, vQ) /\ <<>> \in Seq(AllReqs)
              /\ <<vQ>> \in Seq(AllReqs) /\ Len(<<vQ>>) = 1 /\ <<vQ>>[1] = vQ
              /\ held1 = <<vQ>> \o body /\ held1 \in Seq(AllReqs) /\ pipe1 \in Seq(AllReqs)
              /\ Len(body) \in Nat /\ Len(held1) = 1 + Len(body)
              /\ held1[1] = vQ /\ (\A i \in 1..Len(body) : held1[i + 1] = body[i])
          <5>1. <<vQ>> = Append(<<>>, vQ) /\ <<>> \in Seq(AllReqs)
            BY ONLY <1>a, EmptySeq, AppendProperties
          <5>2. <<vQ>> \in Seq(AllReqs) /\ Len(<<vQ>>) = 1 /\ <<vQ>>[1] = vQ
            BY ONLY <1>a, <5>1, EmptySeq, AppendProperties
          <5> QED BY ONLY <2>1, <3>1, <3>3, <5>1, <5>2, ConcatProperties, LenProperties DEF held1, pipe1
        <4>2. \A i \in 1..Len(pipe1) :
                pipe1[i].t # "victims" /\ i > Len(sqq) =>
                   /\ i - delta \in (Len(sqq) + 1)..Len(pipe) /\ pipe1[i] = pipe[i - delta]
                   /\ SumSeq(SubSeq(pipe1, 1, i), AllocN) = SumSeq(SubSeq(pipe, 1, i - delta), AllocN)
          <5> SUFFICES ASSUME NEW i \in 1..Len(pipe1), pipe1[i].t # "victims", i > Len(sqq)
                       PROVE  /\ i - delta \in (Len(sqq) + 1)..Len(pipe) /\ pipe1[i] = pipe[i - delta]
                              /\ SumSeq(SubSeq(pipe1, 1, i), AllocN) = SumSeq(SubSeq(pipe, 1, i - delta), AllocN)
            OBVIOUS
          <5>1. i >= Len(sqq) + 2
            \* pipe1[Len(sqq) + 1] = held1[1] = vQ has t = "victims"!
            BY <1>a, <3>1, <4>1, ConcatProperties
          <5> DEFINE m == i - Len(sqq) - 1
          <5>2. m \in 1..Len(body) /\ pipe1[i] = body[m]
            BY <3>1, <4>1, <5>1, ConcatProperties
          <5>3. SubSeq(pipe1, 1, i) = sqq \o (<<vQ>> \o SubSeq(body, 1, m))
            <6>1. SubSeq(body, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(body, 1, m)) = m
                  /\ \A j \in 1..m : SubSeq(body, 1, m)[j] = body[j]
              <7>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body)
                    /\ 1 <= m /\ m - 1 + 1 = m /\ \A j \in 1..m : 1 + j - 1 = j BY ONLY <4>1, <5>2
              <7> QED BY ONLY <2>1, <7>1, SubSeqProp
            <6>2. SubSeq(pipe1, 1, i) \in Seq(AllReqs) /\ Len(SubSeq(pipe1, 1, i)) = i
                  /\ \A j \in 1..i : SubSeq(pipe1, 1, i)[j] = pipe1[j]
              <7>1. 1 \in Int /\ i \in Int /\ 1 >= 1 /\ i <= Len(pipe1)
                    /\ 1 <= i /\ i - 1 + 1 = i /\ \A j \in 1..i : 1 + j - 1 = j
                BY ONLY <3>1, <4>1, <5>1, i \in 1..Len(pipe1), ConcatProperties
              <7> QED BY ONLY <4>1, <7>1, SubSeqProp
            <6> QED BY ONLY <3>1, <4>1, <5>1, <6>1, <6>2, ConcatProperties, SeqEqual DEF pipe1
          <5>4. SumSeq(SubSeq(pipe1, 1, i), AllocN) = SumSeq(sqq, AllocN) + SumSeq(SubSeq(body, 1, m), AllocN)
            <6>1. SubSeq(body, 1, m) \in Seq(AllReqs) /\ <<vQ>> \o SubSeq(body, 1, m) \in Seq(AllReqs)
              <7>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body) /\ 1 <= m BY ONLY <4>1, <5>2
              <7>2. SubSeq(body, 1, m) \in Seq(AllReqs) BY ONLY <2>1, <7>1, SubSeqProp
              <7> QED BY ONLY <4>1, <7>2, ConcatProperties
            <6>2. SumSeq(<<vQ>>, AllocN) = 0
              <7>1. <<vQ>> = Append(<<>>, vQ) /\ <<>> \in Seq(AllReqs) BY ONLY <4>1
              <7>2. SumSeq(Append(<<>>, vQ), AllocN) = SumSeq(<<>>, AllocN) + AllocN(vQ)
                <8>0a. <<>> \in Seq(AllReqs) BY <7>1
                <8>0b. vQ \in AllReqs BY <1>a
                <8>1. HIDE DEF AllocN, vQ
                <8> QED BY ONLY <8>0a, <8>0b, SumSeqAppend, Isa
              <7>3. SumSeq(<<>>, AllocN) = 0 BY ONLY SumSeqEmpty, Isa
              <7> QED BY ONLY <1>a, <7>1, <7>2, <7>3, Isa
            <6>3. SumSeq(sqq \o (<<vQ>> \o SubSeq(body, 1, m)), AllocN)
                  = SumSeq(sqq, AllocN) + SumSeq(<<vQ>> \o SubSeq(body, 1, m), AllocN)
                  /\ SumSeq(<<vQ>> \o SubSeq(body, 1, m), AllocN)
                     = SumSeq(<<vQ>>, AllocN) + SumSeq(SubSeq(body, 1, m), AllocN)
                  /\ SumSeq(SubSeq(body, 1, m), AllocN) \in Nat
              <7>0a. sqq \in Seq(AllReqs) BY <3>1
              <7>0b. <<vQ>> \in Seq(AllReqs) BY <4>1
              <7>0c. SubSeq(body, 1, m) \in Seq(AllReqs) BY <6>1
              <7>0d. <<vQ>> \o SubSeq(body, 1, m) \in Seq(AllReqs) BY <6>1
              <7>1. HIDE DEF AllocN, vQ, body
              <7> QED BY ONLY <7>0a, <7>0b, <7>0c, <7>0d, AllocNNat, SumSeqConcat, SumSeqNat, Isa
            <6> QED BY ONLY <5>3, <6>2, <6>3, Isa
          <5>5. CASE drop1
            <6>1. delta = 0 /\ body = Tail(ss.held) /\ Len(ss.held) = 1 + Len(body)
                  /\ ss.held = <<ss.held[1]>> \o body /\ AllocN(ss.held[1]) = 0
              BY <2>1, <3>1, <5>5, HeadTailProperties, LenProperties DEF AllocN
            <6>2. SubSeq(pipe, 1, i) = sqq \o (<<ss.held[1]>> \o SubSeq(body, 1, m))
              <7>1. SubSeq(body, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(body, 1, m)) = m
                    /\ \A j \in 1..m : SubSeq(body, 1, m)[j] = body[j]
                <8>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body)
                      /\ 1 <= m /\ m - 1 + 1 = m /\ \A j \in 1..m : 1 + j - 1 = j BY ONLY <4>1, <5>2
                <8> QED BY ONLY <2>1, <8>1, SubSeqProp
              <7>2. SubSeq(pipe, 1, i) \in Seq(AllReqs) /\ Len(SubSeq(pipe, 1, i)) = i
                    /\ \A j \in 1..i : SubSeq(pipe, 1, i)[j] = pipe[j]
                <8>1. 1 \in Int /\ i \in Int /\ 1 >= 1 /\ i <= Len(pipe)
                      /\ 1 <= i /\ i - 1 + 1 = i /\ \A j \in 1..i : 1 + j - 1 = j
                  BY ONLY <3>1, <4>1, <5>1, <6>1, i \in 1..Len(pipe1), ConcatProperties
                <8> QED BY ONLY <3>1, <8>1, SubSeqProp
              <7>3. ss.held[1] \in AllReqs /\ <<ss.held[1]>> = Append(<<>>, ss.held[1])
                    /\ <<ss.held[1]>> \in Seq(AllReqs) /\ Len(<<ss.held[1]>>) = 1 /\ <<ss.held[1]>>[1] = ss.held[1]
                <8>1. ss.held[1] \in AllReqs BY ONLY <3>1, <5>5, HeadTailProperties
                <8>2. <<ss.held[1]>> = Append(<<>>, ss.held[1]) /\ <<>> \in Seq(AllReqs)
                  BY ONLY <8>1, EmptySeq, AppendProperties
                <8> QED BY ONLY <8>1, <8>2, EmptySeq, AppendProperties
              <7> QED BY ONLY <3>1, <4>1, <5>1, <6>1, <7>1, <7>2, <7>3, ConcatProperties, SeqEqual DEF pipe
            <6>3. SumSeq(SubSeq(pipe, 1, i), AllocN) = SumSeq(sqq, AllocN) + SumSeq(SubSeq(body, 1, m), AllocN)
              <7>0. ss.held[1] \in AllReqs /\ <<ss.held[1]>> \in Seq(AllReqs)
                    /\ SubSeq(body, 1, m) \in Seq(AllReqs)
                    /\ <<ss.held[1]>> \o SubSeq(body, 1, m) \in Seq(AllReqs)
                <8>1. ss.held[1] \in AllReqs BY ONLY <3>1, <5>5, HeadTailProperties
                <8>2. <<ss.held[1]>> = Append(<<>>, ss.held[1]) /\ <<ss.held[1]>> \in Seq(AllReqs)
                  BY ONLY <8>1, EmptySeq, AppendProperties
                <8>3. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body) /\ 1 <= m BY ONLY <4>1, <5>2
                <8>4. SubSeq(body, 1, m) \in Seq(AllReqs) BY ONLY <2>1, <8>3, SubSeqProp
                <8> QED BY ONLY <8>1, <8>2, <8>4, ConcatProperties
              <7>1. SumSeq(<<ss.held[1]>>, AllocN) = 0
                <8>1. <<ss.held[1]>> = Append(<<>>, ss.held[1]) /\ <<>> \in Seq(AllReqs) BY ONLY <7>0, EmptySeq, AppendProperties
                <8>2. SumSeq(Append(<<>>, ss.held[1]), AllocN) = SumSeq(<<>>, AllocN) + AllocN(ss.held[1])
                  <9>0a. <<>> \in Seq(AllReqs) BY <8>1
                  <9>0b. ss.held[1] \in AllReqs BY <7>0
                  <9>1. HIDE DEF AllocN
                  <9> QED BY ONLY <9>0a, <9>0b, SumSeqAppend, Isa
                <8>3. SumSeq(<<>>, AllocN) = 0 BY ONLY SumSeqEmpty, Isa
                <8> QED BY ONLY <6>1, <8>1, <8>2, <8>3, Isa
              <7>2. SumSeq(sqq \o (<<ss.held[1]>> \o SubSeq(body, 1, m)), AllocN)
                    = SumSeq(sqq, AllocN) + SumSeq(<<ss.held[1]>> \o SubSeq(body, 1, m), AllocN)
                    /\ SumSeq(<<ss.held[1]>> \o SubSeq(body, 1, m), AllocN)
                       = SumSeq(<<ss.held[1]>>, AllocN) + SumSeq(SubSeq(body, 1, m), AllocN)
                    /\ SumSeq(SubSeq(body, 1, m), AllocN) \in Nat
                <8>0a. sqq \in Seq(AllReqs) BY <3>1
                <8>0b. <<ss.held[1]>> \in Seq(AllReqs) BY <7>0
                <8>0c. SubSeq(body, 1, m) \in Seq(AllReqs) BY <7>0
                <8>0d. <<ss.held[1]>> \o SubSeq(body, 1, m) \in Seq(AllReqs) BY <7>0
                <8>1. HIDE DEF AllocN, body
                <8> QED BY ONLY <8>0a, <8>0b, <8>0c, <8>0d, AllocNNat, SumSeqConcat, SumSeqNat, Isa
              <7> QED BY ONLY <6>2, <7>1, <7>2, Isa
            <6> QED BY <3>1, <4>1, <5>1, <5>2, <5>4, <6>1, <6>3, ConcatProperties
          <5>6. CASE ~drop1
            <6>1. delta = 1 /\ body = ss.held /\ i - 1 = Len(sqq) + m BY ONLY <2>1, <3>1, <3>3, <5>1, <5>6, i \in 1..Len(pipe1) DEF delta, m
            <6>2. SubSeq(pipe, 1, i - 1) = sqq \o SubSeq(body, 1, m)
              <7>1. SubSeq(body, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(body, 1, m)) = m
                    /\ \A j \in 1..m : SubSeq(body, 1, m)[j] = body[j]
                <8>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body)
                      /\ 1 <= m /\ m - 1 + 1 = m /\ \A j \in 1..m : 1 + j - 1 = j BY ONLY <4>1, <5>2
                <8> QED BY ONLY <2>1, <8>1, SubSeqProp
              <7>2. SubSeq(pipe, 1, i - 1) \in Seq(AllReqs) /\ Len(SubSeq(pipe, 1, i - 1)) = i - 1
                    /\ \A j \in 1..(i - 1) : SubSeq(pipe, 1, i - 1)[j] = pipe[j]
                <8>1. 1 \in Int /\ i - 1 \in Int /\ 1 >= 1 /\ i - 1 <= Len(pipe)
                      /\ 1 <= i - 1 /\ (i - 1) - 1 + 1 = i - 1 /\ \A j \in 1..(i - 1) : 1 + j - 1 = j
                  BY ONLY <3>1, <4>1, <5>1, <6>1, i \in 1..Len(pipe1), ConcatProperties
                <8> QED BY ONLY <3>1, <8>1, SubSeqProp
              <7> QED BY ONLY <3>1, <4>1, <5>1, <6>1, <7>1, <7>2, ConcatProperties, SeqEqual DEF pipe
            <6>3. SumSeq(SubSeq(pipe, 1, i - 1), AllocN) = SumSeq(sqq, AllocN) + SumSeq(SubSeq(body, 1, m), AllocN)
              <7>0a. sqq \in Seq(AllReqs) BY <3>1
              <7>0b. SubSeq(body, 1, m) \in Seq(AllReqs)
                <8>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body) /\ 1 <= m BY ONLY <4>1, <5>2
                <8> QED BY ONLY <2>1, <8>1, SubSeqProp
              <7>1. HIDE DEF AllocN, body
              <7> QED BY ONLY <7>0a, <7>0b, AllocNNat, SumSeqConcat, <6>2, Isa
            <6> QED BY <3>1, <4>1, <5>1, <5>2, <5>4, <6>1, <6>3, ConcatProperties
          <5> QED BY <5>5, <5>6
        <4>3. /\ Len(pipe1) = Len(pipe) + delta /\ Len(sqq) <= Len(pipe) /\ Len(sqq) <= Len(pipe1)
              /\ (\A i \in 1..Len(sqq) : pipe1[i] = sqq[i] /\ pipe[i] = sqq[i])
              /\ (\A i \in 2..Len(held1) : held1[i].t # "victims")
              /\ (\A i \in 1..Len(pipe1) : pipe1[i].t # "victims" /\ i <= Len(sqq) => pipe1[i] = pipe[i])
              /\ \A i \in 1..Len(pipe) :
                    pipe[i].t # "victims" =>
                       /\ (i <= Len(sqq) => pipe1[i] = pipe[i])
                       /\ (i > Len(sqq) => i + delta \in (Len(sqq) + 1)..Len(pipe1) /\ pipe1[i + delta] = pipe[i])
          <5>1. Len(pipe1) = Len(sqq) + 1 + Len(body)
                /\ (\A i \in 1..Len(sqq) : pipe1[i] = sqq[i] /\ pipe[i] = sqq[i])
                /\ (\A i \in 1..Len(body) : pipe1[Len(sqq) + 1 + i] = body[i])
                /\ (\A i \in 2..Len(held1) : held1[i].t # "victims")
            BY ONLY <2>1, <3>1, <4>1, ConcatProperties DEF pipe, pipe1
          <5>2. CASE drop1
            <6>1. delta = 0 /\ body = Tail(ss.held) /\ Len(ss.held) = 1 + Len(body)
                  /\ (\A j \in 1..Len(body) : ss.held[j + 1] = body[j])
                  /\ ss.held[1].t = "victims"
              BY ONLY <2>1, <3>1, <3>3, <5>2, HeadTailProperties, LenProperties DEF drop1, delta
            <6>2. \A i \in (Len(sqq) + 1)..Len(pipe) :
                    pipe[i].t # "victims" => i \in (Len(sqq) + 2)..Len(pipe) /\ pipe1[i] = pipe[i]
              <7> SUFFICES ASSUME NEW i \in (Len(sqq) + 1)..Len(pipe), pipe[i].t # "victims"
                           PROVE  i \in (Len(sqq) + 2)..Len(pipe) /\ pipe1[i] = pipe[i] OBVIOUS
              <7>1. i - Len(sqq) \in 1..Len(ss.held) /\ pipe[i] = ss.held[i - Len(sqq)]
                BY ONLY <3>1, i \in (Len(sqq) + 1)..Len(pipe), ConcatProperties DEF pipe
              <7>2. i >= Len(sqq) + 2
                BY ONLY <3>1, <6>1, <7>1, i \in (Len(sqq) + 1)..Len(pipe), pipe[i].t # "victims"
              <7>3. i - Len(sqq) - 1 \in 1..Len(body)
                BY ONLY <3>1, <4>1, <6>1, <7>2, i \in (Len(sqq) + 1)..Len(pipe)
              <7> QED BY ONLY <3>1, <5>1, <6>1, <7>1, <7>2, <7>3, i \in (Len(sqq) + 1)..Len(pipe)
            <6> QED BY ONLY <3>1, <4>1, <5>1, <6>1, <6>2
          <5>3. CASE ~drop1
            <6>1. delta = 1 /\ body = ss.held /\ Len(ss.held) = Len(body)
              BY ONLY <2>1, <3>1, <3>3, <5>3 DEF drop1, delta
            <6>2. \A i \in (Len(sqq) + 1)..Len(pipe) :
                    i + 1 \in (Len(sqq) + 1)..Len(pipe1) /\ pipe1[i + 1] = pipe[i]
              <7> SUFFICES ASSUME NEW i \in (Len(sqq) + 1)..Len(pipe)
                           PROVE  i + 1 \in (Len(sqq) + 1)..Len(pipe1) /\ pipe1[i + 1] = pipe[i] OBVIOUS
              <7>1. i - Len(sqq) \in 1..Len(body) /\ pipe[i] = body[i - Len(sqq)]
                BY ONLY <3>1, <6>1, i \in (Len(sqq) + 1)..Len(pipe), ConcatProperties DEF pipe
              <7> QED BY ONLY <3>1, <4>1, <5>1, <6>1, <7>1
            <6> QED BY ONLY <3>1, <4>1, <5>1, <6>1, <6>2
          <5> QED BY ONLY <5>2, <5>3
        <4> QED BY ONLY <3>1, <3>3, <4>1, <4>2, <4>3 DEF drop1, chg, delta
      <3> QED BY <3>2, <3>3
    <2>2b. /\ Elems(held1) \subseteq Elems(ss.held) \cup {vQ}
           /\ Elems(pipe1) \subseteq Elems(pipe) \cup {vQ}
           /\ (\A q \in Elems(pipe) : q.t # "victims" => q \in Elems(pipe1))
           /\ (\A q \in Elems(pipe1) : q.t # "victims" => q \in Elems(pipe))
      <3>1. Elems(held1) \subseteq Elems(ss.held) \cup {vQ}
        <4>1. CASE head = ss.vInst BY ONLY <4>1 DEF held1
        <4>2. CASE head # ss.vInst
          <5>1. ss.held \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType
          <5>2. Elems(body) \subseteq Elems(ss.held) BY ONLY <2>1, <5>1, HeadTailProperties, LenProperties DEF Elems
          <5> QED BY ONLY <2>1, <2>2, <4>2, <5>2 DEF Elems
        <4> QED BY ONLY <4>1, <4>2
      <3>2. Elems(pipe1) \subseteq Elems(pipe) \cup {vQ}
        <4>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4> QED BY ONLY <2>2, <3>1, <4>1, ElemsConcat DEF pipe, pipe1
      <3>3. (\A q \in Elems(pipe) : q.t # "victims" => q \in Elems(pipe1))
            /\ (\A q \in Elems(pipe1) : q.t # "victims" => q \in Elems(pipe))
        <4>1. \A i \in 1..Len(pipe) : pipe[i].t # "victims" => \E j \in 1..Len(pipe1) : pipe1[j] = pipe[i]
          <5> SUFFICES ASSUME NEW i \in 1..Len(pipe), pipe[i].t # "victims"
                       PROVE  \E j \in 1..Len(pipe1) : pipe1[j] = pipe[i] OBVIOUS
          <5>1. CASE i <= Len(sqq) BY ONLY <2>2, <5>1, i \in 1..Len(pipe)
          <5>2. CASE i > Len(sqq) BY ONLY <2>2, <5>2, i \in 1..Len(pipe), pipe[i].t # "victims"
          <5> QED BY ONLY <2>2, <5>1, <5>2, i \in 1..Len(pipe)
        <4>2. \A i \in 1..Len(pipe1) : pipe1[i].t # "victims" => \E j \in 1..Len(pipe) : pipe[j] = pipe1[i]
          <5> SUFFICES ASSUME NEW i \in 1..Len(pipe1), pipe1[i].t # "victims"
                       PROVE  \E j \in 1..Len(pipe) : pipe[j] = pipe1[i] OBVIOUS
          <5>1. CASE i <= Len(sqq) BY ONLY <2>2, <5>1, i \in 1..Len(pipe1)
          <5>2. CASE i > Len(sqq) BY ONLY <2>2, <5>2, i \in 1..Len(pipe1), pipe1[i].t # "victims"
          <5> QED BY ONLY <2>2, <5>1, <5>2, i \in 1..Len(pipe1)
        <4> QED BY ONLY <4>1, <4>2 DEF Elems
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>2c. \* Order-preserving index correspondence for non-victims items between `pipe1` and `pipe`.
           /\ (\A i, j \in 1..Len(pipe1) :
                 i < j /\ pipe1[i].t # "victims" /\ pipe1[j].t # "victims" =>
                    \E pi, pj \in 1..Len(pipe) : pi < pj /\ pipe[pi] = pipe1[i] /\ pipe[pj] = pipe1[j])
           /\ (\A i \in 1..Len(pipe1) :
                 pipe1[i].t # "victims" =>
                    \E pi \in 1..Len(pipe) :
                       /\ pipe[pi] = pipe1[i]
                       /\ (\A j \in 1..(i - 1) : pipe1[j].t # "victims" => \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j])
                       /\ (\A j \in (i + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j]))
           /\ (\A pi \in 1..Len(pipe) :
                 pipe[pi].t # "victims" =>
                    \E i \in 1..Len(pipe1) :
                       /\ pipe1[i] = pipe[pi]
                       /\ (\A j \in 1..(i - 1) : pipe1[j].t # "victims" => \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j])
                       /\ (\A j \in (i + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j]))
      <3> DEFINE drop1 == ss.held # <<>> /\ ss.held[1].t = "victims"
                 chg == head # ss.vInst
                 delta == IF chg /\ ~drop1 THEN 1 ELSE 0
                 mapB(k) == IF k <= Len(sqq) THEN k ELSE k - delta
                 mapF(k) == IF k <= Len(sqq) THEN k ELSE k + delta
      <3>0. delta \in {0, 1} BY DEF delta
      <3>1. \A k \in 1..Len(pipe1) : pipe1[k].t # "victims" => mapB(k) \in 1..Len(pipe) /\ pipe[mapB(k)] = pipe1[k]
        BY ONLY <2>2, <3>0 DEF drop1, chg, delta, mapB
      <3>2. \A a, b \in 1..Len(pipe1) : a < b /\ pipe1[a].t # "victims" /\ pipe1[b].t # "victims" => mapB(a) < mapB(b)
        BY ONLY <2>2, <3>0 DEF drop1, chg, delta, mapB
      <3>3. \A pi \in 1..Len(pipe) : pipe[pi].t # "victims" =>
              mapF(pi) \in 1..Len(pipe1) /\ pipe1[mapF(pi)] = pipe[pi] /\ mapB(mapF(pi)) = pi
        BY ONLY <2>2, <3>0 DEF drop1, chg, delta, mapB, mapF
      <3>4. \A i, j \in 1..Len(pipe1) :
              i < j /\ pipe1[i].t # "victims" /\ pipe1[j].t # "victims" =>
                 \E pi, pj \in 1..Len(pipe) : pi < pj /\ pipe[pi] = pipe1[i] /\ pipe[pj] = pipe1[j]
        <4> SUFFICES ASSUME NEW i \in 1..Len(pipe1), NEW j \in 1..Len(pipe1),
                            i < j, pipe1[i].t # "victims", pipe1[j].t # "victims"
                     PROVE  \E pi, pj \in 1..Len(pipe) : pi < pj /\ pipe[pi] = pipe1[i] /\ pipe[pj] = pipe1[j] OBVIOUS
        <4>1. mapB(i) \in 1..Len(pipe) /\ mapB(j) \in 1..Len(pipe)
              /\ mapB(i) < mapB(j) /\ pipe[mapB(i)] = pipe1[i] /\ pipe[mapB(j)] = pipe1[j]
          BY ONLY <3>1, <3>2, i \in 1..Len(pipe1), j \in 1..Len(pipe1), i < j, pipe1[i].t # "victims", pipe1[j].t # "victims"
        <4> QED BY ONLY <4>1
      <3>5. \A i \in 1..Len(pipe1) :
              pipe1[i].t # "victims" =>
                 \E pi \in 1..Len(pipe) :
                    /\ pipe[pi] = pipe1[i]
                    /\ (\A j \in 1..(i - 1) : pipe1[j].t # "victims" => \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j])
                    /\ (\A j \in (i + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j])
        <4> SUFFICES ASSUME NEW i \in 1..Len(pipe1), pipe1[i].t # "victims"
                     PROVE  \E pi \in 1..Len(pipe) :
                               /\ pipe[pi] = pipe1[i]
                               /\ (\A j \in 1..(i - 1) : pipe1[j].t # "victims" => \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j])
                               /\ (\A j \in (i + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j]) OBVIOUS
        <4>1. mapB(i) \in 1..Len(pipe) /\ pipe[mapB(i)] = pipe1[i]
          BY ONLY <3>1, i \in 1..Len(pipe1), pipe1[i].t # "victims"
        <4>2. \A j \in 1..(i - 1) : pipe1[j].t # "victims" => \E pj \in 1..(mapB(i) - 1) : pipe[pj] = pipe1[j]
          <5> SUFFICES ASSUME NEW j \in 1..(i - 1), pipe1[j].t # "victims"
                       PROVE  \E pj \in 1..(mapB(i) - 1) : pipe[pj] = pipe1[j] OBVIOUS
          <5>1. j \in 1..Len(pipe1) /\ j < i BY ONLY <2>2, i \in 1..Len(pipe1), j \in 1..(i - 1)
          <5>2. mapB(j) \in 1..Len(pipe) /\ mapB(j) < mapB(i) /\ pipe[mapB(j)] = pipe1[j]
            BY ONLY <3>1, <3>2, <5>1, i \in 1..Len(pipe1), pipe1[i].t # "victims", pipe1[j].t # "victims"
          <5>3. mapB(j) \in 1..(mapB(i) - 1) BY ONLY <2>2, <4>1, <5>2
          <5> QED BY ONLY <5>2, <5>3
        <4>3. \A j \in (i + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (mapB(i) + 1)..Len(pipe) : pipe[pj] = pipe1[j]
          <5> SUFFICES ASSUME NEW j \in (i + 1)..Len(pipe1), pipe1[j].t # "victims"
                       PROVE  \E pj \in (mapB(i) + 1)..Len(pipe) : pipe[pj] = pipe1[j] OBVIOUS
          <5>1. j \in 1..Len(pipe1) /\ i < j BY ONLY <2>2, i \in 1..Len(pipe1), j \in (i + 1)..Len(pipe1)
          <5>2. mapB(j) \in 1..Len(pipe) /\ mapB(i) < mapB(j) /\ pipe[mapB(j)] = pipe1[j]
            BY ONLY <3>1, <3>2, <5>1, i \in 1..Len(pipe1), pipe1[i].t # "victims", pipe1[j].t # "victims"
          <5>3. mapB(j) \in (mapB(i) + 1)..Len(pipe) BY ONLY <2>2, <4>1, <5>2
          <5> QED BY ONLY <5>2, <5>3
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>6. \A pi \in 1..Len(pipe) :
              pipe[pi].t # "victims" =>
                 \E i \in 1..Len(pipe1) :
                    /\ pipe1[i] = pipe[pi]
                    /\ (\A j \in 1..(i - 1) : pipe1[j].t # "victims" => \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j])
                    /\ (\A j \in (i + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j])
        <4> SUFFICES ASSUME NEW pi \in 1..Len(pipe), pipe[pi].t # "victims"
                     PROVE  \E i \in 1..Len(pipe1) :
                               /\ pipe1[i] = pipe[pi]
                               /\ (\A j \in 1..(i - 1) : pipe1[j].t # "victims" => \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j])
                               /\ (\A j \in (i + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j]) OBVIOUS
        <4>1. mapF(pi) \in 1..Len(pipe1) /\ pipe1[mapF(pi)] = pipe[pi] /\ mapB(mapF(pi)) = pi
          BY ONLY <3>3, pi \in 1..Len(pipe), pipe[pi].t # "victims"
        <4>2. \A j \in 1..(mapF(pi) - 1) : pipe1[j].t # "victims" => \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j]
          <5> SUFFICES ASSUME NEW j \in 1..(mapF(pi) - 1), pipe1[j].t # "victims"
                       PROVE  \E pj \in 1..(pi - 1) : pipe[pj] = pipe1[j] OBVIOUS
          <5>1. j \in 1..Len(pipe1) /\ j < mapF(pi) BY ONLY <2>2, <4>1, j \in 1..(mapF(pi) - 1)
          <5>2. mapB(j) \in 1..Len(pipe) /\ mapB(j) < pi /\ pipe[mapB(j)] = pipe1[j]
            BY ONLY <3>1, <3>2, <4>1, <5>1, pipe[pi].t # "victims", pipe1[j].t # "victims"
          <5>3. mapB(j) \in 1..(pi - 1) BY ONLY <2>2, pi \in 1..Len(pipe), <5>2
          <5> QED BY ONLY <5>2, <5>3
        <4>3. \A j \in (mapF(pi) + 1)..Len(pipe1) : pipe1[j].t # "victims" => \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j]
          <5> SUFFICES ASSUME NEW j \in (mapF(pi) + 1)..Len(pipe1), pipe1[j].t # "victims"
                       PROVE  \E pj \in (pi + 1)..Len(pipe) : pipe[pj] = pipe1[j] OBVIOUS
          <5>1. j \in 1..Len(pipe1) /\ mapF(pi) < j BY ONLY <2>2, <4>1, j \in (mapF(pi) + 1)..Len(pipe1)
          <5>2. mapB(j) \in 1..Len(pipe) /\ pi < mapB(j) /\ pipe[mapB(j)] = pipe1[j]
            BY ONLY <3>1, <3>2, <4>1, <5>1, pipe[pi].t # "victims", pipe1[j].t # "victims"
          <5>3. mapB(j) \in (pi + 1)..Len(pipe) BY ONLY <2>2, pi \in 1..Len(pipe), <5>2
          <5> QED BY ONLY <5>2, <5>3
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3> QED BY ONLY <3>4, <3>5, <3>6
    <2>3. \* `LastVictims(pp.inst, pipe1) = head` and every `alloc` at `idx > Len(sqq)` sees `H = head`!
          /\ LastVictims(pp.inst, pipe1) = head
          /\ \A idx \in (Len(sqq) + 1)..Len(pipe1) :
                pipe1[idx].t = "alloc" => LastVictims(pp.inst, SubSeq(pipe1, 1, idx - 1)) = head
      <3>1. CASE head # ss.vInst
        <4>0. sqq \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ <<vQ>> = Append(<<>>, vQ)
              /\ <<vQ>> \in Seq(AllReqs) /\ Len(<<vQ>>) = 1 /\ <<vQ>>[1] = vQ
          <5>1. sqq \in Seq(AllReqs) /\ Len(sqq) \in Nat BY ONLY <1>0, LenProperties DEF SchedTypeInvAt, QueueType
          <5>2. <<vQ>> = Append(<<>>, vQ) /\ <<>> \in Seq(AllReqs) BY ONLY <1>a, EmptySeq, AppendProperties
          <5> QED BY ONLY <1>a, <5>1, <5>2, EmptySeq, AppendProperties
        <4>1. pipe1 = (sqq \o <<vQ>>) \o body
          BY ONLY <1>a, <2>1, <2>2, <3>1, <4>0, ConcatAssociative DEF held1, pipe1
        <4>2. LastVictims(pp.inst, sqq \o <<vQ>>) = head
          <5>1. sqq \o <<vQ>> = Append(sqq, vQ)
            BY ONLY <1>a, <4>0, EmptySeq, ConcatAppendAssoc, ConcatEmptySeq
          <5> QED BY ONLY <1>a, <4>0, <5>1, LastVictimsAppend
        <4>3. LastVictims(pp.inst, pipe1) = head
          <5>1. LastVictims(pp.inst, (sqq \o <<vQ>>) \o body)
                = LastVictims(LastVictims(pp.inst, sqq \o <<vQ>>), body)
            BY ONLY <1>a, <2>1, <4>0, ConcatProperties, LastVictimsConcat
          <5>2. LastVictims(head, body) = head BY ONLY <2>1, LastVictimsNoVictims
          <5> QED BY ONLY <4>1, <4>2, <5>1, <5>2
        <4>4. \A idx \in (Len(sqq) + 1)..Len(pipe1) :
                pipe1[idx].t = "alloc" => LastVictims(pp.inst, SubSeq(pipe1, 1, idx - 1)) = head
          <5> SUFFICES ASSUME NEW idx \in (Len(sqq) + 1)..Len(pipe1), pipe1[idx].t = "alloc"
                       PROVE  LastVictims(pp.inst, SubSeq(pipe1, 1, idx - 1)) = head OBVIOUS
          <5>0. pipe1[Len(sqq) + 1] = vQ /\ Len(body) \in Nat /\ Len(pipe1) = Len(sqq) + 1 + Len(body)
            BY ONLY <2>1, <2>2, <3>1, <4>0, ConcatProperties, LenProperties DEF pipe1
          <5>1. idx >= Len(sqq) + 2 BY ONLY <1>a, <4>0, <5>0, idx \in (Len(sqq) + 1)..Len(pipe1), pipe1[idx].t = "alloc"
          <5> DEFINE m == idx - Len(sqq) - 2
          <5>2. m \in 0..Len(body) /\ SubSeq(pipe1, 1, idx - 1) = (sqq \o <<vQ>>) \o SubSeq(body, 1, m)
            <6>1. m \in 0..Len(body) /\ Len(sqq \o <<vQ>>) = Len(sqq) + 1 /\ sqq \o <<vQ>> \in Seq(AllReqs)
                  /\ (\A j \in 1..Len(sqq) : (sqq \o <<vQ>>)[j] = sqq[j]) /\ (sqq \o <<vQ>>)[Len(sqq) + 1] = vQ
              BY ONLY <4>0, <5>0, <5>1, idx \in (Len(sqq) + 1)..Len(pipe1), ConcatProperties
            <6>2. SubSeq(body, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(body, 1, m)) = m
                  /\ \A j \in 1..m : SubSeq(body, 1, m)[j] = body[j]
              <7>1. CASE m = 0 BY ONLY <2>1, <7>1, SubSeqEmpty, EmptySeq
              <7>2. CASE m >= 1
                <8>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body)
                      /\ 1 <= m /\ m - 1 + 1 = m /\ \A j \in 1..m : 1 + j - 1 = j BY ONLY <5>0, <6>1, <7>2
                <8> QED BY ONLY <2>1, <8>1, SubSeqProp
              <7> QED BY ONLY <6>1, <7>1, <7>2
            <6>3. SubSeq(pipe1, 1, idx - 1) \in Seq(AllReqs) /\ Len(SubSeq(pipe1, 1, idx - 1)) = idx - 1
                  /\ \A j \in 1..(idx - 1) : SubSeq(pipe1, 1, idx - 1)[j] = pipe1[j]
              <7>1. 1 \in Int /\ idx - 1 \in Int /\ 1 >= 1 /\ idx - 1 <= Len(pipe1)
                    /\ 1 <= idx - 1 /\ (idx - 1) - 1 + 1 = idx - 1 /\ \A j \in 1..(idx - 1) : 1 + j - 1 = j
                BY ONLY <4>0, <5>0, <5>1, idx \in (Len(sqq) + 1)..Len(pipe1)
              <7> QED BY ONLY <2>2, <7>1, SubSeqProp
            <6>4. (sqq \o <<vQ>>) \o SubSeq(body, 1, m) \in Seq(AllReqs)
                  /\ Len((sqq \o <<vQ>>) \o SubSeq(body, 1, m)) = idx - 1
                  /\ \A j \in 1..(idx - 1) : ((sqq \o <<vQ>>) \o SubSeq(body, 1, m))[j] = pipe1[j]
              BY ONLY <4>0, <4>1, <5>0, <5>1, <6>1, <6>2, ConcatProperties
            <6> QED BY ONLY <6>1, <6>3, <6>4, SeqEqual
          <5>3. SubSeq(body, 1, m) \in Seq(AllReqs) /\ \A j \in 1..Len(SubSeq(body, 1, m)) : SubSeq(body, 1, m)[j].t # "victims"
            <6>1. CASE m = 0 BY ONLY <6>1, SubSeqEmpty, EmptySeq
            <6>2. CASE m >= 1
              <7>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(body)
                    /\ 1 <= m /\ m - 1 + 1 = m /\ \A j \in 1..m : 1 + j - 1 = j BY ONLY <5>0, <5>2, <6>2
              <7> QED BY ONLY <2>1, <7>1, SubSeqProp
            <6> QED BY ONLY <5>2, <6>1, <6>2
          <5>4. LastVictims(pp.inst, (sqq \o <<vQ>>) \o SubSeq(body, 1, m))
                = LastVictims(LastVictims(pp.inst, sqq \o <<vQ>>), SubSeq(body, 1, m))
            BY ONLY <4>0, <5>3, ConcatProperties, LastVictimsConcat
          <5> QED BY ONLY <4>2, <5>2, <5>3, <5>4, LastVictimsNoVictims
        <4> QED BY ONLY <4>3, <4>4
      <3>2. CASE head = ss.vInst
        <4>1. held1 = ss.held /\ pipe1 = pipe BY ONLY <3>2 DEF held1, pipe, pipe1
        <4>2. LastVictims(pp.inst, pipe1) = head
          <5>1. LastVictims(pp.inst, pipe) = ss.vInst BY ONLY <1>0, Zenon DEF StaleChooseAt
          <5> QED BY ONLY <3>2, <4>1, <5>1
        <4>3. \A idx \in (Len(sqq) + 1)..Len(pipe1) :
                pipe1[idx].t = "alloc" => LastVictims(pp.inst, SubSeq(pipe1, 1, idx - 1)) = head
          <5> SUFFICES ASSUME NEW idx \in (Len(sqq) + 1)..Len(pipe1), pipe1[idx].t = "alloc"
                       PROVE  LastVictims(pp.inst, SubSeq(pipe1, 1, idx - 1)) = head OBVIOUS
          <5> DEFINE pre == SubSeq(pipe1, 1, idx - 1)
                     suf == SubSeq(pipe1, idx, Len(pipe1))
          <5>1. pre \in Seq(AllReqs) /\ suf \in Seq(AllReqs) /\ pipe1 = pre \o suf
                /\ \A j \in 1..Len(suf) : suf[j].t # "victims"
            <6>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ Len(ss.held) \in Nat
                  /\ Len(pipe1) = Len(sqq) + Len(ss.held)
              BY ONLY <1>0, <4>1, LenProperties, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
            <6>2. pre \in Seq(AllReqs) /\ Len(pre) = idx - 1 /\ \A j \in 1..(idx - 1) : pre[j] = pipe1[j]
              <7>1. CASE idx = 1 BY ONLY <7>1, SubSeqEmpty, EmptySeq DEF pre
              <7>2. CASE idx >= 2
                <8>1. 1 \in Int /\ idx - 1 \in Int /\ 1 >= 1 /\ idx - 1 <= Len(pipe1)
                      /\ 1 <= idx - 1 /\ (idx - 1) - 1 + 1 = idx - 1 /\ \A j \in 1..(idx - 1) : 1 + j - 1 = j
                  BY ONLY <6>1, <7>2, idx \in (Len(sqq) + 1)..Len(pipe1)
                <8> QED BY ONLY <2>2, <8>1, SubSeqProp DEF pre
              <7> QED BY ONLY <6>1, <7>1, <7>2, idx \in (Len(sqq) + 1)..Len(pipe1)
            <6>3. suf \in Seq(AllReqs) /\ Len(suf) = Len(pipe1) - idx + 1
                  /\ \A j \in 1..(Len(pipe1) - idx + 1) : suf[j] = pipe1[idx + j - 1]
              <7>1. idx \in Int /\ Len(pipe1) \in Int /\ idx >= 1 /\ idx <= Len(pipe1)
                    /\ Len(pipe1) <= Len(pipe1)
                BY ONLY <6>1, idx \in (Len(sqq) + 1)..Len(pipe1)
              <7> QED BY ONLY <2>2, <7>1, SubSeqProp DEF suf
            <6>4. pipe1 = pre \o suf BY ONLY <2>2, <6>1, <6>2, <6>3, ConcatProperties, SeqEqual
            <6>5. \A j \in 1..Len(suf) : suf[j].t # "victims"
              <7>0. \A i \in 2..Len(ss.held) : ss.held[i].t # "victims" BY ONLY <1>0, Zenon DEF StaleChooseAt
              <7> SUFFICES ASSUME NEW j \in 1..Len(suf) PROVE suf[j].t # "victims" OBVIOUS
              <7>1. CASE j = 1 BY ONLY <6>3, <7>1, pipe1[idx].t = "alloc"
              <7>2. CASE j >= 2
                <8>1. idx + j - 1 - Len(sqq) \in 2..Len(ss.held) BY ONLY <6>1, <6>3, <7>2, idx \in (Len(sqq) + 1)..Len(pipe1), j \in 1..Len(suf)
                <8>2. pipe1[idx + j - 1] = ss.held[idx + j - 1 - Len(sqq)] BY ONLY <4>1, <6>1, <6>3, <8>1, ConcatProperties DEF pipe
                <8> QED BY ONLY <7>0, <6>3, <8>1, <8>2, j \in 1..Len(suf)
              <7> QED BY ONLY <6>3, <7>1, <7>2, j \in 1..Len(suf)
            <6> QED BY ONLY <6>2, <6>3, <6>4, <6>5
          <5>2. LastVictims(pp.inst, pipe1) = LastVictims(LastVictims(pp.inst, pre), suf)
            BY ONLY <5>1, LastVictimsConcat
          <5>3. LastVictims(LastVictims(pp.inst, pre), suf) = LastVictims(pp.inst, pre)
            BY ONLY <5>1, LastVictimsNoVictims
          <5> QED BY ONLY <4>2, <5>2, <5>3 DEF pre
        <4> QED BY ONLY <4>2, <4>3
      <3> QED BY ONLY <3>1, <3>2
    <2>4. \A r \in Req :
            /\ End(sMid, r) = End(ss, r)
            /\ AllocPipePos(pipe1, r) = AllocPipePos(pipe, r)
            /\ PinPipePos(pipe1, r) = PinPipePos(pipe, r)
            /\ CountAllocPinReq(pipe1, r) = CountAllocPinReq(pipe, r)
      <3> SUFFICES ASSUME NEW r \in Req PROVE
            /\ End(sMid, r) = End(ss, r)
            /\ AllocPipePos(pipe1, r) = AllocPipePos(pipe, r)
            /\ PinPipePos(pipe1, r) = PinPipePos(pipe, r)
            /\ CountAllocPinReq(pipe1, r) = CountAllocPinReq(pipe, r) OBVIOUS
      <3>0. End(sMid, r) = End(ss, r) BY ONLY <1>m1, EndCong
      <3> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
      <3>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
      <3>2. SumSeq(pipe1, F) = SumSeq(pipe, F)
        <4>1. CASE head = ss.vInst
          <5>1. pipe1 = pipe BY ONLY <4>1 DEF held1, pipe, pipe1
          <5> QED BY ONLY <5>1, Isa
        <4>2. CASE head # ss.vInst
          <5>1. pipe1 = sqq \o (<<vQ>> \o body) /\ SumSeq(<<vQ>>, F) = 0
            <6>0. pipe1 = sqq \o (<<vQ>> \o body) /\ F(vQ) = 0 BY ONLY <1>a, <4>2 DEF held1, pipe1, F
            <6>1. <<vQ>> = Append(<<>>, vQ) /\ <<>> \in Seq(AllReqs) BY ONLY <1>a, EmptySeq, AppendProperties
            <6>2. SumSeq(Append(<<>>, vQ), F) = SumSeq(<<>>, F) + F(vQ)
              <7>0a. <<>> \in Seq(AllReqs) BY <6>1
              <7>0b. vQ \in AllReqs BY <1>a
              <7>1. HIDE DEF F, vQ
              <7> QED BY ONLY <7>0a, <7>0b, SumSeqAppend, Isa
            <6>3. SumSeq(<<>>, F) = 0 BY ONLY SumSeqEmpty, Isa
            <6> QED BY ONLY <6>0, <6>1, <6>2, <6>3, Isa
          <5>2. SumSeq(pipe1, F) = SumSeq(sqq, F) + SumSeq(body, F)
            <6>0a. sqq \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, QueueType
            <6>0b. <<vQ>> \in Seq(AllReqs)
              <7>1. <<vQ>> = Append(<<>>, vQ) /\ <<>> \in Seq(AllReqs) BY ONLY <1>a, EmptySeq, AppendProperties
              <7> QED BY ONLY <1>a, <7>1, AppendProperties
            <6>0c. body \in Seq(AllReqs) BY ONLY <2>1
            <6>0d. <<vQ>> \o body \in Seq(AllReqs) BY ONLY <6>0b, <6>0c, ConcatProperties
            <6>1. SumSeq(sqq \o (<<vQ>> \o body), F) = SumSeq(sqq, F) + SumSeq(<<vQ>> \o body, F)
                  /\ SumSeq(<<vQ>> \o body, F) = SumSeq(<<vQ>>, F) + SumSeq(body, F)
                  /\ SumSeq(body, F) \in Nat
              <7>1. HIDE DEF F, vQ, body
              <7> QED BY ONLY <6>0a, <6>0b, <6>0c, <6>0d, <3>1, SumSeqConcat, SumSeqNat, Isa
            <6> QED BY ONLY <5>1, <6>1, Isa
          <5>3. SumSeq(ss.held, F) = SumSeq(body, F)
            <6>1. CASE ss.held # <<>> /\ ss.held[1].t = "victims"
              <7>0. ss.held \in Seq(AllReqs) /\ ss.held # <<>> BY ONLY <1>0, <6>1 DEF SchedTypeInvAt, SchedCtrlType
              <7>0b. F(Head(ss.held)) = 0 /\ Tail(ss.held) = body
                BY ONLY <2>1, <6>1, <7>0, HeadTailProperties DEF F
              <7>1. SumSeq(ss.held, F) = F(Head(ss.held)) + SumSeq(Tail(ss.held), F)
                <8>1. HIDE DEF F
                <8> QED BY ONLY <7>0, <3>1, SumSeqTail, Isa
              <7>2. SumSeq(Tail(ss.held), F) \in Nat
                <8>0. Tail(ss.held) \in Seq(AllReqs) BY ONLY <7>0, HeadTailProperties
                <8>1. HIDE DEF F
                <8> QED BY ONLY <8>0, <3>1, SumSeqNat, Isa
              <7> QED BY ONLY <7>0b, <7>1, <7>2, Isa
            <6>2. CASE ~(ss.held # <<>> /\ ss.held[1].t = "victims")
              <7>1. ss.held = body BY ONLY <2>1, <6>2
              <7> QED BY ONLY <7>1, Isa
            <6> QED BY ONLY <6>1, <6>2, Zenon
          <5>4. SumSeq(pipe, F) = SumSeq(sqq, F) + SumSeq(ss.held, F)
            <6>0a. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>1. HIDE DEF F
            <6> QED BY ONLY <6>0a, <3>1, SumSeqConcat, Isa
          <5> QED BY ONLY <5>2, <5>3, <5>4, Isa
        <4> QED BY ONLY <4>1, <4>2, Zenon
      <3>3. CountAllocPinReq(pipe1, r) = CountAllocPinReq(pipe, r)
        <4>1. CountAllocPinReq(pipe1, r) = SumSeq(pipe1, F) /\ CountAllocPinReq(pipe, r) = SumSeq(pipe, F)
          BY ONLY Isa DEF CountAllocPinReq, F
        <4> QED BY ONLY <3>2, <4>1, Isa
      <3>4. AllocPipePos(pipe1, r) = AllocPipePos(pipe, r) /\ PinPipePos(pipe1, r) = PinPipePos(pipe, r)
        <4>0. HIDE DEF F
        <4>1. \A p0 : p0 \in AllocPipePos(pipe1, r) <=> p0 \in AllocPipePos(pipe, r)
          BY ONLY <2>2b DEF AllocPipePos, Elems
        <4>2. \A p0 : p0 \in PinPipePos(pipe1, r) <=> p0 \in PinPipePos(pipe, r)
          BY ONLY <2>2b DEF PinPipePos, Elems
        <4> QED BY ONLY <4>1, <4>2, Zenon
      <3> QED BY ONLY <3>0, <3>3, <3>4
    <2>5. SchedTypeInvAt(sMid, pp, xx, sqq, <<>>, hh)
          /\ StampInvAt(sMid, pp, xx, sqq) /\ ObsInvAt(sMid, hh)
          /\ OutInvAt(sMid, pp, sqq, <<>>) /\ StoreInvAt(sMid, pp, sqq, <<>>, hh)
      <3>1. SchedTypeInvAt(sMid, pp, xx, sqq, <<>>, hh)
        <4>1. SchedPosType(sMid) BY ONLY <1>0, <1>m1 DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(sMid) BY ONLY <1>0, <1>m2 DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(sMid) BY ONLY <1>0, <1>a, <1>m3 DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(sMid) BY ONLY <1>0, <1>m4 DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(sMid) BY ONLY <1>0, <2>2, <1>m5 DEF SchedTypeInvAt, SchedCtrlType
        <4>6. PoolType(pp) /\ ExecType(xx) /\ HistFlagType(hh) /\ HistStatType(hh) BY ONLY <1>0 DEF SchedTypeInvAt
        <4>7. QueueType(sMid, pp, xx, sqq, <<>>)
          BY ONLY <1>0, <1>a, <2>2b, <1>m5 DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7 DEF SchedTypeInvAt
      <3>2. StampInvAt(sMid, pp, xx, sqq)
        BY ONLY <1>0, <1>a, <2>2b, <1>m5 DEF StampInvAt, Stamped
      <3>3. ObsInvAt(sMid, hh)
        BY ONLY <1>0, <1>m4, <1>m5 DEF ObsInvAt
      <3>4. OutInvAt(sMid, pp, sqq, <<>>)
        BY ONLY <1>0, <1>m5 DEF OutInvAt
      <3>5. StoreInvAt(sMid, pp, sqq, <<>>, hh)
        <4> DEFINE pipeMid == sqq \o sMid.held
        <4>0. pipeMid = pipe1 BY ONLY <1>m5 DEF pipeMid, pipe1
        <4>1. \A i \in 1..Len(pipeMid) :
                pipeMid[i].t = "store" /\ pipeMid[i].again =>
                   /\ hh.storeAt[pipeMid[i].k] # <<>>
                   /\ (pp.hstores > hh.storeAt[pipeMid[i].k][1]
                       \/ (hh.storeAt[pipeMid[i].k][2] = 0 /\ pp.hfree > 0))
                   /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipeMid[i].k
                   /\ ~\E j \in 1..(i - 1) : pipeMid[j].t = "store" /\ pipeMid[j].k = pipeMid[i].k
          <5>0. \A i \in 1..Len(pipe) :
                  pipe[i].t = "store" /\ pipe[i].again =>
                     /\ hh.storeAt[pipe[i].k] # <<>>
                     /\ (pp.hstores > hh.storeAt[pipe[i].k][1]
                         \/ (hh.storeAt[pipe[i].k][2] = 0 /\ pp.hfree > 0))
                     /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
            BY ONLY <1>0, Zenon DEF StoreInvAt, pipe
          <5> QED BY ONLY <5>0, <2>2c, <4>0
        <4>2. /\ sMid.stores + SumSeq(<<>>, OkStore) = pp.hstores
              /\ (\A i \in 1..Len(<<>>) :
                    <<>>[i].t = "stored" /\ ~<<>>[i].ok =>
                       /\ <<>>[i].host[1] = sMid.stores + SumSeq(SubSeq(<<>>, 1, i - 1), OkStore)
                       /\ (<<>>[i].full => <<>>[i].host[2] = 0))
              /\ (\A k \in Keys : hh.storeAt[k] # <<>> => hh.storeAt[k][1] <= pp.hstores)
              /\ (\A k \in Keys :
                    sMid.refused[k] # <<>> =>
                       /\ hh.storeAt[k] # <<>>
                       /\ sMid.refused[k][1] = hh.storeAt[k][1]
                       /\ sMid.refused[k][1] <= sMid.stores
                       /\ (sMid.refused[k][2] <= HostUnits => hh.storeAt[k][2] = 0))
              /\ (\A i \in 1..Len(<<>>) :
                    <<>>[i].t = "stored" /\ <<>>[i].q.again =>
                       /\ ~\E j \in 1..(i - 1) : <<>>[j].t = "stored" /\ <<>>[j].q.k = <<>>[i].q.k
                       /\ (~<<>>[i].ok => <<>>[i].host # hh.storeAt[<<>>[i].q.k]))
          <5>0. /\ ss.stores + SumSeq(<<>>, OkStore) = pp.hstores
                /\ (\A i \in 1..Len(<<>>) :
                      <<>>[i].t = "stored" /\ ~<<>>[i].ok =>
                         /\ <<>>[i].host[1] = ss.stores + SumSeq(SubSeq(<<>>, 1, i - 1), OkStore)
                         /\ (<<>>[i].full => <<>>[i].host[2] = 0))
                /\ (\A k \in Keys : hh.storeAt[k] # <<>> => hh.storeAt[k][1] <= pp.hstores)
                /\ (\A k \in Keys :
                      ss.refused[k] # <<>> =>
                         /\ hh.storeAt[k] # <<>>
                         /\ ss.refused[k][1] = hh.storeAt[k][1]
                         /\ ss.refused[k][1] <= ss.stores
                         /\ (ss.refused[k][2] <= HostUnits => hh.storeAt[k][2] = 0))
                /\ (\A i \in 1..Len(<<>>) :
                      <<>>[i].t = "stored" /\ <<>>[i].q.again =>
                         /\ ~\E j \in 1..(i - 1) : <<>>[j].t = "stored" /\ <<>>[j].q.k = <<>>[i].q.k
                         /\ (~<<>>[i].ok => <<>>[i].host # hh.storeAt[<<>>[i].q.k]))
            BY ONLY <1>0, Zenon DEF StoreInvAt
          <5> QED BY ONLY <5>0, <1>m3, Zenon
        <4> QED BY ONLY <4>1, <4>2, Zenon DEF StoreInvAt, pipeMid
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, <3>5
    <2>6. OwnerInvAt(sMid, pp, xx, sqq, <<>>)
      <3> DEFINE pipeMid == sqq \o sMid.held
      <3>0. pipeMid = pipe1 BY ONLY <1>m5 DEF pipeMid, pipe1
      <3>1. \A r \in Req : PipeAllocValid(pp, pipeMid, r) /\ CommitUnique(pp, xx, pipeMid, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(pp, pipeMid, r) /\ CommitUnique(pp, xx, pipeMid, r) OBVIOUS
        <4>1. PipeAllocValid(pp, pipe, r) /\ CommitUnique(pp, xx, pipe, r)
          BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt, pipe
        <4>2. PipeAllocValid(pp, pipeMid, r)
          <5>1. \A i, j \in 1..Len(pipeMid) :
                  i # j /\ pipeMid[i].t # "victims" /\ pipeMid[j].t # "victims" =>
                     \E pi, pj \in 1..Len(pipe) : pi # pj /\ pipe[pi] = pipeMid[i] /\ pipe[pj] = pipeMid[j]
            <6> SUFFICES ASSUME NEW i \in 1..Len(pipeMid), NEW j \in 1..Len(pipeMid),
                                i # j, pipeMid[i].t # "victims", pipeMid[j].t # "victims"
                         PROVE  \E pi, pj \in 1..Len(pipe) : pi # pj /\ pipe[pi] = pipeMid[i] /\ pipe[pj] = pipeMid[j] OBVIOUS
            <6>1. i < j \/ j < i BY ONLY <2>2, <3>0, i \in 1..Len(pipeMid), j \in 1..Len(pipeMid), i # j
            <6> QED BY ONLY <2>2c, <3>0, <6>1, i \in 1..Len(pipeMid), j \in 1..Len(pipeMid), pipeMid[i].t # "victims", pipeMid[j].t # "victims"
          <5>2. \A i \in 1..Len(pipeMid) :
                  pipeMid[i].t = "alloc" /\ pipeMid[i].r = r =>
                     pipeMid[i].n >= 1 /\ pipeMid[i].at + pipeMid[i].n <= Total[r]
                     /\ \A pos \in Positions(pipeMid[i].at, pipeMid[i].n) : pp.pos[r][pos] = None
            BY ONLY <4>1, <2>2c, <3>0 DEF PipeAllocValid
          <5>3. \A i \in 1..Len(pipeMid) :
                  pipeMid[i].t = "pin" /\ pipeMid[i].r = r =>
                     pipeMid[i].n >= 1 /\ pipeMid[i].n <= Prompt[r] - 1
                     /\ \A pos \in Positions(0, pipeMid[i].n) : pp.pos[r][pos] = None
            BY ONLY <4>1, <2>2c, <3>0 DEF PipeAllocValid
          <5>4. \A i, j \in 1..Len(pipeMid) :
                  i # j /\ HasReq(pipeMid[i], r) /\ HasReq(pipeMid[j], r) =>
                     /\ (pipeMid[i].t = "alloc" /\ pipeMid[j].t = "alloc" =>
                            Positions(pipeMid[i].at, pipeMid[i].n) \cap Positions(pipeMid[j].at, pipeMid[j].n) = {})
                     /\ (pipeMid[i].t = "alloc" /\ pipeMid[j].t = "pin" =>
                            Positions(pipeMid[i].at, pipeMid[i].n) \cap Positions(0, pipeMid[j].n) = {})
                     /\ ~(pipeMid[i].t = "pin" /\ pipeMid[j].t = "pin")
            <6> SUFFICES ASSUME NEW i \in 1..Len(pipeMid), NEW j \in 1..Len(pipeMid),
                                i # j, HasReq(pipeMid[i], r), HasReq(pipeMid[j], r)
                         PROVE  /\ (pipeMid[i].t = "alloc" /\ pipeMid[j].t = "alloc" =>
                                       Positions(pipeMid[i].at, pipeMid[i].n) \cap Positions(pipeMid[j].at, pipeMid[j].n) = {})
                                /\ (pipeMid[i].t = "alloc" /\ pipeMid[j].t = "pin" =>
                                       Positions(pipeMid[i].at, pipeMid[i].n) \cap Positions(0, pipeMid[j].n) = {})
                                /\ ~(pipeMid[i].t = "pin" /\ pipeMid[j].t = "pin") OBVIOUS
            <6>1. pipeMid[i].t # "victims" /\ pipeMid[j].t # "victims"
              BY ONLY HasReq(pipeMid[i], r), HasReq(pipeMid[j], r) DEF HasReq
            <6>2. PICK pi \in 1..Len(pipe), pj \in 1..Len(pipe) :
                    pi # pj /\ pipe[pi] = pipeMid[i] /\ pipe[pj] = pipeMid[j]
              BY ONLY <5>1, <6>1, i \in 1..Len(pipeMid), j \in 1..Len(pipeMid), i # j
            <6> QED BY ONLY <4>1, <6>2, HasReq(pipeMid[i], r), HasReq(pipeMid[j], r) DEF PipeAllocValid
          <5> QED BY ONLY <5>2, <5>3, <5>4, Zenon DEF PipeAllocValid
        <4>3. CommitUnique(pp, xx, pipeMid, r)
          BY ONLY <4>1, <2>2b, <2>2c, <3>0 DEF CommitUnique
        <4> QED BY ONLY <4>2, <4>3
      <3>2. \A r \in Req : sMid.st[r] \in {"wait", "done"} => ReqIdleInv(sMid, pp, xx, pipeMid, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, sMid.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(sMid, pp, xx, pipeMid, <<>>, r) OBVIOUS
        <4>1. ReqIdleInv(ss, pp, xx, pipe, <<>>, r)
          BY ONLY <1>0, <1>m1, r \in Req, sMid.st[r] \in {"wait", "done"}, Zenon DEF OwnerInvAt, pipe
        <4>2. CASE ~ss.det[r]
          <5>0. ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
            BY ONLY <4>1, <4>2, Zenon DEF ReqIdleInv
          <5>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipeMid) \cup pp.defer : HasReq(q, r)
            BY ONLY <5>0, <2>2b, <3>0 DEF HasReq
          <5> QED BY ONLY <4>1, <4>2, <5>1, <1>m1, <1>m2, Zenon DEF ReqIdleInv
        <4>3. CASE ss.det[r]
          <5>0. DetachLoc(pp, xx, pipe, <<>>, r) /\ ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r
            BY ONLY <4>1, <4>3, Zenon DEF ReqIdleInv
          <5>1. DetachLoc(pp, xx, pipeMid, <<>>, r) /\ ~\E q \in Elems(pipeMid) : q.t = "pin" /\ q.r = r
            BY ONLY <5>0, <2>2b, <2>2c, <3>0 DEF DetachLoc, HasReq
          <5> QED BY ONLY <4>1, <4>3, <5>1, <1>m1, <1>m2, Zenon DEF ReqIdleInv
        <4> QED BY ONLY <4>2, <4>3
      <3>3. \A r \in Req : sMid.st[r] = "adm" => ReqAdmInv(sMid, pp, xx, pipeMid, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, sMid.st[r] = "adm"
                     PROVE  ReqAdmInv(sMid, pp, xx, pipeMid, <<>>, r) OBVIOUS
        <4>1. ReqAdmInv(ss, pp, xx, pipe, <<>>, r)
          BY ONLY <1>0, <1>m1, r \in Req, sMid.st[r] = "adm", Zenon DEF OwnerInvAt, pipe
        <4>2. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipeMid) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
              /\ (\A i \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r => pipeMid[i].n = ss.exp[r])
              /\ ((\E q \in Elems(pipeMid) : q.t = "pin" /\ q.r = r) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r))
              /\ ((\E i \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r) =>
                     (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
                     /\ (\A i, j \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r /\ pipeMid[j].t = "alloc" /\ pipeMid[j].r = r => i < j))
          <5>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
                /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = ss.exp[r])
                /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                       \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
            BY ONLY <4>1, Zenon DEF ReqAdmInv
          <5>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipeMid) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r
            BY ONLY <5>0, <2>2b, <3>0
          <5>2. \A i \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r => pipeMid[i].n = ss.exp[r]
            BY ONLY <5>0, <2>2c, <3>0
          <5>3. (\E q \in Elems(pipeMid) : q.t = "pin" /\ q.r = r) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
            BY ONLY <2>2b, <3>0
          <5>4. (\E i \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r) =>
                   (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
                   /\ (\A i, j \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r /\ pipeMid[j].t = "alloc" /\ pipeMid[j].r = r => i < j)
            <6> SUFFICES ASSUME \E i \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r
                         PROVE  (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
                                /\ (\A i, j \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r /\ pipeMid[j].t = "alloc" /\ pipeMid[j].r = r => i < j) OBVIOUS
            <6>1. \E pi \in 1..Len(pipe) : pipe[pi].t = "pin" /\ pipe[pi].r = r
              BY ONLY <2>2c, <3>0, \E i \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r
            <6>2. \A i, j \in 1..Len(pipeMid) : pipeMid[i].t = "pin" /\ pipeMid[i].r = r /\ pipeMid[j].t = "alloc" /\ pipeMid[j].r = r => i < j
              <7> SUFFICES ASSUME NEW i \in 1..Len(pipeMid), NEW j \in 1..Len(pipeMid),
                                  pipeMid[i].t = "pin", pipeMid[i].r = r, pipeMid[j].t = "alloc", pipeMid[j].r = r, ~(i < j)
                           PROVE  FALSE OBVIOUS
              <7>1. j < i BY ONLY <2>2, <3>0, i \in 1..Len(pipeMid), j \in 1..Len(pipeMid), pipeMid[i].t = "pin", pipeMid[j].t = "alloc", ~(i < j)
              <7>2. \E pj, pi \in 1..Len(pipe) : pj < pi /\ pipe[pj] = pipeMid[j] /\ pipe[pi] = pipeMid[i]
                BY ONLY <2>2c, <3>0, <7>1, i \in 1..Len(pipeMid), j \in 1..Len(pipeMid), pipeMid[i].t = "pin", pipeMid[j].t = "alloc"
              <7> QED BY ONLY <5>0, <6>1, <7>2, pipeMid[i].t = "pin", pipeMid[i].r = r, pipeMid[j].t = "alloc", pipeMid[j].r = r
            <6> QED BY ONLY <6>1, <6>2
          <5> QED BY ONLY <5>1, <5>2, <5>3, <5>4
        <4>3. AllocPipePos(pipeMid, r) = AllocPipePos(pipe, r)
              /\ PinPipePos(pipeMid, r) = PinPipePos(pipe, r)
              /\ CountAllocPinReq(pipeMid, r) = CountAllocPinReq(pipe, r)
          BY ONLY <2>4, <3>0, r \in Req
        <4> QED BY ONLY <4>1, <4>2, <4>3, <1>m1, <1>m2, Zenon DEF ReqAdmInv
      <3>4. \A r \in Req : sMid.st[r] \in {"run", "drop"} => ReqRunInv(sMid, pp, xx, pipeMid, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, sMid.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(sMid, pp, xx, pipeMid, <<>>, r) OBVIOUS
        <4>1. ReqRunInv(ss, pp, xx, pipe, <<>>, r)
          BY ONLY <1>0, <1>m1, r \in Req, sMid.st[r] \in {"run", "drop"}, Zenon DEF OwnerInvAt, pipe
        <4>2. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipeMid) \cup pp.defer : q.t = "detach" /\ q.r = r)
              /\ (~\E q \in Elems(pipeMid) : q.t = "pin" /\ q.r = r)
              /\ (\A q \in Elems(xx.stamping) \cup Elems(pipeMid) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < ss.shr[r])
              /\ (\A q \in Elems(pipeMid) : q.t = "alloc" /\ q.r = r => q.at = End(ss, r) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r])
          <5>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r)
                /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
                /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < ss.shr[r])
                /\ (\A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r => q.at = End(ss, r) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r])
            BY ONLY <4>1, Zenon DEF ReqRunInv
          <5> QED BY ONLY <5>0, <2>2b, <3>0
        <4> QED BY ONLY <4>1, <4>2, <2>4, <3>0, <1>m1, <1>m2, r \in Req, Zenon DEF ReqRunInv
      <3> QED BY ONLY <1>0, <1>m1, <1>m2, <3>1, <3>2, <3>3, <3>4, Zenon DEF OwnerInvAt, pipeMid
    <2>7. StaleInvAt(sMid, pp, sqq, <<>>, hh)
      <3> DEFINE pipeMid == sqq \o sMid.held
      <3>0. pipeMid = pipe1 BY ONLY <1>m5 DEF pipeMid, pipe1
      <3>1. \A idx \in 1..Len(pipeMid) :
              pipeMid[idx].t = "alloc" /\ FreshAt(sMid, hh, pipeMid[idx].r) =>
                 LET H == LastVictims(pp.inst, SubSeq(pipeMid, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipeMid, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ \A j \in 1..(idx - 1) :
                       pipeMid[j].t = "pin" =>
                          \A m \in 0..(pipeMid[j].n - 1) : KeyAt(pipeMid[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sqq) =>
                        /\ H = sMid.vOrd
                        /\ \A j \in 1..Len(<<>>), k \in pp.cached :
                              AnsDropsKey(<<>>[j], k) =>
                                 \E j2 \in (j + 1)..Len(<<>>) :
                                    /\ <<>>[j2].t = "committed"
                                    /\ <<>>[j2].q.k = k
                                    /\ (k \in Evictable(pp) => sMid.st[<<>>[j2].q.r] \in {"wait", "done"}))
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipeMid), pipeMid[idx].t = "alloc", FreshAt(sMid, hh, pipeMid[idx].r)
                     PROVE  LET H == LastVictims(pp.inst, SubSeq(pipeMid, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipeMid, 1, idx), AllocN)
                               <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                            /\ \A j \in 1..(idx - 1) :
                                  pipeMid[j].t = "pin" =>
                                     \A m \in 0..(pipeMid[j].n - 1) : KeyAt(pipeMid[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sqq) =>
                                   /\ H = sMid.vOrd
                                   /\ \A j \in 1..Len(<<>>), k \in pp.cached :
                                         AnsDropsKey(<<>>[j], k) =>
                                            \E j2 \in (j + 1)..Len(<<>>) :
                                               /\ <<>>[j2].t = "committed"
                                               /\ <<>>[j2].q.k = k
                                               /\ (k \in Evictable(pp) => sMid.st[<<>>[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4>0. sqq \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ idx \in 1..Len(pipe1) /\ pipe1[idx].t = "alloc"
              /\ FreshAt(sMid, hh, pipe1[idx].r)
          BY ONLY <1>0, <3>0, idx \in 1..Len(pipeMid), pipeMid[idx].t = "alloc", FreshAt(sMid, hh, pipeMid[idx].r), LenProperties DEF SchedTypeInvAt, QueueType
        <4>1. CASE idx <= Len(sqq)
          <5>0. \A i2 \in 1..Len(sqq) :
                  sqq[i2].t = "alloc" /\ FreshAt(ss, hh, sqq[i2].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(sqq, 1, i2 - 1)) IN
                     /\ SumSeq(SubSeq(sqq, 1, i2), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(i2 - 1) :
                           sqq[j].t = "pin" =>
                              \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H)
            BY ONLY <1>0, Zenon DEF StaleChooseAt
          <5>1. \A m \in 0..Len(sqq) : SubSeq(pipe1, 1, m) = SubSeq(sqq, 1, m)
            <6> SUFFICES ASSUME NEW m \in 0..Len(sqq) PROVE SubSeq(pipe1, 1, m) = SubSeq(sqq, 1, m) OBVIOUS
            <6>1. CASE m = 0 BY ONLY <6>1, SubSeqEmpty
            <6>2. CASE m >= 1
              <7>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(sqq) /\ m <= Len(pipe1)
                    /\ 1 <= m /\ m - 1 + 1 = m /\ \A k \in 1..m : 1 + k - 1 = k
                BY ONLY <2>2, <4>0, <6>2, m \in 0..Len(sqq), ConcatProperties, LenProperties DEF pipe
              <7>2. SubSeq(pipe1, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe1, 1, m)) = m
                    /\ \A k \in 1..m : SubSeq(pipe1, 1, m)[k] = pipe1[k]
                BY ONLY <2>2, <7>1, SubSeqProp
              <7>3. SubSeq(sqq, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(sqq, 1, m)) = m
                    /\ \A k \in 1..m : SubSeq(sqq, 1, m)[k] = sqq[k]
                BY ONLY <4>0, <7>1, SubSeqProp
              <7> QED BY ONLY <2>2, <4>0, <7>1, <7>2, <7>3, SeqEqual
            <6> QED BY ONLY <4>0, <6>1, <6>2, m \in 0..Len(sqq)
          <5>2. idx \in 1..Len(sqq) /\ idx - 1 \in 0..Len(sqq) /\ pipe1[idx] = sqq[idx]
                /\ (\A j \in 1..(idx - 1) : pipe1[j] = sqq[j])
                /\ FreshAt(ss, hh, sqq[idx].r)
                /\ SubSeq(pipe1, 1, idx - 1) = SubSeq(sqq, 1, idx - 1)
                /\ SubSeq(pipe1, 1, idx) = SubSeq(sqq, 1, idx)
            BY ONLY <2>2, <1>m1, <4>0, <4>1, <5>1 DEF FreshAt
          <5> QED BY ONLY <3>0, <4>0, <4>1, <5>0, <5>2
        <4>2. CASE idx > Len(sqq)
          <5>0a. (\E r \in Req : hh.fullAt[r] > 0) => ss.stale BY ONLY <1>0, Zenon DEF StaleChooseAt
          <5>0b. \A i2 \in (Len(sqq) + 1)..Len(pipe) :
                   pipe[i2].t = "alloc" /\ FreshAt(ss, hh, pipe[i2].r) =>
                      SumSeq(SubSeq(pipe, 1, i2), AllocN)
                         <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
            BY ONLY <1>0, Zenon DEF StaleChooseAt
          <5>0c. \A q \in Elems(pipe) :
                   q.t = "pin" => \A j \in 0..(q.n - 1) : KeyAt(q.r, j) \notin Elems(ss.vOrd)
            BY ONLY <1>0, Zenon DEF StaleChooseAt
          <5>1. ss.stale
            <6>0. pipe1[idx] \in AllocReqs
              BY ONLY <2>2, <4>0, ElementOfSeq, AllReqsTag
            <6>1. pipe1[idx].r \in Req /\ hh.env \in Nat BY ONLY <1>0, <6>0 DEF AllocReqs, SchedTypeInvAt, HistStatType
            <6>2. hh.fullAt[pipe1[idx].r] > 0 BY ONLY <4>0, <6>1 DEF FreshAt
            <6> QED BY ONLY <5>0a, <6>1, <6>2
          <5>2. LastVictims(pp.inst, SubSeq(pipe1, 1, idx - 1)) = ss.vOrd
            BY ONLY <1>a, <2>2, <2>3, <4>0, <4>2, <5>1
          <5>3. SumSeq(SubSeq(pipe1, 1, idx), AllocN) <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
            BY ONLY <2>2, <1>m1, <4>0, <4>2, <5>0b DEF FreshAt
          <5>4. \A j \in 1..(idx - 1) :
                  pipe1[j].t = "pin" => \A m \in 0..(pipe1[j].n - 1) : KeyAt(pipe1[j].r, m) \notin Elems(ss.vOrd)
            BY ONLY <2>2, <2>2b, <4>0, <5>0c DEF Elems
          <5>5. \A j \in 1..Len(<<>>), k \in pp.cached :
                  AnsDropsKey(<<>>[j], k) =>
                     \E j2 \in (j + 1)..Len(<<>>) :
                        /\ <<>>[j2].t = "committed"
                        /\ <<>>[j2].q.k = k
                        /\ (k \in Evictable(pp) => sMid.st[<<>>[j2].q.r] \in {"wait", "done"})
            BY ONLY EmptySeq
          <5> QED BY ONLY <3>0, <1>m3, <5>2, <5>3, <5>4, <5>5
        <4> QED BY ONLY <4>0, <4>1, <4>2
      <3>2. LastDoneVictims(sMid.vLive, <<>>) = pp.inst
            /\ LastVictims(pp.inst, pipeMid) = sMid.vInst
            /\ (\A i \in 2..Len(sMid.held) : sMid.held[i].t # "victims")
        <4>1. ss.vLive = pp.inst BY ONLY <1>0, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <1>m3, <1>m5, <2>2, <2>3, <3>0, <4>1, LastDoneVictimsEmpty
      <3>3. \A q \in Elems(pipeMid) : q.t = "victims" => DistinctSeq(q.keys)
        <4>1. \A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys) BY ONLY <1>0, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <1>a, <2>2b, <3>0, <4>1
      <3>4. \A q \in Elems(pipeMid) :
              q.t = "pin" => \A j \in 0..(q.n - 1) : q.r \in sMid.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(sMid.vOrd)
        <4>1. \A q \in Elems(pipe) :
                q.t = "pin" => \A j \in 0..(q.n - 1) : q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd)
          BY ONLY <1>0, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <2>2b, <1>m3, <3>0, <4>1
      <3>5. /\ Elems(sMid.vOrd) \subseteq sMid.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A k \in Elems(sMid.vOrd) : \A r \in sMid.vPin[k] : r \in pp.pins[k])
            /\ (\A r \in Req : sMid.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin sMid.vPin[k])
            /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
            /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
            /\ ((\E r \in Req : hh.fullAt[r] > 0) => sMid.stale)
            /\ (\A r \in Req : sMid.st[r] = "adm" /\ sMid.exp[r] \in sMid.know[r] => hh.fullAt[r] = 0)
        <4>0. /\ Elems(ss.vOrd) \subseteq ss.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k])
              /\ (\A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k])
              /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
              /\ (\A r \in Req : hh.fullAt[r] <= hh.env + 1)
              /\ ((\E r \in Req : hh.fullAt[r] > 0) => ss.stale)
              /\ (\A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0)
          BY ONLY <1>0, Zenon DEF StaleChooseAt
        <4>1. sMid.vOrd = ss.vOrd /\ sMid.vC = ss.vC /\ sMid.vPin = ss.vPin
              /\ sMid.st = ss.st /\ sMid.exp = ss.exp /\ sMid.know = ss.know /\ sMid.stale = ss.stale
          BY ONLY <1>m1, <1>m3, <1>m4, Zenon
        <4> QED BY ONLY <4>0, <4>1, Zenon
      <3>6. /\ (\A c \in Elems(<<>>) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
            /\ (\A c \in Elems(<<>>) : c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                   c.q.r \in sMid.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(sMid.vOrd))
            /\ (\A c \in Elems(<<>>) : c.t = "committed" /\ sMid.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
            /\ (\A c \in Elems(<<>>) : c.t = "full" => ~FreshAt(sMid, hh, c.q.r))
        BY ONLY ElemsEmpty
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, Zenon DEF StaleInvAt, pipeMid
    <2> QED BY ONLY <2>2, <2>5, <2>6, <2>7 DEF SchedIndInvAt
  <1>c. \* Step 2 (`s1`): optionally appending `ListReq` preserves `SchedIndInvAt`.
        /\ SchedIndInvAt(s1, pp, xx, sqq, <<>>, hh)
        /\ \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
        /\ s1.stores = pp.hstores /\ s1.wH = pp.hfree
    <2>1. CASE ~list
      <3>1. s1 = sMid BY ONLY <1>a_s1, <2>1
      <3> QED BY ONLY <1>0, <1>b, <1>m3, <1>m4, <1>m5, <3>1
    <2>2. CASE list
      <3> DEFINE pipeMid == sqq \o sMid.held
                 pipe2 == sqq \o s1.held
      <3>0. /\ SchedTypeInvAt(sMid, pp, xx, sqq, <<>>, hh)
            /\ StampInvAt(sMid, pp, xx, sqq) /\ ObsInvAt(sMid, hh)
            /\ OutInvAt(sMid, pp, sqq, <<>>) /\ StoreInvAt(sMid, pp, sqq, <<>>, hh)
            /\ OwnerInvAt(sMid, pp, xx, sqq, <<>>) /\ StaleInvAt(sMid, pp, sqq, <<>>, hh)
        BY ONLY <1>b DEF SchedIndInvAt
      <3>s0. s1 = [ss EXCEPT !.vInst = head, !.held = Append(held1, ListReq)]
        BY ONLY <1>a_s1, <2>2
      <3>s1. s1.st = sMid.st /\ s1.comp = sMid.comp /\ s1.asked = sMid.asked /\ s1.exp = sMid.exp
             /\ s1.hit = sMid.hit /\ s1.shr = sMid.shr /\ s1.know = sMid.know /\ SchedPosShape(s1)
        BY ONLY <1>0, <1>m1, <3>s0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2. s1.infl = sMid.infl /\ s1.short = sMid.short /\ s1.pend = sMid.pend
             /\ s1.adm = sMid.adm /\ s1.det = sMid.det /\ SchedRunShape(s1)
        BY ONLY <1>0, <1>m2, <3>s0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s3. s1.vC = sMid.vC /\ s1.vPin = sMid.vPin /\ s1.vOrd = sMid.vOrd /\ s1.vInst = sMid.vInst
             /\ s1.vLive = sMid.vLive /\ s1.vH = sMid.vH /\ s1.refused = sMid.refused /\ s1.stores = sMid.stores
             /\ SchedCacheShape(s1)
        BY ONLY <1>0, <1>m3, <3>s0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s4. s1.wA = sMid.wA /\ s1.wE = sMid.wE /\ s1.wH = sMid.wH
             /\ s1.avail = sMid.avail /\ s1.seen = sMid.seen /\ s1.stale = sMid.stale /\ SchedCapShape(s1)
        BY ONLY <1>0, <1>m4, <3>s0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s5. s1.held = Append(sMid.held, ListReq) /\ s1.out = sMid.out /\ s1.preempts = sMid.preempts
             /\ s1.sched = sMid.sched /\ s1.idle = sMid.idle /\ SchedCtrlShape(s1)
        BY ONLY <1>0, <1>m5, <3>s0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>1. /\ sqq \in Seq(AllReqs) /\ sMid.held \in Seq(AllReqs)
            /\ pipeMid \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipeMid, ListReq)
            /\ Len(pipeMid) \in Nat /\ Len(pipe2) = Len(pipeMid) + 1
            /\ (\A i \in 1..Len(pipeMid) : pipe2[i] = pipeMid[i]) /\ pipe2[Len(pipeMid) + 1] = ListReq
            /\ Elems(pipe2) = Elems(pipeMid) \cup {ListReq} /\ Elems(s1.held) = Elems(sMid.held) \cup {ListReq}
        <4>1. sqq \in Seq(AllReqs) /\ sMid.held \in Seq(AllReqs)
          BY ONLY <3>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>2. pipe2 = Append(pipeMid, ListReq) BY ONLY <1>a, <3>s5, <4>1, ConcatAppendAssoc DEF pipeMid, pipe2
        <4>3. pipeMid \in Seq(AllReqs) BY ONLY <4>1, ConcatProperties DEF pipeMid
        <4> QED BY ONLY <1>a, <3>s5, <4>1, <4>2, <4>3, AppendProperties, LenProperties, ElemsAppend
      <3>4. SchedTypeInvAt(s1, pp, xx, sqq, <<>>, hh)
        <4>1. SchedPosType(s1) BY ONLY <3>0, <3>s1 DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s1) BY ONLY <3>0, <3>s2 DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s1) BY ONLY <3>0, <3>s3 DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s1) BY ONLY <3>0, <3>s4 DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s1) BY ONLY <3>0, <1>a, <3>s5, AppendProperties DEF SchedTypeInvAt, SchedCtrlType
        <4>6. PoolType(pp) /\ ExecType(xx) /\ HistFlagType(hh) /\ HistStatType(hh) BY ONLY <3>0 DEF SchedTypeInvAt
        <4>7. QueueType(s1, pp, xx, sqq, <<>>) BY ONLY <3>0, <1>a, <3>1, <3>s5 DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7 DEF SchedTypeInvAt
      <3>5. StampInvAt(s1, pp, xx, sqq) /\ ObsInvAt(s1, hh) /\ OutInvAt(s1, pp, sqq, <<>>)
            /\ StoreInvAt(s1, pp, sqq, <<>>, hh)
        <4>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <3>0, <1>a, <3>1, <3>s5 DEF StampInvAt, Stamped
        <4>2. ObsInvAt(s1, hh) BY ONLY <3>0, <3>s4, <3>s5 DEF ObsInvAt
        <4>3. OutInvAt(s1, pp, sqq, <<>>) BY ONLY <3>0, <3>s5 DEF OutInvAt
        <4>4. StoreInvAt(s1, pp, sqq, <<>>, hh)
          <5>1. \A i \in 1..Len(pipe2) :
                  pipe2[i].t = "store" /\ pipe2[i].again =>
                     /\ hh.storeAt[pipe2[i].k] # <<>>
                     /\ (pp.hstores > hh.storeAt[pipe2[i].k][1]
                         \/ (hh.storeAt[pipe2[i].k][2] = 0 /\ pp.hfree > 0))
                     /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe2[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k
            <6>0. \A i \in 1..Len(pipeMid) :
                    pipeMid[i].t = "store" /\ pipeMid[i].again =>
                       /\ hh.storeAt[pipeMid[i].k] # <<>>
                       /\ (pp.hstores > hh.storeAt[pipeMid[i].k][1]
                           \/ (hh.storeAt[pipeMid[i].k][2] = 0 /\ pp.hfree > 0))
                       /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipeMid[i].k
                       /\ ~\E j \in 1..(i - 1) : pipeMid[j].t = "store" /\ pipeMid[j].k = pipeMid[i].k
              BY ONLY <3>0, Zenon DEF StoreInvAt, pipeMid
            <6> QED BY ONLY <6>0, <1>a, <3>1
          <5> QED BY ONLY <3>0, <3>s3, <5>1, Zenon DEF StoreInvAt, pipe2
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>6. OwnerInvAt(s1, pp, xx, sqq, <<>>)
        <4>1. ListReq.t \notin {"alloc", "pin", "commit", "release", "detach"} BY ONLY <1>a
        <4> QED BY ONLY <3>0, <1>a, <3>1, <3>s1, <3>s2, <3>s5, <4>1, OwnerAppendNonReq, Zenon
      <3>7. StaleInvAt(s1, pp, sqq, <<>>, hh) /\ \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
        <4>1. sqq \in Seq(AllReqs) /\ sMid.held \in Seq(AllReqs)
              /\ ListReq \in AllReqs /\ ListReq.t \notin {"alloc", "pin", "victims"}
              /\ s1.held = Append(sMid.held, ListReq)
          BY ONLY <1>a, <3>1, <3>s5
        <4>2. s1.vLive = sMid.vLive /\ s1.vInst = sMid.vInst /\ s1.vOrd = sMid.vOrd
              /\ s1.vC = sMid.vC /\ s1.vPin = sMid.vPin
              /\ s1.st = sMid.st /\ s1.exp = sMid.exp /\ s1.know = sMid.know /\ s1.stale = sMid.stale
              /\ StaleInvAt(sMid, pp, sqq, <<>>, hh)
          BY ONLY <3>0, <3>s1, <3>s3, <3>s4, Zenon
        <4> QED BY ONLY <4>1, <4>2, StaleAppendNonReq, Zenon
      <3> QED BY ONLY <1>0, <1>m3, <1>m4, <3>4, <3>5, <3>6, <3>7, <3>s3, <3>s4 DEF SchedIndInvAt
    <2> QED BY ONLY <2>1, <2>2
  <1> QED BY ONLY <1>c, Zenon DEF s1

-----------------------------------------------------------------------------
(* Stage 7b: `Reoffer(ss)` appends re-offered `StoreReq(k, TRUE)` items.   *)

THEOREM ReofferPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh,
         SchedIndInvAt(ss, pp, xx, sqq, <<>>, hh),
         ss.stores = pp.hstores,
         ss.wH = pp.hfree,
         \A i \in 2..Len(ss.held) : ss.held[i].t # "victims"
  PROVE  LET s1 == Reoffer(ss)
         IN  /\ SchedIndInvAt(s1, pp, xx, sqq, <<>>, hh)
             /\ \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE storing == {k \in Keys : \E i \in 1..Len(ss.held \o ss.out) :
                                         (ss.held \o ss.out)[i].t = "store" /\ (ss.held \o ss.out)[i].k = k}
             again(k) == /\ ss.refused[k] # <<>>
                         /\ k \in ss.vC /\ k \notin ss.vH /\ ss.vPin[k] = {} /\ k \notin storing
                         /\ (ss.stores > ss.refused[k][1] \/ ss.wH > ss.refused[k][2])
             ks == {k \in Keys : again(k)}
  <1>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, <<>>, hh)
        /\ OutInvAt(ss, pp, sqq, <<>>)
        /\ StoreInvAt(ss, pp, sqq, <<>>, hh)
    BY DEF SchedIndInvAt
  <1>1. IsFiniteSet(ks) /\ Cardinality(ks) \in Nat /\ ks \subseteq Keys BY FS_Subset, FS_CardinalityType DEF ks
  <1>2. \* For every `k \in ks`, `k` has no `store` in `sqq \o ss.held` and satisfies the progress bound.
        \A k \in ks :
          /\ k \in Keys
          /\ hh.storeAt[k] # <<>>
          /\ (pp.hstores > hh.storeAt[k][1] \/ (hh.storeAt[k][2] = 0 /\ pp.hfree > 0))
          /\ ~\E j \in 1..Len(sqq \o ss.held) : (sqq \o ss.held)[j].t = "store" /\ (sqq \o ss.held)[j].k = k
    <2> SUFFICES ASSUME NEW k \in ks PROVE
          /\ k \in Keys
          /\ hh.storeAt[k] # <<>>
          /\ (pp.hstores > hh.storeAt[k][1] \/ (hh.storeAt[k][2] = 0 /\ pp.hfree > 0))
          /\ ~\E j \in 1..Len(sqq \o ss.held) : (sqq \o ss.held)[j].t = "store" /\ (sqq \o ss.held)[j].k = k OBVIOUS
    <2>0. k \in Keys /\ ss.refused[k] # <<>> /\ k \notin storing
          /\ (ss.stores > ss.refused[k][1] \/ ss.wH > ss.refused[k][2])
      BY ONLY k \in ks DEF ks, again
    <2>1. hh.storeAt[k] # <<>>
          /\ (pp.hstores > hh.storeAt[k][1] \/ (hh.storeAt[k][2] = 0 /\ pp.hfree > 0))
      <3>0. HIDE DEF storing, again, ks
      <3>1. ss.refused[k] # <<>> =>
              /\ hh.storeAt[k] # <<>>
              /\ ss.refused[k][1] = hh.storeAt[k][1]
              /\ ss.refused[k][1] <= ss.stores
              /\ (ss.refused[k][2] <= HostUnits => hh.storeAt[k][2] = 0)
        BY ONLY <1>0, <2>0, Zenon DEF StoreInvAt
      <3>2. ss.refused[k] \in Nat \X (0..(HostUnits + 1)) /\ HostUnits \in Nat
            /\ pp.hfree \in 0..HostUnits /\ pp.hstores \in Nat
        BY ONLY <1>0, <2>0, SchedAssumptions DEF SchedTypeInvAt, SchedCacheType, PoolType, SchedAssumptions, Sizes
      <3>3. ss.refused[k][1] \in Nat /\ ss.refused[k][2] \in 0..(HostUnits + 1)
        BY ONLY <3>2
      <3> QED BY ONLY <2>0, <3>1, <3>2, <3>3, ss.stores = pp.hstores, ss.wH = pp.hfree
    <2>2. ~\E j \in 1..Len(sqq \o ss.held) : (sqq \o ss.held)[j].t = "store" /\ (sqq \o ss.held)[j].k = k
      <3> SUFFICES ASSUME NEW j \in 1..Len(sqq \o ss.held),
                          (sqq \o ss.held)[j].t = "store", (sqq \o ss.held)[j].k = k
                   PROVE  FALSE OBVIOUS
      <3>0. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ ss.out \in Seq(AllReqs)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
      <3>1. (sqq \o ss.held)[j] \in Elems(sqq) \cup Elems(ss.held)
        <4>1. (sqq \o ss.held)[j] \in Elems(sqq \o ss.held) BY ONLY j \in 1..Len(sqq \o ss.held) DEF Elems
        <4>2. Elems(sqq \o ss.held) = Elems(sqq) \cup Elems(ss.held) BY ONLY <3>0, ElemsConcat
        <4> QED BY ONLY <4>1, <4>2
      <3>2. Elems(sqq) \subseteq Elems(ss.out)
        <4>0. HIDE DEF storing, again, ks
        <4> SUFFICES ASSUME NEW q0 \in Elems(sqq) PROVE q0 \in Elems(ss.out) OBVIOUS
        <4>1. q0 \in AllReqs BY ONLY <3>0, q0 \in Elems(sqq), ElemsSubset
        <4>2. CountReq(sqq, q0) \in Nat /\ CountReq(sqq, q0) > 0 /\ CountReq(ss.out, q0) \in Nat /\ CountAns(<<>>, q0) = 0
          BY ONLY <3>0, <4>1, q0 \in Elems(sqq), CountReqPos, CountAnsEmpty
        <4>2b. CountReq(ss.out, q0) = CountReq(sqq, q0) + (IF q0 \in pp.defer THEN 1 ELSE 0) + CountAns(<<>>, q0)
          BY ONLY <1>0, <4>1, Zenon DEF OutInvAt
        <4>3. CountReq(ss.out, q0) > 0
          <5> DEFINE a == CountReq(sqq, q0)
          <5>1. a \in Nat /\ a > 0 BY ONLY <4>2 DEF a
          <5>2. CASE q0 \in pp.defer
            <6>1. CountReq(ss.out, q0) = (a + 1) + 0 BY ONLY <4>2, <4>2b, <5>2 DEF a
            <6> QED BY ONLY <5>1, <6>1
          <5>3. CASE q0 \notin pp.defer
            <6>1. CountReq(ss.out, q0) = (a + 0) + 0 BY ONLY <4>2, <4>2b, <5>3 DEF a
            <6> QED BY ONLY <5>1, <6>1
          <5> QED BY ONLY <5>2, <5>3
        <4> QED BY ONLY <3>0, <4>1, <4>3, CountReqPos
      <3>3. (sqq \o ss.held)[j] \in Elems(ss.held \o ss.out)
        BY ONLY <3>0, <3>1, <3>2, ElemsConcat
      <3> QED BY ONLY <2>0, <3>3, (sqq \o ss.held)[j].t = "store", (sqq \o ss.held)[j].k = k
              DEF storing, Elems
    <2> QED BY ONLY <2>0, <2>1, <2>2
  <1>h_ks. HIDE DEF storing, again, ks
  <1> DEFINE StepF(st, i) == LET k == CHOOSE y \in st[2] : TRUE
                             IN << Append(st[1], StoreReq(k, TRUE)), st[2] \ {k} >>
             Q(m) == m <= Cardinality(ks) =>
               LET st == Fold(m, <<ss.held, ks>>, StepF)
                   sm == [ss EXCEPT !.held = st[1]]
               IN  /\ SchedIndInvAt(sm, pp, xx, sqq, <<>>, hh)
                   /\ \A i \in 2..Len(st[1]) : st[1][i].t # "victims"
                   /\ st[2] \subseteq ks
                   /\ IsFiniteSet(st[2])
                   /\ Cardinality(st[2]) = Cardinality(ks) - m
                   /\ \A k \in st[2] : ~\E j \in 1..Len(sqq \o st[1]) :
                         (sqq \o st[1])[j].t = "store" /\ (sqq \o st[1])[j].k = k
  <1>3. Q(0)
    <2>1. Fold(0, <<ss.held, ks>>, StepF) = <<ss.held, ks>> BY ONLY FoldZero, Isa
    <2>2. [ss EXCEPT !.held = ss.held] = ss BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>3. LET st == <<ss.held, ks>>
              sm == [ss EXCEPT !.held = st[1]]
          IN  /\ SchedIndInvAt(sm, pp, xx, sqq, <<>>, hh)
              /\ \A i \in 2..Len(st[1]) : st[1][i].t # "victims"
              /\ st[2] \subseteq ks
              /\ IsFiniteSet(st[2])
              /\ Cardinality(st[2]) = Cardinality(ks) - 0
              /\ \A k \in st[2] : ~\E j \in 1..Len(sqq \o st[1]) :
                    (sqq \o st[1])[j].t = "store" /\ (sqq \o st[1])[j].k = k
      <3>0. HIDE DEF StepF, Q
      <3>1. <<ss.held, ks>>[1] = ss.held /\ <<ss.held, ks>>[2] = ks /\ Cardinality(ks) - 0 = Cardinality(ks)
        BY ONLY <1>1
      <3> QED BY ONLY <1>1, <1>2, <2>2, <3>1,
                      SchedIndInvAt(ss, pp, xx, sqq, <<>>, hh),
                      (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
    <2> QED BY ONLY <2>1, <2>3, Isa DEF Q
  <1>4. \A m \in Nat : Q(m) => Q(m + 1)
    <2> SUFFICES ASSUME NEW m \in Nat, Q(m), m + 1 <= Cardinality(ks)
                 PROVE  LET st1 == Fold(m + 1, <<ss.held, ks>>, StepF)
                            sm1 == [ss EXCEPT !.held = st1[1]]
                        IN  /\ SchedIndInvAt(sm1, pp, xx, sqq, <<>>, hh)
                            /\ \A i \in 2..Len(st1[1]) : st1[1][i].t # "victims"
                            /\ st1[2] \subseteq ks
                            /\ IsFiniteSet(st1[2])
                            /\ Cardinality(st1[2]) = Cardinality(ks) - (m + 1)
                            /\ \A k \in st1[2] : ~\E j \in 1..Len(sqq \o st1[1]) :
                                  (sqq \o st1[1])[j].t = "store" /\ (sqq \o st1[1])[j].k = k
      BY Zenon DEF Q
    <2>0. m <= Cardinality(ks)
      <3>1. HIDE DEF StepF, Q
      <3> QED BY ONLY <1>1, m \in Nat, m + 1 <= Cardinality(ks)
    <2> DEFINE st == Fold(m, <<ss.held, ks>>, StepF)
               st1 == Fold(m + 1, <<ss.held, ks>>, StepF)
               sm == [ss EXCEPT !.held = st[1]]
               sm1 == [ss EXCEPT !.held = st1[1]]
    <2>a. st1 = StepF(st, m + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY m \in Nat, FoldStep, Isa
    <2>1. /\ SchedIndInvAt(sm, pp, xx, sqq, <<>>, hh)
          /\ \A i \in 2..Len(st[1]) : st[1][i].t # "victims"
          /\ st[2] \subseteq ks /\ IsFiniteSet(st[2])
          /\ Cardinality(st[2]) = Cardinality(ks) - m
          /\ \A k \in st[2] : ~\E j \in 1..Len(sqq \o st[1]) :
                (sqq \o st[1])[j].t = "store" /\ (sqq \o st[1])[j].k = k
      BY ONLY <2>0, Q(m), Isa DEF Q
    <2>b. HIDE DEF StepF, st, st1, Q
    <2>m0. /\ SchedTypeInvAt(sm, pp, xx, sqq, <<>>, hh)
           /\ StampInvAt(sm, pp, xx, sqq) /\ ObsInvAt(sm, hh)
           /\ OutInvAt(sm, pp, sqq, <<>>) /\ StoreInvAt(sm, pp, sqq, <<>>, hh)
           /\ OwnerInvAt(sm, pp, xx, sqq, <<>>) /\ StaleInvAt(sm, pp, sqq, <<>>, hh)
      BY ONLY <2>1 DEF SchedIndInvAt
    <2>m1. sm1.st = sm.st /\ sm1.comp = sm.comp /\ sm1.asked = sm.asked /\ sm1.exp = sm.exp
           /\ sm1.hit = sm.hit /\ sm1.shr = sm.shr /\ sm1.know = sm.know /\ SchedPosShape(sm1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>m2. sm1.infl = sm.infl /\ sm1.short = sm.short /\ sm1.pend = sm.pend
           /\ sm1.adm = sm.adm /\ sm1.det = sm.det /\ SchedRunShape(sm1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>m3. sm1.vC = sm.vC /\ sm1.vPin = sm.vPin /\ sm1.vOrd = sm.vOrd /\ sm1.vInst = sm.vInst
           /\ sm1.vLive = sm.vLive /\ sm1.vH = sm.vH /\ sm1.refused = sm.refused /\ sm1.stores = sm.stores
           /\ SchedCacheShape(sm1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>m4. sm1.wA = sm.wA /\ sm1.wE = sm.wE /\ sm1.wH = sm.wH
           /\ sm1.avail = sm.avail /\ sm1.seen = sm.seen /\ sm1.stale = sm.stale /\ SchedCapShape(sm1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>m5. sm1.held = st1[1] /\ sm.held = st[1] /\ sm1.out = sm.out /\ sm1.preempts = sm.preempts
           /\ sm1.sched = sm.sched /\ sm1.idle = sm.idle /\ SchedCtrlShape(sm1)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>b2. HIDE DEF sm, sm1
    <2>2. st[2] # {} BY ONLY <1>1, <2>1, m \in Nat, m + 1 <= Cardinality(ks), FS_EmptySet
    <2> DEFINE k0 == CHOOSE y \in st[2] : TRUE
               stQ == StoreReq(k0, TRUE)
               pipe == sqq \o sm.held
               pipe2 == sqq \o sm1.held
    <2>3. k0 \in st[2] /\ k0 \in ks /\ k0 \in Keys
          /\ stQ \in StoreReqs /\ stQ \in AllReqs /\ stQ.t = "store" /\ stQ.k = k0 /\ stQ.again
          /\ AllocN(stQ) = 0
      BY ONLY <1>1, <2>1, <2>2 DEF k0, stQ, StoreReq, StoreReqs, AllReqs, AllocN
    <2>4. st1 = <<Append(st[1], stQ), st[2] \ {k0}>> BY ONLY <2>a DEF StepF, k0, stQ
    <2>5. /\ sqq \in Seq(AllReqs) /\ sm.held \in Seq(AllReqs)
          /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipe, stQ)
          /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
          /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = stQ
          /\ Elems(pipe2) = Elems(pipe) \cup {stQ} /\ Elems(sm1.held) = Elems(sm.held) \cup {stQ}
          /\ st1[1] = Append(st[1], stQ) /\ st1[2] = st[2] \ {k0}
      <3>1. sqq \in Seq(AllReqs) /\ sm.held \in Seq(AllReqs)
            /\ st1[1] = Append(st[1], stQ) /\ st1[2] = st[2] \ {k0}
        BY ONLY <2>m0, <2>4 DEF SchedTypeInvAt, SchedCtrlType, QueueType
      <3>2. pipe2 = Append(pipe, stQ) BY ONLY <2>3, <2>m5, <3>1, ConcatAppendAssoc DEF pipe, pipe2
      <3>3. pipe \in Seq(AllReqs) BY ONLY <3>1, ConcatProperties DEF pipe
      <3> QED BY ONLY <2>3, <2>m5, <3>1, <3>2, <3>3, AppendProperties, LenProperties, ElemsAppend
    <2>7. /\ st1[2] \subseteq ks
          /\ IsFiniteSet(st1[2]) /\ Cardinality(st1[2]) = Cardinality(ks) - (m + 1)
          /\ \A k \in st1[2] : ~\E j \in 1..Len(sqq \o st1[1]) :
                (sqq \o st1[1])[j].t = "store" /\ (sqq \o st1[1])[j].k = k
      <3>1. st1[2] \subseteq ks /\ IsFiniteSet(st1[2]) /\ Cardinality(st1[2]) = Cardinality(ks) - (m + 1)
        BY ONLY <1>1, <2>1, <2>3, <2>5, m \in Nat, m + 1 <= Cardinality(ks), FS_RemoveElement
      <3>2. \A k \in st1[2] : ~\E j \in 1..Len(sqq \o st1[1]) :
              (sqq \o st1[1])[j].t = "store" /\ (sqq \o st1[1])[j].k = k
        BY ONLY <2>1, <2>3, <2>5, <2>m5 DEF pipe, pipe2
      <3> QED BY ONLY <3>1, <3>2
    <2>8. StoreInvAt(sm1, pp, sqq, <<>>, hh)
      <3>1. \A i \in 1..Len(pipe2) :
              pipe2[i].t = "store" /\ pipe2[i].again =>
                 /\ hh.storeAt[pipe2[i].k] # <<>>
                 /\ (pp.hstores > hh.storeAt[pipe2[i].k][1]
                     \/ (hh.storeAt[pipe2[i].k][2] = 0 /\ pp.hfree > 0))
                 /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe2[i].k
                 /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k
        <4>0. \A i \in 1..Len(pipe) :
                pipe[i].t = "store" /\ pipe[i].again =>
                   /\ hh.storeAt[pipe[i].k] # <<>>
                   /\ (pp.hstores > hh.storeAt[pipe[i].k][1]
                       \/ (hh.storeAt[pipe[i].k][2] = 0 /\ pp.hfree > 0))
                   /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe[i].k
                   /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
          BY ONLY <2>m0, Zenon DEF StoreInvAt, pipe
        <4> QED BY ONLY <4>0, <1>2, <2>1, <2>3, <2>5, <2>m5, EmptySeq DEF pipe
      <3> QED BY ONLY <2>m0, <2>m3, <3>1, Zenon DEF StoreInvAt, pipe2
    <2>9. SchedIndInvAt(sm1, pp, xx, sqq, <<>>, hh) /\ \A i \in 2..Len(st1[1]) : st1[1][i].t # "victims"
      <3>1. SchedTypeInvAt(sm1, pp, xx, sqq, <<>>, hh)
        <4>1. SchedPosType(sm1) BY ONLY <2>m0, <2>m1 DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(sm1) BY ONLY <2>m0, <2>m2 DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(sm1) BY ONLY <2>m0, <2>m3 DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(sm1) BY ONLY <2>m0, <2>m4 DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(sm1) BY ONLY <2>m0, <2>3, <2>5, <2>m5, AppendProperties DEF SchedTypeInvAt, SchedCtrlType
        <4>6. PoolType(pp) /\ ExecType(xx) /\ HistFlagType(hh) /\ HistStatType(hh) BY ONLY <2>m0 DEF SchedTypeInvAt
        <4>7. QueueType(sm1, pp, xx, sqq, <<>>) BY ONLY <2>m0, <2>3, <2>5, <2>m5 DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7 DEF SchedTypeInvAt
      <3>2. StampInvAt(sm1, pp, xx, sqq) /\ ObsInvAt(sm1, hh) /\ OutInvAt(sm1, pp, sqq, <<>>)
        <4>1. StampInvAt(sm1, pp, xx, sqq) BY ONLY <2>m0, <2>3, <2>5, <2>m5 DEF StampInvAt, Stamped
        <4>2. ObsInvAt(sm1, hh) BY ONLY <2>m0, <2>m4, <2>m5 DEF ObsInvAt
        <4>3. OutInvAt(sm1, pp, sqq, <<>>) BY ONLY <2>m0, <2>m5 DEF OutInvAt
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>3. OwnerInvAt(sm1, pp, xx, sqq, <<>>)
        <4>1. stQ.t \notin {"alloc", "pin", "commit", "release", "detach"} /\ sm1.held = Append(sm.held, stQ)
          BY ONLY <2>3, <2>5, <2>m5
        <4> QED BY ONLY <2>m0, <2>3, <2>5, <2>m1, <2>m2, <4>1, OwnerAppendNonReq, Zenon
      <3>4. StaleInvAt(sm1, pp, sqq, <<>>, hh) /\ \A i \in 2..Len(sm1.held) : sm1.held[i].t # "victims"
        <4>1. sqq \in Seq(AllReqs) /\ sm.held \in Seq(AllReqs)
              /\ stQ \in AllReqs /\ stQ.t \notin {"alloc", "pin", "victims"}
              /\ sm1.held = Append(sm.held, stQ)
          BY ONLY <2>3, <2>5, <2>m5
        <4>2. sm1.vLive = sm.vLive /\ sm1.vInst = sm.vInst /\ sm1.vOrd = sm.vOrd
              /\ sm1.vC = sm.vC /\ sm1.vPin = sm.vPin
              /\ sm1.st = sm.st /\ sm1.exp = sm.exp /\ sm1.know = sm.know /\ sm1.stale = sm.stale
              /\ StaleInvAt(sm, pp, sqq, <<>>, hh)
          BY ONLY <2>m0, <2>m1, <2>m3, <2>m4, Zenon
        <4> QED BY ONLY <4>1, <4>2, StaleAppendNonReq, Zenon
      <3> QED BY ONLY <2>8, <2>m5, <3>1, <3>2, <3>3, <3>4 DEF SchedIndInvAt
    <2> QED BY ONLY <2>7, <2>9, Zenon DEF st1, sm1
  <1>5. HIDE DEF Q
  <1>6. \A m \in Nat : Q(m) BY ONLY <1>3, <1>4, NatInduction, Isa
  <1>7. Fold(Cardinality(ks), <<ss.held, ks>>, StepF)[1] = OfferKeys(ss.held, ks)
    <2>1. \A i \in 1..Cardinality(ks) : \A st :
             StepF(st, i) = LET k == CHOOSE y \in st[2] : TRUE
                            IN << Append(st[1], StoreReq(k, TRUE)), st[2] \ {k} >>
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF OfferKeys
  <1>8. Reoffer(ss) = [ss EXCEPT !.held = OfferKeys(ss.held, ks)]
    <2>1. {k \in Keys :
             /\ ss.refused[k] # <<>>
             /\ k \in ss.vC /\ k \notin ss.vH /\ ss.vPin[k] = {} /\ k \notin storing
             /\ ("StoreLoop" \in Hazards \/ ss.stores > ss.refused[k][1] \/ ss.wH > ss.refused[k][2])} = ks
      BY ONLY SchedAssumptions DEF SchedAssumptions, Design, ks, again
    <2>2. HIDE DEF OfferKeys, StepF, storing, again, ks
    <2> QED BY ONLY <2>1, Isa DEF Reoffer, storing
  <1>9. HIDE DEF StepF
  <1>10. Q(Cardinality(ks)) BY ONLY <1>1, <1>6, Zenon
  <1>11. LET st == Fold(Cardinality(ks), <<ss.held, ks>>, StepF)
             sm == [ss EXCEPT !.held = st[1]]
         IN  /\ SchedIndInvAt(sm, pp, xx, sqq, <<>>, hh)
             /\ \A i \in 2..Len(st[1]) : st[1][i].t # "victims"
    <2>1. Cardinality(ks) <= Cardinality(ks) BY ONLY <1>1
    <2> QED BY ONLY <1>10, <2>1, Isa DEF Q
  <1>12. Reoffer(ss).held = OfferKeys(ss.held, ks)
    BY ONLY <1>0, <1>8 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1> QED BY ONLY <1>7, <1>8, <1>11, <1>12, Zenon

-----------------------------------------------------------------------------
(* Stage 8: `PostAll` moves a prefix of `held` onto `sq` and `out`.        *)

LEMMA PostAllProp ==
  ASSUME NEW held \in Seq(AllReqs), NEW out \in Seq(AllReqs)
  PROVE  LET post == PostAll(held, out)
         IN  /\ post[1] \in Seq(AllReqs) /\ post[2] \in Seq(AllReqs) /\ post[3] \in Seq(AllReqs)
             /\ post[3] \o post[1] = held
             /\ post[2] = out \o post[3]
  <1> DEFINE StepF(acc, i) == PostStep(acc, held[i])
             Q(k) == k <= Len(held) =>
               LET acc == Fold(k, << <<>>, out, <<>>, FALSE >>, StepF)
               IN  /\ acc[1] \in Seq(AllReqs) /\ acc[2] \in Seq(AllReqs) /\ acc[3] \in Seq(AllReqs)
                   /\ acc[4] \in BOOLEAN
                   /\ (~acc[4] => acc[1] = <<>>)
                   /\ acc[3] \o acc[1] = SubSeq(held, 1, k)
                   /\ acc[2] = out \o acc[3]
  <1>1. Len(held) \in Nat BY LenProperties
  <1>2. Q(0)
    <2>1. Fold(0, << <<>>, out, <<>>, FALSE >>, StepF) = << <<>>, out, <<>>, FALSE >> BY ONLY FoldZero, Isa
    <2>2. <<>> \o <<>> = <<>> /\ out \o <<>> = out /\ SubSeq(held, 1, 0) = <<>>
      BY EmptySeq, ConcatEmptySeq, SubSeqEmpty
    <2> QED BY <2>1, <2>2, EmptySeq DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(held)
                 PROVE  LET acc1 == Fold(k + 1, << <<>>, out, <<>>, FALSE >>, StepF)
                        IN  /\ acc1[1] \in Seq(AllReqs) /\ acc1[2] \in Seq(AllReqs) /\ acc1[3] \in Seq(AllReqs)
                            /\ acc1[4] \in BOOLEAN
                            /\ (~acc1[4] => acc1[1] = <<>>)
                            /\ acc1[3] \o acc1[1] = SubSeq(held, 1, k + 1)
                            /\ acc1[2] = out \o acc1[3]
      BY DEF Q
    <2> DEFINE acc == Fold(k, << <<>>, out, <<>>, FALSE >>, StepF)
               acc1 == Fold(k + 1, << <<>>, out, <<>>, FALSE >>, StepF)
               q == held[k + 1]
    <2>0. k <= Len(held) /\ k + 1 \in 1..Len(held) /\ q \in AllReqs BY <1>1, ElementOfSeq
    <2>a. acc1 = StepF(acc, k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep, Isa
    <2>1. /\ acc[1] \in Seq(AllReqs) /\ acc[2] \in Seq(AllReqs) /\ acc[3] \in Seq(AllReqs)
          /\ acc[4] \in BOOLEAN /\ (~acc[4] => acc[1] = <<>>)
          /\ acc[3] \o acc[1] = SubSeq(held, 1, k) /\ acc[2] = out \o acc[3]
      BY <2>0 DEF Q
    <2>2. Append(SubSeq(held, 1, k), q) = SubSeq(held, 1, k + 1)
      <3>1. SubSeq(held, 1, k) \in Seq(AllReqs) /\ Len(SubSeq(held, 1, k)) = k
            /\ \A j \in 1..k : SubSeq(held, 1, k)[j] = held[j]
        <4>1. CASE k = 0 BY ONLY <1>1, <4>1, SubSeqEmpty, EmptySeq
        <4>2. CASE k >= 1
          <5>1. 1 \in Int /\ k \in Int /\ 1 >= 1 /\ k <= Len(held)
                /\ 1 <= k /\ k - 1 + 1 = k /\ \A j \in 1..k : 1 + j - 1 = j
            BY ONLY <1>1, <2>0, <4>2, k \in Nat
          <5> QED BY ONLY held \in Seq(AllReqs), <5>1, SubSeqProp
        <4> QED BY ONLY <4>1, <4>2, k \in Nat
      <3>2. SubSeq(held, 1, k + 1) \in Seq(AllReqs) /\ Len(SubSeq(held, 1, k + 1)) = k + 1
            /\ \A j \in 1..(k + 1) : SubSeq(held, 1, k + 1)[j] = held[j]
        <4>1. 1 \in Int /\ k + 1 \in Int /\ 1 >= 1 /\ k + 1 <= Len(held)
              /\ 1 <= k + 1 /\ (k + 1) - 1 + 1 = k + 1 /\ \A j \in 1..(k + 1) : 1 + j - 1 = j
          BY ONLY <1>1, <2>0, k \in Nat, k + 1 <= Len(held)
        <4> QED BY ONLY held \in Seq(AllReqs), <4>1, SubSeqProp
      <3>3a. Append(SubSeq(held, 1, k), q) \in Seq(AllReqs)
             /\ Len(Append(SubSeq(held, 1, k), q)) = k + 1
             /\ (\A j \in 1..k : Append(SubSeq(held, 1, k), q)[j] = SubSeq(held, 1, k)[j])
             /\ Append(SubSeq(held, 1, k), q)[k + 1] = q
        BY ONLY <2>0, <3>1, k \in Nat, AppendProperties
      <3>3. Append(SubSeq(held, 1, k), q) \in Seq(AllReqs)
            /\ Len(Append(SubSeq(held, 1, k), q)) = k + 1
            /\ \A j \in 1..(k + 1) : Append(SubSeq(held, 1, k), q)[j] = held[j]
        BY ONLY <3>1, <3>3a, k \in Nat DEF q
      <3> QED BY ONLY <3>2, <3>3, SeqEqual
    <2>b. HIDE DEF StepF, acc, acc1, Q
    <2>3. acc1 = PostStep(acc, q) BY ONLY <2>a DEF StepF, q
    <2>4. CASE acc[4] \/ SumSeq(acc[2], Cost) + Cost(q) > Ring
      <3>1. acc1 = <<Append(acc[1], q), acc[2], acc[3], TRUE>> BY <2>3, <2>4 DEF PostStep
      <3>2. acc[3] \o Append(acc[1], q) = Append(acc[3] \o acc[1], q)
        BY <2>0, <2>1, ConcatAppendAssoc
      <3> QED BY <2>0, <2>1, <2>2, <3>1, <3>2, AppendProperties DEF acc1
    <2>5. CASE ~(acc[4] \/ SumSeq(acc[2], Cost) + Cost(q) > Ring)
      <3>1. acc1 = <<acc[1], Append(acc[2], q), Append(acc[3], q), FALSE>> BY <2>3, <2>5 DEF PostStep
      <3>2. acc[1] = <<>> /\ acc[3] \o <<>> = acc[3] /\ Append(acc[3], q) \o <<>> = Append(acc[3], q)
        BY <2>0, <2>1, <2>5, EmptySeq, AppendProperties, ConcatEmptySeq
      <3>3. Append(out \o acc[3], q) = out \o Append(acc[3], q)
        BY <2>0, <2>1, ConcatAppendAssoc
      <3> QED BY <2>0, <2>1, <2>2, <3>1, <3>2, <3>3, AppendProperties DEF acc1
    <2> QED BY <2>4, <2>5
  <1>4. HIDE DEF Q
  <1>5. \A k \in Nat : Q(k) BY ONLY <1>2, <1>3, NatInduction, Isa
  <1>6. Fold(Len(held), << <<>>, out, <<>>, FALSE >>, StepF) = PostAll(held, out)
    <2>1. \A i \in 1..Len(held) : \A acc : StepF(acc, i) = PostStep(acc, held[i]) BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF PostAll
  <1>7. SubSeq(held, 1, Len(held)) = held BY SubSeqFull
  <1>8. HIDE DEF StepF
  <1> QED BY ONLY <1>1, <1>5, <1>6, <1>7 DEF Q

THEOREM PostAllPres ==
  ASSUME NEW s7, NEW pp, NEW x2, NEW sqq, NEW h2,
         SchedIndInvAt(s7, pp, x2, sqq, <<>>, h2),
         \A i \in 2..Len(s7.held) : s7.held[i].t # "victims"
  PROVE  LET post == PostAll(s7.held, s7.out)
             s8 == [s7 EXCEPT !.held = post[1], !.out = post[2]]
             sq2 == sqq \o post[3]
         IN  SchedIndInvAt(s8, pp, x2, sq2, <<>>, h2)
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE post == PostAll(s7.held, s7.out)
             s8 == [s7 EXCEPT !.held = post[1], !.out = post[2]]
             sq2 == sqq \o post[3]
             pipe == sqq \o s7.held
             pipe2 == sq2 \o s8.held
  <1>0. /\ SchedTypeInvAt(s7, pp, x2, sqq, <<>>, h2)
        /\ StampInvAt(s7, pp, x2, sqq) /\ ObsInvAt(s7, h2)
        /\ OutInvAt(s7, pp, sqq, <<>>) /\ StoreInvAt(s7, pp, sqq, <<>>, h2)
        /\ OwnerInvAt(s7, pp, x2, sqq, <<>>) /\ StaleInvAt(s7, pp, sqq, <<>>, h2)
    BY DEF SchedIndInvAt
  <1>a0. post[1] \in Seq(AllReqs) /\ post[2] \in Seq(AllReqs) /\ post[3] \in Seq(AllReqs)
         /\ post[3] \o post[1] = s7.held /\ post[2] = s7.out \o post[3]
    <2>1. s7.held \in Seq(AllReqs) /\ s7.out \in Seq(AllReqs)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType
    <2> QED BY ONLY <2>1, PostAllProp DEF post
  <1>hp. HIDE DEF post
  <1>s1. s8.st = s7.st /\ s8.comp = s7.comp /\ s8.asked = s7.asked /\ s8.exp = s7.exp
         /\ s8.hit = s7.hit /\ s8.shr = s7.shr /\ s8.know = s7.know /\ SchedPosShape(s8)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>s2. s8.infl = s7.infl /\ s8.short = s7.short /\ s8.pend = s7.pend
         /\ s8.adm = s7.adm /\ s8.det = s7.det /\ SchedRunShape(s8)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>s3. s8.vC = s7.vC /\ s8.vPin = s7.vPin /\ s8.vOrd = s7.vOrd /\ s8.vInst = s7.vInst
         /\ s8.vLive = s7.vLive /\ s8.vH = s7.vH /\ s8.refused = s7.refused /\ s8.stores = s7.stores
         /\ SchedCacheShape(s8)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>s4. s8.wA = s7.wA /\ s8.wE = s7.wE /\ s8.wH = s7.wH
         /\ s8.avail = s7.avail /\ s8.seen = s7.seen /\ s8.stale = s7.stale /\ SchedCapShape(s8)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>s5. s8.held = post[1] /\ s8.out = post[2] /\ s8.preempts = s7.preempts
         /\ s8.sched = s7.sched /\ s8.idle = s7.idle /\ SchedCtrlShape(s8)
    BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>hs. HIDE DEF s8
  <1>a. /\ post[1] \in Seq(AllReqs) /\ post[2] \in Seq(AllReqs) /\ post[3] \in Seq(AllReqs)
        /\ post[3] \o post[1] = s7.held /\ post[2] = s7.out \o post[3]
        /\ sq2 = sqq \o post[3] /\ sq2 \in Seq(AllReqs) /\ pipe2 = pipe
        /\ Elems(s8.held) \subseteq Elems(s7.held) /\ Elems(post[3]) \subseteq Elems(s7.held)
        /\ Elems(s8.out) = Elems(s7.out) \cup Elems(post[3])
        /\ Elems(sq2) = Elems(sqq) \cup Elems(post[3])
        /\ Elems(sq2) \subseteq Elems(pipe)
        /\ Len(sq2) >= Len(sqq) /\ Len(sqq) \in Nat /\ Len(sq2) \in Nat
        /\ \A i \in 2..Len(s8.held) : s8.held[i].t # "victims"
    <2>1. s7.held \in Seq(AllReqs) /\ s7.out \in Seq(AllReqs) /\ sqq \in Seq(AllReqs)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
    <2>2. pipe2 = pipe
      BY ONLY <2>1, <1>a0, <1>s5, ConcatAssociative DEF pipe, pipe2, sq2
    <2>3. \A i \in 2..Len(s8.held) : s8.held[i].t # "victims"
      <3> SUFFICES ASSUME NEW i \in 2..Len(s8.held) PROVE s8.held[i].t # "victims" OBVIOUS
      <3>1. Len(post[3]) \in Nat /\ Len(post[1]) \in Nat /\ Len(s7.held) = Len(post[3]) + Len(post[1])
        BY ONLY <1>a0, LenProperties, ConcatProperties
      <3>2. Len(post[3]) + i \in 2..Len(s7.held) /\ s7.held[Len(post[3]) + i] = post[1][i]
        BY ONLY <1>s5, <1>a0, <3>1, i \in 2..Len(s8.held), ConcatProperties
      <3> QED BY ONLY <1>s5, <3>2, \A j \in 2..Len(s7.held) : s7.held[j].t # "victims"
    <2>4. Elems(s7.held) = Elems(post[3]) \cup Elems(post[1])
          /\ Elems(s8.out) = Elems(s7.out) \cup Elems(post[3])
          /\ Elems(sq2) = Elems(sqq) \cup Elems(post[3])
          /\ Elems(pipe) = Elems(sqq) \cup Elems(s7.held)
      <3>1. Elems(s7.held) = Elems(post[3]) \cup Elems(post[1]) BY ONLY <1>a0, ElemsConcat
      <3>2. Elems(s8.out) = Elems(s7.out) \cup Elems(post[3]) BY ONLY <1>a0, <1>s5, <2>1, ElemsConcat
      <3>3. Elems(sq2) = Elems(sqq) \cup Elems(post[3]) BY ONLY <1>a0, <2>1, ElemsConcat DEF sq2
      <3>4. Elems(pipe) = Elems(sqq) \cup Elems(s7.held) BY ONLY <2>1, ElemsConcat DEF pipe
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>5. sq2 = sqq \o post[3] /\ sq2 \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ Len(post[3]) \in Nat
          /\ Len(sq2) = Len(sqq) + Len(post[3]) /\ Len(sq2) \in Nat
      BY ONLY <1>a0, <2>1, ConcatProperties, LenProperties DEF sq2
    <2> QED BY ONLY <1>a0, <1>s5, <2>2, <2>3, <2>4, <2>5
  <1>hs2. HIDE DEF sq2, pipe, pipe2
  <1>1. SchedTypeInvAt(s8, pp, x2, sq2, <<>>, h2)
        /\ StampInvAt(s8, pp, x2, sq2) /\ ObsInvAt(s8, h2)
        /\ StoreInvAt(s8, pp, sq2, <<>>, h2)
        /\ OwnerInvAt(s8, pp, x2, sq2, <<>>)
    <2>1. SchedTypeInvAt(s8, pp, x2, sq2, <<>>, h2)
      <3>1. SchedPosType(s8) BY ONLY <1>0, <1>s1 DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s8) BY ONLY <1>0, <1>s2 DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s8) BY ONLY <1>0, <1>s3 DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s8) BY ONLY <1>0, <1>s4 DEF SchedTypeInvAt, SchedCapType
      <3>5. SchedCtrlType(s8) BY ONLY <1>0, <1>a, <1>s5 DEF SchedTypeInvAt, SchedCtrlType
      <3>6. PoolType(pp) /\ ExecType(x2) /\ HistFlagType(h2) /\ HistStatType(h2) BY ONLY <1>0 DEF SchedTypeInvAt
      <3>7. QueueType(s8, pp, x2, sq2, <<>>) BY ONLY <1>0, <1>a, <1>s5 DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <3>7 DEF SchedTypeInvAt
    <2>2. StampInvAt(s8, pp, x2, sq2) BY ONLY <1>0, <1>a, <1>s5 DEF StampInvAt
    <2>3. ObsInvAt(s8, h2) BY ONLY <1>0, <1>s4, <1>s5 DEF ObsInvAt
    <2>4. StoreInvAt(s8, pp, sq2, <<>>, h2)
      <3>0. StoreInvAt(s7, pp, sqq, <<>>, h2) BY ONLY <1>0, Zenon
      <3>1. sq2 \o s8.held = sqq \o s7.held BY ONLY <1>a DEF pipe, pipe2
      <3>2. s8.stores = s7.stores /\ s8.refused = s7.refused BY ONLY <1>s3
      <3>3. /\ s8.stores + SumSeq(<<>>, OkStore) = pp.hstores
            /\ (\A i \in 1..Len(<<>>) :
                  <<>>[i].t = "stored" /\ ~<<>>[i].ok =>
                     /\ <<>>[i].host[1] = s8.stores + SumSeq(SubSeq(<<>>, 1, i - 1), OkStore)
                     /\ (<<>>[i].full => <<>>[i].host[2] = 0))
            /\ (\A k \in Keys : h2.storeAt[k] # <<>> => h2.storeAt[k][1] <= pp.hstores)
            /\ (\A k \in Keys :
                  s8.refused[k] # <<>> =>
                     /\ h2.storeAt[k] # <<>>
                     /\ s8.refused[k][1] = h2.storeAt[k][1]
                     /\ s8.refused[k][1] <= s8.stores
                     /\ (s8.refused[k][2] <= HostUnits => h2.storeAt[k][2] = 0))
            /\ (\A i \in 1..Len(<<>>) :
                  <<>>[i].t = "stored" /\ <<>>[i].q.again =>
                     /\ ~\E j \in 1..(i - 1) : <<>>[j].t = "stored" /\ <<>>[j].q.k = <<>>[i].q.k
                     /\ (~<<>>[i].ok => <<>>[i].host # h2.storeAt[<<>>[i].q.k]))
        BY ONLY <3>0, <3>2, Zenon DEF StoreInvAt
      <3>4a. \A i \in 1..Len(sqq \o s7.held) :
               (sqq \o s7.held)[i].t = "store" /\ (sqq \o s7.held)[i].again =>
                  /\ h2.storeAt[(sqq \o s7.held)[i].k] # <<>>
                  /\ (pp.hstores > h2.storeAt[(sqq \o s7.held)[i].k][1]
                      \/ (h2.storeAt[(sqq \o s7.held)[i].k][2] = 0 /\ pp.hfree > 0))
                  /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = (sqq \o s7.held)[i].k
                  /\ ~\E j \in 1..(i - 1) : (sqq \o s7.held)[j].t = "store" /\ (sqq \o s7.held)[j].k = (sqq \o s7.held)[i].k
        BY ONLY <3>0, Zenon DEF StoreInvAt
      <3>4. \A i \in 1..Len(sq2 \o s8.held) :
              (sq2 \o s8.held)[i].t = "store" /\ (sq2 \o s8.held)[i].again =>
                 /\ h2.storeAt[(sq2 \o s8.held)[i].k] # <<>>
                 /\ (pp.hstores > h2.storeAt[(sq2 \o s8.held)[i].k][1]
                     \/ (h2.storeAt[(sq2 \o s8.held)[i].k][2] = 0 /\ pp.hfree > 0))
                 /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = (sq2 \o s8.held)[i].k
                 /\ ~\E j \in 1..(i - 1) : (sq2 \o s8.held)[j].t = "store" /\ (sq2 \o s8.held)[j].k = (sq2 \o s8.held)[i].k
        BY ONLY <3>4a, <3>1, Zenon
      <3> QED BY ONLY <3>3, <3>4, Zenon DEF StoreInvAt
    <2>5. OwnerInvAt(s8, pp, x2, sq2, <<>>)
      <3>0. \A r \in Req : End(s8, r) = End(s7, r) BY ONLY <1>s1, EndCong
      <3>0p. pipe2 = pipe BY ONLY <1>a
      <3>1. \A r \in Req : s8.st[r] \in {"wait", "done"} => ReqIdleInv(s8, pp, x2, pipe2, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s8.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s8, pp, x2, pipe2, <<>>, r) OBVIOUS
        <4>1. ReqIdleInv(s7, pp, x2, pipe2, <<>>, r)
          BY ONLY <1>0, <1>s1, <3>0p, r \in Req, s8.st[r] \in {"wait", "done"}, Zenon DEF OwnerInvAt, pipe
        <4> QED BY ONLY <4>1, <1>s1, <1>s2, Zenon DEF ReqIdleInv
      <3>2. \A r \in Req : s8.st[r] = "adm" => ReqAdmInv(s8, pp, x2, pipe2, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s8.st[r] = "adm"
                     PROVE  ReqAdmInv(s8, pp, x2, pipe2, <<>>, r) OBVIOUS
        <4>1. ReqAdmInv(s7, pp, x2, pipe2, <<>>, r)
          BY ONLY <1>0, <1>s1, <3>0p, r \in Req, s8.st[r] = "adm", Zenon DEF OwnerInvAt, pipe
        <4> QED BY ONLY <4>1, <1>s1, <1>s2, Zenon DEF ReqAdmInv
      <3>3. \A r \in Req : s8.st[r] \in {"run", "drop"} => ReqRunInv(s8, pp, x2, pipe2, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s8.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(s8, pp, x2, pipe2, <<>>, r) OBVIOUS
        <4>1. ReqRunInv(s7, pp, x2, pipe2, <<>>, r)
          BY ONLY <1>0, <1>s1, <3>0p, r \in Req, s8.st[r] \in {"run", "drop"}, Zenon DEF OwnerInvAt, pipe
        <4>2. End(s8, r) = End(s7, r) BY ONLY <3>0, r \in Req
        <4> QED BY ONLY <4>1, <4>2, <1>s1, <1>s2, Zenon DEF ReqRunInv
      <3> QED BY ONLY <1>0, <1>a, <1>s1, <1>s2, <3>1, <3>2, <3>3, Zenon DEF OwnerInvAt, pipe, pipe2
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>2. OutInvAt(s8, pp, sq2, <<>>)
    <2>0. s7.out \in Seq(AllReqs) /\ sqq \in Seq(AllReqs) /\ s7.held \in Seq(AllReqs)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
    <2>1. \A q \in AllReqs :
            CountReq(s8.out, q) = CountReq(sq2, q) + (IF q \in pp.defer THEN 1 ELSE 0) + CountAns(<<>>, q)
      <3> SUFFICES ASSUME NEW q \in AllReqs PROVE
            CountReq(s8.out, q) = CountReq(sq2, q) + (IF q \in pp.defer THEN 1 ELSE 0) + CountAns(<<>>, q) OBVIOUS
      <3>1. CountReq(s8.out, q) = CountReq(s7.out, q) + CountReq(post[3], q)
            /\ CountReq(sq2, q) = CountReq(sqq, q) + CountReq(post[3], q)
        BY ONLY <2>0, <1>a, <1>s5, CountReqConcat
      <3>2. CountReq(sqq, q) \in Nat /\ CountReq(post[3], q) \in Nat /\ CountAns(<<>>, q) = 0
        BY ONLY <2>0, <1>a, CountReqPos, CountAnsEmpty
      <3>3. CountReq(s7.out, q) = CountReq(sqq, q) + (IF q \in pp.defer THEN 1 ELSE 0) + CountAns(<<>>, q)
        BY ONLY <1>0, q \in AllReqs, Zenon DEF OutInvAt
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>2. \A q \in Elems(sq2) : q.t \in Stamped => q \notin pp.defer
      <3> SUFFICES ASSUME NEW q \in Elems(sq2), q.t \in Stamped, q \in pp.defer PROVE FALSE OBVIOUS
      <3>1. q \in AllReqs /\ q.t # "release" /\ q \in Elems(pipe)
        BY ONLY <1>0, <1>a, q \in Elems(sq2), ElemsSubset DEF SchedTypeInvAt, QueueType
      <3>2. CASE q.t = "commit"
        <4>1. q \in CommitReqs /\ q.r \in Req BY ONLY <3>1, <3>2, AllReqsTag DEF CommitReqs
        <4>2. CommitUnique(pp, x2, pipe, q.r) BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt, pipe
        <4> QED BY ONLY <3>1, <3>2, <4>1, <4>2, q \in pp.defer DEF CommitUnique
      <3>3. CASE q.t = "detach"
        <4>1. q \in DetachReqs /\ q.r \in Req BY ONLY <3>1, <3>3, AllReqsTag DEF DetachReqs
        <4>2. s7.st[q.r] \in {"wait", "done", "adm", "run", "drop"} BY ONLY <1>0, <4>1 DEF SchedTypeInvAt, SchedPosType
        <4>3. s7.st[q.r] \in {"wait", "done"} /\ s7.det[q.r]
          <5>1. s7.st[q.r] # "adm"
            <6>1. s7.st[q.r] = "adm" => ~\E q0 \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : q0.t \in {"detach", "commit"} /\ q0.r = q.r
              BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt, ReqAdmInv, pipe
            <6> QED BY ONLY <6>1, <3>1, <3>3
          <5>2. s7.st[q.r] \notin {"run", "drop"}
            <6>1. s7.st[q.r] \in {"run", "drop"} => ~\E q0 \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : q0.t = "detach" /\ q0.r = q.r
              BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt, ReqRunInv, pipe
            <6> QED BY ONLY <6>1, <3>1, <3>3
          <5>3. ~s7.det[q.r] => ~\E q0 \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q0, q.r)
            BY ONLY <1>0, <4>1, <4>2, <5>1, <5>2, Zenon DEF OwnerInvAt, ReqIdleInv, pipe
          <5>4. HasReq(q, q.r) BY ONLY <3>3 DEF HasReq
          <5> QED BY ONLY <4>2, <5>1, <5>2, <5>3, <5>4, <3>1
        <4>4. DetachLoc(pp, x2, pipe, <<>>, q.r)
          BY ONLY <1>0, <4>1, <4>3, Zenon DEF OwnerInvAt, ReqIdleInv, pipe
        <4>5. HasReq(q, q.r) BY ONLY <3>3 DEF HasReq
        <4> QED BY ONLY <3>1, <3>3, <4>4, <4>5, q \in pp.defer, EmptySeq, ElemsEmpty DEF DetachLoc, Elems
      <3> QED BY ONLY <3>1, <3>2, <3>3, q.t \in Stamped DEF Stamped
    <2>3. \A i, j \in 1..Len(sq2) : i # j /\ sq2[i].t \in Stamped => sq2[i] # sq2[j]
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq2), NEW j \in 1..Len(sq2),
                          i # j, sq2[i].t \in Stamped, sq2[i] = sq2[j]
                   PROVE  FALSE OBVIOUS
      <3>1. i \in 1..Len(pipe) /\ j \in 1..Len(pipe) /\ pipe[i] = sq2[i] /\ pipe[j] = sq2[j]
            /\ sq2[i] \in AllReqs /\ sq2[i].t # "release"
        BY ONLY <1>0, <2>0, <1>a, <1>s5, i \in 1..Len(sq2), j \in 1..Len(sq2), ConcatProperties, LenProperties, ElementOfSeq
        DEF SchedTypeInvAt, QueueType, Elems, pipe2
      <3>2. CASE sq2[i].t = "commit"
        <4>1. sq2[i] \in CommitReqs /\ sq2[i].r \in Req BY ONLY <3>1, <3>2, AllReqsTag DEF CommitReqs
        <4>2. CommitUnique(pp, x2, pipe, sq2[i].r) BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt, pipe
        <4> QED BY ONLY <3>1, <3>2, <4>1, <4>2, i # j, sq2[i] = sq2[j] DEF CommitUnique
      <3>3. CASE sq2[i].t = "detach"
        <4>1. sq2[i] \in DetachReqs /\ sq2[i].r \in Req BY ONLY <3>1, <3>3, AllReqsTag DEF DetachReqs
        <4>2. pipe[i] \in Elems(pipe) BY ONLY <3>1 DEF Elems
        <4>3. s7.st[sq2[i].r] \in {"wait", "done", "adm", "run", "drop"} BY ONLY <1>0, <4>1 DEF SchedTypeInvAt, SchedPosType
        <4>4. s7.st[sq2[i].r] \in {"wait", "done"} /\ s7.det[sq2[i].r]
          <5>1. s7.st[sq2[i].r] # "adm"
            <6>1. s7.st[sq2[i].r] = "adm" => ~\E q0 \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : q0.t \in {"detach", "commit"} /\ q0.r = sq2[i].r
              BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt, ReqAdmInv, pipe
            <6> QED BY ONLY <6>1, <3>1, <3>3, <4>2
          <5>2. s7.st[sq2[i].r] \notin {"run", "drop"}
            <6>1. s7.st[sq2[i].r] \in {"run", "drop"} => ~\E q0 \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : q0.t = "detach" /\ q0.r = sq2[i].r
              BY ONLY <1>0, <4>1, Zenon DEF OwnerInvAt, ReqRunInv, pipe
            <6> QED BY ONLY <6>1, <3>1, <3>3, <4>2
          <5>3. ~s7.det[sq2[i].r] => ~\E q0 \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q0, sq2[i].r)
            BY ONLY <1>0, <4>1, <4>3, <5>1, <5>2, Zenon DEF OwnerInvAt, ReqIdleInv, pipe
          <5>4. HasReq(pipe[i], sq2[i].r) BY ONLY <3>1, <3>3 DEF HasReq
          <5> QED BY ONLY <4>3, <5>1, <5>2, <5>3, <5>4, <4>2
        <4>5. DetachLoc(pp, x2, pipe, <<>>, sq2[i].r)
          BY ONLY <1>0, <4>1, <4>4, Zenon DEF OwnerInvAt, ReqIdleInv, pipe
        <4>6. HasReq(pipe[i], sq2[i].r) BY ONLY <3>1, <3>3 DEF HasReq
        <4> QED BY ONLY <3>1, <3>3, <4>2, <4>5, <4>6, i # j, sq2[i] = sq2[j], EmptySeq, ElemsEmpty DEF DetachLoc
      <3> QED BY ONLY <3>1, <3>2, <3>3, sq2[i].t \in Stamped DEF Stamped
    <2>4. SumSeq(s8.out, AllocN) = SumSeq(sq2, AllocN) + SumSeq(<<>>, LAMBDA c : AllocN(c.q))
      <3>1. SumSeq(s8.out, AllocN) = SumSeq(s7.out, AllocN) + SumSeq(post[3], AllocN)
            /\ SumSeq(sq2, AllocN) = SumSeq(sqq, AllocN) + SumSeq(post[3], AllocN)
            /\ SumSeq(sqq, AllocN) \in Nat /\ SumSeq(post[3], AllocN) \in Nat
        <4>0a. s7.out \in Seq(AllReqs) /\ sqq \in Seq(AllReqs) /\ post[3] \in Seq(AllReqs)
          BY ONLY <2>0, <1>a
        <4>0b. s8.out = s7.out \o post[3] /\ sq2 = sqq \o post[3] BY ONLY <1>a, <1>s5
        <4>1. HIDE DEF AllocN, post, sq2, s8
        <4> QED BY ONLY <4>0a, <4>0b, AllocNNat, SumSeqConcat, SumSeqNat, Isa
      <3>2. SumSeq(<<>>, LAMBDA c : AllocN(c.q)) = 0 BY ONLY SumSeqEmpty, Isa
      <3>3. SumSeq(s7.out, AllocN) = SumSeq(sqq, AllocN) + SumSeq(<<>>, LAMBDA c : AllocN(c.q))
        BY ONLY <1>0, Zenon DEF OutInvAt
      <3> QED BY ONLY <3>1, <3>2, <3>3, Isa
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4 DEF OutInvAt
  <1>3. StaleInvAt(s8, pp, sq2, <<>>, h2)
    <2>0. s8.vLive = s7.vLive /\ s8.vInst = s7.vInst /\ s8.vOrd = s7.vOrd /\ s8.vC = s7.vC
          /\ s8.vPin = s7.vPin /\ s8.st = s7.st /\ s8.exp = s7.exp /\ s8.know = s7.know
          /\ s8.stale = s7.stale
      BY ONLY <1>s1, <1>s3, <1>s4, Zenon
    <2>1. /\ LastDoneVictims(s8.vLive, <<>>) = pp.inst
          /\ LastVictims(pp.inst, pipe2) = s8.vInst
          /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(s8.held) : s8.held[i].t # "victims")
          /\ (\A c \in Elems(<<>>) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
          /\ Elems(s8.vOrd) \subseteq s8.vC
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A k \in Elems(s8.vOrd) : \A r \in s8.vPin[k] : r \in pp.pins[k])
          /\ (\A q \in Elems(pipe2) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s8.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s8.vOrd))
          /\ (\A c \in Elems(<<>>) :
                c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                   c.q.r \in s8.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s8.vOrd))
          /\ (\A r \in Req : s8.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s8.vPin[k])
          /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
          /\ (\A c \in Elems(<<>>) :
                c.t = "committed" /\ s8.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
          /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
          /\ ((\E r \in Req : h2.fullAt[r] > 0) => s8.stale)
          /\ (\A r \in Req : s8.st[r] = "adm" /\ s8.exp[r] \in s8.know[r] => h2.fullAt[r] = 0)
          /\ (\A c \in Elems(<<>>) : c.t = "full" => ~FreshAt(s8, h2, c.q.r))
      <3>0. /\ LastDoneVictims(s7.vLive, <<>>) = pp.inst
            /\ LastVictims(pp.inst, pipe) = s7.vInst
            /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A c \in Elems(<<>>) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
            /\ Elems(s7.vOrd) \subseteq s7.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A k \in Elems(s7.vOrd) : \A r \in s7.vPin[k] : r \in pp.pins[k])
            /\ (\A q \in Elems(pipe) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s7.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s7.vOrd))
            /\ (\A c \in Elems(<<>>) :
                  c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                     c.q.r \in s7.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s7.vOrd))
            /\ (\A r \in Req : s7.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s7.vPin[k])
            /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
            /\ (\A c \in Elems(<<>>) :
                  c.t = "committed" /\ s7.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
            /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
            /\ ((\E r \in Req : h2.fullAt[r] > 0) => s7.stale)
            /\ (\A r \in Req : s7.st[r] = "adm" /\ s7.exp[r] \in s7.know[r] => h2.fullAt[r] = 0)
            /\ (\A c \in Elems(<<>>) : c.t = "full" => ~FreshAt(s7, h2, c.q.r))
        BY ONLY <1>0, Zenon DEF StaleInvAt, pipe
      <3>1. pipe2 = pipe /\ (\A i \in 2..Len(s8.held) : s8.held[i].t # "victims")
            /\ (\A r : FreshAt(s8, h2, r) <=> FreshAt(s7, h2, r))
        BY ONLY <1>a, <2>0, Zenon DEF FreshAt
      <3>2a. /\ LastDoneVictims(s8.vLive, <<>>) = pp.inst
             /\ LastVictims(pp.inst, pipe2) = s8.vInst
             /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
             /\ (\A i \in 2..Len(s8.held) : s8.held[i].t # "victims")
             /\ (\A c \in Elems(<<>>) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
        BY ONLY <3>0, <3>1, <1>s3, Zenon
      <3>2b. /\ Elems(s8.vOrd) \subseteq s8.vC
             /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
             /\ (\A k \in Elems(s8.vOrd) : \A r \in s8.vPin[k] : r \in pp.pins[k])
             /\ (\A q \in Elems(pipe2) :
                   q.t = "pin" => \A j \in 0..(q.n - 1) :
                      q.r \in s8.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s8.vOrd))
        BY ONLY <3>0, <3>1, <1>s3, Zenon
      <3>3a. /\ (\A c \in Elems(<<>>) :
                   c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                      c.q.r \in s8.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s8.vOrd))
             /\ (\A r \in Req : s8.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s8.vPin[k])
             /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
             /\ (\A c \in Elems(<<>>) :
                   c.t = "committed" /\ s8.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k])
        BY ONLY <3>0, <1>s1, <1>s3, Zenon
      <3>3b0. /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
              /\ ((\E r \in Req : h2.fullAt[r] > 0) => s7.stale)
              /\ (\A r \in Req : s7.st[r] = "adm" /\ s7.exp[r] \in s7.know[r] => h2.fullAt[r] = 0)
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3>3b. /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
             /\ ((\E r \in Req : h2.fullAt[r] > 0) => s8.stale)
             /\ (\A r \in Req : s8.st[r] = "adm" /\ s8.exp[r] \in s8.know[r] => h2.fullAt[r] = 0)
        BY ONLY <3>3b0, <1>s1, <1>s4, Zenon
      <3>3c. \A c \in Elems(<<>>) : c.t = "full" => ~FreshAt(s8, h2, c.q.r)
        BY ONLY ElemsEmpty
      <3> QED BY ONLY <3>2a, <3>2b, <3>3a, <3>3b, <3>3c, Zenon
    <2>2. \A idx \in 1..Len(pipe2) :
            pipe2[idx].t = "alloc" /\ FreshAt(s8, h2, pipe2[idx].r) =>
               LET H == LastVictims(pp.inst, SubSeq(pipe2, 1, idx - 1)) IN
               /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                  <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
               /\ \A j \in 1..(idx - 1) :
                     pipe2[j].t = "pin" =>
                        \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
               /\ (idx > Len(sq2) =>
                      /\ H = s8.vOrd
                      /\ \A j \in 1..Len(<<>>), k \in pp.cached :
                            AnsDropsKey(<<>>[j], k) =>
                               \E j2 \in (j + 1)..Len(<<>>) :
                                  /\ <<>>[j2].t = "committed"
                                  /\ <<>>[j2].q.k = k
                                  /\ (k \in Evictable(pp) => s8.st[<<>>[j2].q.r] \in {"wait", "done"}))
      <3>0. \A idx \in 1..Len(pipe) :
              pipe[idx].t = "alloc" /\ FreshAt(s7, h2, pipe[idx].r) =>
                 LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ \A j \in 1..(idx - 1) :
                       pipe[j].t = "pin" =>
                          \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sqq) =>
                        /\ H = s7.vOrd
                        /\ \A j \in 1..Len(<<>>), k \in pp.cached :
                              AnsDropsKey(<<>>[j], k) =>
                                 \E j2 \in (j + 1)..Len(<<>>) :
                                    /\ <<>>[j2].t = "committed"
                                    /\ <<>>[j2].q.k = k
                                    /\ (k \in Evictable(pp) => s7.st[<<>>[j2].q.r] \in {"wait", "done"}))
        BY ONLY <1>0, Zenon DEF StaleInvAt, pipe
      <3>1a. \A idx \in 1..Len(pipe2) : idx > Len(sq2) => idx > Len(sqq)
        BY ONLY <1>a
      <3>1b. pipe2 = pipe /\ (\A r : FreshAt(s8, h2, r) <=> FreshAt(s7, h2, r))
        BY ONLY <1>a, <2>0, Zenon DEF FreshAt
      <3> QED BY ONLY <3>0, <3>1a, <3>1b, <2>0
    <2> QED BY ONLY <2>1, <2>2, Zenon DEF StaleInvAt, pipe2
  <1> QED BY ONLY <1>1, <1>2, <1>3, Zenon DEF SchedIndInvAt, post, s8, sq2

-----------------------------------------------------------------------------
(* Complete `Step` preservation theorem: `SchedIndInv /\ Step => SchedIndInv'`. *)

THEOREM StepStep == SchedIndInv /\ Step => SchedIndInv'
  <1> SUFFICES ASSUME SchedIndInv, Step PROVE SchedIndInv' OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE o == ApplyOutputs(s, x)
             a == ApplyAnswers(o[1], o[2], [h EXCEPT !.fulls = 0], cq)
             s1 == a[1]
             x1 == a[2]
             h1 == a[3]
             s2 == ReadCapWords(s1, p)
             read == Max(0, s2.wA + (IF s2.stale THEN 0 ELSE BeyondHead(s2)) - LeftHead(s2) - Taking(s2))
             s3 == [s2 EXCEPT !.avail = read, !.seen = read]
             s4 == Start(s3)
  <1>1. SchedMidInvAt(o[1], p, o[2], sq, cq, h) /\ ~o[2].finished
        /\ o[2].done = x.done /\ o[2].launched = x.launched
    BY ONLY SchedIndInv, ApplyOutputsPres DEF SchedIndInv, o
  <1>h_o. HIDE DEF o
  <1>2. SchedMidInvAt(s1, p, x1, sq, <<>>, h1) /\ ~x1.finished
        /\ s1.vLive = p.inst /\ s1.stores = p.hstores
        /\ SumSeq(s1.out, AllocN) = SumSeq(sq, AllocN)
    BY ONLY <1>1, ApplyAnswersPres DEF a, s1, x1, h1
  <1>h_a. HIDE DEF a, s1, x1, h1
  <1>2b. s3 = ReadCap(s1, p) /\ s4 = Start(ReadCap(s1, p))
    BY ONLY Zenon DEF s2, read, s3, s4, ReadCap
  <1>3. SchedChooseInvAt(s4, p, x1, sq, h1)
    <2>1. s2.wA = WordAvailable(p) /\ s2.wE = WordEvictable(p) /\ s2.wH = p.hfree
      BY ONLY <1>2 DEF s2, ReadCapWords, SchedMidInvAt, SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>2. s4 = Start([ [s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree]
                       EXCEPT !.avail = Max(0, WordAvailable(p)
                                               + (IF [s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree].stale
                                                  THEN 0
                                                  ELSE BeyondHead([s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree]))
                                               - LeftHead([s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree])
                                               - Taking([s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree])),
                              !.seen = Max(0, WordAvailable(p)
                                              + (IF [s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree].stale
                                                 THEN 0
                                                 ELSE BeyondHead([s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree]))
                                              - LeftHead([s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree])
                                              - Taking([s1 EXCEPT !.wA = WordAvailable(p), !.wE = WordEvictable(p), !.wH = p.hfree])) ])
      BY ONLY <2>1, Zenon DEF s2, ReadCapWords, read, s3, s4
    <2> QED BY ONLY <1>2, <2>2, ReadCapStartPres
  <1>h_s4. HIDE DEF s2, read, s3, s4
  <1>4. PICK rows \in StepChoices(s4, x1) :
          LET res == StepApplyChoice(s4, x1, h1, p, rows)
              post == PostAll(res[1].held, res[1].out)
          IN /\ s' = [res[1] EXCEPT !.held = post[1], !.out = post[2]]
             /\ x' = res[2]
             /\ sq' = sq \o post[3]
             /\ cq' = <<>>
             /\ h' = res[3]
             /\ UNCHANGED p
    BY ONLY Step, <1>2b, Zenon DEF Step, o, a, s1, x1, h1
  <1> DEFINE wd == JudgeStall(s4, x1, rows)
             s5 == StepLaunchS(wd[1], rows)
             x2 == StepLaunchX(x1, rows)
             h2 == StepHist(s4, x1, h1, rows, wd[2])
             ah == AheadAll(s5, x2, p)
             s6 == AdmitAll(ah[1])
             s7i == Install(s6)
             s7 == Reoffer(s7i)
             post == PostAll(s7.held, s7.out)
  <1>4b. /\ s' = [s7 EXCEPT !.held = post[1], !.out = post[2]]
         /\ x' = ah[2]
         /\ sq' = sq \o post[3]
         /\ cq' = <<>>
         /\ h' = h2
         /\ p' = p
    <2>1. StepApplyChoice(s4, x1, h1, p, rows) = <<s7, ah[2], h2>>
      BY ONLY Zenon DEF StepApplyChoice, wd, s5, x2, h2, ah, s6, s7i, s7
    <2>h. HIDE DEF wd, s5, x2, h2, ah, s6, s7i, s7, post
    <2> QED BY ONLY <1>4, <2>1 DEF post
  <1>5. SchedChooseInvAt(s5, p, x2, sq, h2)
    <2>1. rows \in IF s4.sched = "custom"
                   THEN {ans \in SUBSET Req : Check(s4, x1, ans)}
                   ELSE {ArrivalBatch(s4, x1)}
      BY ONLY <1>4, Zenon DEF StepChoices
    <2> QED BY ONLY <1>2, <1>3, <2>1, ChooseLaunchPres, Isa
            DEF wd, s5, x2, h2, StepLaunchS, StepLaunchX, StepHist
  <1>h_5. HIDE DEF wd, s5, x2, h2
  <1>6. SchedChooseInvAt(ah[1], p, ah[2], sq, h2)
    BY ONLY <1>5, AheadAllPres, Zenon DEF ah
  <1>h_6. HIDE DEF ah
  <1>7. SchedChooseInvAt(s6, p, ah[2], sq, h2)
    BY ONLY <1>6, AdmitAllPres, Zenon DEF s6
  <1>h_7. HIDE DEF s6
  <1>8. SchedIndInvAt(s7i, p, ah[2], sq, <<>>, h2)
        /\ s7i.stores = p.hstores /\ s7i.wH = p.hfree
        /\ \A i \in 2..Len(s7i.held) : s7i.held[i].t # "victims"
    BY ONLY <1>7, InstallPres, Zenon DEF s7i
  <1>h_8. HIDE DEF s7i
  <1>9. SchedIndInvAt(s7, p, ah[2], sq, <<>>, h2)
        /\ \A i \in 2..Len(s7.held) : s7.held[i].t # "victims"
    BY ONLY <1>8, ReofferPres, Zenon DEF s7
  <1>h_9. HIDE DEF s7
  <1>10. SchedIndInvAt([s7 EXCEPT !.held = post[1], !.out = post[2]], p, ah[2], sq \o post[3], <<>>, h2)
    BY ONLY <1>9, PostAllPres, Zenon DEF post
  <1> QED BY ONLY <1>4b, <1>10, Zenon DEF SchedIndInv
=============================================================================
