-------------------------- MODULE SchedStepChoose ---------------------------
(***************************************************************************)
(* Stages 3 to 6 of `Step`: capacity read + `Start`, checked schedule      *)
(* choice + `JudgeStall` + launch, `AheadAll` (asks ahead & preemption),   *)
(* and `AdmitAll` (prefix admission).                                      *)
(***************************************************************************)
EXTENDS SchedStepApply

-----------------------------------------------------------------------------
(* Intra-step invariant after `ApplyAnswers` drains `cq` to `<<>>`, held   *)
(* across Stages 3 (`read_capacity` + `Start`), 4 (`Check`/`ArrivalBatch`  *)
(* + `JudgeStall` + launch), 5 (`AheadAll`), and 6 (`AdmitAll`) until      *)
(* `Install` restores full `StaleInvAt`.                                   *)

StaleChooseAt(ss, pp, sqq, hh) ==
    LET pipe == sqq \o ss.held IN
    /\ ss.vLive = pp.inst
    /\ LastVictims(pp.inst, pipe) = ss.vInst
    /\ \A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys)
    /\ \A i \in 2..Len(ss.held) : ss.held[i].t # "victims"
    /\ Elems(ss.vOrd) \subseteq ss.vC
    /\ \A k \in Keys : k \notin pp.cached => pp.pins[k] = {}
    /\ \A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k]
    /\ \A q \in Elems(pipe) :
          q.t = "pin" => \A j \in 0..(q.n - 1) :
             q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd)
    /\ \A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k]
    /\ \A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]]
    /\ \A r \in Req : hh.fullAt[r] <= hh.env + 1
    /\ (\E r \in Req : hh.fullAt[r] > 0) => ss.stale
    /\ \A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0
    /\ \A idx \in 1..Len(sqq) :
          sqq[idx].t = "alloc" /\ FreshAt(ss, hh, sqq[idx].r) =>
             LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
             /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
             /\ \A j \in 1..(idx - 1) :
                   sqq[j].t = "pin" =>
                      \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H)
    /\ \A idx \in (Len(sqq) + 1)..Len(pipe) :
          pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
             SumSeq(SubSeq(pipe, 1, idx), AllocN)
                <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
    /\ (ss.stale /\ ss.avail > 0) =>
          ss.avail + SumSeq(pipe, AllocN)
             <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))

SchedChooseInvAt(ss, pp, xx, sqq, hh) ==
    /\ SchedTypeInvAt(ss, pp, xx, sqq, <<>>, hh)
    /\ StampInvAt(ss, pp, xx, sqq)
    /\ ObsInvAt(ss, hh)
    /\ OutInvAt(ss, pp, sqq, <<>>)
    /\ StoreInvAt(ss, pp, sqq, <<>>, hh)
    /\ OwnerInvAt(ss, pp, xx, sqq, <<>>)
    /\ StaleChooseAt(ss, pp, sqq, hh)
    /\ ss.stores = pp.hstores
    /\ ss.wH = pp.hfree

-----------------------------------------------------------------------------
(* Small set & sequence helpers for Stages 3 to 6.                         *)

LEMMA CardDiffSubset ==
  ASSUME NEW A, NEW B, NEW C,
         IsFiniteSet(A), IsFiniteSet(C), A \cap B \subseteq C
  PROVE  /\ IsFiniteSet(A \ B)
         /\ Cardinality(A) <= Cardinality(A \ B) + Cardinality(C)
  <1> DEFINE D == A \ B
             I == A \cap B
  <1>1. D \subseteq A /\ I \subseteq A /\ D \cap I = {} /\ D \cup I = A OBVIOUS
  <1>2. IsFiniteSet(D) /\ IsFiniteSet(I) BY <1>1, FS_Subset
  <1>3. Cardinality(I) <= Cardinality(C) BY FS_Subset
  <1>4. Cardinality(A) = Cardinality(D) + Cardinality(I) - Cardinality(D \cap I)
    BY <1>1, <1>2, FS_Union
  <1>5. Cardinality(D \cap I) = 0 BY <1>1, FS_EmptySet
  <1>6. Cardinality(A) \in Nat /\ Cardinality(D) \in Nat /\ Cardinality(I) \in Nat /\ Cardinality(C) \in Nat
    BY <1>2, FS_CardinalityType
  <1> QED BY <1>2, <1>3, <1>4, <1>5, <1>6

LEMMA ConcatAppendAssoc ==
  ASSUME NEW S, NEW a \in Seq(S), NEW b \in Seq(S), NEW e \in S
  PROVE  a \o Append(b, e) = Append(a \o b, e)
  <1>1. Len(a) \in Nat /\ Len(b) \in Nat BY LenProperties
  <1>2a. Append(b, e) \in Seq(S) /\ a \o b \in Seq(S) BY ConcatProperties, AppendProperties
  <1>2. Append(b, e) \in Seq(S) /\ a \o Append(b, e) \in Seq(S)
        /\ a \o b \in Seq(S) /\ Append(a \o b, e) \in Seq(S)
    BY <1>2a, ConcatProperties, AppendProperties
  <1>3. Len(a \o Append(b, e)) = Len(a) + Len(b) + 1
        /\ Len(Append(a \o b, e)) = Len(a) + Len(b) + 1
    BY <1>1, <1>2, ConcatProperties, AppendProperties
  <1>4. \A i \in 1..(Len(a) + Len(b) + 1) : (a \o Append(b, e))[i] = Append(a \o b, e)[i]
    <2> SUFFICES ASSUME NEW i \in 1..(Len(a) + Len(b) + 1)
                 PROVE  (a \o Append(b, e))[i] = Append(a \o b, e)[i] OBVIOUS
    <2>1. CASE i <= Len(a)
      BY <1>1, <1>2, <2>1, ConcatProperties, AppendProperties
    <2>2. CASE i > Len(a) /\ i <= Len(a) + Len(b)
      <3>1. i - Len(a) \in 1..Len(b) BY <1>1, <2>2
      <3>2. (a \o Append(b, e))[i] = Append(b, e)[i - Len(a)]
        BY <1>1, <1>2, <2>2, ConcatProperties, AppendProperties
      <3>3. Append(b, e)[i - Len(a)] = b[i - Len(a)] BY <3>1, AppendProperties
      <3>4. Append(a \o b, e)[i] = (a \o b)[i] BY <1>1, <1>2, <2>2, ConcatProperties, AppendProperties
      <3>5. (a \o b)[i] = b[i - Len(a)] BY <1>1, <2>2, ConcatProperties
      <3> QED BY <3>2, <3>3, <3>4, <3>5
    <2>3. CASE i = Len(a) + Len(b) + 1
      <3>1. (a \o Append(b, e))[i] = Append(b, e)[Len(b) + 1]
        BY <1>1, <1>2, <2>3, ConcatProperties, AppendProperties
      <3>2. Append(b, e)[Len(b) + 1] = e BY AppendProperties
      <3>3. Append(a \o b, e)[i] = e BY <1>1, <1>2, <2>3, ConcatProperties, AppendProperties
      <3> QED BY <3>1, <3>2, <3>3
    <2> QED BY <1>1, <2>1, <2>2, <2>3
  <1> QED BY <1>2, <1>3, <1>4, SeqEqual

LEMMA ConcatPair ==
  ASSUME NEW S, NEW a \in Seq(S), NEW xx \in S, NEW y \in S
  PROVE  a \o <<xx, y>> = Append(Append(a, xx), y)
  <1>1. <<xx, y>> = Append(<<xx>>, y) /\ <<xx>> = Append(<<>>, xx)
        /\ <<>> \in Seq(S) /\ <<xx>> \in Seq(S) /\ <<xx, y>> \in Seq(S)
    BY EmptySeq, AppendProperties
  <1>2. a \o <<xx>> = Append(a, xx)
    <2>1. a \o <<>> = a BY ConcatEmptySeq
    <2>2. a \o Append(<<>>, xx) = Append(a \o <<>>, xx) BY <1>1, ConcatAppendAssoc
    <2> QED BY <1>1, <2>1, <2>2
  <1>3. a \o Append(<<xx>>, y) = Append(a \o <<xx>>, y) BY <1>1, ConcatAppendAssoc
  <1> QED BY <1>1, <1>2, <1>3

LEMMA SubSeqAppendPrefix ==
  ASSUME NEW S, NEW q \in Seq(S), NEW e \in S, NEW m \in 0..Len(q)
  PROVE  SubSeq(Append(q, e), 1, m) = SubSeq(q, 1, m)
  <1>1. Len(q) \in Nat /\ Append(q, e) \in Seq(S) /\ Len(Append(q, e)) = Len(q) + 1
        /\ \A k \in 1..Len(q) : Append(q, e)[k] = q[k]
    BY LenProperties, AppendProperties
  <1>2. CASE m = 0 BY <1>2, SubSeqEmpty
  <1>3. CASE m >= 1
    <2>1. 1 <= m /\ m - 1 + 1 = m /\ \A k \in 1..m : 1 + k - 1 = k BY <1>1, <1>3
    <2>2. SubSeq(Append(q, e), 1, m) \in Seq(S) /\ SubSeq(q, 1, m) \in Seq(S)
          /\ Len(SubSeq(Append(q, e), 1, m)) = m /\ Len(SubSeq(q, 1, m)) = m
          /\ (\A k \in 1..m : SubSeq(Append(q, e), 1, m)[k] = Append(q, e)[k])
          /\ (\A k \in 1..m : SubSeq(q, 1, m)[k] = q[k])
      BY <1>1, <2>1, SubSeqProp
    <2> QED BY <1>1, <2>2, SeqEqual
  <1> QED BY <1>1, <1>2, <1>3

LEMMA SubSeqFull ==
  ASSUME NEW S, NEW q \in Seq(S)
  PROVE  SubSeq(q, 1, Len(q)) = q
  <1>1. Len(q) \in Nat BY LenProperties
  <1>2. CASE Len(q) = 0 BY <1>2, SubSeqEmpty, EmptySeq, SeqEqual
  <1>3. CASE Len(q) >= 1
    <2>1. 1 <= Len(q) /\ Len(q) - 1 + 1 = Len(q) /\ \A k \in 1..Len(q) : 1 + k - 1 = k BY <1>1, <1>3
    <2> QED BY <2>1, SubSeqProp, SeqEqual
  <1> QED BY <1>1, <1>2, <1>3

LEMMA SubSeqPrefixLeSum ==
  ASSUME NEW S, NEW q \in Seq(S), NEW F(_), \A y \in S : F(y) \in Nat, NEW m \in 0..Len(q)
  PROVE  SumSeq(SubSeq(q, 1, m), F) <= SumSeq(q, F)
  <1>1. SumSeq(q, F) = SumSeq(SubSeq(q, 1, m), F) + SumSeq(SubSeq(q, m + 1, Len(q)), F)
    BY SumSeqSubSeqSplit, Isa
  <1>2. SubSeq(q, 1, m) \in Seq(S) /\ SubSeq(q, m + 1, Len(q)) \in Seq(S)
    BY LenProperties, SubSeqProp
  <1>3. SumSeq(SubSeq(q, 1, m), F) \in Nat /\ SumSeq(SubSeq(q, m + 1, Len(q)), F) \in Nat
    BY <1>2, SumSeqNat, Isa
  <1> QED BY <1>1, <1>3

LEMMA AllocNNat ==
  \A y \in AllReqs : AllocN(y) \in Nat
  BY DEF AllReqs, AllocReqs, PinReqs, CommitReqs, ReleaseReqs, DetachReqs,
         VictimsReqs, EvictReqs, ListReqs, StoreReqs, StampedReqSet, AllocN

LEMMA CountAllocPinReqZero ==
  ASSUME NEW pipe \in Seq(AllReqs), NEW r \in Req,
         CountAllocPinReq(pipe, r) = 0
  PROVE  /\ ~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r
         /\ AllocPipePos(pipe, r) = {}
         /\ PinPipePos(pipe, r) = {}
  <1> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
  <1>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
  <1>2. ~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r
    <2> SUFFICES ASSUME NEW i \in 1..Len(pipe), pipe[i].t \in {"alloc", "pin"}, pipe[i].r = r
                 PROVE  FALSE OBVIOUS
    <2>1. Len(pipe) \in Nat /\ i - 1 \in 0..Len(pipe) /\ (i - 1) + 1 = i BY LenProperties
    <2>2. SumSeq(pipe, F) = SumSeq(SubSeq(pipe, 1, i - 1), F) + SumSeq(SubSeq(pipe, i, Len(pipe)), F)
      <3> DEFINE k == i - 1
      <3>0. k \in 0..Len(pipe) /\ k + 1 = i BY ONLY <2>1 DEF k
      <3>1. SumSeq(pipe, F) = SumSeq(SubSeq(pipe, 1, k), F) + SumSeq(SubSeq(pipe, k + 1, Len(pipe)), F)
        <4>1. HIDE DEF F, k
        <4> QED BY ONLY pipe \in Seq(AllReqs), <3>0, <1>1, SumSeqSubSeqSplit, Isa
      <3>2. HIDE DEF F
      <3> QED BY ONLY <3>0, <3>1 DEF k
    <2>3. SubSeq(pipe, i, Len(pipe)) \in Seq(AllReqs) /\ SubSeq(pipe, i, Len(pipe)) # <<>>
          /\ Head(SubSeq(pipe, i, Len(pipe))) = pipe[i]
      <3>1. i \in Int /\ Len(pipe) \in Int /\ i >= 1 /\ i <= Len(pipe) BY <2>1
      <3>2. SubSeq(pipe, i, Len(pipe)) \in Seq(AllReqs) /\ Len(SubSeq(pipe, i, Len(pipe))) = Len(pipe) - i + 1
            /\ SubSeq(pipe, i, Len(pipe))[1] = pipe[i]
        BY <3>1, SubSeqProp
      <3> QED BY <3>1, <3>2, EmptySeq, HeadTailProperties
    <2>4. SumSeq(SubSeq(pipe, i, Len(pipe)), F) = F(pipe[i]) + SumSeq(Tail(SubSeq(pipe, i, Len(pipe))), F)
      <3>0. SubSeq(pipe, i, Len(pipe)) \in Seq(AllReqs) /\ SubSeq(pipe, i, Len(pipe)) # <<>> BY <2>3
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0, <1>1, <2>3, SumSeqTail, Isa
    <2>5. SumSeq(SubSeq(pipe, 1, i - 1), F) \in Nat /\ SumSeq(Tail(SubSeq(pipe, i, Len(pipe))), F) \in Nat
      <3>0a. SubSeq(pipe, 1, i - 1) \in Seq(AllReqs) BY <2>1, SubSeqProp
      <3>0b. Tail(SubSeq(pipe, i, Len(pipe))) \in Seq(AllReqs) BY <2>3, HeadTailProperties
      <3>1. HIDE DEF F
      <3> QED BY ONLY <3>0a, <3>0b, <1>1, SumSeqNat, Isa
    <2>6. CountAllocPinReq(pipe, r) = SumSeq(pipe, F) /\ F(pipe[i]) = 1
      <3>1. CountAllocPinReq(pipe, r) = SumSeq(pipe, F) BY ONLY Isa DEF CountAllocPinReq, F
      <3>2. F(pipe[i]) = 1 BY ONLY pipe[i].t \in {"alloc", "pin"}, pipe[i].r = r DEF F
      <3>3. HIDE DEF F
      <3> QED BY ONLY <3>1, <3>2
    <2>7. HIDE DEF F
    <2> QED BY ONLY CountAllocPinReq(pipe, r) = 0, <2>2, <2>4, <2>5, <2>6
  <1> QED BY <1>2 DEF AllocPipePos, PinPipePos

LEMMA CountAllocPinReqEqZero ==
  ASSUME NEW pipe \in Seq(AllReqs), NEW r \in Req,
         ~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r
  PROVE  CountAllocPinReq(pipe, r) = 0
  <1> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
             P(q) == (~\E i \in 1..Len(q) : q[i].t \in {"alloc", "pin"} /\ q[i].r = r) => SumSeq(q, F) = 0
  <1>1. P(<<>>) BY ONLY SumSeqEmpty, Isa DEF P
  <1>2. \A q \in Seq(AllReqs), e \in AllReqs : P(q) => P(Append(q, e))
    <2> SUFFICES ASSUME NEW q \in Seq(AllReqs), NEW e \in AllReqs, P(q),
                        ~\E i \in 1..Len(Append(q, e)) : Append(q, e)[i].t \in {"alloc", "pin"} /\ Append(q, e)[i].r = r
                 PROVE  SumSeq(Append(q, e), F) = 0
      BY Zenon DEF P
    <2>1. Len(q) \in Nat /\ Len(Append(q, e)) = Len(q) + 1
          /\ (\A i \in 1..Len(q) : Append(q, e)[i] = q[i]) /\ Append(q, e)[Len(q) + 1] = e
      BY ONLY q \in Seq(AllReqs), e \in AllReqs, LenProperties, AppendProperties
    <2>2. (~\E i \in 1..Len(q) : q[i].t \in {"alloc", "pin"} /\ q[i].r = r) /\ F(e) = 0
      BY ONLY <2>1, (~\E i \in 1..Len(Append(q, e)) : Append(q, e)[i].t \in {"alloc", "pin"} /\ Append(q, e)[i].r = r) DEF F
    <2>3. SumSeq(q, F) = 0 BY ONLY <2>2, P(q), Zenon DEF P
    <2>4. SumSeq(Append(q, e), F) = SumSeq(q, F) + F(e)
      <3>1. HIDE DEF F, P
      <3> QED BY ONLY q \in Seq(AllReqs), e \in AllReqs, SumSeqAppend, Isa
    <2> QED BY ONLY <2>2, <2>3, <2>4, Isa
  <1>3. HIDE DEF P
  <1>4. \A q \in Seq(AllReqs) : P(q) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1>5. SumSeq(pipe, F) = 0 BY ONLY pipe \in Seq(AllReqs), <1>4,
                                    (~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r), Zenon DEF P
  <1> QED BY ONLY <1>5, Isa DEF CountAllocPinReq, F

-----------------------------------------------------------------------------
(* Stage 3: Capacity read (`wA`, `wE`, `wH`, `avail`, `seen`) and `Start`. *)

THEOREM ReadCapStartPres ==
  ASSUME NEW s1, NEW pp, NEW x1, NEW sqq, NEW h1,
         SchedMidInvAt(s1, pp, x1, sqq, <<>>, h1),
         s1.vLive = pp.inst,
         s1.stores = pp.hstores,
         SumSeq(s1.out, AllocN) = SumSeq(sqq, AllocN)
  PROVE  LET wA == WordAvailable(pp)
             wE == WordEvictable(pp)
             s2 == [s1 EXCEPT !.wA = wA, !.wE = wE, !.wH = pp.hfree]
             read == Max(0, wA + (IF s2.stale THEN 0 ELSE BeyondHead(s2)) - LeftHead(s2) - Taking(s2))
             s3 == [s2 EXCEPT !.avail = read, !.seen = read]
             s4 == Start(s3)
         IN  SchedChooseInvAt(s4, pp, x1, sqq, h1)
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE wA == WordAvailable(pp)
             wE == WordEvictable(pp)
             s2 == [s1 EXCEPT !.wA = wA, !.wE = wE, !.wH = pp.hfree]
             read == Max(0, wA + (IF s2.stale THEN 0 ELSE BeyondHead(s2)) - LeftHead(s2) - Taking(s2))
             s3 == [s2 EXCEPT !.avail = read, !.seen = read]
             s4 == Start(s3)
             pipe == sqq \o s1.held
  <1>0. /\ SchedTypeInvAt(s1, pp, x1, sqq, <<>>, h1)
        /\ StampInvAt(s1, pp, x1, sqq)
        /\ ObsMidAt(s1, h1)
        /\ OutInvAt(s1, pp, sqq, <<>>)
        /\ StoreInvAt(s1, pp, sqq, <<>>, h1)
        /\ OwnerInvAt(s1, pp, x1, sqq, <<>>)
        /\ StaleMidAt(s1, pp, sqq, <<>>, h1)
    BY DEF SchedMidInvAt
  <1>1. \* Capacity word typing and stale capacity budget at `s3`.
        /\ wA \in Nat /\ wE \in Nat /\ read \in Nat
        /\ (s1.stale => read <= wA)
        /\ (s1.stale /\ read > 0 =>
               read + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
    <2>0. /\ s2.vInst = s1.vInst /\ s2.vLive = s1.vLive /\ s2.vOrd = s1.vOrd
          /\ s2.wA = wA /\ s2.wE = wE /\ s2.wH = pp.hfree /\ s2.stale = s1.stale
          /\ s2.held = s1.held /\ s2.out = s1.out
      <3>1. s2.vInst = s1.vInst /\ s2.vLive = s1.vLive /\ s2.vOrd = s1.vOrd
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>2. s2.wA = wA /\ s2.wE = wE /\ s2.wH = pp.hfree /\ s2.stale = s1.stale
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>3. s2.held = s1.held /\ s2.out = s1.out
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>1. IsFiniteSet(Elems(pp.inst)) /\ IsFiniteSet(Elems(s1.vInst))
          /\ IsFiniteSet(Elems(s1.vOrd)) /\ IsFiniteSet(Evictable(pp))
      <3>1. Elems(pp.inst) \subseteq Keys /\ Elems(s1.vInst) \subseteq Keys
            /\ Elems(s1.vOrd) \subseteq Keys /\ Evictable(pp) \subseteq Keys
        BY <1>0, ElemsSubset DEF SchedTypeInvAt, PoolType, SchedCacheType, Evictable
      <3> QED BY <3>1, FS_Subset
    <2>2. IsFiniteSet(Elems(pp.inst) \cap Evictable(pp)) /\ IsFiniteSet(Elems(s1.vOrd) \cap Evictable(pp))
          /\ IsFiniteSet(Elems(s1.vOrd) \ Elems(s1.vInst))
          /\ IsFiniteSet((Elems(s1.vInst) \cup Elems(s1.vLive)) \ Elems(s1.vOrd))
      <3>1. IsFiniteSet(Elems(s1.vInst) \cup Elems(s1.vLive)) BY <2>1, FS_Union
      <3> QED BY <2>1, <3>1, FS_Subset
    <2>3. wA \in Nat /\ wE \in Nat /\ BeyondHead(s2) \in Nat /\ LeftHead(s2) \in Nat
          /\ Cardinality(Elems(pp.inst) \cap Evictable(pp)) \in Nat
          /\ Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) \in Nat
      BY <1>0, <2>0, <2>1, <2>2, FS_CardinalityType
      DEF WordAvailable, WordEvictable, BeyondHead, LeftHead, SchedTypeInvAt, PoolType
    <2>4. Taking(s2) \in Nat /\ SumSeq(s1.held \o s1.out, AllocN) <= Taking(s2)
      <3>1. s2.held \in Seq(AllReqs) /\ s2.out \in Seq(AllReqs) /\ s2.vInst \in Seq(Keys)
        BY ONLY <1>0, <2>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCacheType
      <3> QED BY ONLY <2>0, <3>1, TakingLowerBound
    <2>5. SumSeq(s1.held \o s1.out, AllocN) = SumSeq(pipe, AllocN) /\ SumSeq(pipe, AllocN) \in Nat
      <3>1. s1.held \in Seq(AllReqs) /\ s1.out \in Seq(AllReqs) /\ sqq \in Seq(AllReqs)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
      <3>2. SumSeq(s1.held \o s1.out, AllocN) = SumSeq(s1.held, AllocN) + SumSeq(s1.out, AllocN)
        <4>1. HIDE DEF AllocN
        <4> QED BY ONLY <3>1, AllocNNat, SumSeqConcat, Isa
      <3>3. SumSeq(sqq \o s1.held, AllocN) = SumSeq(sqq, AllocN) + SumSeq(s1.held, AllocN)
        <4>1. HIDE DEF AllocN
        <4> QED BY ONLY <3>1, AllocNNat, SumSeqConcat, Isa
      <3>4. SumSeq(s1.held, AllocN) \in Nat /\ SumSeq(sqq, AllocN) \in Nat
        <4>1. HIDE DEF AllocN
        <4> QED BY ONLY <3>1, AllocNNat, SumSeqNat, Isa
      <3>5. HIDE DEF AllocN
      <3> QED BY ONLY <3>2, <3>3, <3>4, SumSeq(s1.out, AllocN) = SumSeq(sqq, AllocN) DEF pipe
    <2>6. Cardinality(Elems(pp.inst) \cap Evictable(pp))
          <= Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) + LeftHead(s2)
      <3>1. Cardinality(Elems(pp.inst) \cap Evictable(pp))
            <= Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
               + Cardinality((Elems(s1.vInst) \cup Elems(pp.inst)) \ Elems(s1.vOrd))
        BY <2>1, StaleCapIneq
      <3> QED BY ONLY <2>0, <3>1, s1.vLive = pp.inst DEF LeftHead
    <2>7. read \in Nat /\ (s1.stale => read <= wA)
      BY ONLY <2>0, <2>3, <2>4 DEF Max
    <2>8. s1.stale /\ read > 0 =>
            read + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
      <3>1. pp.free \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, PoolType
      <3> QED BY ONLY <2>0, <2>3, <2>4, <2>5, <2>6, <3>1,
                 SumSeq(s1.held \o s1.out, AllocN) <= Taking(s2) DEF WordAvailable, Max
    <2> QED BY ONLY <2>3, <2>7, <2>8
  <1>2. SchedChooseInvAt(s3, pp, x1, sqq, h1)
    <2>h0. HIDE DEF wA, wE, read
    <2>s1. s3.st = s1.st /\ s3.comp = s1.comp /\ s3.asked = s1.asked /\ s3.exp = s1.exp
           /\ s3.hit = s1.hit /\ s3.shr = s1.shr /\ s3.know = s1.know /\ SchedPosShape(s3)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s2. s3.infl = s1.infl /\ s3.short = s1.short /\ s3.pend = s1.pend
           /\ s3.adm = s1.adm /\ s3.det = s1.det /\ SchedRunShape(s3)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>s3. s3.vC = s1.vC /\ s3.vPin = s1.vPin /\ s3.vOrd = s1.vOrd /\ s3.vInst = s1.vInst
           /\ s3.vLive = s1.vLive /\ s3.vH = s1.vH /\ s3.refused = s1.refused /\ s3.stores = s1.stores
           /\ SchedCacheShape(s3)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s4. s3.wA = wA /\ s3.wE = wE /\ s3.wH = pp.hfree /\ s3.avail = read
           /\ s3.seen = read /\ s3.stale = s1.stale /\ SchedCapShape(s3)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s5. s3.held = s1.held /\ s3.out = s1.out /\ s3.preempts = s1.preempts
           /\ s3.sched = s1.sched /\ s3.idle = s1.idle /\ SchedCtrlShape(s3)
      BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>h1. HIDE DEF s2, s3
    <2>1. SchedTypeInvAt(s3, pp, x1, sqq, <<>>, h1)
      <3>1. SchedPosType(s3) BY ONLY <1>0, <2>s1 DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s3) BY ONLY <1>0, <2>s2 DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s3) BY ONLY <1>0, <2>s3 DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s3) BY ONLY <1>0, <1>1, <2>s4 DEF SchedTypeInvAt, SchedCapType, PoolType
      <3>5. SchedCtrlType(s3) BY ONLY <1>0, <2>s5 DEF SchedTypeInvAt, SchedCtrlType
      <3>6. QueueType(s3, pp, x1, sqq, <<>>) BY ONLY <1>0, <2>s5 DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6 DEF SchedTypeInvAt
    <2>2. StampInvAt(s3, pp, x1, sqq) /\ ObsInvAt(s3, h1)
          /\ OutInvAt(s3, pp, sqq, <<>>) /\ StoreInvAt(s3, pp, sqq, <<>>, h1)
      <3>1. StampInvAt(s3, pp, x1, sqq) /\ OutInvAt(s3, pp, sqq, <<>>)
        BY ONLY <1>0, <2>s5, Zenon DEF StampInvAt, OutInvAt
      <3>2. ObsInvAt(s3, h1) BY ONLY <1>0, <1>1, <2>s4, <2>s5 DEF ObsMidAt, ObsInvAt
      <3>3. StoreInvAt(s3, pp, sqq, <<>>, h1)
        <4>0. StoreInvAt(s1, pp, sqq, <<>>, h1) BY ONLY <1>0, Zenon
        <4>1. s3.stores = s1.stores /\ s3.refused = s1.refused /\ s3.held = s1.held BY ONLY <2>s3, <2>s5
        <4> QED BY ONLY <4>0, <4>1 DEF StoreInvAt
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>3. OwnerInvAt(s3, pp, x1, sqq, <<>>)
      <3>0. s3.held = s1.held /\ (\A r \in Req : End(s3, r) = End(s1, r))
        BY ONLY <2>s1, <2>s5, EndCong
      <3>1. \A r \in Req : s3.st[r] \in {"wait", "done"} => ReqIdleInv(s3, pp, x1, sqq \o s3.held, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s3.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s3, pp, x1, sqq \o s3.held, <<>>, r) OBVIOUS
        <4>1. ReqIdleInv(s1, pp, x1, sqq \o s1.held, <<>>, r)
          BY ONLY <1>0, <2>s1, r \in Req, s3.st[r] \in {"wait", "done"}, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>1, <2>s1, <2>s2, <2>s5, Zenon DEF ReqIdleInv
      <3>2. \A r \in Req : s3.st[r] = "adm" => ReqAdmInv(s3, pp, x1, sqq \o s3.held, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s3.st[r] = "adm"
                     PROVE  ReqAdmInv(s3, pp, x1, sqq \o s3.held, <<>>, r) OBVIOUS
        <4>1. ReqAdmInv(s1, pp, x1, sqq \o s1.held, <<>>, r)
          BY ONLY <1>0, <2>s1, r \in Req, s3.st[r] = "adm", Zenon DEF OwnerInvAt
        <4>2. s3.det = s1.det /\ s3.comp = s1.comp /\ s3.shr = s1.shr /\ s3.infl = s1.infl
              /\ s3.exp = s1.exp /\ s3.hit = s1.hit /\ s3.asked = s1.asked /\ s3.pend = s1.pend
              /\ s3.know = s1.know /\ s3.held = s1.held
          BY ONLY <2>s1, <2>s2, <2>s5
        <4> QED BY ONLY <4>1, <4>2 DEF ReqAdmInv
      <3>3. \A r \in Req : s3.st[r] \in {"run", "drop"} => ReqRunInv(s3, pp, x1, sqq \o s3.held, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s3.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(s3, pp, x1, sqq \o s3.held, <<>>, r) OBVIOUS
        <4>1. ReqRunInv(s1, pp, x1, sqq \o s1.held, <<>>, r)
          BY ONLY <1>0, <2>s1, r \in Req, s3.st[r] \in {"run", "drop"}, Zenon DEF OwnerInvAt
        <4>2. End(s3, r) = End(s1, r) BY ONLY <3>0, r \in Req
        <4> QED BY ONLY <4>1, <4>2, <2>s1, <2>s2, <2>s5, Zenon DEF ReqRunInv
      <3> QED BY ONLY <1>0, <2>s1, <2>s2, <3>0, <3>1, <3>2, <3>3, Zenon DEF OwnerInvAt
    <2>4. StaleChooseAt(s3, pp, sqq, h1)
      <3>1. \A idx \in 1..Len(sqq) :
              SubSeq(pipe, 1, idx) = SubSeq(sqq, 1, idx)
              /\ SubSeq(pipe, 1, idx - 1) = SubSeq(sqq, 1, idx - 1)
        <4> SUFFICES ASSUME NEW idx \in 1..Len(sqq)
                     PROVE  SubSeq(pipe, 1, idx) = SubSeq(sqq, 1, idx)
                            /\ SubSeq(pipe, 1, idx - 1) = SubSeq(sqq, 1, idx - 1) OBVIOUS
        <4>1. sqq \in Seq(AllReqs) /\ s1.held \in Seq(AllReqs) /\ pipe \in Seq(AllReqs)
              /\ Len(sqq) \in Nat /\ Len(s1.held) \in Nat /\ Len(pipe) = Len(sqq) + Len(s1.held)
              /\ \A j \in 1..Len(sqq) : pipe[j] = sqq[j]
          BY ONLY <1>0, ConcatProperties, LenProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>2. \A m \in 0..Len(sqq) : SubSeq(pipe, 1, m) = SubSeq(sqq, 1, m)
          <5> SUFFICES ASSUME NEW m \in 0..Len(sqq) PROVE SubSeq(pipe, 1, m) = SubSeq(sqq, 1, m) OBVIOUS
          <5>1. CASE m = 0 BY ONLY <5>1, SubSeqEmpty
          <5>2. CASE m >= 1
            <6>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(pipe) /\ m <= Len(sqq)
                  /\ 1 <= m /\ m - 1 + 1 = m /\ \A k \in 1..m : 1 + k - 1 = k
              BY ONLY <4>1, <5>2, m \in 0..Len(sqq)
            <6>2a. SubSeq(pipe, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe, 1, m)) = m - 1 + 1
                   /\ (\A k \in 1..(m - 1 + 1) : SubSeq(pipe, 1, m)[k] = pipe[1 + k - 1])
              BY ONLY <4>1, <6>1, SubSeqProp
            <6>2b. SubSeq(sqq, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(sqq, 1, m)) = m - 1 + 1
                   /\ (\A k \in 1..(m - 1 + 1) : SubSeq(sqq, 1, m)[k] = sqq[1 + k - 1])
              BY ONLY <4>1, <6>1, SubSeqProp
            <6>2. SubSeq(pipe, 1, m) \in Seq(AllReqs) /\ SubSeq(sqq, 1, m) \in Seq(AllReqs)
                  /\ Len(SubSeq(pipe, 1, m)) = m /\ Len(SubSeq(sqq, 1, m)) = m
                  /\ (\A k \in 1..m : SubSeq(pipe, 1, m)[k] = pipe[k])
                  /\ (\A k \in 1..m : SubSeq(sqq, 1, m)[k] = sqq[k])
              BY ONLY <6>1, <6>2a, <6>2b
            <6> QED BY ONLY <4>1, <6>2, SeqEqual
          <5> QED BY ONLY <4>1, <5>1, <5>2, m \in 0..Len(sqq)
        <4> QED BY ONLY <4>1, <4>2, idx \in 1..Len(sqq)
      <3>2. \A idx \in 1..Len(sqq) :
              sqq[idx].t = "alloc" /\ FreshAt(s3, h1, sqq[idx].r) =>
                 LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ \A j \in 1..(idx - 1) :
                       sqq[j].t = "pin" =>
                          \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H)
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s1, h1, pipe[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. sqq \in Seq(AllReqs) /\ s1.held \in Seq(AllReqs)
              /\ Len(sqq) \in Nat /\ Len(pipe) = Len(sqq) + Len(s1.held)
              /\ \A j \in 1..Len(sqq) : pipe[j] = sqq[j]
          BY ONLY <1>0, ConcatProperties, LenProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4> QED BY ONLY <4>0, <4>1, <2>s1, <3>1 DEF FreshAt
      <3>3. \A idx \in (Len(sqq) + 1)..Len(pipe) :
              pipe[idx].t = "alloc" /\ FreshAt(s3, h1, pipe[idx].r) =>
                 SumSeq(SubSeq(pipe, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp))
        <4> SUFFICES ASSUME NEW idx \in (Len(sqq) + 1)..Len(pipe),
                            pipe[idx].t = "alloc", FreshAt(s3, h1, pipe[idx].r)
                     PROVE  SumSeq(SubSeq(pipe, 1, idx), AllocN)
                               <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)) OBVIOUS
        <4> DEFINE H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1))
        <4>0. \A i \in 1..Len(pipe) :
                pipe[i].t = "alloc" /\ FreshAt(s1, h1, pipe[i].r) =>
                   LET H0 == LastVictims(pp.inst, SubSeq(pipe, 1, i - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, i), AllocN)
                      <= pp.free + Cardinality(Elems(H0) \cap Evictable(pp))
                   /\ (i > Len(sqq) =>
                          \A k \in Elems(H0) \cap Evictable(pp) :
                             /\ s1.vPin[k] = {}
                             /\ (k \in Elems(s1.vOrd)
                                 \/ \E j2 \in 1..Len(<<>>) :
                                       /\ <<>>[j2].t = "committed"
                                       /\ <<>>[j2].q.k = k
                                       /\ s1.st[<<>>[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleMidAt, pipe
        <4>1. Len(sqq) \in Nat /\ Len(pipe) \in Nat /\ idx \in 1..Len(pipe) /\ idx > Len(sqq)
          BY ONLY <1>0, ConcatProperties, LenProperties, idx \in (Len(sqq) + 1)..Len(pipe)
          DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>2. FreshAt(s1, h1, pipe[idx].r) BY ONLY <2>s1, FreshAt(s3, h1, pipe[idx].r) DEF FreshAt
        <4>3. SumSeq(SubSeq(pipe, 1, idx), AllocN) <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
              /\ Elems(H) \cap Evictable(pp) \subseteq Elems(s1.vOrd) \cap Evictable(pp)
          <5>1. Len(<<>>) = 0 BY ONLY EmptySeq
          <5> QED BY ONLY <4>0, <4>1, <4>2, <5>1, pipe[idx].t = "alloc"
        <4>4. IsFiniteSet(Elems(s1.vOrd) \cap Evictable(pp))
          BY <1>0, ElemsSubset, FS_Subset DEF SchedTypeInvAt, SchedCacheType, PoolType, Evictable
        <4>5. Cardinality(Elems(H) \cap Evictable(pp)) <= Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
          BY ONLY <4>3, <4>4, FS_Subset
        <4>6. pp.free \in Nat /\ Cardinality(Elems(H) \cap Evictable(pp)) \in Nat
              /\ Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) \in Nat
              /\ SumSeq(SubSeq(pipe, 1, idx), AllocN) \in Nat
          <5>1. SubSeq(pipe, 1, idx) \in Seq(AllReqs)
            <6>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6> QED BY ONLY <4>1, <6>1, SubSeqProp
          <5>2. SumSeq(SubSeq(pipe, 1, idx), AllocN) \in Nat
            <6>1. HIDE DEF AllocN, pipe
            <6> QED BY ONLY <5>1, AllocNNat, SumSeqNat, Isa
          <5> QED BY ONLY <1>0, <4>3, <4>4, <5>2, FS_Subset, FS_CardinalityType DEF SchedTypeInvAt, PoolType
        <4> QED BY ONLY <2>s3, <4>3, <4>5, <4>6
      <3>4. /\ s3.vLive = pp.inst
            /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
            /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
            /\ Elems(s3.vOrd) \subseteq s3.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A k \in Elems(s3.vOrd) : \A r \in s3.vPin[k] : r \in pp.pins[k])
            /\ (\A q \in Elems(sqq \o s3.held) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s3.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s3.vOrd))
            /\ (\A r \in Req : s3.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s3.vPin[k])
            /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
            /\ (\A r \in Req : h1.fullAt[r] <= h1.env + 1)
            /\ ((\E r \in Req : h1.fullAt[r] > 0) => s3.stale)
            /\ (\A r \in Req : s3.st[r] = "adm" /\ s3.exp[r] \in s3.know[r] => h1.fullAt[r] = 0)
        <4>0. /\ LastVictims(pp.inst, sqq \o s1.held) = s1.vInst
              /\ (\A q \in Elems(sqq \o s1.held) : q.t = "victims" => DistinctSeq(q.keys))
              /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
              /\ Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A k \in Elems(s1.vOrd) : \A r \in s1.vPin[k] : r \in pp.pins[k])
              /\ (\A q \in Elems(sqq \o s1.held) :
                    q.t = "pin" => \A j \in 0..(q.n - 1) :
                       q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
              /\ (\A r \in Req : s1.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s1.vPin[k])
              /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
              /\ (\A r \in Req : h1.fullAt[r] <= h1.env + 1)
              /\ ((\E r \in Req : h1.fullAt[r] > 0) => s1.stale)
              /\ (\A r \in Req : s1.st[r] = "adm" /\ s1.exp[r] \in s1.know[r] => h1.fullAt[r] = 0)
          BY ONLY <1>0, Zenon DEF StaleMidAt
        <4>1. s3.vLive = pp.inst /\ s3.vInst = s1.vInst /\ s3.vOrd = s1.vOrd /\ s3.vC = s1.vC
              /\ s3.vPin = s1.vPin /\ s3.st = s1.st /\ s3.exp = s1.exp /\ s3.know = s1.know
              /\ s3.stale = s1.stale /\ s3.held = s1.held
          BY ONLY <2>s1, <2>s3, <2>s4, <2>s5, s1.vLive = pp.inst, Zenon
        <4> QED BY ONLY <4>0, <4>1
      <3>5. (s3.stale /\ s3.avail > 0) =>
              s3.avail + SumSeq(sqq \o s3.held, AllocN) <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp))
        BY ONLY <1>1, <2>s3, <2>s4, <2>s5
      <3> QED BY ONLY <2>s5, <3>2, <3>3, <3>4, <3>5, Zenon DEF StaleChooseAt
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>s3, <2>s4, s1.stores = pp.hstores DEF SchedChooseInvAt
  <1>3. \* `Start(s3) = s4` preserves `SchedChooseInvAt`.
        SchedChooseInvAt(s4, pp, x1, sqq, h1)
    <2>h0. HIDE DEF wA, wE, s2, read, s3
    <2> DEFINE done == {r \in Req : Admitted(s3, r)}
    <2>0. /\ SchedTypeInvAt(s3, pp, x1, sqq, <<>>, h1)
          /\ StampInvAt(s3, pp, x1, sqq)
          /\ ObsInvAt(s3, h1)
          /\ OutInvAt(s3, pp, sqq, <<>>)
          /\ StoreInvAt(s3, pp, sqq, <<>>, h1)
          /\ OwnerInvAt(s3, pp, x1, sqq, <<>>)
          /\ StaleChooseAt(s3, pp, sqq, h1)
          /\ s3.stores = pp.hstores /\ s3.wH = pp.hfree
      BY ONLY <1>2 DEF SchedChooseInvAt
    <2>a0. "TrustView" \notin Hazards BY ONLY SchedAssumptions DEF Design
    <2>d0. \A r \in Req : r \in done <=> Admitted(s3, r) BY DEF done
    <2>a1. {r \in Req : Admitted(s3, r) \/ ("TrustView" \in Hazards /\ s3.st[r] = "adm" /\ s3.pend[r] = 0)} = done
      BY ONLY <2>a0 DEF done
    <2>hd. HIDE DEF done
    <2>s1. s4.st = [r \in Req |-> IF r \in done THEN "run" ELSE s3.st[r]]
           /\ s4.comp = [r \in Req |-> IF r \in done THEN s3.hit[r] ELSE s3.comp[r]]
           /\ s4.asked = s3.asked /\ s4.exp = s3.exp /\ s4.hit = s3.hit
           /\ s4.shr = [r \in Req |-> IF r \in done THEN s3.hit[r] ELSE s3.shr[r]]
           /\ s4.know = s3.know /\ SchedPosShape(s4)
      BY ONLY <2>0, <2>a0, <2>a1, Isa DEF Start, s4, SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>s2. s4.infl = s3.infl /\ s4.short = s3.short /\ s4.pend = s3.pend /\ s4.det = s3.det
           /\ SchedRunShape(s4)
      BY ONLY <2>0, <2>a0, <2>a1, Isa DEF Start, s4, SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>b. s4.adm \in Seq(Req)
      <3> DEFINE T(r) == r \in done
      <3>0. s4.adm = s3.adm \o FilterSeq(Order, T)
        BY ONLY <2>0, <2>a0, <2>a1, Isa DEF Start, s4, SchedTypeInvAt, SchedRunType, SchedRunShape, T
      <3>1. FilterSeq(Order, T) \in Seq(Req)
        <4>1. HIDE DEF T
        <4> QED BY ONLY SchedAssumptions, FilterSeqProp, Isa DEF Sizes
      <3> QED BY ONLY <2>0, <3>0, <3>1, ConcatProperties, Isa DEF SchedTypeInvAt, SchedRunType
    <2>s3. s4.vC = s3.vC /\ s4.vPin = s3.vPin /\ s4.vOrd = s3.vOrd /\ s4.vInst = s3.vInst
           /\ s4.vLive = s3.vLive /\ s4.vH = s3.vH /\ s4.refused = s3.refused /\ s4.stores = s3.stores
           /\ SchedCacheShape(s4)
      BY ONLY <2>0, <2>a0, <2>a1, Isa DEF Start, s4, SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>s4. s4.wA = s3.wA /\ s4.wE = s3.wE /\ s4.wH = s3.wH
           /\ s4.avail = s3.avail /\ s4.seen = s3.seen /\ s4.stale = s3.stale /\ SchedCapShape(s4)
      BY ONLY <2>0, <2>a0, <2>a1, Isa DEF Start, s4, SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>s5. s4.held = s3.held /\ s4.out = s3.out /\ s4.preempts = s3.preempts
           /\ s4.sched = s3.sched /\ s4.idle = s3.idle /\ SchedCtrlShape(s4)
      BY ONLY <2>0, <2>a0, <2>a1, Isa DEF Start, s4, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>h1. HIDE DEF s4
    <2>c. \A r \in done :
            /\ r \in Req /\ s3.st[r] = "adm" /\ s3.pend[r] = 0 /\ ~s3.det[r]
            /\ s3.hit[r] <= s3.exp[r] /\ s3.exp[r] <= Prompt[r] - 1
            /\ s3.asked[r] >= s3.exp[r] + 1 /\ s3.asked[r] <= Total[r]
            /\ s3.know[r] = 0..(s3.asked[r] - 1)
            /\ End(s4, r) = s3.asked[r]
            /\ CountAllocPinReq(sqq \o s3.held, r) = 0 /\ CountAllocPinAns(<<>>, r) = 0
            /\ h1.fullAt[r] = 0
      <3> SUFFICES ASSUME NEW r \in done PROVE
            /\ r \in Req /\ s3.st[r] = "adm" /\ s3.pend[r] = 0 /\ ~s3.det[r]
            /\ s3.hit[r] <= s3.exp[r] /\ s3.exp[r] <= Prompt[r] - 1
            /\ s3.asked[r] >= s3.exp[r] + 1 /\ s3.asked[r] <= Total[r]
            /\ s3.know[r] = 0..(s3.asked[r] - 1)
            /\ End(s4, r) = s3.asked[r]
            /\ CountAllocPinReq(sqq \o s3.held, r) = 0 /\ CountAllocPinAns(<<>>, r) = 0
            /\ h1.fullAt[r] = 0 OBVIOUS
      <3>0. r \in Req /\ s3.st[r] = "adm" /\ s3.pend[r] = 0 /\ \A i \in 0..(s3.asked[r] - 1) : i \in s3.know[r]
        BY ONLY r \in done DEF done, Admitted
      <3>1. ReqAdmInv(s3, pp, x1, sqq \o s3.held, <<>>, r) BY ONLY <2>0, <3>0, Zenon DEF OwnerInvAt
      <3>1b. /\ ~s3.det[r] /\ s3.exp[r] <= Prompt[r] - 1 /\ s3.hit[r] <= s3.exp[r]
             /\ s3.asked[r] >= s3.exp[r] + 1 /\ s3.asked[r] <= Total[r]
             /\ s3.know[r] \subseteq 0..(s3.asked[r] - 1)
             /\ s3.pend[r] = CountAllocPinReq(sqq \o s3.held, r) + CountAllocPinAns(<<>>, r)
        BY ONLY <3>1, Zenon DEF ReqAdmInv
      <3>2. s3.know[r] = 0..(s3.asked[r] - 1) /\ s3.exp[r] \in s3.know[r]
        <4>1. s3.exp[r] \in 0..MaxT /\ s3.asked[r] \in 0..MaxT BY ONLY <2>0, <3>0 DEF SchedTypeInvAt, SchedPosType
        <4> QED BY ONLY <3>0, <3>1b, <4>1, MaxTProp
      <3>3. End(s4, r) = s3.asked[r]
        <4>1. s4.know[r] = s3.know[r] /\ s3.asked[r] \in 0..MaxT
          BY ONLY <2>0, <2>s1, <3>0 DEF SchedTypeInvAt, SchedPosType
        <4> QED BY ONLY <3>0, <3>2, <4>1, EndPrefix
      <3>4. CountAllocPinReq(sqq \o s3.held, r) = 0 /\ CountAllocPinAns(<<>>, r) = 0
        <4>1. CountAllocPinAns(<<>>, r) = 0 BY ONLY SumSeqEmpty, Isa DEF CountAllocPinAns
        <4>2. CountAllocPinReq(sqq \o s3.held, r) \in Nat
          <5>1. sqq \o s3.held \in Seq(AllReqs)
            BY ONLY <2>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
          <5> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
          <5>2. \A y \in AllReqs : F(y) \in Nat BY DEF F
          <5>3. SumSeq(sqq \o s3.held, F) \in Nat
            <6>1. HIDE DEF F
            <6> QED BY ONLY <5>1, <5>2, SumSeqNat, Isa
          <5> QED BY ONLY <5>3, Isa DEF CountAllocPinReq, F
        <4> QED BY ONLY <3>0, <3>1b, <4>1, <4>2
      <3>5. h1.fullAt[r] = 0
        <4>1. \A r2 \in Req : s3.st[r2] = "adm" /\ s3.exp[r2] \in s3.know[r2] => h1.fullAt[r2] = 0
          BY ONLY <2>0, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <4>1, <3>0, <3>2
      <3> QED BY ONLY <3>0, <3>1b, <3>2, <3>3, <3>4, <3>5
    <2>d. \A r \in Req : FreshAt(s4, h1, r) <=> FreshAt(s3, h1, r)
      <3>1. h1.env \in Nat BY ONLY <2>0 DEF SchedTypeInvAt, HistStatType
      <3> QED BY ONLY <2>s1, <2>c, <3>1 DEF FreshAt
    <2>1. SchedTypeInvAt(s4, pp, x1, sqq, <<>>, h1)
      <3>1. SchedPosType(s4) BY ONLY <2>0, <2>s1 DEF SchedTypeInvAt, SchedPosType
      <3>2. SchedRunType(s4) BY ONLY <2>0, <2>s2, <2>b DEF SchedTypeInvAt, SchedRunType
      <3>3. SchedCacheType(s4) BY ONLY <2>0, <2>s3 DEF SchedTypeInvAt, SchedCacheType
      <3>4. SchedCapType(s4) BY ONLY <2>0, <2>s4 DEF SchedTypeInvAt, SchedCapType
      <3>5. SchedCtrlType(s4) BY ONLY <2>0, <2>s5 DEF SchedTypeInvAt, SchedCtrlType
      <3>6. QueueType(s4, pp, x1, sqq, <<>>) BY ONLY <2>0, <2>s5 DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <2>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6 DEF SchedTypeInvAt
    <2>1b. StampInvAt(s4, pp, x1, sqq) /\ ObsInvAt(s4, h1)
           /\ OutInvAt(s4, pp, sqq, <<>>) /\ StoreInvAt(s4, pp, sqq, <<>>, h1)
      <3>1. StampInvAt(s4, pp, x1, sqq) /\ ObsInvAt(s4, h1) /\ OutInvAt(s4, pp, sqq, <<>>)
        BY ONLY <2>0, <2>s4, <2>s5, Zenon DEF StampInvAt, ObsInvAt, OutInvAt
      <3>2. StoreInvAt(s4, pp, sqq, <<>>, h1)
        <4>0. StoreInvAt(s3, pp, sqq, <<>>, h1) BY ONLY <2>0, Zenon
        <4>1. s4.stores = s3.stores /\ s4.refused = s3.refused /\ s4.held = s3.held BY ONLY <2>s3, <2>s5
        <4> QED BY ONLY <4>0, <4>1 DEF StoreInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2>2. OwnerInvAt(s4, pp, x1, sqq, <<>>)
      <3>0. s4.held = s3.held /\ (\A r \in Req : End(s4, r) = End(s3, r))
        BY ONLY <2>s1, <2>s5, EndCong
      <3>1. \A r \in done : ReqRunInv(s4, pp, x1, sqq \o s4.held, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in done PROVE ReqRunInv(s4, pp, x1, sqq \o s4.held, <<>>, r) OBVIOUS
        <4>1. ReqAdmInv(s3, pp, x1, sqq \o s3.held, <<>>, r) BY ONLY <2>0, <2>c, r \in done, Zenon DEF OwnerInvAt
        <4>1b. /\ (~\E q \in Elems(x1.stamping) \cup Elems(sqq \o s3.held) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
               /\ \A i \in Pos :
                     CASE i \in s3.know[r] ->
                            IF i < s3.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                       [] i \in AllocAnsPos(<<>>, r) -> pp.pos[r][i] = Priv
                       [] i \in PinAnsPos(<<>>, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                       [] OTHER -> pp.pos[r][i] = None
          BY ONLY <4>1, Zenon DEF ReqAdmInv
        <4>2. sqq \o s3.held \in Seq(AllReqs)
          BY ONLY <2>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>3. ~\E i \in 1..Len(sqq \o s3.held) : (sqq \o s3.held)[i].t \in {"alloc", "pin"} /\ (sqq \o s3.held)[i].r = r
          BY ONLY <2>c, <4>2, r \in done, CountAllocPinReqZero
        <4>4. AllocAnsPos(<<>>, r) = {} /\ PinAnsPos(<<>>, r) = {}
          BY ONLY EmptySeq DEF AllocAnsPos, PinAnsPos
        <4>5. s3.hit[r] \in 0..MaxT /\ s3.asked[r] \in 0..MaxT /\ s3.exp[r] \in 0..MaxT
          BY ONLY <2>0, <2>c, r \in done DEF SchedTypeInvAt, SchedPosType
        <4>6. \A i \in Pos :
                CASE i \in s4.know[r] ->
                       IF i < s4.shr[r]
                       THEN pp.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})
                       ELSE pp.pos[r][i] = Priv
                  [] i \in AllocAnsPos(<<>>, r) -> pp.pos[r][i] = Priv
                  [] OTHER -> pp.pos[r][i] = None
          BY ONLY <2>s1, <2>c, <4>1b, <4>4, <4>5, r \in done, ReqProp, MaxTProp, PosProp
        <4>7a. /\ ~s4.det[r]
               /\ s4.shr[r] = s3.hit[r] /\ s4.comp[r] = s3.hit[r]
               /\ s4.asked[r] = s3.asked[r] /\ s4.know[r] = s3.know[r] /\ s4.held = s3.held
               /\ s4.shr[r] <= s4.comp[r] /\ s4.comp[r] <= Total[r]
               /\ s4.shr[r] <= Prompt[r] /\ s4.comp[r] <= End(s4, r)
               /\ End(s4, r) <= s4.asked[r] /\ s4.asked[r] <= Total[r]
               /\ s4.know[r] = 0..(End(s4, r) - 1)
               /\ CountAllocPinReq(sqq \o s4.held, r) + CountAllocPinAns(<<>>, r) <= 1
               /\ (CountAllocPinReq(sqq \o s4.held, r) + CountAllocPinAns(<<>>, r) = 0 => End(s4, r) = s4.asked[r])
          BY ONLY <2>s1, <2>s2, <2>s5, <2>c, <4>5, r \in done, ReqProp, MaxTProp
        <4>7b. /\ (~\E q \in Elems(x1.stamping) \cup Elems(sqq \o s4.held) \cup pp.defer : q.t = "detach" /\ q.r = r)
               /\ (~\E c \in Elems(<<>>) : c.q.t = "detach" /\ c.q.r = r)
               /\ (~\E q \in Elems(sqq \o s4.held) : q.t = "pin" /\ q.r = r)
               /\ (~\E c \in Elems(<<>>) : c.t = "pinned" /\ c.q.r = r)
               /\ (\A q \in Elems(x1.stamping) \cup Elems(sqq \o s4.held) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < s4.shr[r])
               /\ (\A q \in Elems(sqq \o s4.held) : q.t = "alloc" /\ q.r = r => q.at = End(s4, r) /\ q.n >= 1 /\ q.at + q.n = s4.asked[r])
               /\ (\A c \in Elems(<<>>) : c.t \in {"allocated", "full"} /\ c.q.r = r => c.q.at = End(s4, r) /\ c.q.n >= 1 /\ c.q.at + c.q.n = s4.asked[r])
          BY ONLY <4>7a, <4>1b, <4>3, ElemsEmpty DEF Elems
        <4> QED BY ONLY <4>6, <4>7a, <4>7b, Zenon DEF ReqRunInv
      <3>2. \A r \in Req : s4.st[r] \in {"wait", "done"} => ReqIdleInv(s4, pp, x1, sqq \o s4.held, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s4.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s4, pp, x1, sqq \o s4.held, <<>>, r) OBVIOUS
        <4>1. r \notin done /\ s4.st[r] = s3.st[r] /\ s4.comp[r] = s3.comp[r] /\ s4.shr[r] = s3.shr[r]
              /\ s4.asked[r] = s3.asked[r] /\ s4.exp[r] = s3.exp[r] /\ s4.hit[r] = s3.hit[r]
              /\ s4.know[r] = s3.know[r] /\ s4.infl[r] = s3.infl[r] /\ s4.pend[r] = s3.pend[r] /\ s4.det[r] = s3.det[r]
          BY ONLY <2>s1, <2>s2, r \in Req, s4.st[r] \in {"wait", "done"}
        <4>2. ReqIdleInv(s3, pp, x1, sqq \o s3.held, <<>>, r)
          BY ONLY <2>0, <4>1, r \in Req, s4.st[r] \in {"wait", "done"}, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>1, <4>2, <2>s5, Zenon DEF ReqIdleInv
      <3>3. \A r \in Req : s4.st[r] = "adm" => ReqAdmInv(s4, pp, x1, sqq \o s4.held, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s4.st[r] = "adm"
                     PROVE  ReqAdmInv(s4, pp, x1, sqq \o s4.held, <<>>, r) OBVIOUS
        <4>1. r \notin done /\ s4.st[r] = s3.st[r] /\ s4.comp[r] = s3.comp[r] /\ s4.shr[r] = s3.shr[r]
              /\ s4.asked[r] = s3.asked[r] /\ s4.exp[r] = s3.exp[r] /\ s4.hit[r] = s3.hit[r]
              /\ s4.know[r] = s3.know[r] /\ s4.infl[r] = s3.infl[r] /\ s4.pend[r] = s3.pend[r] /\ s4.det[r] = s3.det[r]
              /\ s4.held = s3.held
          BY ONLY <2>s1, <2>s2, <2>s5, r \in Req, s4.st[r] = "adm"
        <4>2. ReqAdmInv(s3, pp, x1, sqq \o s3.held, <<>>, r)
          BY ONLY <2>0, <4>1, r \in Req, s4.st[r] = "adm", Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>1, <4>2 DEF ReqAdmInv
      <3>4. \A r \in Req : s4.st[r] \in {"run", "drop"} => ReqRunInv(s4, pp, x1, sqq \o s4.held, <<>>, r)
        <4> SUFFICES ASSUME NEW r \in Req, s4.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(s4, pp, x1, sqq \o s4.held, <<>>, r) OBVIOUS
        <4>1. CASE r \in done BY ONLY <3>1, <4>1
        <4>2. CASE r \notin done
          <5>1. s4.st[r] = s3.st[r] /\ s4.comp[r] = s3.comp[r] /\ s4.shr[r] = s3.shr[r]
                /\ s4.asked[r] = s3.asked[r] /\ s4.know[r] = s3.know[r] /\ s4.det[r] = s3.det[r]
                /\ End(s4, r) = End(s3, r)
            BY ONLY <2>s1, <2>s2, <3>0, <4>2, r \in Req
          <5>2. ReqRunInv(s3, pp, x1, sqq \o s3.held, <<>>, r)
            BY ONLY <2>0, <5>1, r \in Req, s4.st[r] \in {"run", "drop"}, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>1, <5>2, <2>s5, Zenon DEF ReqRunInv
        <4> QED BY ONLY <4>1, <4>2
      <3>5. \A r \in x1.batch :
              s4.st[r] \in {"run", "drop"} /\ s4.comp[r] >= 1
              /\ (s4.comp[r] - 1) \in s4.know[r] /\ (s4.comp[r] - 1) >= s4.shr[r]
        <4>1. x1.batch \subseteq Req BY ONLY <2>0 DEF SchedTypeInvAt, ExecType
        <4>2. \A r \in x1.batch : s3.st[r] \in {"run", "drop"} /\ s3.comp[r] >= 1
                                  /\ (s3.comp[r] - 1) \in s3.know[r] /\ (s3.comp[r] - 1) >= s3.shr[r]
          BY ONLY <2>0, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>1, <4>2, <2>s1, <2>c
      <3> QED BY ONLY <2>0, <2>s1, <2>s2, <3>0, <3>2, <3>3, <3>4, <3>5, Zenon DEF OwnerInvAt
    <2>3. StaleChooseAt(s4, pp, sqq, h1)
      <3>1. /\ s4.vLive = pp.inst
            /\ LastVictims(pp.inst, sqq \o s4.held) = s4.vInst
            /\ (\A q \in Elems(sqq \o s4.held) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A i \in 2..Len(s4.held) : s4.held[i].t # "victims")
            /\ Elems(s4.vOrd) \subseteq s4.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A k \in Elems(s4.vOrd) : \A r \in s4.vPin[k] : r \in pp.pins[k])
            /\ (\A q \in Elems(sqq \o s4.held) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s4.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s4.vOrd))
            /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
            /\ (\A r \in Req : h1.fullAt[r] <= h1.env + 1)
            /\ ((\E r \in Req : h1.fullAt[r] > 0) => s4.stale)
            /\ ((s4.stale /\ s4.avail > 0) =>
                   s4.avail + SumSeq(sqq \o s4.held, AllocN)
                      <= pp.free + Cardinality(Elems(s4.vOrd) \cap Evictable(pp)))
        <4>0. /\ s3.vLive = pp.inst
              /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
              /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
              /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
              /\ Elems(s3.vOrd) \subseteq s3.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A k \in Elems(s3.vOrd) : \A r \in s3.vPin[k] : r \in pp.pins[k])
              /\ (\A q \in Elems(sqq \o s3.held) :
                    q.t = "pin" => \A j \in 0..(q.n - 1) :
                       q.r \in s3.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s3.vOrd))
              /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
              /\ (\A r \in Req : h1.fullAt[r] <= h1.env + 1)
              /\ ((\E r \in Req : h1.fullAt[r] > 0) => s3.stale)
              /\ ((s3.stale /\ s3.avail > 0) =>
                     s3.avail + SumSeq(sqq \o s3.held, AllocN)
                        <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
          BY ONLY <2>0, Zenon DEF StaleChooseAt
        <4>1. s4.vLive = s3.vLive /\ s4.vInst = s3.vInst /\ s4.vOrd = s3.vOrd /\ s4.vC = s3.vC
              /\ s4.vPin = s3.vPin /\ s4.stale = s3.stale /\ s4.avail = s3.avail /\ s4.held = s3.held
          BY ONLY <2>s3, <2>s4, <2>s5, Zenon
        <4> QED BY ONLY <4>0, <4>1
      <3>2. /\ (\A r \in Req : s4.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s4.vPin[k])
            /\ (\A r \in Req : s4.st[r] = "adm" /\ s4.exp[r] \in s4.know[r] => h1.fullAt[r] = 0)
        <4>0. /\ (\A r \in Req : s3.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s3.vPin[k])
              /\ (\A r \in Req : s3.st[r] = "adm" /\ s3.exp[r] \in s3.know[r] => h1.fullAt[r] = 0)
          BY ONLY <2>0, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <4>0, <2>s1, <2>s3
      <3>3. /\ (\A idx \in 1..Len(sqq) :
                  sqq[idx].t = "alloc" /\ FreshAt(s4, h1, sqq[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           sqq[j].t = "pin" =>
                              \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
            /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s4.held) :
                  (sqq \o s4.held)[idx].t = "alloc" /\ FreshAt(s4, h1, (sqq \o s4.held)[idx].r) =>
                     SumSeq(SubSeq(sqq \o s4.held, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(s4.vOrd) \cap Evictable(pp)))
        <4>0. /\ (\A idx \in 1..Len(sqq) :
                    sqq[idx].t = "alloc" /\ FreshAt(s3, h1, sqq[idx].r) =>
                       LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                       /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                       /\ \A j \in 1..(idx - 1) :
                             sqq[j].t = "pin" =>
                                \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
              /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s3.held) :
                    (sqq \o s3.held)[idx].t = "alloc" /\ FreshAt(s3, h1, (sqq \o s3.held)[idx].r) =>
                       SumSeq(SubSeq(sqq \o s3.held, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
          BY ONLY <2>0, Zenon DEF StaleChooseAt
        <4>1. \A idx \in 1..Len(sqq) : sqq[idx].t = "alloc" => sqq[idx].r \in Req
          <5>1. sqq \in Seq(AllReqs) BY ONLY <2>0 DEF SchedTypeInvAt, QueueType
          <5>2. \A idx \in 1..Len(sqq) : sqq[idx] \in AllReqs BY ONLY <5>1, ElementOfSeq
          <5> QED BY ONLY <5>2, AllReqsTag DEF AllocReqs
        <4>2. \A idx \in 1..Len(sqq \o s3.held) : (sqq \o s3.held)[idx].t = "alloc" => (sqq \o s3.held)[idx].r \in Req
          <5>1. sqq \o s3.held \in Seq(AllReqs)
            BY ONLY <2>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
          <5>2. \A idx \in 1..Len(sqq \o s3.held) : (sqq \o s3.held)[idx] \in AllReqs BY ONLY <5>1, ElementOfSeq
          <5> QED BY ONLY <5>2, AllReqsTag DEF AllocReqs
        <4>3. Len(sqq) \in Nat /\ Len(sqq \o s3.held) \in Nat
          BY ONLY <2>0, ConcatProperties, LenProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4> QED BY ONLY <4>0, <4>1, <4>2, <4>3, <2>d, <2>s3, <2>s5
      <3> QED BY ONLY <3>1, <3>2, <3>3, Zenon DEF StaleChooseAt
    <2> QED BY ONLY <2>0, <2>1, <2>1b, <2>2, <2>3, <2>s3, <2>s4 DEF SchedChooseInvAt
  <1> QED BY ONLY <1>3

-----------------------------------------------------------------------------
(* Stage 4: Checked schedule choice + `JudgeStall` + batch launch.         *)

THEOREM ChooseLaunchPres ==
  ASSUME NEW s4, NEW pp, NEW x1, NEW sqq, NEW h1, NEW rows,
         SchedChooseInvAt(s4, pp, x1, sqq, h1),
         ~x1.finished,
         rows \in IF s4.sched = "custom"
                  THEN {ans \in SUBSET Req : Check(s4, x1, ans)}
                  ELSE {ArrivalBatch(s4, x1)}
  PROVE  LET ready == x1.batch = {} /\ \E r \in Req : Ready(s4, x1, r)
             wd == JudgeStall(s4, x1, rows)
             s4w == wd[1]
             stalled == wd[2]
             answered == s4.sched # "custom" \/ rows # {}
             s5 == [s4w EXCEPT !.comp = [r \in Req |-> IF r \in rows THEN @[r] + 1 ELSE @[r]],
                               !.infl = [r \in Req |-> IF r \in rows THEN TRUE ELSE @[r]]]
             x2 == IF rows = {} THEN x1 ELSE [x1 EXCEPT !.batch = rows, !.launched = @ + 1]
             h2 == [h1 EXCEPT !.ready = ready, !.formed = rows # {}, !.answered = answered,
                              !.fault = IF stalled /\ "NoWatchdog" \notin Hazards THEN "stalled" ELSE @,
                              !.spin = IF "NoWatchdog" \in Hazards /\ stalled /\ rows = {} THEN ~@ ELSE @,
                              !.defect = @ \/ \E r \in rows : s4.comp[r] \notin x1.table[r]]
         IN  SchedChooseInvAt(s5, pp, x2, sqq, h2)
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE ready == x1.batch = {} /\ \E r \in Req : Ready(s4, x1, r)
             wd == JudgeStall(s4, x1, rows)
             s4w == wd[1]
             stalled == wd[2]
             answered == s4.sched # "custom" \/ rows # {}
             s5 == [s4w EXCEPT !.comp = [r \in Req |-> IF r \in rows THEN @[r] + 1 ELSE @[r]],
                               !.infl = [r \in Req |-> IF r \in rows THEN TRUE ELSE @[r]]]
             x2 == IF rows = {} THEN x1 ELSE [x1 EXCEPT !.batch = rows, !.launched = @ + 1]
             h2 == [h1 EXCEPT !.ready = ready, !.formed = rows # {}, !.answered = answered,
                              !.fault = IF stalled /\ "NoWatchdog" \notin Hazards THEN "stalled" ELSE @,
                              !.spin = IF "NoWatchdog" \in Hazards /\ stalled /\ rows = {} THEN ~@ ELSE @,
                              !.defect = @ \/ \E r \in rows : s4.comp[r] \notin x1.table[r]]
  <1>0. /\ SchedTypeInvAt(s4, pp, x1, sqq, <<>>, h1)
        /\ StampInvAt(s4, pp, x1, sqq)
        /\ ObsInvAt(s4, h1)
        /\ OutInvAt(s4, pp, sqq, <<>>)
        /\ StoreInvAt(s4, pp, sqq, <<>>, h1)
        /\ OwnerInvAt(s4, pp, x1, sqq, <<>>)
        /\ StaleChooseAt(s4, pp, sqq, h1)
        /\ s4.stores = pp.hstores /\ s4.wH = pp.hfree
    BY DEF SchedChooseInvAt
  <1>1. \* Validity of `rows`: subset of `Req`, empty if `x1.batch # {}`, every `r \in rows` is ready!
        /\ rows \subseteq Req
        /\ (rows # {} => x1.batch = {})
        /\ \A r \in rows :
              /\ s4.st[r] = "run" /\ ~s4.infl[r] /\ s4.comp[r] < Total[r]
              /\ s4.comp[r] \in s4.know[r] /\ s4.comp[r] >= s4.shr[r]
    <2>1. CASE s4.sched = "custom"
      BY <2>1 DEF Check
    <2>2. CASE s4.sched # "custom"
      BY <2>2 DEF ArrivalBatch, Ready
    <2> QED BY <2>1, <2>2
  <1>2. \* `ObsBatched`: when `ready` and `answered`, `rows # {}`.
        ready /\ answered => rows # {}
    <2> SUFFICES ASSUME ready, answered PROVE rows # {} OBVIOUS
    <2>1. CASE s4.sched = "custom"
      BY <2>1
    <2>2. CASE s4.sched # "custom"
      <3>1. x1.batch = {} /\ rows = ArrivalBatch(s4, x1) BY <2>2
      <3>2. PICK r0 \in Req : Ready(s4, x1, r0) BY <3>1
      <3>3. Callable(s4, r0) BY <3>2 DEF Ready, Callable
      <3>4. CASE \E r1 \in Req : Callable(s4, r1) /\ Prefilling(s4, r1)
        <4>1. PICK r1 \in Req : Callable(s4, r1) /\ Prefilling(s4, r1) BY <3>4
        <4>2. s4.comp[r1] \in s4.know[r1]
          BY ONLY <1>0, <4>1, SchedAssumptions, ReqProp, MaxTProp
          DEF SchedAssumptions, Design, Callable, Prefilling, SchedTypeInvAt, SchedPosType
        <4>3a. ReqRunInv(s4, pp, x1, sqq \o s4.held, <<>>, r1)
          <5>1. s4.st[r1] = "run" BY ONLY <4>1 DEF Callable
          <5> QED BY ONLY <1>0, <4>1, <5>1, Zenon DEF OwnerInvAt
        <4>3. s4.comp[r1] >= s4.shr[r1]
          <5>1. s4.shr[r1] <= s4.comp[r1] BY ONLY <4>3a, Zenon DEF ReqRunInv
          <5>2. s4.shr[r1] \in 0..MaxT /\ s4.comp[r1] \in 0..MaxT
            BY ONLY <1>0, <4>1 DEF SchedTypeInvAt, SchedPosType
          <5> QED BY ONLY <5>1, <5>2, MaxTProp
        <4>4. Ready(s4, x1, r1) BY ONLY <3>1, <4>1, <4>2, <4>3 DEF Ready, Callable
        <4>5. r1 \in ArrivalBatch(s4, x1) BY ONLY <3>1, <3>4, <4>1, <4>4 DEF ArrivalBatch
        <4> QED BY ONLY <3>1, <4>5
      <3>5. CASE ~(\E r1 \in Req : Callable(s4, r1) /\ Prefilling(s4, r1))
        <4>1. ~Prefilling(s4, r0) BY <3>3, <3>5
        <4>2. r0 \in ArrivalBatch(s4, x1) BY <3>1, <3>2, <3>3, <3>5, <4>1 DEF ArrivalBatch
        <4> QED BY <3>1, <4>2
      <3> QED BY <3>4, <3>5
    <2> QED BY <2>1, <2>2
  <1>3. \* Watchdog preservation and typing of `s4w`.
        /\ s4w.sched \in {"custom", "arrival"}
        /\ s4w.idle \in [Req -> 0..(Stall + 1)]
        /\ (s4w.sched = "custom" => \A r \in Req : s4w.idle[r] <= Stall)
        /\ s4w = [s4 EXCEPT !.sched = s4w.sched, !.idle = s4w.idle]
        /\ stalled \in BOOLEAN
    <2>1. CASE s4.sched # "custom" \/ x1.batch # {}
      BY ONLY <1>0, <2>1 DEF JudgeStall, ObsInvAt, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>2. CASE s4.sched = "custom" /\ x1.batch = {}
      <3> DEFINE nextIdle == [r \in Req |->
                                IF Ready(s4, x1, r)
                                THEN IF r \in rows THEN 0 ELSE IncIdle(s4.idle[r])
                                ELSE s4.idle[r]]
                 st == \E r \in Req : Ready(s4, x1, r) /\ r \notin rows /\ nextIdle[r] > Stall
      <3>1. nextIdle \in [Req -> 0..(Stall + 1)]
        BY <1>0 DEF IncIdle, SchedTypeInvAt, SchedCtrlType
      <3>2. CASE st
        <4>1. wd = <<[s4 EXCEPT !.sched = "arrival", !.idle = [r \in Req |-> 0]], TRUE>>
          BY ONLY <2>2, <3>2, SchedAssumptions, Zenon DEF Design, wd, JudgeStall, nextIdle, st
        <4>2. s4w = [s4 EXCEPT !.sched = "arrival", !.idle = [r \in Req |-> 0]] /\ stalled = TRUE
          BY ONLY <4>1 DEF s4w, stalled
        <4> QED BY ONLY <1>0, <4>2, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>3. CASE ~st
        <4>1. wd = <<[s4 EXCEPT !.idle = nextIdle], FALSE>>
          BY <2>2, <3>3 DEF wd, JudgeStall, nextIdle, st
        <4>2. s4w = [s4 EXCEPT !.idle = nextIdle] /\ stalled = FALSE
          BY ONLY <4>1 DEF s4w, stalled
        <4>3. \A r \in Req : nextIdle[r] <= Stall
          BY <1>0, <2>2, <3>3 DEF ObsInvAt, IncIdle, SchedTypeInvAt, SchedCtrlType, nextIdle, st
        <4> QED BY ONLY <1>0, <3>1, <4>2, <4>3 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3> QED BY <3>2, <3>3
    <2> QED BY <2>1, <2>2
  <1>3b. ready \in BOOLEAN /\ answered \in BOOLEAN BY DEF ready, answered
  <1>h_pre. HIDE DEF ready, wd, s4w, stalled, answered
  <1>s1. s5.st = s4.st /\ s5.comp = [r \in Req |-> IF r \in rows THEN s4.comp[r] + 1 ELSE s4.comp[r]]
         /\ s5.asked = s4.asked /\ s5.exp = s4.exp /\ s5.hit = s4.hit /\ s5.shr = s4.shr /\ s5.know = s4.know
         /\ SchedPosShape(s5)
    BY ONLY <1>0, <1>3 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>s2. s5.infl = [r \in Req |-> IF r \in rows THEN TRUE ELSE s4.infl[r]]
         /\ s5.short = s4.short /\ s5.pend = s4.pend /\ s5.adm = s4.adm /\ s5.det = s4.det /\ SchedRunShape(s5)
    BY ONLY <1>0, <1>3 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>s3. s5.vC = s4.vC /\ s5.vPin = s4.vPin /\ s5.vOrd = s4.vOrd /\ s5.vInst = s4.vInst
         /\ s5.vLive = s4.vLive /\ s5.vH = s4.vH /\ s5.refused = s4.refused /\ s5.stores = s4.stores
         /\ SchedCacheShape(s5)
    BY ONLY <1>0, <1>3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>s4. s5.wA = s4.wA /\ s5.wE = s4.wE /\ s5.wH = s4.wH
         /\ s5.avail = s4.avail /\ s5.seen = s4.seen /\ s5.stale = s4.stale /\ SchedCapShape(s5)
    BY ONLY <1>0, <1>3 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>s5. s5.held = s4.held /\ s5.out = s4.out /\ s5.preempts = s4.preempts
         /\ s5.sched = s4w.sched /\ s5.idle = s4w.idle /\ SchedCtrlShape(s5)
    BY ONLY <1>0, <1>3 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>x. x2.launched = (IF rows = {} THEN x1.launched ELSE x1.launched + 1)
        /\ x2.done = x1.done /\ x2.batch = (IF rows = {} THEN x1.batch ELSE rows)
        /\ x2.finished = x1.finished /\ x2.table = x1.table /\ x2.stamping = x1.stamping /\ ExecShape(x2)
    BY ONLY <1>0 DEF SchedTypeInvAt, ExecType, ExecShape
  <1>h1. h2.ready = ready /\ h2.formed = (rows # {}) /\ h2.answered = answered
         /\ h2.defect = (h1.defect \/ \E r \in rows : s4.comp[r] \notin x1.table[r])
         /\ h2.loop = h1.loop /\ h2.storeLoop = h1.storeLoop
         /\ h2.spin = (IF "NoWatchdog" \in Hazards /\ stalled /\ rows = {} THEN ~h1.spin ELSE h1.spin)
         /\ h2.fault = (IF stalled /\ "NoWatchdog" \notin Hazards THEN "stalled" ELSE h1.fault)
         /\ HistFlagShape(h2)
    BY ONLY <1>0 DEF SchedTypeInvAt, HistFlagType, HistFlagShape
  <1>h2. h2.env = h1.env /\ h2.fullAt = h1.fullAt /\ h2.staleFulls = h1.staleFulls
         /\ h2.storeAt = h1.storeAt /\ h2.shortPins = h1.shortPins /\ h2.lists = h1.lists
         /\ h2.duplicates = h1.duplicates /\ h2.fulls = h1.fulls /\ HistStatShape(h2)
    BY ONLY <1>0 DEF SchedTypeInvAt, HistStatType, HistStatShape
  <1>h3. HIDE DEF s5, x2, h2
  <1>4. \* `~h2.defect` and `h2` typing.
        ~h2.defect /\ h2.fault \in {"none", "refused", "stalled"}
    <2>1. \A r \in rows : s4.comp[r] \in x1.table[r]
      <3>1. x1.table = s4.know BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <1>1, <3>1
    <2> QED BY ONLY <1>0, <1>3, <1>h1, <2>1 DEF ObsInvAt, SchedTypeInvAt, HistFlagType
  <1>5. SchedTypeInvAt(s5, pp, x2, sqq, <<>>, h2)
    <2>1. \A r \in rows : s4.comp[r] + 1 \in 0..MaxT
      BY ONLY <1>0, <1>1, ReqProp, MaxTProp DEF SchedTypeInvAt, SchedPosType
    <2>2. SchedPosType(s5) BY ONLY <1>0, <1>3, <1>s1, <2>1 DEF SchedTypeInvAt, SchedPosType
    <2>3. SchedRunType(s5) BY ONLY <1>0, <1>3, <1>s2 DEF SchedTypeInvAt, SchedRunType
    <2>4. SchedCacheType(s5) BY ONLY <1>0, <1>3, <1>s3 DEF SchedTypeInvAt, SchedCacheType
    <2>5. SchedCapType(s5) BY ONLY <1>0, <1>3, <1>s4 DEF SchedTypeInvAt, SchedCapType
    <2>6. SchedCtrlType(s5) BY ONLY <1>0, <1>3, <1>s5 DEF SchedTypeInvAt, SchedCtrlType
    <2>7. ExecType(x2) BY ONLY <1>0, <1>1, <1>x DEF SchedTypeInvAt, ExecType
    <2>8. HistFlagType(h2) BY ONLY <1>0, <1>3, <1>3b, <1>4, <1>h1 DEF SchedTypeInvAt, HistFlagType
    <2>9. HistStatType(h2) BY ONLY <1>0, <1>h2 DEF SchedTypeInvAt, HistStatType
    <2>10. QueueType(s5, pp, x2, sqq, <<>>) BY ONLY <1>0, <1>s5, <1>x DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <1>0, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10 DEF SchedTypeInvAt
  <1>5b. StampInvAt(s5, pp, x2, sqq) /\ ObsInvAt(s5, h2)
         /\ OutInvAt(s5, pp, sqq, <<>>) /\ StoreInvAt(s5, pp, sqq, <<>>, h2)
    <2>1. StampInvAt(s5, pp, x2, sqq)
      <3>1. x1.launched \in Nat /\ x2.launched \in Nat /\ x2.launched >= x1.launched
        BY ONLY <1>0, <1>x DEF SchedTypeInvAt, ExecType
      <3>2. (\A q \in Elems(s4.held) \cup Elems(s4.out) \cup Elems(sqq) \cup pp.defer :
                q.t \in Stamped => q.s \in Nat /\ q.min \in Nat)
            /\ (\A q \in Elems(x1.stamping) : q.min \in Nat)
        <4>1a. s4.held \in Seq(AllReqs) /\ s4.out \in Seq(AllReqs) /\ sqq \in Seq(AllReqs)
               /\ pp.defer \subseteq StampedReqSet /\ x1.stamping \in Seq(StampedReqSet)
          BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, PoolType, ExecType, QueueType
        <4>1b. (\A q \in Elems(s4.held) \cup Elems(s4.out) \cup Elems(sqq) : q \in AllReqs)
               /\ (\A q \in pp.defer \cup Elems(x1.stamping) : q \in StampedReqSet)
          BY ONLY <4>1a, ElemsSubset
        <4>1c. \A q \in AllReqs : q.t \in Stamped => q \in StampedReqSet
          BY ONLY AllReqsTag DEF Stamped, StampedReqSet
        <4>1d. \A q \in StampedReqSet : q.s \in Nat /\ q.min \in Nat
          BY ONLY DEF StampedReqSet, CommitReqs, ReleaseReqs, DetachReqs
        <4> QED BY ONLY <4>1b, <4>1c, <4>1d
      <3> QED BY ONLY <1>0, <1>s5, <1>x, <3>1, <3>2 DEF StampInvAt
    <2>2. ObsInvAt(s5, h2)
      <3>1. h2.fulls = h1.fulls /\ s5.stale = s4.stale /\ s5.seen = s4.seen /\ s5.wA = s4.wA
            /\ s5.sched = s4w.sched /\ s5.idle = s4w.idle
        BY ONLY <1>h2, <1>s4, <1>s5, Zenon
      <3>2. h2.ready /\ h2.answered => h2.formed BY ONLY <1>2, <1>h1
      <3>3. s5.sched = "custom" => \A r \in Req : s5.idle[r] <= Stall BY ONLY <1>3, <3>1
      <3> QED BY ONLY <1>0, <1>4, <1>h1, <3>1, <3>2, <3>3 DEF ObsInvAt
    <2>3. OutInvAt(s5, pp, sqq, <<>>) BY ONLY <1>0, <1>s5, Zenon DEF OutInvAt
    <2>4. StoreInvAt(s5, pp, sqq, <<>>, h2)
      <3>0. StoreInvAt(s4, pp, sqq, <<>>, h1) BY ONLY <1>0, Zenon
      <3>1. s5.stores = s4.stores /\ s5.refused = s4.refused /\ s5.held = s4.held /\ h2.storeAt = h1.storeAt
        BY ONLY <1>s3, <1>s5, <1>h2
      <3> QED BY ONLY <3>0, <3>1 DEF StoreInvAt
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4
  <1>6. OwnerInvAt(s5, pp, x2, sqq, <<>>)
    <2>0. s5.held = s4.held /\ x2.stamping = x1.stamping /\ (\A r \in Req : End(s5, r) = End(s4, r))
      BY ONLY <1>s1, <1>s5, <1>x, EndCong
    <2>1. \A r \in Req : s5.infl[r] <=> r \in x2.batch
      <3>0. \A r \in Req : s4.infl[r] <=> r \in x1.batch BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>1. CASE rows = {} BY ONLY <3>0, <1>s2, <1>x, <3>1
      <3>2. CASE rows # {} BY ONLY <3>0, <1>1, <1>s2, <1>x, <3>2
      <3> QED BY ONLY <3>1, <3>2
    <2>2. \A r \in x2.batch :
            s5.st[r] \in {"run", "drop"} /\ s5.comp[r] >= 1
            /\ (s5.comp[r] - 1) \in s5.know[r] /\ (s5.comp[r] - 1) >= s5.shr[r]
      <3>0. \A r \in x1.batch : s4.st[r] \in {"run", "drop"} /\ s4.comp[r] >= 1
                                /\ (s4.comp[r] - 1) \in s4.know[r] /\ (s4.comp[r] - 1) >= s4.shr[r]
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>1. CASE rows = {}
        <4>1. x1.batch \subseteq Req BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
        <4> QED BY ONLY <3>0, <4>1, <1>s1, <1>x, <3>1
      <3>2. CASE rows # {}
        <4>1. \A r \in rows : s4.comp[r] \in 0..MaxT BY ONLY <1>0, <1>1 DEF SchedTypeInvAt, SchedPosType
        <4> QED BY ONLY <1>1, <1>s1, <1>x, <3>2, <4>1, MaxTProp
      <3> QED BY ONLY <3>1, <3>2
    <2>3. (~x2.finished /\ x2.batch # {} => x2.done < x2.launched)
          /\ (x2.finished => x2.batch # {} /\ x2.done = x2.launched)
      <3>0. (~x1.finished /\ x1.batch # {} => x1.done < x1.launched)
            /\ (x1.finished => x1.batch # {} /\ x1.done = x1.launched)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>1. x1.launched \in Nat /\ x1.done \in 0..x1.launched BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
      <3> QED BY ONLY <3>0, <3>1, <1>x, ~x1.finished
    <2>4. \A r \in Req : PipeAllocValid(pp, sqq \o s5.held, r) /\ CommitUnique(pp, x2, sqq \o s5.held, r)
      <3> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(pp, sqq \o s5.held, r) /\ CommitUnique(pp, x2, sqq \o s5.held, r) OBVIOUS
      <3>0. PipeAllocValid(pp, sqq \o s4.held, r) /\ CommitUnique(pp, x1, sqq \o s4.held, r)
        BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt
      <3>1. s5.held = s4.held /\ x2.stamping = x1.stamping BY ONLY <1>s5, <1>x
      <3> QED BY ONLY <3>0, <3>1 DEF PipeAllocValid, CommitUnique
    <2>5. \A r \in Req : s5.st[r] \in {"wait", "done"} => ReqIdleInv(s5, pp, x2, sqq \o s5.held, <<>>, r)
      <3> SUFFICES ASSUME NEW r \in Req, s5.st[r] \in {"wait", "done"}
                   PROVE  ReqIdleInv(s5, pp, x2, sqq \o s5.held, <<>>, r) OBVIOUS
      <3>0. ReqIdleInv(s4, pp, x1, sqq \o s4.held, <<>>, r)
        BY ONLY <1>0, <1>s1, r \in Req, s5.st[r] \in {"wait", "done"}, Zenon DEF OwnerInvAt
      <3>1. r \notin rows /\ s5.comp[r] = s4.comp[r] /\ s5.infl[r] = s4.infl[r]
            /\ s5.st[r] = s4.st[r] /\ s5.asked[r] = s4.asked[r] /\ s5.exp[r] = s4.exp[r]
            /\ s5.hit[r] = s4.hit[r] /\ s5.shr[r] = s4.shr[r] /\ s5.know[r] = s4.know[r]
            /\ s5.pend[r] = s4.pend[r] /\ s5.det[r] = s4.det[r]
            /\ s5.held = s4.held /\ x2.stamping = x1.stamping
        BY ONLY <1>1, <1>s1, <1>s2, <1>s5, <1>x, r \in Req, s5.st[r] \in {"wait", "done"}
      <3>2. DetachLoc(pp, x2, sqq \o s5.held, <<>>, r) <=> DetachLoc(pp, x1, sqq \o s4.held, <<>>, r)
        BY ONLY <3>1 DEF DetachLoc
      <3> QED BY ONLY <3>0, <3>1, <3>2, Zenon DEF ReqIdleInv
    <2>6. \A r \in Req : s5.st[r] = "adm" => ReqAdmInv(s5, pp, x2, sqq \o s5.held, <<>>, r)
      <3> SUFFICES ASSUME NEW r \in Req, s5.st[r] = "adm"
                   PROVE  ReqAdmInv(s5, pp, x2, sqq \o s5.held, <<>>, r) OBVIOUS
      <3>0. ReqAdmInv(s4, pp, x1, sqq \o s4.held, <<>>, r)
        BY ONLY <1>0, <1>s1, r \in Req, s5.st[r] = "adm", Zenon DEF OwnerInvAt
      <3>1. r \notin rows /\ s5.comp[r] = s4.comp[r] /\ s5.infl[r] = s4.infl[r]
            /\ s5.st[r] = s4.st[r] /\ s5.asked[r] = s4.asked[r] /\ s5.exp[r] = s4.exp[r]
            /\ s5.hit[r] = s4.hit[r] /\ s5.shr[r] = s4.shr[r] /\ s5.know[r] = s4.know[r]
            /\ s5.pend[r] = s4.pend[r] /\ s5.det[r] = s4.det[r]
            /\ s5.held = s4.held /\ x2.stamping = x1.stamping
        BY ONLY <1>1, <1>s1, <1>s2, <1>s5, <1>x, r \in Req, s5.st[r] = "adm"
      <3> QED BY ONLY <3>0, <3>1 DEF ReqAdmInv
    <2>7. \A r \in Req : s5.st[r] \in {"run", "drop"} => ReqRunInv(s5, pp, x2, sqq \o s5.held, <<>>, r)
      <3> SUFFICES ASSUME NEW r \in Req, s5.st[r] \in {"run", "drop"}
                   PROVE  ReqRunInv(s5, pp, x2, sqq \o s5.held, <<>>, r) OBVIOUS
      <3>0. ReqRunInv(s4, pp, x1, sqq \o s4.held, <<>>, r)
        BY ONLY <1>0, <1>s1, r \in Req, s5.st[r] \in {"run", "drop"}, Zenon DEF OwnerInvAt
      <3>1. s5.comp[r] <= End(s5, r) /\ s5.shr[r] <= s5.comp[r] /\ s5.comp[r] <= Total[r]
        <4>1b. s4.shr[r] <= s4.comp[r] /\ s4.comp[r] <= Total[r] /\ s4.comp[r] <= End(s4, r)
               /\ s4.know[r] = 0..(End(s4, r) - 1)
          BY ONLY <3>0, Zenon DEF ReqRunInv
        <4>2. CASE r \notin rows
          <5>1. s5.comp[r] = s4.comp[r] /\ s5.shr[r] = s4.shr[r] BY ONLY <1>s1, <4>2, r \in Req
          <5> QED BY ONLY <2>0, <4>1b, <5>1, r \in Req
        <4>3. CASE r \in rows
          <5>1. s4.comp[r] \in 0..MaxT /\ s4.shr[r] \in 0..MaxT /\ s4.know[r] \subseteq Pos
            BY ONLY <1>0, r \in Req DEF SchedTypeInvAt, SchedPosType
          <5>2. End(s4, r) \in 0..MaxT BY ONLY r \in Req, <5>1, EndProp
          <5>3. s4.comp[r] \in 0..(End(s4, r) - 1) BY ONLY <1>1, <4>1b, <4>3
          <5> QED BY ONLY <1>1, <1>s1, <2>0, <4>1b, <4>3, <5>1, <5>2, <5>3, r \in Req, ReqProp, MaxTProp
        <4> QED BY ONLY <4>2, <4>3
      <3>2. s5.asked[r] = s4.asked[r] /\ s5.shr[r] = s4.shr[r] /\ s5.know[r] = s4.know[r]
            /\ s5.det[r] = s4.det[r] /\ s5.held = s4.held /\ x2.stamping = x1.stamping /\ End(s5, r) = End(s4, r)
        BY ONLY <1>s1, <1>s2, <1>s5, <1>x, <2>0, r \in Req
      <3> QED BY ONLY <3>0, <3>1, <3>2, Zenon DEF ReqRunInv
    <2> QED BY ONLY <1>0, <1>s1, <1>x, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, Zenon DEF OwnerInvAt
  <1>7. StaleChooseAt(s5, pp, sqq, h2)
    <2>0. s5.vLive = s4.vLive /\ s5.vInst = s4.vInst /\ s5.vOrd = s4.vOrd /\ s5.vC = s4.vC
          /\ s5.vPin = s4.vPin /\ s5.st = s4.st /\ s5.exp = s4.exp /\ s5.know = s4.know
          /\ s5.stale = s4.stale /\ s5.avail = s4.avail /\ s5.held = s4.held
          /\ h2.fullAt = h1.fullAt /\ h2.env = h1.env
      BY ONLY <1>s1, <1>s3, <1>s4, <1>s5, <1>h2, Zenon
    <2>1. /\ s5.vLive = pp.inst
          /\ LastVictims(pp.inst, sqq \o s5.held) = s5.vInst
          /\ (\A q \in Elems(sqq \o s5.held) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(s5.held) : s5.held[i].t # "victims")
          /\ Elems(s5.vOrd) \subseteq s5.vC
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A k \in Elems(s5.vOrd) : \A r \in s5.vPin[k] : r \in pp.pins[k])
          /\ (\A q \in Elems(sqq \o s5.held) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s5.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s5.vOrd))
          /\ (\A r \in Req : s5.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s5.vPin[k])
          /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
          /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
          /\ ((\E r \in Req : h2.fullAt[r] > 0) => s5.stale)
          /\ (\A r \in Req : s5.st[r] = "adm" /\ s5.exp[r] \in s5.know[r] => h2.fullAt[r] = 0)
      <3>0. /\ s4.vLive = pp.inst
            /\ LastVictims(pp.inst, sqq \o s4.held) = s4.vInst
            /\ (\A q \in Elems(sqq \o s4.held) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A i \in 2..Len(s4.held) : s4.held[i].t # "victims")
            /\ Elems(s4.vOrd) \subseteq s4.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A k \in Elems(s4.vOrd) : \A r \in s4.vPin[k] : r \in pp.pins[k])
            /\ (\A q \in Elems(sqq \o s4.held) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s4.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s4.vOrd))
            /\ (\A r \in Req : s4.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s4.vPin[k])
            /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
            /\ (\A r \in Req : h1.fullAt[r] <= h1.env + 1)
            /\ ((\E r \in Req : h1.fullAt[r] > 0) => s4.stale)
            /\ (\A r \in Req : s4.st[r] = "adm" /\ s4.exp[r] \in s4.know[r] => h1.fullAt[r] = 0)
        BY ONLY <1>0, Zenon DEF StaleChooseAt
      <3>1. /\ s5.vLive = pp.inst
            /\ LastVictims(pp.inst, sqq \o s5.held) = s5.vInst
            /\ (\A q \in Elems(sqq \o s5.held) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A i \in 2..Len(s5.held) : s5.held[i].t # "victims")
            /\ Elems(s5.vOrd) \subseteq s5.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
        BY ONLY <3>0, <2>0
      <3>2. /\ (\A k \in Elems(s5.vOrd) : \A r \in s5.vPin[k] : r \in pp.pins[k])
            /\ (\A q \in Elems(sqq \o s5.held) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s5.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s5.vOrd))
            /\ (\A r \in Req : s5.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s5.vPin[k])
            /\ (\A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]])
        BY ONLY <3>0, <2>0
      <3>3. /\ (\A r \in Req : h2.fullAt[r] <= h2.env + 1)
            /\ ((\E r \in Req : h2.fullAt[r] > 0) => s5.stale)
            /\ (\A r \in Req : s5.st[r] = "adm" /\ s5.exp[r] \in s5.know[r] => h2.fullAt[r] = 0)
        BY ONLY <3>0, <2>0
      <3> QED BY ONLY <3>1, <3>2, <3>3, Zenon
    <2>2. /\ (\A idx \in 1..Len(sqq) :
                sqq[idx].t = "alloc" /\ FreshAt(s5, h2, sqq[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         sqq[j].t = "pin" =>
                            \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
          /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s5.held) :
                (sqq \o s5.held)[idx].t = "alloc" /\ FreshAt(s5, h2, (sqq \o s5.held)[idx].r) =>
                   SumSeq(SubSeq(sqq \o s5.held, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(s5.vOrd) \cap Evictable(pp)))
          /\ ((s5.stale /\ s5.avail > 0) =>
                 s5.avail + SumSeq(sqq \o s5.held, AllocN)
                    <= pp.free + Cardinality(Elems(s5.vOrd) \cap Evictable(pp)))
      <3>0. /\ (\A idx \in 1..Len(sqq) :
                  sqq[idx].t = "alloc" /\ FreshAt(s4, h1, sqq[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           sqq[j].t = "pin" =>
                              \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
            /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s4.held) :
                  (sqq \o s4.held)[idx].t = "alloc" /\ FreshAt(s4, h1, (sqq \o s4.held)[idx].r) =>
                     SumSeq(SubSeq(sqq \o s4.held, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(s4.vOrd) \cap Evictable(pp)))
            /\ ((s4.stale /\ s4.avail > 0) =>
                   s4.avail + SumSeq(sqq \o s4.held, AllocN)
                      <= pp.free + Cardinality(Elems(s4.vOrd) \cap Evictable(pp)))
        BY ONLY <1>0, Zenon DEF StaleChooseAt
      <3> QED BY ONLY <3>0, <2>0, Zenon DEF FreshAt
    <2> QED BY ONLY <2>1, <2>2, Zenon DEF StaleChooseAt
  <1> QED BY ONLY <1>0, <1>s3, <1>s4, <1>5, <1>5b, <1>6, <1>7, Zenon
          DEF SchedChooseInvAt, ready, wd, s4w, stalled, answered, s5, x2, h2

-----------------------------------------------------------------------------
(* Stage 5: `AheadAll` (`Ask` and `Preempt` in arrival order).             *)

LEMMA PreemptChoosePres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh, NEW r \in Req,
         SchedChooseInvAt(ss, pp, xx, sqq, hh)
  PROVE  LET res == Preempt(ss, xx, r)
         IN  SchedChooseInvAt(res[1], pp, res[2], sqq, hh)
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE need == Needed(ss, r) - ss.avail
             pages == SubSeq(ss.vOrd, 1, Min(Max(need, 0), Len(ss.vOrd)))
             evQ == EvictReq(Elems(pages))
             s1 == IF need > 0 /\ pages # <<>> THEN [ss EXCEPT !.held = Append(@, evQ)] ELSE ss
             rest == need - Len(pages)
             cands == {i \in 1..Len(s1.adm) : s1.st[s1.adm[i]] = "run"}
             v == IF cands = {} THEN r ELSE s1.adm[CHOOSE i \in cands : \A j \in cands : j <= i]
             ends == rest > 0 /\ cands # {} /\ s1.preempts < MaxPreempt
                     /\ ~(v = r /\ Running(s1) = {r})
             s2 == IF ~ends THEN s1
                   ELSE IF s1.infl[v]
                   THEN [s1 EXCEPT !.st[v] = "drop", !.preempts = @ + 1, !.adm = Drop(@, v)]
                   ELSE [Forget(s1, v) EXCEPT !.st[v] = "wait", !.preempts = @ + 1]
             d == IF ends /\ ~s1.infl[v] THEN HandDetach(s2, xx, v) ELSE <<s2, xx>>
             s3 == d[1]
             x2 == d[2]
             s4 == IF s3.st[r] = "run" THEN [s3 EXCEPT !.short[r] = Max(1, Needed(s3, r))] ELSE s3
  <1>0_eq. Preempt(ss, xx, r) = <<s4, x2>>
    <2>1. PreemptNeed(ss, r) = need /\ PreemptPages(ss, r) = pages
      BY ONLY Zenon DEF PreemptNeed, PreemptPages, need, pages
    <2>2. PreemptEvict(ss, r) = s1
      BY ONLY <2>1, Zenon DEF PreemptEvict, evQ, s1
    <2>3. PreemptCands(s1) = cands /\ PreemptVictim(s1, r) = v
      BY ONLY Zenon DEF PreemptCands, PreemptVictim, cands, v
    <2>h. HIDE DEF need, pages, evQ, s1, rest, cands, v
    <2>4. PreemptDropAt(s1, xx, r, rest, v) = d
      <3>0. (rest > 0 /\ PreemptCands(s1) # {} /\ s1.preempts < MaxPreempt /\ ~(v = r /\ Running(s1) = {r})) <=> ends
        BY ONLY <2>3, Zenon DEF ends
      <3>1. CASE ~ends BY ONLY <3>0, <3>1, Zenon DEF PreemptDropAt, s2, d
      <3>2. CASE ends /\ s1.infl[v] BY ONLY <3>0, <3>2 DEF PreemptDropAt, s2, d
      <3>3. CASE ends /\ ~s1.infl[v] BY ONLY <3>0, <3>3 DEF PreemptDropAt, s2, d
      <3> QED BY ONLY <3>1, <3>2, <3>3, Zenon
    <2>h2. HIDE DEF ends, s2, d, s3, x2
    <2>5. PreemptMark(s3, x2, r) = <<s4, x2>>
      BY ONLY Zenon DEF PreemptMark, s4
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, Zenon DEF Preempt, rest, s3, x2
  <1>1. SchedChooseInvAt(s1, pp, xx, sqq, hh)
    <2>h. HIDE DEF rest, cands, v, ends, s2, d, s3, x2, s4
    <2>1. CASE ~(need > 0 /\ pages # <<>>)
      BY ONLY <2>1, SchedChooseInvAt(ss, pp, xx, sqq, hh), Zenon DEF s1
    <2>2. CASE need > 0 /\ pages # <<>>
      <3> DEFINE pipe == sqq \o ss.held
                 pipe2 == sqq \o s1.held
      <3>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, <<>>, hh)
            /\ StampInvAt(ss, pp, xx, sqq) /\ ObsInvAt(ss, hh)
            /\ OutInvAt(ss, pp, sqq, <<>>) /\ StoreInvAt(ss, pp, sqq, <<>>, hh)
            /\ OwnerInvAt(ss, pp, xx, sqq, <<>>) /\ StaleChooseAt(ss, pp, sqq, hh)
            /\ ss.stores = pp.hstores /\ ss.wH = pp.hfree
        BY DEF SchedChooseInvAt
      <3>a. Elems(pages) \subseteq Keys /\ evQ \in EvictReqs /\ evQ \in AllReqs /\ evQ.t = "evict" /\ AllocN(evQ) = 0
        <4>1a1. ss.vOrd \in Seq(Keys) BY ONLY <3>0 DEF SchedTypeInvAt, SchedCacheType
        <4>1a2. ss.asked[r] \in 0..MaxT /\ ss.comp[r] \in 0..MaxT BY ONLY <3>0, r \in Req DEF SchedTypeInvAt, SchedPosType
        <4>1a3. ss.avail \in Nat BY ONLY <3>0 DEF SchedTypeInvAt, SchedCapType
        <4>1. ss.vOrd \in Seq(Keys) /\ Len(ss.vOrd) \in Nat /\ ss.asked[r] \in Nat
              /\ ss.comp[r] \in Nat /\ ss.avail \in Nat
          BY ONLY <4>1a1, <4>1a2, <4>1a3, LenProperties, MaxTProp
        <4>2. Min(Max(need, 0), Len(ss.vOrd)) \in 0..Len(ss.vOrd) BY ONLY <4>1 DEF Needed, Max, Min
        <4>3. pages \in Seq(Keys) BY ONLY <4>1, <4>2, SubSeqProp
        <4> QED BY ONLY <4>3, ElemsSubset DEF EvictReq, EvictReqs, AllReqs, AllocN
      <3>h_pre. HIDE DEF need, pages, evQ
      <3>s1. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked /\ s1.exp = ss.exp
             /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
        BY ONLY <3>0, <2>2 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
             /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
        BY ONLY <3>0, <2>2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s3. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
             /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores
             /\ SchedCacheShape(s1)
        BY ONLY <3>0, <2>2 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s4. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
             /\ s1.avail = ss.avail /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
        BY ONLY <3>0, <2>2 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s5. s1.held = Append(ss.held, evQ) /\ s1.out = ss.out /\ s1.preempts = ss.preempts
             /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
        BY ONLY <3>0, <2>2 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>h0. HIDE DEF s1
      <3>b. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipe, evQ)
            /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
            /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = evQ
            /\ Elems(pipe2) = Elems(pipe) \cup {evQ} /\ Elems(s1.held) = Elems(ss.held) \cup {evQ}
        <4>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ s1.held = Append(ss.held, evQ)
          BY ONLY <3>0, <3>s5 DEF SchedTypeInvAt, SchedCtrlType, QueueType
        <4>2. pipe2 = Append(pipe, evQ) BY ONLY <3>a, <4>1, ConcatAppendAssoc DEF pipe, pipe2
        <4>3. pipe \in Seq(AllReqs) BY ONLY <4>1, ConcatProperties DEF pipe
        <4> QED BY ONLY <3>a, <4>1, <4>2, <4>3, AppendProperties, LenProperties, ElemsAppend
      <3>c. SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN)
        <4>1. SumSeq(Append(pipe, evQ), AllocN) = SumSeq(pipe, AllocN) + AllocN(evQ)
          <5>0a. pipe \in Seq(AllReqs) BY ONLY <3>b
          <5>0b. evQ \in AllReqs BY ONLY <3>a
          <5>1. HIDE DEF AllocN, pipe, evQ
          <5> QED BY ONLY <5>0a, <5>0b, SumSeqAppend, Isa
        <4>2. SumSeq(pipe, AllocN) \in Nat
          <5>0. pipe \in Seq(AllReqs) BY ONLY <3>b
          <5>1. HIDE DEF AllocN, pipe
          <5> QED BY ONLY <5>0, AllocNNat, SumSeqNat, Isa
        <4> QED BY ONLY <3>a, <3>b, <4>1, <4>2, Isa
      <3>d. \A r2 \in Req :
              /\ ~HasReq(evQ, r2) /\ End(s1, r2) = End(ss, r2)
              /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
              /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2)
        <4> SUFFICES ASSUME NEW r2 \in Req PROVE
              /\ ~HasReq(evQ, r2) /\ End(s1, r2) = End(ss, r2)
              /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
              /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2) OBVIOUS
        <4>1. ~HasReq(evQ, r2) /\ End(s1, r2) = End(ss, r2)
          BY ONLY <3>s1, <3>a, EndCong, r2 \in Req DEF HasReq
        <4>2. AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
              /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
          <5>1. {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r2}
                = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r2}
            BY ONLY <3>a, <3>b
          <5>2. {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r2}
                = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r2}
            BY ONLY <3>a, <3>b
          <5> QED BY ONLY <3>b, <5>1, <5>2 DEF AllocPipePos, PinPipePos
        <4>3. CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2)
          <5> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r2 THEN 1 ELSE 0
          <5>1. SumSeq(Append(pipe, evQ), F) = SumSeq(pipe, F) + F(evQ)
            <6>0a. pipe \in Seq(AllReqs) BY ONLY <3>b
            <6>0b. evQ \in AllReqs BY ONLY <3>a
            <6>1. HIDE DEF F, pipe, evQ
            <6> QED BY ONLY <6>0a, <6>0b, SumSeqAppend, Isa
          <5>2. F(evQ) = 0 BY ONLY <3>a DEF F
          <5>3. SumSeq(pipe, F) \in Nat
            <6>0. pipe \in Seq(AllReqs) BY ONLY <3>b
            <6>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
            <6>2. HIDE DEF F, pipe
            <6> QED BY ONLY <6>0, <6>1, SumSeqNat, Isa
          <5>4. CountAllocPinReq(pipe2, r2) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r2) = SumSeq(pipe, F)
            BY ONLY Isa DEF CountAllocPinReq, F
          <5>5. SumSeq(pipe2, F) = SumSeq(pipe, F) BY ONLY <3>b, <5>1, <5>2, <5>3, Isa
          <5> QED BY ONLY <5>4, <5>5, Isa
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>e. LastVictims(pp.inst, pipe2) = s1.vInst
            /\ \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
        <4>0. LastVictims(pp.inst, pipe) = ss.vInst BY ONLY <3>0, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <4>0, <3>s3, <3>a, <3>b, LastVictimsAppend, SubSeqAppendPrefix
      <3>f. \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
        <4>0. \A i \in 2..Len(ss.held) : ss.held[i].t # "victims" BY ONLY <3>0, Zenon DEF StaleChooseAt
        <4>1. ss.held \in Seq(AllReqs) BY ONLY <3>0 DEF SchedTypeInvAt, SchedCtrlType
        <4> QED BY ONLY <4>0, <4>1, <3>s5, <3>a, AppendProperties, LenProperties
      <3>1. SchedTypeInvAt(s1, pp, xx, sqq, <<>>, hh)
        <4>1. SchedPosType(s1) BY ONLY <3>0, <3>s1 DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s1) BY ONLY <3>0, <3>s2 DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s1) BY ONLY <3>0, <3>s3 DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s1) BY ONLY <3>0, <3>s4 DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s1) BY ONLY <3>0, <3>s5, <3>a, AppendProperties DEF SchedTypeInvAt, SchedCtrlType
        <4>6. QueueType(s1, pp, xx, sqq, <<>>) BY ONLY <3>0, <3>s5, <3>a, <3>b DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <3>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6 DEF SchedTypeInvAt
      <3>2. StampInvAt(s1, pp, xx, sqq) /\ ObsInvAt(s1, hh)
            /\ OutInvAt(s1, pp, sqq, <<>>) /\ StoreInvAt(s1, pp, sqq, <<>>, hh)
        <4>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <3>0, <3>s5, <3>a, <3>b DEF StampInvAt, Stamped
        <4>2. ObsInvAt(s1, hh) BY ONLY <3>0, <3>s4, <3>s5 DEF ObsInvAt
        <4>3. OutInvAt(s1, pp, sqq, <<>>) BY ONLY <3>0, <3>s5, Zenon DEF OutInvAt
        <4>4. StoreInvAt(s1, pp, sqq, <<>>, hh)
          <5>1. \A i \in 1..Len(pipe2) :
                  pipe2[i].t = "store" /\ pipe2[i].again =>
                     /\ hh.storeAt[pipe2[i].k] # <<>>
                     /\ (pp.hstores > hh.storeAt[pipe2[i].k][1]
                         \/ (hh.storeAt[pipe2[i].k][2] = 0 /\ pp.hfree > 0))
                     /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe2[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k
            <6>0. \A i \in 1..Len(pipe) :
                    pipe[i].t = "store" /\ pipe[i].again =>
                       /\ hh.storeAt[pipe[i].k] # <<>>
                       /\ (pp.hstores > hh.storeAt[pipe[i].k][1]
                           \/ (hh.storeAt[pipe[i].k][2] = 0 /\ pp.hfree > 0))
                       /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe[i].k
                       /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
              BY ONLY <3>0, Zenon DEF StoreInvAt, pipe
            <6> QED BY ONLY <6>0, <3>a, <3>b
          <5> QED BY ONLY <3>0, <3>s3, <5>1, Zenon DEF StoreInvAt, pipe2
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>3. OwnerInvAt(s1, pp, xx, sqq, <<>>)
        <4>0. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"alloc", "pin", "commit", "detach"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
          BY ONLY <3>a, <3>b
        <4>1. \A r2 \in Req : PipeAllocValid(pp, pipe2, r2) /\ CommitUnique(pp, xx, pipe2, r2)
          <5>0. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, xx, pipe, r2)
            BY ONLY <3>0, Zenon DEF OwnerInvAt, pipe
          <5> QED BY ONLY <5>0, <4>0, <3>a, <3>b DEF PipeAllocValid, CommitUnique, HasReq
        <4>2. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"wait", "done"}
                       PROVE  ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
          <5>0. ReqIdleInv(ss, pp, xx, pipe, <<>>, r2)
            BY ONLY <3>0, <3>s1, r2 \in Req, s1.st[r2] \in {"wait", "done"}, Zenon DEF OwnerInvAt, pipe
          <5>1. CASE ~ss.det[r2]
            <6>0. ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r2)
              BY ONLY <5>0, <5>1, Zenon DEF ReqIdleInv
            <6>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : HasReq(q, r2)
              BY ONLY <6>0, <3>b, <3>d, r2 \in Req
            <6> QED BY ONLY <5>0, <5>1, <6>1, <3>s1, <3>s2, Zenon DEF ReqIdleInv
          <5>2. CASE ss.det[r2]
            <6>0. DetachLoc(pp, xx, pipe, <<>>, r2) /\ ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2
              BY ONLY <5>0, <5>2, Zenon DEF ReqIdleInv
            <6>1. DetachLoc(pp, xx, pipe2, <<>>, r2) /\ ~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2
              BY ONLY <6>0, <4>0, <3>a, <3>b, <3>d, r2 \in Req DEF DetachLoc
            <6> QED BY ONLY <5>0, <5>2, <6>1, <3>s1, <3>s2, Zenon DEF ReqIdleInv
          <5> QED BY ONLY <5>1, <5>2
        <4>3. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] = "adm"
                       PROVE  ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
          <5>0. ReqAdmInv(ss, pp, xx, pipe, <<>>, r2)
            BY ONLY <3>0, <3>s1, r2 \in Req, s1.st[r2] = "adm", Zenon DEF OwnerInvAt, pipe
          <5>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 => pipe2[i].n = ss.exp[r2])
                /\ ((\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2))
                /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2) =>
                       (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2)
                       /\ (\A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r2 => i < j))
            <6>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                  /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 => pipe[i].n = ss.exp[r2])
                  /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2) =>
                         \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 /\ pipe[j].t = "alloc" /\ pipe[j].r = r2 => i < j)
              BY ONLY <5>0, Zenon DEF ReqAdmInv
            <6> QED BY ONLY <6>0, <4>0, <3>a, <3>b
          <5> QED BY ONLY <5>0, <5>1, <3>s1, <3>s2, <3>d, r2 \in Req, Zenon DEF ReqAdmInv
        <4>4. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, pipe2, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"run", "drop"}
                       PROVE  ReqRunInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
          <5>0. ReqRunInv(ss, pp, xx, pipe, <<>>, r2)
            BY ONLY <3>0, <3>s1, r2 \in Req, s1.st[r2] \in {"run", "drop"}, Zenon DEF OwnerInvAt, pipe
          <5>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2)
                /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                /\ (\A q \in Elems(pipe2) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
            <6>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                  /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
                  /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                  /\ (\A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
              BY ONLY <5>0, Zenon DEF ReqRunInv
            <6> QED BY ONLY <6>0, <3>a, <3>b
          <5> QED BY ONLY <5>0, <5>1, <3>s1, <3>s2, <3>d, r2 \in Req, Zenon DEF ReqRunInv
        <4> QED BY ONLY <3>0, <3>s1, <3>s2, <4>1, <4>2, <4>3, <4>4, Zenon DEF OwnerInvAt, pipe2
      <3>4. StaleChooseAt(s1, pp, sqq, hh)
        <4>1. /\ s1.vLive = pp.inst
              /\ Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
              /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
              /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
              /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
              /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
              /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
          <5>0. /\ ss.vLive = pp.inst
                /\ Elems(ss.vOrd) \subseteq ss.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k] : r2 \in pp.pins[k])
                /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k])
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale)
                /\ (\A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0)
            BY ONLY <3>0, Zenon DEF StaleChooseAt
          <5>1. /\ s1.vLive = pp.inst
                /\ Elems(s1.vOrd) \subseteq s1.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
                /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
            BY ONLY <5>0, <3>s1, <3>s3, Zenon
          <5>2a. s1.st = ss.st /\ s1.exp = ss.exp /\ s1.know = ss.know /\ s1.stale = ss.stale
            BY ONLY <3>s1, <3>s4
          <5>2. /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
                /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
            BY ONLY <5>0, <5>2a, Zenon
          <5> QED BY ONLY <5>1, <5>2, Zenon
        <4>2. /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
              /\ (\A q \in Elems(pipe2) :
                    q.t = "pin" => \A j \in 0..(q.n - 1) :
                       q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
          <5>0. /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
                /\ (\A q \in Elems(pipe) :
                      q.t = "pin" => \A j \in 0..(q.n - 1) :
                         q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd))
            BY ONLY <3>0, Zenon DEF StaleChooseAt
          <5> QED BY ONLY <5>0, <3>s3, <3>a, <3>b
        <4>3. /\ (\A idx \in 1..Len(sqq) :
                    sqq[idx].t = "alloc" /\ FreshAt(s1, hh, sqq[idx].r) =>
                       LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                       /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                       /\ \A j \in 1..(idx - 1) :
                             sqq[j].t = "pin" =>
                                \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
              /\ (\A idx \in (Len(sqq) + 1)..Len(pipe2) :
                    pipe2[idx].t = "alloc" /\ FreshAt(s1, hh, pipe2[idx].r) =>
                       SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
              /\ ((s1.stale /\ s1.avail > 0) =>
                     s1.avail + SumSeq(pipe2, AllocN)
                        <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
          <5>0. /\ (\A idx \in 1..Len(sqq) :
                      sqq[idx].t = "alloc" /\ FreshAt(ss, hh, sqq[idx].r) =>
                         LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                         /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                         /\ \A j \in 1..(idx - 1) :
                               sqq[j].t = "pin" =>
                                  \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                /\ (\A idx \in (Len(sqq) + 1)..Len(pipe) :
                      pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                         SumSeq(SubSeq(pipe, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp)))
                /\ ((ss.stale /\ ss.avail > 0) =>
                       ss.avail + SumSeq(pipe, AllocN)
                          <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp)))
            BY ONLY <3>0, Zenon DEF StaleChooseAt, pipe
          <5>1. Len(sqq) \in Nat BY ONLY <3>0, LenProperties DEF SchedTypeInvAt, QueueType
          <5>2. \A idx \in (Len(sqq) + 1)..Len(pipe2) : pipe2[idx].t = "alloc" =>
                  idx \in (Len(sqq) + 1)..Len(pipe) /\ pipe2[idx] = pipe[idx]
                  /\ SubSeq(pipe2, 1, idx) = SubSeq(pipe, 1, idx)
            BY ONLY <3>a, <3>b, <3>e, <5>1
          <5> QED BY ONLY <5>0, <5>2, <3>s1, <3>s3, <3>s4, <3>c, Zenon DEF FreshAt
        <4> QED BY ONLY <3>e, <3>f, <4>1, <4>2, <4>3, Zenon DEF StaleChooseAt, pipe2
      <3> QED BY ONLY <3>0, <3>s3, <3>s4, <3>1, <3>2, <3>3, <3>4 DEF SchedChooseInvAt
    <2> QED BY ONLY <2>1, <2>2, Zenon
  <1>h1. HIDE DEF need, pages, evQ, s1
  <1>2. SchedChooseInvAt(s3, pp, x2, sqq, hh)
    <2>h. HIDE DEF s4
    <2>1. CASE ~ends
      <3>1. d = <<s1, xx>> BY ONLY <2>1, Zenon DEF s2, d
      <3>h. HIDE DEF rest, cands, v, ends, s2, d
      <3>2. s3 = s1 /\ x2 = xx BY ONLY <3>1 DEF s3, x2
      <3> QED BY ONLY <1>1, <3>2, Zenon
    <2>2. CASE ends
      <3>0. /\ SchedTypeInvAt(s1, pp, xx, sqq, <<>>, hh)
            /\ StampInvAt(s1, pp, xx, sqq) /\ ObsInvAt(s1, hh)
            /\ OutInvAt(s1, pp, sqq, <<>>) /\ StoreInvAt(s1, pp, sqq, <<>>, hh)
            /\ OwnerInvAt(s1, pp, xx, sqq, <<>>) /\ StaleChooseAt(s1, pp, sqq, hh)
            /\ s1.stores = pp.hstores /\ s1.wH = pp.hfree
        BY ONLY <1>1 DEF SchedChooseInvAt
      <3>1. v \in Req /\ s1.st[v] = "run" /\ s1.preempts < MaxPreempt
        <4>1. cands # {} /\ s1.adm \in Seq(Req) /\ Len(s1.adm) \in Nat /\ s1.preempts < MaxPreempt
          BY ONLY <2>2, <3>0, LenProperties DEF SchedTypeInvAt, SchedRunType, ends
        <4>2. \E i \in cands : \A j \in cands : j <= i
          <5>1. IsFiniteSet(cands) /\ cands \subseteq Nat
            BY ONLY <4>1, FS_Interval, FS_Subset DEF cands
          <5> DEFINE P(T) == T \subseteq Nat => (T = {} \/ \E m \in T : \A j \in T : j <= m)
          <5>2. P({}) OBVIOUS
          <5>3. ASSUME NEW T \in SUBSET cands, IsFiniteSet(T), P(T), NEW y \in cands \ T PROVE P(T \cup {y})
            <6> SUFFICES ASSUME T \cup {y} \subseteq Nat PROVE T \cup {y} = {} \/ \E m \in T \cup {y} : \A j \in T \cup {y} : j <= m
              BY DEF P
            <6>1. T \subseteq Nat /\ y \in Nat OBVIOUS
            <6>2. CASE T = {} BY <6>1, <6>2
            <6>3. CASE T # {}
              <7>1. PICK m \in T : \A j \in T : j <= m BY <5>3, <6>1, <6>3 DEF P
              <7>2. m \in Nat BY <6>1, <7>1
              <7> QED BY <6>1, <7>1, <7>2
            <6> QED BY <6>2, <6>3
          <5>4. HIDE DEF P, cands
          <5>5. P(cands) BY ONLY <5>1, <5>2, <5>3, FS_Induction, Isa
          <5> QED BY ONLY <4>1, <5>1, <5>5 DEF P
        <4>4. \A idx \in cands : idx \in 1..Len(s1.adm) /\ s1.st[s1.adm[idx]] = "run"
          BY DEF cands
        <4>5. \A idx \in cands : s1.adm[idx] \in Req /\ s1.st[s1.adm[idx]] = "run"
          BY ONLY <4>1, <4>4, ElementOfSeq
        <4>h_c. HIDE DEF cands, s2, d, s3, x2
        <4>3. (CHOOSE i \in cands : \A j \in cands : j <= i) \in cands
          BY ONLY <4>2
        <4> QED BY ONLY <4>1, <4>3, <4>5, Zenon DEF v
      <3>h_cv. HIDE DEF rest, cands, v, ends
      <3>2. CASE s1.infl[v]
        <4>1a. d = <<[s1 EXCEPT !.st[v] = "drop", !.preempts = @ + 1, !.adm = Drop(@, v)], xx>>
          BY ONLY <2>2, <3>2, Zenon DEF s2, d
        <4>h_d. HIDE DEF s2, d
        <4>1. s3 = [s1 EXCEPT !.st[v] = "drop", !.preempts = @ + 1, !.adm = Drop(@, v)] /\ x2 = xx
          BY ONLY <4>1a DEF s3, x2
        <4>s1. s3.st = [s1.st EXCEPT ![v] = "drop"] /\ s3.comp = s1.comp /\ s3.asked = s1.asked
               /\ s3.exp = s1.exp /\ s3.hit = s1.hit /\ s3.shr = s1.shr /\ s3.know = s1.know /\ SchedPosShape(s3)
          BY ONLY <3>0, <4>1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>s2. s3.infl = s1.infl /\ s3.short = s1.short /\ s3.pend = s1.pend
               /\ s3.adm = Drop(s1.adm, v) /\ s3.det = s1.det /\ SchedRunShape(s3)
          BY ONLY <3>0, <4>1 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>s3. s3.vC = s1.vC /\ s3.vPin = s1.vPin /\ s3.vOrd = s1.vOrd /\ s3.vInst = s1.vInst
               /\ s3.vLive = s1.vLive /\ s3.vH = s1.vH /\ s3.refused = s1.refused /\ s3.stores = s1.stores
               /\ SchedCacheShape(s3)
          BY ONLY <3>0, <4>1 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>s4. s3.wA = s1.wA /\ s3.wE = s1.wE /\ s3.wH = s1.wH
               /\ s3.avail = s1.avail /\ s3.seen = s1.seen /\ s3.stale = s1.stale /\ SchedCapShape(s3)
          BY ONLY <3>0, <4>1 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>s5. s3.held = s1.held /\ s3.out = s1.out /\ s3.preempts = s1.preempts + 1
               /\ s3.sched = s1.sched /\ s3.idle = s1.idle /\ SchedCtrlShape(s3)
          BY ONLY <3>0, <4>1 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>h0. HIDE DEF s3, x2
        <4>2. Drop(s1.adm, v) \in Seq(Req) BY ONLY <3>0, DropProp DEF SchedTypeInvAt, SchedRunType
        <4>3. \A r2 \in Req : End(s3, r2) = End(s1, r2) /\ (FreshAt(s3, hh, r2) <=> FreshAt(s1, hh, r2))
          <5>1. \A r2 \in Req : End(s3, r2) = End(s1, r2) BY ONLY <4>s1, EndCong
          <5>2. \A r2 \in Req : s3.st[r2] \in {"run", "drop"} <=> s1.st[r2] \in {"run", "drop"}
            BY ONLY <3>0, <3>1, <4>s1 DEF SchedTypeInvAt, SchedPosType
          <5> QED BY ONLY <5>1, <5>2 DEF FreshAt
        <4>4. SchedTypeInvAt(s3, pp, x2, sqq, <<>>, hh)
          <5>1. SchedPosType(s3) BY ONLY <3>0, <3>1, <4>s1 DEF SchedTypeInvAt, SchedPosType
          <5>2. SchedRunType(s3) BY ONLY <3>0, <4>s2, <4>2 DEF SchedTypeInvAt, SchedRunType
          <5>3. SchedCacheType(s3) BY ONLY <3>0, <4>s3 DEF SchedTypeInvAt, SchedCacheType
          <5>4. SchedCapType(s3) BY ONLY <3>0, <4>s4 DEF SchedTypeInvAt, SchedCapType
          <5>5. SchedCtrlType(s3) BY ONLY <3>0, <3>1, <4>s5, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCtrlType
          <5>6. QueueType(s3, pp, x2, sqq, <<>>) BY ONLY <3>0, <4>1, <4>s5 DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <3>0, <4>1, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6 DEF SchedTypeInvAt
        <4>5. StampInvAt(s3, pp, x2, sqq) /\ ObsInvAt(s3, hh)
              /\ OutInvAt(s3, pp, sqq, <<>>) /\ StoreInvAt(s3, pp, sqq, <<>>, hh)
          <5>1. StampInvAt(s3, pp, x2, sqq) /\ ObsInvAt(s3, hh) /\ OutInvAt(s3, pp, sqq, <<>>)
            BY ONLY <3>0, <4>1, <4>s4, <4>s5, Zenon DEF StampInvAt, ObsInvAt, OutInvAt
          <5>2. StoreInvAt(s3, pp, sqq, <<>>, hh)
            <6>0. StoreInvAt(s1, pp, sqq, <<>>, hh) BY ONLY <3>0, Zenon
            <6>1. s3.stores = s1.stores /\ s3.refused = s1.refused /\ s3.held = s1.held BY ONLY <4>s3, <4>s5
            <6> QED BY ONLY <6>0, <6>1 DEF StoreInvAt
          <5> QED BY ONLY <5>1, <5>2
        <4>6. OwnerInvAt(s3, pp, x2, sqq, <<>>)
          <5>0. s3.held = s1.held /\ x2 = xx
                /\ (\A r2 \in Req : (s3.st[r2] \in {"wait", "done"} <=> s1.st[r2] \in {"wait", "done"})
                                    /\ (s3.st[r2] = "adm" <=> s1.st[r2] = "adm")
                                    /\ (s3.st[r2] \in {"run", "drop"} <=> s1.st[r2] \in {"run", "drop"}))
            BY ONLY <3>0, <3>1, <4>1, <4>s1, <4>s5 DEF SchedTypeInvAt, SchedPosType
          <5>0b. s3.comp = s1.comp /\ s3.asked = s1.asked /\ s3.exp = s1.exp /\ s3.hit = s1.hit
                 /\ s3.shr = s1.shr /\ s3.know = s1.know /\ s3.infl = s1.infl /\ s3.pend = s1.pend
                 /\ s3.det = s1.det /\ s3.held = s1.held /\ x2 = xx
            BY ONLY <4>1, <4>s1, <4>s2, <4>s5
          <5>1. \A r2 \in Req : s3.st[r2] \in {"wait", "done"} => ReqIdleInv(s3, pp, x2, sqq \o s3.held, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] \in {"wait", "done"}
                         PROVE  ReqIdleInv(s3, pp, x2, sqq \o s3.held, <<>>, r2) OBVIOUS
            <6>0. ReqIdleInv(s1, pp, xx, sqq \o s1.held, <<>>, r2)
              BY ONLY <3>0, <5>0, r2 \in Req, s3.st[r2] \in {"wait", "done"}, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <5>0b, Zenon DEF ReqIdleInv
          <5>2. \A r2 \in Req : s3.st[r2] = "adm" => ReqAdmInv(s3, pp, x2, sqq \o s3.held, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] = "adm"
                         PROVE  ReqAdmInv(s3, pp, x2, sqq \o s3.held, <<>>, r2) OBVIOUS
            <6>0. ReqAdmInv(s1, pp, xx, sqq \o s1.held, <<>>, r2)
              BY ONLY <3>0, <5>0, r2 \in Req, s3.st[r2] = "adm", Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <5>0b DEF ReqAdmInv
          <5>3. \A r2 \in Req : s3.st[r2] \in {"run", "drop"} => ReqRunInv(s3, pp, x2, sqq \o s3.held, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] \in {"run", "drop"}
                         PROVE  ReqRunInv(s3, pp, x2, sqq \o s3.held, <<>>, r2) OBVIOUS
            <6>0. ReqRunInv(s1, pp, xx, sqq \o s1.held, <<>>, r2)
              BY ONLY <3>0, <5>0, r2 \in Req, s3.st[r2] \in {"run", "drop"}, Zenon DEF OwnerInvAt
            <6>1. End(s3, r2) = End(s1, r2) BY ONLY <4>3, r2 \in Req
            <6> QED BY ONLY <6>0, <6>1, <5>0b DEF ReqRunInv
          <5>4. \A r2 \in x2.batch :
                  s3.st[r2] \in {"run", "drop"} /\ s3.comp[r2] >= 1
                  /\ (s3.comp[r2] - 1) \in s3.know[r2] /\ (s3.comp[r2] - 1) >= s3.shr[r2]
            <6>0. \A r2 \in xx.batch : s1.st[r2] \in {"run", "drop"} /\ s1.comp[r2] >= 1
                                       /\ (s1.comp[r2] - 1) \in s1.know[r2] /\ (s1.comp[r2] - 1) >= s1.shr[r2]
              BY ONLY <3>0, Zenon DEF OwnerInvAt
            <6>1. xx.batch \subseteq Req BY ONLY <3>0 DEF SchedTypeInvAt, ExecType
            <6> QED BY ONLY <6>0, <6>1, <4>s1, <5>0, Zenon
          <5> QED BY ONLY <3>0, <4>s1, <4>s2, <5>0, <5>1, <5>2, <5>3, <5>4, Zenon DEF OwnerInvAt
        <4>7. StaleChooseAt(s3, pp, sqq, hh)
          <5>0. s3.vLive = s1.vLive /\ s3.vInst = s1.vInst /\ s3.vOrd = s1.vOrd /\ s3.vC = s1.vC
                /\ s3.vPin = s1.vPin /\ s3.stale = s1.stale /\ s3.avail = s1.avail /\ s3.held = s1.held
            BY ONLY <4>s3, <4>s4, <4>s5, Zenon
          <5>1. /\ s3.vLive = pp.inst
                /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
                /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
                /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
                /\ Elems(s3.vOrd) \subseteq s3.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(s3.vOrd) : \A r2 \in s3.vPin[k] : r2 \in pp.pins[k])
                /\ (\A q \in Elems(sqq \o s3.held) :
                      q.t = "pin" => \A j \in 0..(q.n - 1) :
                         q.r \in s3.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s3.vOrd))
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s3.stale)
                /\ ((s3.stale /\ s3.avail > 0) =>
                       s3.avail + SumSeq(sqq \o s3.held, AllocN)
                          <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
            <6>0. /\ s1.vLive = pp.inst
                  /\ LastVictims(pp.inst, sqq \o s1.held) = s1.vInst
                  /\ (\A q \in Elems(sqq \o s1.held) : q.t = "victims" => DistinctSeq(q.keys))
                  /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
                  /\ Elems(s1.vOrd) \subseteq s1.vC
                  /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                  /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
                  /\ (\A q \in Elems(sqq \o s1.held) :
                        q.t = "pin" => \A j \in 0..(q.n - 1) :
                           q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
                  /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                  /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                  /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
                  /\ ((s1.stale /\ s1.avail > 0) =>
                         s1.avail + SumSeq(sqq \o s1.held, AllocN)
                            <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
              BY ONLY <3>0, Zenon DEF StaleChooseAt
            <6> QED BY ONLY <6>0, <5>0, Zenon
          <5>2. /\ (\A r2 \in Req : s3.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s3.vPin[k])
                /\ (\A r2 \in Req : s3.st[r2] = "adm" /\ s3.exp[r2] \in s3.know[r2] => hh.fullAt[r2] = 0)
            <6>0. /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
                  /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
              BY ONLY <3>0, Zenon DEF StaleChooseAt
            <6>1. \A r2 \in Req : (s3.st[r2] \in {"wait", "done"} <=> s1.st[r2] \in {"wait", "done"})
                                  /\ (s3.st[r2] = "adm" <=> s1.st[r2] = "adm")
              BY ONLY <3>0, <3>1, <4>s1 DEF SchedTypeInvAt, SchedPosType
            <6> QED BY ONLY <6>0, <6>1, <4>s1, <4>s3, Zenon
          <5>3. /\ (\A idx \in 1..Len(sqq) :
                      sqq[idx].t = "alloc" /\ FreshAt(s3, hh, sqq[idx].r) =>
                         LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                         /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                         /\ \A j \in 1..(idx - 1) :
                               sqq[j].t = "pin" =>
                                  \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s3.held) :
                      (sqq \o s3.held)[idx].t = "alloc" /\ FreshAt(s3, hh, (sqq \o s3.held)[idx].r) =>
                         SumSeq(SubSeq(sqq \o s3.held, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
            <6>0. /\ (\A idx \in 1..Len(sqq) :
                        sqq[idx].t = "alloc" /\ FreshAt(s1, hh, sqq[idx].r) =>
                           LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                           /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                              <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                           /\ \A j \in 1..(idx - 1) :
                                 sqq[j].t = "pin" =>
                                    \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                  /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s1.held) :
                        (sqq \o s1.held)[idx].t = "alloc" /\ FreshAt(s1, hh, (sqq \o s1.held)[idx].r) =>
                           SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN)
                              <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
              BY ONLY <3>0, Zenon DEF StaleChooseAt
            <6>1. \A idx \in 1..Len(sqq) : sqq[idx].t = "alloc" => sqq[idx].r \in Req
              <7>1. sqq \in Seq(AllReqs) BY ONLY <3>0 DEF SchedTypeInvAt, QueueType
              <7>2. \A idx \in 1..Len(sqq) : sqq[idx] \in AllReqs BY ONLY <7>1, ElementOfSeq
              <7> QED BY ONLY <7>2, AllReqsTag DEF AllocReqs
            <6>2. \A idx \in 1..Len(sqq \o s1.held) : (sqq \o s1.held)[idx].t = "alloc" => (sqq \o s1.held)[idx].r \in Req
              <7>1. sqq \o s1.held \in Seq(AllReqs)
                BY ONLY <3>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
              <7>2. \A idx \in 1..Len(sqq \o s1.held) : (sqq \o s1.held)[idx] \in AllReqs BY ONLY <7>1, ElementOfSeq
              <7> QED BY ONLY <7>2, AllReqsTag DEF AllocReqs
            <6>3. Len(sqq) \in Nat /\ Len(sqq \o s1.held) \in Nat
              BY ONLY <3>0, ConcatProperties, LenProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6> QED BY ONLY <6>0, <6>1, <6>2, <6>3, <4>3, <5>0
          <5> QED BY ONLY <5>1, <5>2, <5>3, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <3>0, <4>s3, <4>s4, <4>4, <4>5, <4>6, <4>7 DEF SchedChooseInvAt
      <3>3. CASE ~s1.infl[v]
        <4> DEFINE pipe == sqq \o s1.held
                   mine == {k \in Keys : v \in s1.vPin[k]}
                   freed == {k \in mine : s1.vPin[k] = {v} /\ k \in s1.vC}
                   detQ == [Detach(v) EXCEPT !.min = xx.launched]
        <4>1. v \notin xx.batch /\ (~\E qq \in Elems(pipe) : qq.t = "pin" /\ qq.r = v)
              /\ (~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : qq.t = "detach" /\ qq.r = v)
          <5>0. ReqRunInv(s1, pp, xx, pipe, <<>>, v) /\ (s1.infl[v] <=> v \in xx.batch)
            BY ONLY <3>0, <3>1, Zenon DEF OwnerInvAt, pipe
          <5> QED BY ONLY <5>0, <3>3, Zenon DEF ReqRunInv
        <4>2a. d = <<[[Forget(s1, v) EXCEPT !.st[v] = "wait", !.preempts = @ + 1] EXCEPT !.det[v] = TRUE],
                     [[xx EXCEPT !.table[v] = {}] EXCEPT !.stamping = Append(@, detQ)]>>
          <5>1. d = HandDetach([Forget(s1, v) EXCEPT !.st[v] = "wait", !.preempts = @ + 1], xx, v)
            BY ONLY <2>2, <3>3, Zenon DEF s2, d
          <5> QED BY ONLY <3>0, <5>1, SchedAssumptions DEF Design, HandDetach, Hand, detQ, SchedTypeInvAt, ExecType, ExecShape
        <4>h_d. HIDE DEF s2, d
        <4> DEFINE sU == Unpin(s1, v)
                   sF == Forget(s1, v)
        <4>2. s3 = [[sF EXCEPT !.st[v] = "wait", !.preempts = @ + 1] EXCEPT !.det[v] = TRUE]
              /\ x2 = [[xx EXCEPT !.table[v] = {}] EXCEPT !.stamping = Append(@, detQ)]
          BY ONLY <4>2a DEF s3, x2, sF
        <4>2b. detQ \in DetachReqs /\ detQ \in StampedReqSet /\ detQ.t = "detach" /\ detQ.r = v
               /\ detQ.min = xx.launched /\ detQ.t # "release"
          BY ONLY <3>0, <3>1 DEF Detach, DetachReqs, StampedReqSet, SchedTypeInvAt, ExecType, detQ
        <4>f0. freed \subseteq Keys /\ (\A k \in freed : k \in s1.vC /\ s1.vPin[k] = {v})
          BY DEF mine, freed
        <4>us1. sU.st = s1.st /\ sU.comp = s1.comp /\ sU.asked = s1.asked /\ sU.exp = s1.exp
                /\ sU.hit = s1.hit /\ sU.shr = s1.shr /\ sU.know = s1.know /\ SchedPosShape(sU)
          BY ONLY <3>0 DEF sU, Unpin, SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>us2. sU.infl = s1.infl /\ sU.short = s1.short /\ sU.pend = s1.pend
                /\ sU.adm = s1.adm /\ sU.det = s1.det /\ SchedRunShape(sU)
          BY ONLY <3>0 DEF sU, Unpin, SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>us3. sU.vC = s1.vC /\ sU.vPin = [k \in Keys |-> s1.vPin[k] \ {v}]
                /\ sU.vOrd = JoinOrder(s1.vOrd, v, freed) /\ sU.vInst = s1.vInst /\ sU.vLive = s1.vLive
                /\ sU.vH = s1.vH /\ sU.refused = s1.refused /\ sU.stores = s1.stores /\ SchedCacheShape(sU)
          BY ONLY <3>0 DEF sU, Unpin, mine, freed, SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>us4. sU.wA = s1.wA /\ sU.wE = s1.wE /\ sU.wH = s1.wH
                /\ sU.avail = s1.avail /\ sU.seen = s1.seen /\ sU.stale = s1.stale /\ SchedCapShape(sU)
          BY ONLY <3>0 DEF sU, Unpin, SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>us5. sU.held = s1.held /\ sU.out = s1.out /\ sU.preempts = s1.preempts
                /\ sU.sched = s1.sched /\ sU.idle = s1.idle /\ SchedCtrlShape(sU)
          BY ONLY <3>0 DEF sU, Unpin, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>sfeq. sF = ForgetFields(sU, v) BY ONLY DEF sF, sU, Forget
        <4>h_su. HIDE DEF sU, mine, freed
        <4>fs1. sF.st = s1.st /\ sF.comp = [s1.comp EXCEPT ![v] = 0] /\ sF.asked = [s1.asked EXCEPT ![v] = 0]
                /\ sF.exp = [s1.exp EXCEPT ![v] = 0] /\ sF.hit = [s1.hit EXCEPT ![v] = 0]
                /\ sF.shr = [s1.shr EXCEPT ![v] = 0] /\ sF.know = [s1.know EXCEPT ![v] = {}] /\ SchedPosShape(sF)
          BY ONLY <4>sfeq, <4>us1 DEF ForgetFields, SchedPosShape
        <4>fs2. sF.infl = [s1.infl EXCEPT ![v] = FALSE] /\ sF.short = [s1.short EXCEPT ![v] = 0]
                /\ sF.pend = [s1.pend EXCEPT ![v] = 0] /\ sF.adm = Drop(s1.adm, v)
                /\ sF.det = s1.det /\ SchedRunShape(sF)
          BY ONLY <4>sfeq, <4>us2 DEF ForgetFields, SchedRunShape
        <4>fs3. sF.vC = s1.vC /\ sF.vPin = [k \in Keys |-> s1.vPin[k] \ {v}]
                /\ sF.vOrd = JoinOrder(s1.vOrd, v, freed) /\ sF.vInst = s1.vInst /\ sF.vLive = s1.vLive
                /\ sF.vH = s1.vH /\ sF.refused = s1.refused /\ sF.stores = s1.stores /\ SchedCacheShape(sF)
          BY ONLY <4>sfeq, <4>us3 DEF ForgetFields, SchedCacheShape
        <4>fs4. sF.wA = s1.wA /\ sF.wE = s1.wE /\ sF.wH = s1.wH
                /\ sF.avail = s1.avail /\ sF.seen = s1.seen /\ sF.stale = s1.stale /\ SchedCapShape(sF)
          BY ONLY <4>sfeq, <4>us4 DEF ForgetFields, SchedCapShape
        <4>fs5. sF.held = s1.held /\ sF.out = s1.out /\ sF.preempts = s1.preempts
                /\ sF.sched = s1.sched /\ sF.idle = [s1.idle EXCEPT ![v] = 0] /\ SchedCtrlShape(sF)
          BY ONLY <4>sfeq, <4>us5 DEF ForgetFields, SchedCtrlShape
        <4>h_mf. HIDE DEF detQ, sF
        <4>s1. s3.st = [s1.st EXCEPT ![v] = "wait"]
               /\ s3.comp = [s1.comp EXCEPT ![v] = 0]
               /\ s3.asked = [s1.asked EXCEPT ![v] = 0]
               /\ s3.exp = [s1.exp EXCEPT ![v] = 0]
               /\ s3.hit = [s1.hit EXCEPT ![v] = 0]
               /\ s3.shr = [s1.shr EXCEPT ![v] = 0]
               /\ s3.know = [s1.know EXCEPT ![v] = {}] /\ SchedPosShape(s3)
          BY ONLY <4>2, <4>fs1 DEF SchedPosShape
        <4>s2. s3.infl = [s1.infl EXCEPT ![v] = FALSE]
               /\ s3.short = [s1.short EXCEPT ![v] = 0]
               /\ s3.pend = [s1.pend EXCEPT ![v] = 0]
               /\ s3.adm = Drop(s1.adm, v)
               /\ s3.det = [s1.det EXCEPT ![v] = TRUE] /\ SchedRunShape(s3)
          BY ONLY <4>2, <4>fs2 DEF SchedRunShape
        <4>s3. s3.vC = s1.vC
               /\ s3.vPin = [k \in Keys |-> s1.vPin[k] \ {v}]
               /\ s3.vOrd = JoinOrder(s1.vOrd, v, freed)
               /\ s3.vInst = s1.vInst /\ s3.vLive = s1.vLive /\ s3.vH = s1.vH
               /\ s3.refused = s1.refused /\ s3.stores = s1.stores /\ SchedCacheShape(s3)
          BY ONLY <4>2, <4>fs3 DEF SchedCacheShape
        <4>s4. s3.wA = s1.wA /\ s3.wE = s1.wE /\ s3.wH = s1.wH
               /\ s3.avail = s1.avail /\ s3.seen = s1.seen /\ s3.stale = s1.stale /\ SchedCapShape(s3)
          BY ONLY <4>2, <4>fs4 DEF SchedCapShape
        <4>s5. s3.held = s1.held /\ s3.out = s1.out /\ s3.preempts = s1.preempts + 1
               /\ s3.sched = s1.sched /\ s3.idle = [s1.idle EXCEPT ![v] = 0] /\ SchedCtrlShape(s3)
          BY ONLY <4>2, <4>fs5 DEF SchedCtrlShape
        <4>x. x2.launched = xx.launched /\ x2.done = xx.done /\ x2.batch = xx.batch
              /\ x2.finished = xx.finished /\ x2.table = [xx.table EXCEPT ![v] = {}]
              /\ x2.stamping = Append(xx.stamping, detQ) /\ ExecShape(x2)
          BY ONLY <3>0, <4>2 DEF SchedTypeInvAt, ExecType, ExecShape
        <4>h0. HIDE DEF s3, x2
        <4>3. /\ JoinOrder(s1.vOrd, v, freed) \in Seq(Keys) /\ DistinctSeq(JoinOrder(s1.vOrd, v, freed))
              /\ Elems(s1.vOrd) \subseteq Elems(JoinOrder(s1.vOrd, v, freed))
              /\ Elems(JoinOrder(s1.vOrd, v, freed)) \subseteq Elems(s1.vOrd) \cup freed
              /\ Drop(s1.adm, v) \in Seq(Req)
          BY ONLY <3>0, <3>1, <4>f0, JoinOrderProp, DropProp DEF SchedTypeInvAt, SchedRunType, SchedCacheType
        <4>4. x2.stamping \in Seq(StampedReqSet) /\ Len(xx.stamping) \in Nat
              /\ Len(x2.stamping) = Len(xx.stamping) + 1
              /\ (\A i \in 1..Len(xx.stamping) : x2.stamping[i] = xx.stamping[i])
              /\ x2.stamping[Len(xx.stamping) + 1] = detQ
              /\ Elems(x2.stamping) = Elems(xx.stamping) \cup {detQ}
          BY ONLY <3>0, <4>2b, <4>x, AppendProperties, LenProperties, ElemsAppend
          DEF SchedTypeInvAt, ExecType
        <4>5. Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) <= Cardinality(Elems(s3.vOrd) \cap Evictable(pp))
          <5>1. Elems(s3.vOrd) \subseteq Keys /\ IsFiniteSet(Elems(s3.vOrd) \cap Evictable(pp))
            BY ONLY <4>s3, <4>3, ElemsSubset, FS_Subset, SchedAssumptions DEF Sizes, Evictable
          <5>2. Elems(s1.vOrd) \cap Evictable(pp) \subseteq Elems(s3.vOrd) \cap Evictable(pp)
            BY ONLY <4>s3, <4>3
          <5> QED BY ONLY <5>1, <5>2, FS_Subset
        <4>5b. SchedTypeInvAt(s3, pp, x2, sqq, <<>>, hh)
          <5>1. SchedPosType(s3) BY ONLY <3>0, <3>1, <4>s1, MaxTProp DEF SchedTypeInvAt, SchedPosType
          <5>2. SchedRunType(s3) BY ONLY <3>0, <3>1, <4>s2, <4>3 DEF SchedTypeInvAt, SchedRunType
          <5>3. SchedCacheType(s3) BY ONLY <3>0, <4>s3, <4>3 DEF SchedTypeInvAt, SchedCacheType
          <5>4. SchedCapType(s3) BY ONLY <3>0, <4>s4 DEF SchedTypeInvAt, SchedCapType
          <5>5. SchedCtrlType(s3) BY ONLY <3>0, <3>1, <4>s5, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCtrlType
          <5>6. ExecType(x2) BY ONLY <3>0, <3>1, <4>x, <4>4 DEF SchedTypeInvAt, ExecType
          <5>7. QueueType(s3, pp, x2, sqq, <<>>) BY ONLY <3>0, <4>2b, <4>s5, <4>4 DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <3>0, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6, <5>7 DEF SchedTypeInvAt
        <4>5c. StampInvAt(s3, pp, x2, sqq) /\ ObsInvAt(s3, hh)
               /\ OutInvAt(s3, pp, sqq, <<>>) /\ StoreInvAt(s3, pp, sqq, <<>>, hh)
          <5>1. StampInvAt(s3, pp, x2, sqq)
            <6>0. StampInvAt(s1, pp, xx, sqq) BY ONLY <3>0, Zenon
            <6>1. xx.launched \in Nat BY ONLY <3>0 DEF SchedTypeInvAt, ExecType
            <6> QED BY ONLY <6>0, <6>1, <4>2b, <4>s5, <4>x, <4>4 DEF StampInvAt, Stamped
          <5>2a. ObsInvAt(s3, hh)
            BY ONLY <3>0, <3>1, <4>s4, <4>s5, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCtrlType, ObsInvAt
          <5>2b. OutInvAt(s3, pp, sqq, <<>>)
            BY ONLY <3>0, <4>s5, Zenon DEF OutInvAt
          <5>3. StoreInvAt(s3, pp, sqq, <<>>, hh)
            <6>0. StoreInvAt(s1, pp, sqq, <<>>, hh) BY ONLY <3>0, Zenon
            <6>1. s3.stores = s1.stores /\ s3.refused = s1.refused /\ s3.held = s1.held BY ONLY <4>s3, <4>s5
            <6> QED BY ONLY <6>0, <6>1 DEF StoreInvAt
          <5> QED BY ONLY <5>1, <5>2a, <5>2b, <5>3
        <4>6. OwnerInvAt(s3, pp, x2, sqq, <<>>)
          <5>0. s3.held = s1.held /\ x2.table = s3.know /\ (\A r2 \in Req : s3.infl[r2] <=> r2 \in x2.batch)
            <6>0. xx.table = s1.know /\ (\A r2 \in Req : s1.infl[r2] <=> r2 \in xx.batch)
              BY ONLY <3>0, Zenon DEF OwnerInvAt
            <6>1. s1.know \in [Req -> SUBSET Pos] /\ xx.table \in [Req -> SUBSET Pos] /\ s1.infl \in [Req -> BOOLEAN]
              BY ONLY <3>0 DEF SchedTypeInvAt, SchedPosType, SchedRunType, ExecType
            <6>2. x2.table = s3.know BY ONLY <6>0, <6>1, <3>1, <4>s1, <4>x
            <6>3. \A r2 \in Req : s3.infl[r2] <=> r2 \in x2.batch BY ONLY <6>0, <6>1, <3>1, <3>3, <4>1, <4>s2, <4>x
            <6> QED BY ONLY <4>s5, <6>2, <6>3
          <5>1. DetachLoc(pp, x2, pipe, <<>>, v)
            <6>0. \A j \in 1..Len(xx.stamping) : ~(xx.stamping[j].t = "detach" /\ xx.stamping[j].r = v)
              BY ONLY <4>1 DEF Elems
            <6>1. LET d0 == Len(x2.stamping) IN
                  /\ d0 \in 1..Len(x2.stamping) /\ x2.stamping[d0].t = "detach" /\ x2.stamping[d0].r = v
                  /\ ~\E j \in 1..Len(x2.stamping) : j # d0 /\ x2.stamping[j].t = "detach" /\ x2.stamping[j].r = v
                  /\ ~\E j \in (d0 + 1)..Len(x2.stamping) : HasReq(x2.stamping[j], v)
                  /\ ~\E qq \in Elems(pipe) \cup pp.defer : qq.t = "detach" /\ qq.r = v
                  /\ ~\E c \in Elems(<<>>) : c.q.t = "detach" /\ c.q.r = v
              BY ONLY <4>1, <4>2b, <4>4, <6>0, ElemsEmpty
            <6> QED BY ONLY <6>1 DEF DetachLoc
          <5>2. \A r2 \in Req : r2 # v => End(s3, r2) = End(s1, r2) /\ ~HasReq(detQ, r2)
            <6>1. \A r2 \in Req : r2 # v => s3.know[r2] = s1.know[r2]
              BY ONLY <3>0, <3>1, <4>s1 DEF SchedTypeInvAt, SchedPosType
            <6> QED BY ONLY <6>1, <4>2b, EndCong DEF HasReq
          <5>3. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, x2, pipe, r2)
            <6>0. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, xx, pipe, r2)
              BY ONLY <3>0, Zenon DEF OwnerInvAt, pipe
            <6> QED BY ONLY <6>0, <4>2b, <4>4 DEF CommitUnique
          <5>4. \A r2 \in Req : s3.st[r2] \in {"wait", "done"} => ReqIdleInv(s3, pp, x2, pipe, <<>>, r2)
            <6>0. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, pipe, <<>>, r2)
              BY ONLY <3>0, Zenon DEF OwnerInvAt, pipe
            <6>1. ReqIdleInv(s3, pp, x2, pipe, <<>>, v)
              <7>1. s3.comp[v] = 0 /\ s3.asked[v] = 0 /\ s3.exp[v] = 0 /\ s3.hit[v] = 0
                    /\ s3.shr[v] = 0 /\ s3.know[v] = {} /\ ~s3.infl[v] /\ s3.pend[v] = 0 /\ s3.det[v]
                BY ONLY <3>0, <3>1, <4>s1, <4>s2 DEF SchedTypeInvAt, SchedPosType, SchedRunType
              <7> QED BY ONLY <7>1, <4>1, <5>1, ElemsEmpty DEF ReqIdleInv
            <6>2. \A r2 \in Req : r2 # v /\ s3.st[r2] \in {"wait", "done"} => ReqIdleInv(s3, pp, x2, pipe, <<>>, r2)
              <7> SUFFICES ASSUME NEW r2 \in Req, r2 # v, s3.st[r2] \in {"wait", "done"}
                           PROVE  ReqIdleInv(s3, pp, x2, pipe, <<>>, r2) OBVIOUS
              <7>1. s3.st[r2] = s1.st[r2] /\ s3.comp[r2] = s1.comp[r2] /\ s3.asked[r2] = s1.asked[r2]
                    /\ s3.exp[r2] = s1.exp[r2] /\ s3.hit[r2] = s1.hit[r2] /\ s3.shr[r2] = s1.shr[r2]
                    /\ s3.know[r2] = s1.know[r2] /\ s3.infl[r2] = s1.infl[r2] /\ s3.pend[r2] = s1.pend[r2]
                    /\ s3.det[r2] = s1.det[r2]
                BY ONLY <3>0, <3>1, <4>s1, <4>s2, r2 \in Req, r2 # v DEF SchedTypeInvAt, SchedPosType, SchedRunType
              <7>2. ReqIdleInv(s1, pp, xx, pipe, <<>>, r2) BY ONLY <6>0, <7>1, r2 \in Req, s3.st[r2] \in {"wait", "done"}
              <7>3. CASE ~s1.det[r2]
                <8>0. ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(qq, r2)
                  BY ONLY <7>2, <7>3, Zenon DEF ReqIdleInv
                <8>1. ~\E qq \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(qq, r2)
                  BY ONLY <8>0, <4>4, <5>2, r2 \in Req, r2 # v
                <8> QED BY ONLY <7>1, <7>2, <7>3, <8>1, Zenon DEF ReqIdleInv
              <7>4. CASE s1.det[r2]
                <8>0. DetachLoc(pp, xx, pipe, <<>>, r2) BY ONLY <7>2, <7>4, Zenon DEF ReqIdleInv
                <8>1. DetachLoc(pp, x2, pipe, <<>>, r2) BY ONLY <8>0, <4>2b, <4>4, <5>2, r2 \in Req, r2 # v DEF DetachLoc
                <8> QED BY ONLY <7>1, <7>2, <7>4, <8>1, Zenon DEF ReqIdleInv
              <7> QED BY ONLY <7>3, <7>4
            <6> QED BY ONLY <6>1, <6>2
          <5>5. \A r2 \in Req : s3.st[r2] = "adm" => ReqAdmInv(s3, pp, x2, pipe, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] = "adm"
                         PROVE  ReqAdmInv(s3, pp, x2, pipe, <<>>, r2) OBVIOUS
            <6>1. r2 # v /\ s1.st[r2] = "adm" /\ s3.comp[r2] = s1.comp[r2] /\ s3.asked[r2] = s1.asked[r2]
                  /\ s3.exp[r2] = s1.exp[r2] /\ s3.hit[r2] = s1.hit[r2] /\ s3.shr[r2] = s1.shr[r2]
                  /\ s3.know[r2] = s1.know[r2] /\ s3.infl[r2] = s1.infl[r2] /\ s3.pend[r2] = s1.pend[r2]
                  /\ s3.det[r2] = s1.det[r2]
              BY ONLY <3>0, <3>1, <4>s1, <4>s2, r2 \in Req, s3.st[r2] = "adm" DEF SchedTypeInvAt, SchedPosType, SchedRunType
            <6>2. ReqAdmInv(s1, pp, xx, pipe, <<>>, r2) BY ONLY <3>0, <6>1, r2 \in Req, Zenon DEF OwnerInvAt, pipe
            <6>3. ~\E qq \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : qq.t \in {"detach", "commit"} /\ qq.r = r2
              <7>0. ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : qq.t \in {"detach", "commit"} /\ qq.r = r2
                BY ONLY <6>2, Zenon DEF ReqAdmInv
              <7> QED BY ONLY <7>0, <4>2b, <4>4, <6>1
            <6> QED BY ONLY <6>1, <6>2, <6>3, Zenon DEF ReqAdmInv
          <5>6. \A r2 \in Req : s3.st[r2] \in {"run", "drop"} => ReqRunInv(s3, pp, x2, pipe, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s3.st[r2] \in {"run", "drop"}
                         PROVE  ReqRunInv(s3, pp, x2, pipe, <<>>, r2) OBVIOUS
            <6>1. r2 # v /\ s1.st[r2] \in {"run", "drop"} /\ s3.comp[r2] = s1.comp[r2]
                  /\ s3.asked[r2] = s1.asked[r2] /\ s3.shr[r2] = s1.shr[r2]
                  /\ s3.know[r2] = s1.know[r2] /\ s3.det[r2] = s1.det[r2]
              BY ONLY <3>0, <3>1, <4>s1, <4>s2, r2 \in Req, s3.st[r2] \in {"run", "drop"} DEF SchedTypeInvAt, SchedPosType, SchedRunType
            <6>2. ReqRunInv(s1, pp, xx, pipe, <<>>, r2) BY ONLY <3>0, <6>1, r2 \in Req, Zenon DEF OwnerInvAt, pipe
            <6>3. (~\E qq \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : qq.t = "detach" /\ qq.r = r2)
                  /\ (\A qq \in Elems(x2.stamping) \cup Elems(pipe) \cup pp.defer : qq.t = "commit" /\ qq.r = r2 => qq.at < s1.shr[r2])
              <7>0. (~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : qq.t = "detach" /\ qq.r = r2)
                    /\ (\A qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : qq.t = "commit" /\ qq.r = r2 => qq.at < s1.shr[r2])
                BY ONLY <6>2, Zenon DEF ReqRunInv
              <7> QED BY ONLY <7>0, <4>2b, <4>4, <6>1
            <6> QED BY ONLY <6>1, <6>2, <6>3, <5>2, r2 \in Req, Zenon DEF ReqRunInv
          <5>7. \A r2 \in x2.batch :
                  s3.st[r2] \in {"run", "drop"} /\ s3.comp[r2] >= 1
                  /\ (s3.comp[r2] - 1) \in s3.know[r2] /\ (s3.comp[r2] - 1) >= s3.shr[r2]
            <6>0. \A r2 \in xx.batch : s1.st[r2] \in {"run", "drop"} /\ s1.comp[r2] >= 1
                                       /\ (s1.comp[r2] - 1) \in s1.know[r2] /\ (s1.comp[r2] - 1) >= s1.shr[r2]
              BY ONLY <3>0, Zenon DEF OwnerInvAt
            <6>1. xx.batch \subseteq Req BY ONLY <3>0 DEF SchedTypeInvAt, ExecType
            <6> QED BY ONLY <3>0, <6>0, <6>1, <3>1, <4>1, <4>s1, <4>x DEF SchedTypeInvAt, SchedPosType
          <5> QED BY ONLY <3>0, <4>x, <5>0, <5>3, <5>4, <5>5, <5>6, <5>7, Zenon DEF OwnerInvAt, pipe
        <4>7. StaleChooseAt(s3, pp, sqq, hh)
          <5>1. /\ Elems(s3.vOrd) \subseteq s3.vC
                /\ \A k \in Elems(s3.vOrd) : \A r2 \in s3.vPin[k] : r2 \in pp.pins[k]
            <6>0. /\ Elems(s1.vOrd) \subseteq s1.vC
                  /\ \A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k]
              BY ONLY <3>0, Zenon DEF StaleChooseAt
            <6>1. Elems(s3.vOrd) \subseteq Keys BY ONLY <4>s3, <4>3, ElemsSubset
            <6> QED BY ONLY <6>0, <6>1, <4>f0, <4>s3, <4>3
          <5>2. \A qq \in Elems(pipe) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s3.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s3.vOrd)
            <6> SUFFICES ASSUME NEW qq \in Elems(pipe), qq.t = "pin", NEW j \in 0..(qq.n - 1)
                         PROVE  qq.r \in s3.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s3.vOrd) OBVIOUS
            <6>1. qq.r # v BY ONLY <4>1, qq \in Elems(pipe), qq.t = "pin", Zenon
            <6>2. qq.r \in s1.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s1.vOrd)
              <7>0. \A q0 \in Elems(pipe) : q0.t = "pin" => \A m \in 0..(q0.n - 1) :
                       q0.r \in s1.vPin[KeyAt(q0.r, m)] /\ KeyAt(q0.r, m) \notin Elems(s1.vOrd)
                BY ONLY <3>0, Zenon DEF StaleChooseAt, pipe
              <7> QED BY ONLY <7>0, qq \in Elems(pipe), qq.t = "pin", j \in 0..(qq.n - 1)
            <6>3. KeyAt(qq.r, j) \in Keys
              <7>1. pipe \in Seq(AllReqs)
                BY ONLY <3>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
              <7>2. qq \in PinReqs /\ qq.r \in Req /\ qq.n \in Nat
                BY ONLY <7>1, qq \in Elems(pipe), qq.t = "pin", ElemsSubset, AllReqsTag DEF PinReqs
              <7>3. PipeAllocValid(pp, pipe, qq.r) BY ONLY <3>0, <7>2, Zenon DEF OwnerInvAt, pipe
              <7>4. qq.n <= Prompt[qq.r] - 1 BY ONLY <7>2, <7>3, qq \in Elems(pipe), qq.t = "pin" DEF PipeAllocValid, Elems
              <7> QED BY ONLY <7>2, <7>4, j \in 0..(qq.n - 1), ReqProp, KeyAtProp
            <6>4. KeyAt(qq.r, j) \notin freed BY ONLY <4>f0, <6>1, <6>2
            <6> QED BY ONLY <4>s3, <4>3, <6>1, <6>2, <6>3, <6>4
          <5>3. \A r2 \in Req : FreshAt(s3, hh, r2) => FreshAt(s1, hh, r2)
            BY ONLY <3>0, <3>1, <4>s1 DEF FreshAt, SchedTypeInvAt, SchedPosType
          <5>4. /\ (\A r2 \in Req : s3.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s3.vPin[k])
                /\ (\A r2 \in Req : s3.st[r2] = "adm" /\ s3.exp[r2] \in s3.know[r2] => hh.fullAt[r2] = 0)
            <6>0. /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
                  /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
              BY ONLY <3>0, Zenon DEF StaleChooseAt
            <6> QED BY ONLY <3>0, <6>0, <3>1, <4>s1, <4>s3 DEF SchedTypeInvAt, SchedPosType
          <5>5. /\ s3.vLive = pp.inst
                /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
                /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
                /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s3.stale)
            <6>0. /\ s1.vLive = pp.inst
                  /\ LastVictims(pp.inst, sqq \o s1.held) = s1.vInst
                  /\ (\A q \in Elems(sqq \o s1.held) : q.t = "victims" => DistinctSeq(q.keys))
                  /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
                  /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                  /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                  /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                  /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
              BY ONLY <3>0, Zenon DEF StaleChooseAt
            <6>1a. s3.vLive = s1.vLive /\ s3.vInst = s1.vInst /\ s3.held = s1.held BY ONLY <4>s3, <4>s5
            <6>1. /\ s3.vLive = pp.inst
                  /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
                  /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
                  /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
              BY ONLY <6>0, <6>1a
            <6>2. /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                  /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                  /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                  /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s3.stale)
              BY ONLY <6>0, <4>s4
            <6> QED BY ONLY <6>1, <6>2, Zenon
          <5>6. /\ (\A idx \in 1..Len(sqq) :
                      sqq[idx].t = "alloc" /\ FreshAt(s3, hh, sqq[idx].r) =>
                         LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                         /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                         /\ \A j \in 1..(idx - 1) :
                               sqq[j].t = "pin" =>
                                  \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s3.held) :
                      (sqq \o s3.held)[idx].t = "alloc" /\ FreshAt(s3, hh, (sqq \o s3.held)[idx].r) =>
                         SumSeq(SubSeq(sqq \o s3.held, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
                /\ ((s3.stale /\ s3.avail > 0) =>
                       s3.avail + SumSeq(sqq \o s3.held, AllocN)
                          <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
            <6>0. /\ (\A idx \in 1..Len(sqq) :
                        sqq[idx].t = "alloc" /\ FreshAt(s1, hh, sqq[idx].r) =>
                           LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                           /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                              <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                           /\ \A j \in 1..(idx - 1) :
                                 sqq[j].t = "pin" =>
                                    \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                  /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s1.held) :
                        (sqq \o s1.held)[idx].t = "alloc" /\ FreshAt(s1, hh, (sqq \o s1.held)[idx].r) =>
                           SumSeq(SubSeq(sqq \o s1.held, 1, idx), AllocN)
                              <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
                  /\ ((s1.stale /\ s1.avail > 0) =>
                         s1.avail + SumSeq(sqq \o s1.held, AllocN)
                            <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
              BY ONLY <3>0, Zenon DEF StaleChooseAt
            <6>1. \A idx \in 1..Len(sqq) : sqq[idx].t = "alloc" => sqq[idx].r \in Req
              <7>1. sqq \in Seq(AllReqs) BY ONLY <3>0 DEF SchedTypeInvAt, QueueType
              <7>2. \A idx \in 1..Len(sqq) : sqq[idx] \in AllReqs BY ONLY <7>1, ElementOfSeq
              <7> QED BY ONLY <7>2, AllReqsTag DEF AllocReqs
            <6>2. \A idx \in 1..Len(pipe) : pipe[idx].t = "alloc" => pipe[idx].r \in Req
              <7>1. pipe \in Seq(AllReqs)
                BY ONLY <3>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
              <7>2. \A idx \in 1..Len(pipe) : pipe[idx] \in AllReqs BY ONLY <7>1, ElementOfSeq
              <7> QED BY ONLY <7>2, AllReqsTag DEF AllocReqs
            <6>3. pp.free \in Nat /\ Len(sqq) \in Nat /\ Len(pipe) \in Nat
                  /\ s1.avail \in Nat /\ SumSeq(pipe, AllocN) \in Nat
                  /\ (\A idx \in (Len(sqq) + 1)..Len(pipe) : SumSeq(SubSeq(pipe, 1, idx), AllocN) \in Nat)
                  /\ Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) \in Nat
                  /\ Cardinality(Elems(s3.vOrd) \cap Evictable(pp)) \in Nat
              <7>1. IsFiniteSet(Elems(s1.vOrd) \cap Evictable(pp)) /\ IsFiniteSet(Elems(s3.vOrd) \cap Evictable(pp))
                BY <3>0, <4>s3, <4>3, ElemsSubset, FS_Subset DEF SchedTypeInvAt, SchedCacheType, Evictable
              <7>2. pipe \in Seq(AllReqs)
                BY ONLY <3>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
              <7>3. SumSeq(pipe, AllocN) \in Nat
                <8>1. HIDE DEF AllocN, pipe
                <8> QED BY ONLY <7>2, AllocNNat, SumSeqNat, Isa
              <7>4. \A idx \in (Len(sqq) + 1)..Len(pipe) : SumSeq(SubSeq(pipe, 1, idx), AllocN) \in Nat
                <8> SUFFICES ASSUME NEW idx \in (Len(sqq) + 1)..Len(pipe) PROVE SumSeq(SubSeq(pipe, 1, idx), AllocN) \in Nat OBVIOUS
                <8>1. SubSeq(pipe, 1, idx) \in Seq(AllReqs)
                  BY ONLY <3>0, <7>2, idx \in (Len(sqq) + 1)..Len(pipe), LenProperties, SubSeqProp DEF SchedTypeInvAt, QueueType
                <8>2. HIDE DEF AllocN, pipe
                <8> QED BY ONLY <8>1, AllocNNat, SumSeqNat, Isa
              <7> QED BY ONLY <3>0, <7>1, <7>2, <7>3, <7>4, LenProperties, FS_CardinalityType
                      DEF SchedTypeInvAt, SchedCapType, PoolType, QueueType
            <6> QED BY ONLY <6>0, <6>1, <6>2, <6>3, <4>s4, <4>s5, <4>5, <5>3 DEF pipe
          <5> QED BY ONLY <5>1, <5>2, <5>4, <5>5, <5>6, <4>s5, Zenon DEF StaleChooseAt, pipe
        <4> QED BY ONLY <3>0, <4>s3, <4>s4, <4>5b, <4>5c, <4>6, <4>7 DEF SchedChooseInvAt
      <3> QED BY ONLY <3>2, <3>3, Zenon
    <2> QED BY ONLY <2>1, <2>2, Zenon
  <1>h2. HIDE DEF rest, cands, v, ends, s2, d, s3, x2
  <1>3. SchedChooseInvAt(s4, pp, x2, sqq, hh)
    <2>1. CASE s3.st[r] = "run"
      <3>0. /\ SchedTypeInvAt(s3, pp, x2, sqq, <<>>, hh)
            /\ StampInvAt(s3, pp, x2, sqq) /\ ObsInvAt(s3, hh)
            /\ OutInvAt(s3, pp, sqq, <<>>) /\ StoreInvAt(s3, pp, sqq, <<>>, hh)
            /\ OwnerInvAt(s3, pp, x2, sqq, <<>>) /\ StaleChooseAt(s3, pp, sqq, hh)
            /\ s3.stores = pp.hstores /\ s3.wH = pp.hfree
        BY ONLY <1>2 DEF SchedChooseInvAt
      <3>s1. s4.st = s3.st /\ s4.comp = s3.comp /\ s4.asked = s3.asked /\ s4.exp = s3.exp
             /\ s4.hit = s3.hit /\ s4.shr = s3.shr /\ s4.know = s3.know /\ SchedPosShape(s4)
        BY ONLY <3>0, <2>1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2. s4.infl = s3.infl /\ s4.short = [s3.short EXCEPT ![r] = Max(1, Needed(s3, r))]
             /\ s4.pend = s3.pend /\ s4.adm = s3.adm /\ s4.det = s3.det /\ SchedRunShape(s4)
        BY ONLY <3>0, <2>1 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s3. s4.vC = s3.vC /\ s4.vPin = s3.vPin /\ s4.vOrd = s3.vOrd /\ s4.vInst = s3.vInst
             /\ s4.vLive = s3.vLive /\ s4.vH = s3.vH /\ s4.refused = s3.refused /\ s4.stores = s3.stores
             /\ SchedCacheShape(s4)
        BY ONLY <3>0, <2>1 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s4. s4.wA = s3.wA /\ s4.wE = s3.wE /\ s4.wH = s3.wH
             /\ s4.avail = s3.avail /\ s4.seen = s3.seen /\ s4.stale = s3.stale /\ SchedCapShape(s4)
        BY ONLY <3>0, <2>1 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s5. s4.held = s3.held /\ s4.out = s3.out /\ s4.preempts = s3.preempts
             /\ s4.sched = s3.sched /\ s4.idle = s3.idle /\ SchedCtrlShape(s4)
        BY ONLY <3>0, <2>1 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>h0. HIDE DEF s4
      <3>1. Max(1, Needed(s3, r)) \in Nat
        BY ONLY <3>0, r \in Req, ReqProp, MaxTProp DEF SchedTypeInvAt, SchedPosType, Needed, Max
      <3>2. SchedTypeInvAt(s4, pp, x2, sqq, <<>>, hh)
        <4>1. SchedPosType(s4) BY ONLY <3>0, <3>s1 DEF SchedTypeInvAt, SchedPosType
        <4>2. SchedRunType(s4) BY ONLY <3>0, <3>s2, <3>1, r \in Req DEF SchedTypeInvAt, SchedRunType
        <4>3. SchedCacheType(s4) BY ONLY <3>0, <3>s3 DEF SchedTypeInvAt, SchedCacheType
        <4>4. SchedCapType(s4) BY ONLY <3>0, <3>s4 DEF SchedTypeInvAt, SchedCapType
        <4>5. SchedCtrlType(s4) BY ONLY <3>0, <3>s5 DEF SchedTypeInvAt, SchedCtrlType
        <4>6. QueueType(s4, pp, x2, sqq, <<>>) BY ONLY <3>0, <3>s5 DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <3>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6 DEF SchedTypeInvAt
      <3>3. StampInvAt(s4, pp, x2, sqq) /\ ObsInvAt(s4, hh)
            /\ OutInvAt(s4, pp, sqq, <<>>) /\ StoreInvAt(s4, pp, sqq, <<>>, hh)
        <4>1. StampInvAt(s4, pp, x2, sqq) /\ ObsInvAt(s4, hh) /\ OutInvAt(s4, pp, sqq, <<>>)
          BY ONLY <3>0, <3>s4, <3>s5, Zenon DEF StampInvAt, ObsInvAt, OutInvAt
        <4>2. StoreInvAt(s4, pp, sqq, <<>>, hh)
          <5>0. StoreInvAt(s3, pp, sqq, <<>>, hh) BY ONLY <3>0, Zenon
          <5>1. s4.stores = s3.stores /\ s4.refused = s3.refused /\ s4.held = s3.held BY ONLY <3>s3, <3>s5
          <5> QED BY ONLY <5>0, <5>1 DEF StoreInvAt
        <4> QED BY ONLY <4>1, <4>2
      <3>4. OwnerInvAt(s4, pp, x2, sqq, <<>>)
        <4>0. s4.held = s3.held /\ (\A r2 \in Req : End(s4, r2) = End(s3, r2))
          BY ONLY <3>s1, <3>s5, EndCong
        <4>0b. s4.det = s3.det /\ s4.comp = s3.comp /\ s4.shr = s3.shr /\ s4.infl = s3.infl
               /\ s4.exp = s3.exp /\ s4.hit = s3.hit /\ s4.asked = s3.asked /\ s4.pend = s3.pend
               /\ s4.know = s3.know /\ s4.held = s3.held
          BY ONLY <3>s1, <3>s2, <3>s5
        <4>1. \A r2 \in Req : s4.st[r2] \in {"wait", "done"} => ReqIdleInv(s4, pp, x2, sqq \o s4.held, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s4.st[r2] \in {"wait", "done"}
                       PROVE  ReqIdleInv(s4, pp, x2, sqq \o s4.held, <<>>, r2) OBVIOUS
          <5>0. ReqIdleInv(s3, pp, x2, sqq \o s3.held, <<>>, r2)
            BY ONLY <3>0, <3>s1, r2 \in Req, s4.st[r2] \in {"wait", "done"}, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <4>0b, Zenon DEF ReqIdleInv
        <4>2. \A r2 \in Req : s4.st[r2] = "adm" => ReqAdmInv(s4, pp, x2, sqq \o s4.held, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s4.st[r2] = "adm"
                       PROVE  ReqAdmInv(s4, pp, x2, sqq \o s4.held, <<>>, r2) OBVIOUS
          <5>0. ReqAdmInv(s3, pp, x2, sqq \o s3.held, <<>>, r2)
            BY ONLY <3>0, <3>s1, r2 \in Req, s4.st[r2] = "adm", Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <4>0b DEF ReqAdmInv
        <4>3. \A r2 \in Req : s4.st[r2] \in {"run", "drop"} => ReqRunInv(s4, pp, x2, sqq \o s4.held, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s4.st[r2] \in {"run", "drop"}
                       PROVE  ReqRunInv(s4, pp, x2, sqq \o s4.held, <<>>, r2) OBVIOUS
          <5>0. ReqRunInv(s3, pp, x2, sqq \o s3.held, <<>>, r2)
            BY ONLY <3>0, <3>s1, r2 \in Req, s4.st[r2] \in {"run", "drop"}, Zenon DEF OwnerInvAt
          <5>1. End(s4, r2) = End(s3, r2) BY ONLY <4>0, r2 \in Req
          <5> QED BY ONLY <5>0, <5>1, <3>s1, <3>s2, <3>s5, Zenon DEF ReqRunInv
        <4> QED BY ONLY <3>0, <3>s1, <3>s2, <4>0, <4>1, <4>2, <4>3, Zenon DEF OwnerInvAt
      <3>5. StaleChooseAt(s4, pp, sqq, hh)
        <4>0. s4.vLive = s3.vLive /\ s4.vInst = s3.vInst /\ s4.vOrd = s3.vOrd /\ s4.vC = s3.vC
              /\ s4.vPin = s3.vPin /\ s4.st = s3.st /\ s4.exp = s3.exp /\ s4.know = s3.know
              /\ s4.stale = s3.stale /\ s4.avail = s3.avail /\ s4.held = s3.held
          BY ONLY <3>s1, <3>s3, <3>s4, <3>s5, Zenon
        <4>1. /\ s4.vLive = pp.inst
              /\ LastVictims(pp.inst, sqq \o s4.held) = s4.vInst
              /\ (\A q \in Elems(sqq \o s4.held) : q.t = "victims" => DistinctSeq(q.keys))
              /\ (\A i \in 2..Len(s4.held) : s4.held[i].t # "victims")
              /\ Elems(s4.vOrd) \subseteq s4.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A k \in Elems(s4.vOrd) : \A r2 \in s4.vPin[k] : r2 \in pp.pins[k])
              /\ (\A q \in Elems(sqq \o s4.held) :
                    q.t = "pin" => \A j \in 0..(q.n - 1) :
                       q.r \in s4.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s4.vOrd))
              /\ (\A r2 \in Req : s4.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s4.vPin[k])
              /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
              /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
              /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s4.stale)
              /\ (\A r2 \in Req : s4.st[r2] = "adm" /\ s4.exp[r2] \in s4.know[r2] => hh.fullAt[r2] = 0)
          <5>0. /\ s3.vLive = pp.inst
                /\ LastVictims(pp.inst, sqq \o s3.held) = s3.vInst
                /\ (\A q \in Elems(sqq \o s3.held) : q.t = "victims" => DistinctSeq(q.keys))
                /\ (\A i \in 2..Len(s3.held) : s3.held[i].t # "victims")
                /\ Elems(s3.vOrd) \subseteq s3.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(s3.vOrd) : \A r2 \in s3.vPin[k] : r2 \in pp.pins[k])
                /\ (\A q \in Elems(sqq \o s3.held) :
                      q.t = "pin" => \A j \in 0..(q.n - 1) :
                         q.r \in s3.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s3.vOrd))
                /\ (\A r2 \in Req : s3.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s3.vPin[k])
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s3.stale)
                /\ (\A r2 \in Req : s3.st[r2] = "adm" /\ s3.exp[r2] \in s3.know[r2] => hh.fullAt[r2] = 0)
            BY ONLY <3>0, Zenon DEF StaleChooseAt
          <5> QED BY ONLY <5>0, <4>0
        <4>2. /\ (\A idx \in 1..Len(sqq) :
                    sqq[idx].t = "alloc" /\ FreshAt(s4, hh, sqq[idx].r) =>
                       LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                       /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                       /\ \A j \in 1..(idx - 1) :
                             sqq[j].t = "pin" =>
                                \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
              /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s4.held) :
                    (sqq \o s4.held)[idx].t = "alloc" /\ FreshAt(s4, hh, (sqq \o s4.held)[idx].r) =>
                       SumSeq(SubSeq(sqq \o s4.held, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(s4.vOrd) \cap Evictable(pp)))
              /\ ((s4.stale /\ s4.avail > 0) =>
                     s4.avail + SumSeq(sqq \o s4.held, AllocN)
                        <= pp.free + Cardinality(Elems(s4.vOrd) \cap Evictable(pp)))
          <5>0. /\ (\A idx \in 1..Len(sqq) :
                      sqq[idx].t = "alloc" /\ FreshAt(s3, hh, sqq[idx].r) =>
                         LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                         /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                         /\ \A j \in 1..(idx - 1) :
                               sqq[j].t = "pin" =>
                                  \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s3.held) :
                      (sqq \o s3.held)[idx].t = "alloc" /\ FreshAt(s3, hh, (sqq \o s3.held)[idx].r) =>
                         SumSeq(SubSeq(sqq \o s3.held, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
                /\ ((s3.stale /\ s3.avail > 0) =>
                       s3.avail + SumSeq(sqq \o s3.held, AllocN)
                          <= pp.free + Cardinality(Elems(s3.vOrd) \cap Evictable(pp)))
            BY ONLY <3>0, Zenon DEF StaleChooseAt
          <5> QED BY ONLY <5>0, <4>0 DEF FreshAt
        <4> QED BY ONLY <4>1, <4>2, Zenon DEF StaleChooseAt
      <3> QED BY ONLY <3>0, <3>s3, <3>s4, <3>2, <3>3, <3>4, <3>5 DEF SchedChooseInvAt
    <2>2. CASE s3.st[r] # "run" BY ONLY <1>2, <2>2, Zenon DEF s4
    <2> QED BY ONLY <2>1, <2>2, Zenon
  <1>h3. HIDE DEF s4
  <1> QED
    <2>1. Preempt(ss, xx, r)[1] = s4 /\ Preempt(ss, xx, r)[2] = x2 BY ONLY <1>0_eq
    <2> QED BY ONLY <1>3, <2>1, Zenon

LEMMA AskChoosePres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh, NEW r \in Req, NEW n \in Nat,
         SchedChooseInvAt(ss, pp, xx, sqq, hh),
         ss.st[r] = "run",
         ~HasAlloc(ss, r),
         n >= 1,
         ss.asked[r] + n <= Total[r],
         ss.avail >= n
  PROVE  SchedChooseInvAt(Ask(ss, r, n), pp, xx, sqq, hh)
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1> DEFINE alQ == Alloc(r, ss.asked[r], n)
             s1 == Ask(ss, r, n)
             pipe == sqq \o ss.held
             pipe2 == sqq \o s1.held
  <1>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, <<>>, hh)
        /\ StampInvAt(ss, pp, xx, sqq) /\ ObsInvAt(ss, hh)
        /\ OutInvAt(ss, pp, sqq, <<>>) /\ StoreInvAt(ss, pp, sqq, <<>>, hh)
        /\ OwnerInvAt(ss, pp, xx, sqq, <<>>) /\ StaleChooseAt(ss, pp, sqq, hh)
        /\ ss.stores = pp.hstores /\ ss.wH = pp.hfree
    BY DEF SchedChooseInvAt
  <1>s1. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = [ss.asked EXCEPT ![r] = ss.asked[r] + n]
         /\ s1.exp = ss.exp /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
    BY ONLY <1>0 DEF Ask, SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>s2. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = ss.pend
         /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
    BY ONLY <1>0 DEF Ask, SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>s3. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
         /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores
         /\ SchedCacheShape(s1)
    BY ONLY <1>0 DEF Ask, SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>s4. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
         /\ s1.avail = ss.avail - n /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
    BY ONLY <1>0 DEF Ask, SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>s5. s1.held = Append(ss.held, alQ) /\ s1.out = ss.out /\ s1.preempts = ss.preempts
         /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
    BY ONLY <1>0 DEF Ask, SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>h0. HIDE DEF s1
  <1>a. /\ alQ \in AllocReqs /\ alQ \in AllReqs /\ alQ.t = "alloc" /\ alQ.r = r
        /\ alQ.at = ss.asked[r] /\ alQ.n = n /\ AllocN(alQ) = n
        /\ Positions(alQ.at, alQ.n) \subseteq Pos
    BY ONLY <1>0, r \in Req, n \in Nat, n >= 1, ss.asked[r] + n <= Total[r], ReqProp, MaxTProp, PositionsProp
    DEF Alloc, AllocReqs, AllReqs, AllocN, SchedTypeInvAt, SchedPosType
  <1>b. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipe, alQ)
        /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
        /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = alQ
        /\ Elems(pipe2) = Elems(pipe) \cup {alQ} /\ Elems(s1.held) = Elems(ss.held) \cup {alQ}
    <2>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ s1.held = Append(ss.held, alQ)
      BY ONLY <1>0, <1>s5 DEF SchedTypeInvAt, SchedCtrlType, QueueType
    <2>2. pipe2 = Append(pipe, alQ) BY ONLY <1>a, <2>1, ConcatAppendAssoc DEF pipe, pipe2
    <2>3. pipe \in Seq(AllReqs) BY ONLY <2>1, ConcatProperties DEF pipe
    <2> QED BY ONLY <1>a, <2>1, <2>2, <2>3, AppendProperties, LenProperties, ElemsAppend
  <1>c. \* `~HasAlloc(ss, r)` implies no `alloc` or `pin` for `r` in `pipe`, hence `End(ss, r) = ss.asked[r]`.
        /\ ~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r
        /\ CountAllocPinReq(pipe, r) = 0
        /\ End(ss, r) = ss.asked[r]
        /\ \A pos \in Positions(alQ.at, alQ.n) : pp.pos[r][pos] = None
    <2>1. ~\E i \in 1..Len(pipe) : pipe[i].t = "alloc" /\ pipe[i].r = r
      <3> SUFFICES ASSUME NEW i \in 1..Len(pipe), pipe[i].t = "alloc", pipe[i].r = r PROVE FALSE OBVIOUS
      <3>0. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ ss.out \in Seq(AllReqs)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
      <3>1. pipe[i] \in Elems(sqq) \cup Elems(ss.held)
        <4>1. pipe[i] \in Elems(pipe) BY ONLY i \in 1..Len(pipe) DEF Elems
        <4>2. Elems(pipe) = Elems(sqq) \cup Elems(ss.held) BY ONLY <3>0, ElemsConcat DEF pipe
        <4> QED BY ONLY <4>1, <4>2
      <3>2. Elems(sqq) \subseteq Elems(ss.out)
        <4> SUFFICES ASSUME NEW q0 \in Elems(sqq) PROVE q0 \in Elems(ss.out) OBVIOUS
        <4>1. q0 \in AllReqs BY ONLY <3>0, q0 \in Elems(sqq), ElemsSubset
        <4>2. CountReq(sqq, q0) > 0 /\ CountReq(sqq, q0) \in Nat
              /\ CountReq(ss.out, q0) \in Nat /\ CountAns(<<>>, q0) = 0
          BY ONLY <3>0, <4>1, q0 \in Elems(sqq), CountReqPos, CountAnsEmpty
        <4>3. CountReq(ss.out, q0) = CountReq(sqq, q0) + (IF q0 \in pp.defer THEN 1 ELSE 0) + CountAns(<<>>, q0)
          BY ONLY <1>0, <4>1, Zenon DEF OutInvAt
        <4>4. CountReq(ss.out, q0) > 0
          <5>1. CASE q0 \in pp.defer BY ONLY <4>2, <4>3, <5>1
          <5>2. CASE q0 \notin pp.defer BY ONLY <4>2, <4>3, <5>2
          <5> QED BY ONLY <5>1, <5>2
        <4> QED BY ONLY <3>0, <4>1, <4>4, CountReqPos
      <3>3. pipe[i] \in Elems(ss.held \o ss.out) BY ONLY <3>0, <3>1, <3>2, ElemsConcat
      <3> QED BY ONLY <3>3, pipe[i].t = "alloc", pipe[i].r = r, ~HasAlloc(ss, r) DEF HasAlloc, Elems
    <2>2. ~\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r
      <3>0. ReqRunInv(ss, pp, xx, pipe, <<>>, r) BY ONLY <1>0, r \in Req, ss.st[r] = "run", Zenon DEF OwnerInvAt, pipe
      <3>1. ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r BY ONLY <3>0, Zenon DEF ReqRunInv
      <3> QED BY ONLY <3>1 DEF Elems
    <2>3. CountAllocPinReq(pipe, r) = 0
      BY ONLY <1>b, <2>1, <2>2, r \in Req, CountAllocPinReqEqZero
    <2>4. End(ss, r) = ss.asked[r]
      <3>0. ReqRunInv(ss, pp, xx, pipe, <<>>, r) BY ONLY <1>0, r \in Req, ss.st[r] = "run", Zenon DEF OwnerInvAt, pipe
      <3>1. CountAllocPinAns(<<>>, r) = 0 BY ONLY SumSeqEmpty, Isa DEF CountAllocPinAns
      <3>2. (CountAllocPinReq(pipe, r) + CountAllocPinAns(<<>>, r) = 0) => End(ss, r) = ss.asked[r]
        BY ONLY <3>0, Zenon DEF ReqRunInv
      <3> QED BY ONLY <2>3, <3>1, <3>2
    <2>5. \A pos \in Positions(alQ.at, alQ.n) : pp.pos[r][pos] = None
      <3>1. AllocAnsPos(<<>>, r) = {} BY ONLY EmptySeq DEF AllocAnsPos
      <3>2. ReqRunInv(ss, pp, xx, pipe, <<>>, r) BY ONLY <1>0, r \in Req, ss.st[r] = "run", Zenon DEF OwnerInvAt, pipe
      <3>3. ss.know[r] = 0..(End(ss, r) - 1)
            /\ \A i \in Pos :
                  CASE i \in ss.know[r] ->
                         IF i < ss.shr[r]
                         THEN pp.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})
                         ELSE pp.pos[r][i] = Priv
                    [] i \in AllocAnsPos(<<>>, r) -> pp.pos[r][i] = Priv
                    [] OTHER -> pp.pos[r][i] = None
        BY ONLY <3>2, Zenon DEF ReqRunInv
      <3>4. ss.asked[r] \in 0..MaxT BY ONLY <1>0, r \in Req DEF SchedTypeInvAt, SchedPosType
      <3> QED BY ONLY <1>a, <2>4, <3>1, <3>3, <3>4, n \in Nat, MaxTProp DEF Positions
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>d. SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN) + n /\ SumSeq(pipe, AllocN) \in Nat
    <2>1. SumSeq(Append(pipe, alQ), AllocN) = SumSeq(pipe, AllocN) + AllocN(alQ)
      <3>0a. pipe \in Seq(AllReqs) BY ONLY <1>b
      <3>0b. alQ \in AllReqs BY ONLY <1>a
      <3>1. HIDE DEF AllocN, pipe, alQ
      <3> QED BY ONLY <3>0a, <3>0b, SumSeqAppend, Isa
    <2>2. SumSeq(pipe, AllocN) \in Nat
      <3>0. pipe \in Seq(AllReqs) BY ONLY <1>b
      <3>1. HIDE DEF AllocN, pipe
      <3> QED BY ONLY <3>0, AllocNNat, SumSeqNat, Isa
    <2> QED BY ONLY <1>a, <1>b, <2>1, <2>2, Isa
  <1>e. \A r2 \in Req :
          /\ End(s1, r2) = End(ss, r2)
          /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
          /\ (r2 # r => ~HasReq(alQ, r2) /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                        /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
          /\ CountAllocPinReq(pipe2, r) = 1
    <2> SUFFICES ASSUME NEW r2 \in Req PROVE
          /\ End(s1, r2) = End(ss, r2)
          /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
          /\ (r2 # r => ~HasReq(alQ, r2) /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                        /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
          /\ CountAllocPinReq(pipe2, r) = 1 OBVIOUS
    <2>1. End(s1, r2) = End(ss, r2) /\ (r2 # r => ~HasReq(alQ, r2))
      BY ONLY <1>s1, <1>a, EndCong, r2 \in Req DEF HasReq
    <2>2. PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
          /\ (r2 # r => AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2))
      <3>1. {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r2}
            = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r2}
        BY ONLY <1>a, <1>b
      <3>2. r2 # r => {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r2}
                      = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r2}
        BY ONLY <1>a, <1>b
      <3> QED BY ONLY <1>b, <3>1, <3>2 DEF PinPipePos, AllocPipePos
    <2>3. (r2 # r => CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
          /\ CountAllocPinReq(pipe2, r) = 1
      <3> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r2 THEN 1 ELSE 0
                 Fr(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
      <3>1. SumSeq(Append(pipe, alQ), F) = SumSeq(pipe, F) + F(alQ)
            /\ SumSeq(Append(pipe, alQ), Fr) = SumSeq(pipe, Fr) + Fr(alQ)
        <4>0a. pipe \in Seq(AllReqs) BY ONLY <1>b
        <4>0b. alQ \in AllReqs BY ONLY <1>a
        <4>1. HIDE DEF F, Fr, pipe, alQ
        <4> QED BY ONLY <4>0a, <4>0b, SumSeqAppend, Isa
      <3>2. SumSeq(pipe, F) \in Nat
        <4>0. pipe \in Seq(AllReqs) BY ONLY <1>b
        <4>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
        <4>2. HIDE DEF F, pipe
        <4> QED BY ONLY <4>0, <4>1, SumSeqNat, Isa
      <3>3. (r2 # r => F(alQ) = 0) /\ Fr(alQ) = 1 BY ONLY <1>a DEF F, Fr
      <3>4. CountAllocPinReq(pipe2, r2) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r2) = SumSeq(pipe, F)
            /\ CountAllocPinReq(pipe2, r) = SumSeq(pipe2, Fr) /\ CountAllocPinReq(pipe, r) = SumSeq(pipe, Fr)
        BY ONLY Isa DEF CountAllocPinReq, F, Fr
      <3>5. (r2 # r => SumSeq(pipe2, F) = SumSeq(pipe, F)) /\ SumSeq(pipe2, Fr) = 1
        BY ONLY <1>b, <1>c, <3>1, <3>2, <3>3, <3>4, Isa
      <3> QED BY ONLY <3>4, <3>5, Isa
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>1. SchedTypeInvAt(s1, pp, xx, sqq, <<>>, hh)
    <2>1. ss.asked[r] + n \in 0..MaxT /\ ss.avail - n \in Nat
      BY ONLY <1>0, r \in Req, n \in Nat, ss.asked[r] + n <= Total[r], ss.avail >= n, ReqProp, MaxTProp
      DEF SchedTypeInvAt, SchedPosType, SchedCapType
    <2>2. SchedPosType(s1) BY ONLY <1>0, <1>s1, <2>1, r \in Req DEF SchedTypeInvAt, SchedPosType
    <2>3. SchedRunType(s1) BY ONLY <1>0, <1>s2 DEF SchedTypeInvAt, SchedRunType
    <2>4. SchedCacheType(s1) BY ONLY <1>0, <1>s3 DEF SchedTypeInvAt, SchedCacheType
    <2>5. SchedCapType(s1) BY ONLY <1>0, <1>s4, <2>1 DEF SchedTypeInvAt, SchedCapType
    <2>6. SchedCtrlType(s1) BY ONLY <1>0, <1>s5, <1>a, AppendProperties DEF SchedTypeInvAt, SchedCtrlType
    <2>7. QueueType(s1, pp, xx, sqq, <<>>) BY ONLY <1>0, <1>s5, <1>a, <1>b DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <1>0, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF SchedTypeInvAt
  <1>1b. StampInvAt(s1, pp, xx, sqq) /\ ObsInvAt(s1, hh)
         /\ OutInvAt(s1, pp, sqq, <<>>) /\ StoreInvAt(s1, pp, sqq, <<>>, hh)
    <2>1. StampInvAt(s1, pp, xx, sqq) BY ONLY <1>0, <1>s5, <1>a, <1>b DEF StampInvAt, Stamped
    <2>2. ObsInvAt(s1, hh) BY ONLY <1>0, <1>s4, <1>s5 DEF ObsInvAt
    <2>3. OutInvAt(s1, pp, sqq, <<>>) BY ONLY <1>0, <1>s5, Zenon DEF OutInvAt
    <2>4. StoreInvAt(s1, pp, sqq, <<>>, hh)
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
          BY ONLY <1>0, Zenon DEF StoreInvAt, pipe
        <4> QED BY ONLY <4>0, <1>a, <1>b
      <3> QED BY ONLY <1>0, <1>s3, <3>1, Zenon DEF StoreInvAt, pipe2
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4
  <1>2. OwnerInvAt(s1, pp, xx, sqq, <<>>)
    <2>0. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"pin", "commit", "detach"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
      BY ONLY <1>a, <1>b
    <2>1. \A r2 \in Req : PipeAllocValid(pp, pipe2, r2) /\ CommitUnique(pp, xx, pipe2, r2)
      <3>0. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, xx, pipe, r2)
        BY ONLY <1>0, Zenon DEF OwnerInvAt, pipe
      <3> QED BY ONLY <3>0, <2>0, <1>a, <1>b, <1>c, n >= 1, ss.asked[r] + n <= Total[r]
              DEF PipeAllocValid, CommitUnique, HasReq
    <2>2. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2)
      <3> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"wait", "done"}
                   PROVE  ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
      <3>0a. r2 # r /\ ss.st[r2] \in {"wait", "done"} BY ONLY <1>s1, r \in Req, r2 \in Req, ss.st[r] = "run", s1.st[r2] \in {"wait", "done"}
      <3>0b. ReqIdleInv(ss, pp, xx, pipe, <<>>, r2) BY ONLY <1>0, <3>0a, r2 \in Req, Zenon DEF OwnerInvAt, pipe
      <3>0. ReqIdleInv(ss, pp, xx, pipe, <<>>, r2) /\ r2 # r /\ s1.asked[r2] = ss.asked[r2]
        BY ONLY <1>0, <1>s1, <3>0a, <3>0b, r \in Req, r2 \in Req DEF SchedTypeInvAt, SchedPosType
      <3>1. CASE ~ss.det[r2]
        <4>0. ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r2)
          BY ONLY <3>0, <3>1, Zenon DEF ReqIdleInv
        <4>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : HasReq(q, r2)
          BY ONLY <4>0, <1>b, <1>e, <3>0, r2 \in Req
        <4> QED BY ONLY <3>0, <3>1, <4>1, <1>s1, <1>s2, Zenon DEF ReqIdleInv
      <3>2. CASE ss.det[r2]
        <4>0. DetachLoc(pp, xx, pipe, <<>>, r2) /\ ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2
          BY ONLY <3>0, <3>2, Zenon DEF ReqIdleInv
        <4>1. DetachLoc(pp, xx, pipe2, <<>>, r2) /\ ~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2
          BY ONLY <4>0, <2>0, <1>a, <1>b, <1>e, <3>0, r2 \in Req DEF DetachLoc
        <4> QED BY ONLY <3>0, <3>2, <4>1, <1>s1, <1>s2, Zenon DEF ReqIdleInv
      <3> QED BY ONLY <3>1, <3>2
    <2>3. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2)
      <3> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] = "adm"
                   PROVE  ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
      <3>0a. r2 # r /\ ss.st[r2] = "adm" BY ONLY <1>s1, r \in Req, r2 \in Req, ss.st[r] = "run", s1.st[r2] = "adm"
      <3>0b. ReqAdmInv(ss, pp, xx, pipe, <<>>, r2) BY ONLY <1>0, <3>0a, r2 \in Req, Zenon DEF OwnerInvAt, pipe
      <3>0. ReqAdmInv(ss, pp, xx, pipe, <<>>, r2) /\ r2 # r /\ s1.asked[r2] = ss.asked[r2]
        BY ONLY <1>0, <1>s1, <3>0a, <3>0b, r \in Req, r2 \in Req DEF SchedTypeInvAt, SchedPosType
      <3>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
            /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 => pipe2[i].n = ss.exp[r2])
            /\ ((\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2))
            /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2) =>
                   (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2)
                   /\ (\A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r2 => i < j))
        <4>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
              /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 => pipe[i].n = ss.exp[r2])
              /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2) =>
                     \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 /\ pipe[j].t = "alloc" /\ pipe[j].r = r2 => i < j)
          BY ONLY <3>0, Zenon DEF ReqAdmInv
        <4> QED BY ONLY <4>0, <2>0, <1>a, <1>b, <3>0
      <3> QED BY ONLY <3>0, <3>1, <1>s1, <1>s2, <1>e, r2 \in Req, Zenon DEF ReqAdmInv
    <2>4. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, pipe2, <<>>, r2)
      <3>0. \A r2 \in Req : ss.st[r2] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, <<>>, r2)
        BY ONLY <1>0, Zenon DEF OwnerInvAt, pipe
      <3>1. CountAllocPinAns(<<>>, r) = 0 BY ONLY SumSeqEmpty, Isa DEF CountAllocPinAns
      <3>2. ReqRunInv(s1, pp, xx, pipe2, <<>>, r)
        <4>0. ReqRunInv(ss, pp, xx, pipe, <<>>, r) BY ONLY <3>0, r \in Req, ss.st[r] = "run"
        <4>1. /\ s1.asked[r] = ss.asked[r] + n /\ s1.asked[r] <= Total[r]
              /\ End(s1, r) <= s1.asked[r]
              /\ CountAllocPinReq(pipe2, r) + CountAllocPinAns(<<>>, r) <= 1
              /\ CountAllocPinReq(pipe2, r) + CountAllocPinAns(<<>>, r) # 0
              /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "detach" /\ q.r = r)
              /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r)
              /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < ss.shr[r])
              /\ (\A q \in Elems(pipe2) : q.t = "alloc" /\ q.r = r => q.at = End(s1, r) /\ q.n >= 1 /\ q.at + q.n = s1.asked[r])
          <5>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r)
                /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
                /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r => q.at < ss.shr[r])
            BY ONLY <4>0, Zenon DEF ReqRunInv
          <5>1. ss.asked[r] \in 0..MaxT /\ s1.asked[r] = ss.asked[r] + n
            BY ONLY <1>0, <1>s1, r \in Req DEF SchedTypeInvAt, SchedPosType
          <5> QED BY ONLY <5>0, <5>1, <3>1, <1>s1, <1>a, <1>b, <1>c, <1>e,
                          r \in Req, n \in Nat, n >= 1, ss.asked[r] + n <= Total[r], MaxTProp DEF Elems
        <4>2. s1.comp[r] = ss.comp[r] /\ s1.shr[r] = ss.shr[r] /\ s1.know[r] = ss.know[r]
              /\ s1.det[r] = ss.det[r] /\ End(s1, r) = End(ss, r)
          BY ONLY <1>s1, <1>s2, <1>e, r \in Req
        <4> QED BY ONLY <4>0, <4>1, <4>2, ElemsEmpty DEF ReqRunInv
      <3>3. \A r2 \in Req : r2 # r /\ s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, pipe2, <<>>, r2)
        <4> SUFFICES ASSUME NEW r2 \in Req, r2 # r, s1.st[r2] \in {"run", "drop"}
                     PROVE  ReqRunInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
        <4>0. ReqRunInv(ss, pp, xx, pipe, <<>>, r2) /\ s1.asked[r2] = ss.asked[r2]
          BY ONLY <1>0, <3>0, <1>s1, r \in Req, r2 \in Req, r2 # r, s1.st[r2] \in {"run", "drop"} DEF SchedTypeInvAt, SchedPosType
        <4>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "detach" /\ q.r = r2)
              /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2)
              /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
              /\ (\A q \in Elems(pipe2) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
          <5>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
                /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                /\ (\A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
            BY ONLY <4>0, Zenon DEF ReqRunInv
          <5> QED BY ONLY <5>0, <1>a, <1>b, r2 # r
        <4> QED BY ONLY <4>0, <4>1, <1>s1, <1>s2, <1>e, r2 \in Req, r2 # r, Zenon DEF ReqRunInv
      <3> QED BY ONLY <3>2, <3>3
    <2> QED BY ONLY <1>0, <1>s1, <1>s2, <2>1, <2>2, <2>3, <2>4, Zenon DEF OwnerInvAt, pipe2
  <1>3. StaleChooseAt(s1, pp, sqq, hh)
    <2>1. /\ LastVictims(pp.inst, pipe2) = s1.vInst
          /\ (\A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m))
          /\ SubSeq(pipe2, 1, Len(pipe2)) = pipe2
          /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
      <3>0. LastVictims(pp.inst, pipe) = ss.vInst /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
        BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
      <3>1. ss.held \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType
      <3>2. LastVictims(pp.inst, pipe2) = s1.vInst BY ONLY <3>0, <1>s3, <1>a, <1>b, LastVictimsAppend
      <3>3. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
        BY ONLY <1>a, <1>b, SubSeqAppendPrefix
      <3>4. SubSeq(pipe2, 1, Len(pipe2)) = pipe2 BY ONLY <1>b, SubSeqFull
      <3>5. \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
        <4>1. Len(ss.held) \in Nat /\ Len(s1.held) = Len(ss.held) + 1
              /\ (\A i \in 1..Len(ss.held) : s1.held[i] = ss.held[i])
              /\ s1.held[Len(ss.held) + 1] = alQ
          BY ONLY <3>1, <1>s5, <1>a, AppendProperties, LenProperties
        <4> QED BY ONLY <3>0, <1>a, <4>1
      <3> QED BY ONLY <3>2, <3>3, <3>4, <3>5
    <2>2. ss.stale =>
            s1.avail + SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
      <3> SUFFICES ASSUME ss.stale PROVE
            s1.avail + SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) OBVIOUS
      <3>1. ss.avail \in Nat /\ ss.avail > 0
        BY ONLY <1>0, n \in Nat, n >= 1, ss.avail >= n DEF SchedTypeInvAt, SchedCapType
      <3>2. ss.avail + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
        <4>0. (ss.stale /\ ss.avail > 0) =>
                ss.avail + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
          BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
        <4> QED BY ONLY <4>0, ss.stale, <3>1
      <3> QED BY ONLY <1>s3, <1>s4, <1>d, <3>1, <3>2, n \in Nat
    <2>2b. (s1.stale /\ s1.avail > 0) =>
             s1.avail + SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
      BY ONLY <1>s4, <2>2
    <2>3. FreshAt(s1, hh, r) => SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
      <3> SUFFICES ASSUME FreshAt(s1, hh, r) PROVE SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) OBVIOUS
      <3>1. hh.fullAt[r] > 0 BY ONLY <1>0, FreshAt(s1, hh, r) DEF FreshAt, SchedTypeInvAt, HistStatType
      <3>2. ss.stale
        <4>0. (\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale BY ONLY <1>0, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <4>0, <3>1, r \in Req
      <3>3. s1.avail \in Nat /\ SumSeq(pipe2, AllocN) \in Nat
            /\ pp.free \in Nat /\ Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) \in Nat
        <4>1. IsFiniteSet(Elems(s1.vOrd) \cap Evictable(pp))
          BY ONLY <1>1, ElemsSubset, FS_Subset, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCacheType, Evictable
        <4> QED BY ONLY <1>0, <1>1, <1>d, <4>1, n \in Nat, FS_CardinalityType DEF SchedTypeInvAt, SchedCapType, PoolType
      <3> QED BY ONLY <2>2, <3>2, <3>3
    <2>4. /\ s1.vLive = pp.inst
          /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
          /\ Elems(s1.vOrd) \subseteq s1.vC
          /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
          /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
          /\ (\A q \in Elems(pipe2) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
          /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
          /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
          /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
          /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
          /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
      <3>0. /\ ss.vLive = pp.inst
            /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
            /\ Elems(ss.vOrd) \subseteq ss.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A k \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k] : r2 \in pp.pins[k])
            /\ (\A q \in Elems(pipe) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd))
            /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k])
            /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
            /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
            /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale)
            /\ (\A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0)
        BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
      <3>1a. \A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys)
        <4>0. \A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys) BY ONLY <3>0, Zenon
        <4> QED BY ONLY <4>0, <1>a, <1>b
      <3>1b. \A q \in Elems(pipe2) :
               q.t = "pin" => \A j \in 0..(q.n - 1) :
                  q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd)
        <4>0. \A q \in Elems(pipe) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd)
          BY ONLY <3>0, Zenon
        <4> QED BY ONLY <4>0, <1>s3, <1>a, <1>b
      <3>2. /\ s1.vLive = pp.inst
            /\ Elems(s1.vOrd) \subseteq s1.vC
            /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
            /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
        BY ONLY <3>0, <1>s1, <1>s3, Zenon
      <3>3a. s1.st = ss.st /\ s1.exp = ss.exp /\ s1.know = ss.know /\ s1.stale = ss.stale
        BY ONLY <1>s1, <1>s4
      <3>3. /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
            /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
            /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
            /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
        BY ONLY <3>0, <3>3a, Zenon
      <3> QED BY ONLY <3>1a, <3>1b, <3>2, <3>3, Zenon
    <2>5. /\ (\A idx \in 1..Len(sqq) :
                sqq[idx].t = "alloc" /\ FreshAt(s1, hh, sqq[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         sqq[j].t = "pin" =>
                            \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
          /\ (\A idx \in (Len(sqq) + 1)..Len(pipe2) :
                pipe2[idx].t = "alloc" /\ FreshAt(s1, hh, pipe2[idx].r) =>
                   SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
      <3>0. /\ (\A idx \in 1..Len(sqq) :
                  sqq[idx].t = "alloc" /\ FreshAt(ss, hh, sqq[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           sqq[j].t = "pin" =>
                              \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
            /\ (\A idx \in (Len(sqq) + 1)..Len(pipe) :
                  pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                     SumSeq(SubSeq(pipe, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp)))
        BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
      <3>1. Len(sqq) \in Nat BY ONLY <1>0, LenProperties DEF SchedTypeInvAt, QueueType
      <3>2. \A idx \in 1..Len(sqq) :
              sqq[idx].t = "alloc" /\ FreshAt(s1, hh, sqq[idx].r) =>
                 LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                 /\ \A j \in 1..(idx - 1) :
                       sqq[j].t = "pin" =>
                          \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H)
        BY ONLY <3>0, <1>s1, Zenon DEF FreshAt
      <3>3. \A idx \in (Len(sqq) + 1)..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s1, hh, pipe2[idx].r) =>
                 SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
        <4> SUFFICES ASSUME NEW idx \in (Len(sqq) + 1)..Len(pipe2),
                            pipe2[idx].t = "alloc", FreshAt(s1, hh, pipe2[idx].r)
                     PROVE  SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) OBVIOUS
        <4>1. CASE idx <= Len(pipe)
          <5>1. idx \in (Len(sqq) + 1)..Len(pipe) /\ pipe2[idx] = pipe[idx]
                /\ SubSeq(pipe2, 1, idx) = SubSeq(pipe, 1, idx) /\ FreshAt(ss, hh, pipe[idx].r)
            BY ONLY <1>b, <1>s1, <2>1, <3>1, <4>1, idx \in (Len(sqq) + 1)..Len(pipe2), FreshAt(s1, hh, pipe2[idx].r) DEF FreshAt
          <5> QED BY ONLY <3>0, <1>s3, <5>1, pipe2[idx].t = "alloc"
        <4>2. CASE idx = Len(pipe2)
          <5>1. pipe2[idx] = alQ /\ SubSeq(pipe2, 1, idx) = pipe2 BY ONLY <1>b, <2>1, <4>2
          <5> QED BY ONLY <1>a, <2>3, <5>1, FreshAt(s1, hh, pipe2[idx].r)
        <4> QED BY ONLY <1>b, <3>1, <4>1, <4>2, idx \in (Len(sqq) + 1)..Len(pipe2)
      <3> QED BY ONLY <3>2, <3>3
    <2>1b. LastVictims(pp.inst, pipe2) = s1.vInst /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
      BY ONLY <2>1
    <2> QED BY ONLY <2>1b, <2>2b, <2>4, <2>5, Zenon DEF StaleChooseAt, pipe2
  <1> QED BY ONLY <1>0, <1>s3, <1>s4, <1>1, <1>1b, <1>2, <1>3, Zenon DEF SchedChooseInvAt, s1

LEMMA AheadOnePres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh, NEW r \in Req,
         SchedChooseInvAt(ss, pp, xx, sqq, hh)
  PROVE  LET res == AheadOne(ss, xx, pp, r)
         IN  SchedChooseInvAt(res[1], pp, res[2], sqq, hh)
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1>1. CASE ss.st[r] # "run" BY <1>1 DEF AheadOne
  <1>2. CASE ss.st[r] = "run"
    <2> DEFINE waits == ss.short[r] > 0 /\ ss.avail < ss.short[r] /\ Returning(ss, pp, xx)
               s0 == [ss EXCEPT !.short[r] = 0]
               target == Min(Total[r], s0.comp[r] + 1 + LW)
               count == target - s0.asked[r]
               needed == Needed(s0, r)
    <2>1. CASE waits BY <1>2, <2>1 DEF AheadOne
    <2>2. CASE ~waits
      <3>1. SchedChooseInvAt(s0, pp, xx, sqq, hh) /\ s0.st = ss.st /\ s0.comp = ss.comp /\ s0.asked = ss.asked /\ s0.avail = ss.avail
        <4>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, <<>>, hh)
              /\ StampInvAt(ss, pp, xx, sqq) /\ ObsInvAt(ss, hh)
              /\ OutInvAt(ss, pp, sqq, <<>>) /\ StoreInvAt(ss, pp, sqq, <<>>, hh)
              /\ OwnerInvAt(ss, pp, xx, sqq, <<>>) /\ StaleChooseAt(ss, pp, sqq, hh)
              /\ ss.stores = pp.hstores /\ ss.wH = pp.hfree
          BY DEF SchedChooseInvAt
        <4>s1. s0.st = ss.st /\ s0.comp = ss.comp /\ s0.asked = ss.asked /\ s0.exp = ss.exp
               /\ s0.hit = ss.hit /\ s0.shr = ss.shr /\ s0.know = ss.know /\ SchedPosShape(s0)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
        <4>s2. s0.infl = ss.infl /\ s0.short = [ss.short EXCEPT ![r] = 0] /\ s0.pend = ss.pend
               /\ s0.adm = ss.adm /\ s0.det = ss.det /\ SchedRunShape(s0)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
        <4>s3. s0.vC = ss.vC /\ s0.vPin = ss.vPin /\ s0.vOrd = ss.vOrd /\ s0.vInst = ss.vInst
               /\ s0.vLive = ss.vLive /\ s0.vH = ss.vH /\ s0.refused = ss.refused /\ s0.stores = ss.stores
               /\ SchedCacheShape(s0)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
        <4>s4. s0.wA = ss.wA /\ s0.wE = ss.wE /\ s0.wH = ss.wH
               /\ s0.avail = ss.avail /\ s0.seen = ss.seen /\ s0.stale = ss.stale /\ SchedCapShape(s0)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
        <4>s5. s0.held = ss.held /\ s0.out = ss.out /\ s0.preempts = ss.preempts
               /\ s0.sched = ss.sched /\ s0.idle = ss.idle /\ SchedCtrlShape(s0)
          BY ONLY <4>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
        <4>h0. HIDE DEF waits, s0, target, count, needed
        <4>1. SchedTypeInvAt(s0, pp, xx, sqq, <<>>, hh)
          <5>1. SchedPosType(s0) BY ONLY <4>0, <4>s1 DEF SchedTypeInvAt, SchedPosType
          <5>2. SchedRunType(s0) BY ONLY <4>0, <4>s2, r \in Req DEF SchedTypeInvAt, SchedRunType
          <5>3. SchedCacheType(s0) BY ONLY <4>0, <4>s3 DEF SchedTypeInvAt, SchedCacheType
          <5>4. SchedCapType(s0) BY ONLY <4>0, <4>s4 DEF SchedTypeInvAt, SchedCapType
          <5>5. SchedCtrlType(s0) BY ONLY <4>0, <4>s5 DEF SchedTypeInvAt, SchedCtrlType
          <5>6. QueueType(s0, pp, xx, sqq, <<>>) BY ONLY <4>0, <4>s5 DEF SchedTypeInvAt, QueueType
          <5> QED BY ONLY <4>0, <5>1, <5>2, <5>3, <5>4, <5>5, <5>6 DEF SchedTypeInvAt
        <4>2. StampInvAt(s0, pp, xx, sqq) /\ ObsInvAt(s0, hh)
              /\ OutInvAt(s0, pp, sqq, <<>>) /\ StoreInvAt(s0, pp, sqq, <<>>, hh)
          <5>1. StampInvAt(s0, pp, xx, sqq) /\ ObsInvAt(s0, hh) /\ OutInvAt(s0, pp, sqq, <<>>)
            BY ONLY <4>0, <4>s4, <4>s5, Zenon DEF StampInvAt, ObsInvAt, OutInvAt
          <5>2. StoreInvAt(s0, pp, sqq, <<>>, hh)
            <6>0. StoreInvAt(ss, pp, sqq, <<>>, hh) BY ONLY <4>0, Zenon
            <6>1. s0.stores = ss.stores /\ s0.refused = ss.refused /\ s0.held = ss.held BY ONLY <4>s3, <4>s5
            <6> QED BY ONLY <6>0, <6>1 DEF StoreInvAt
          <5> QED BY ONLY <5>1, <5>2
        <4>3. OwnerInvAt(s0, pp, xx, sqq, <<>>)
          <5>0. s0.held = ss.held /\ (\A r2 \in Req : End(s0, r2) = End(ss, r2))
            BY ONLY <4>s1, <4>s5, EndCong
          <5>0b. s0.det = ss.det /\ s0.comp = ss.comp /\ s0.shr = ss.shr /\ s0.infl = ss.infl
                 /\ s0.exp = ss.exp /\ s0.hit = ss.hit /\ s0.asked = ss.asked /\ s0.pend = ss.pend
                 /\ s0.know = ss.know /\ s0.held = ss.held
            BY ONLY <4>s1, <4>s2, <4>s5
          <5>1. \A r2 \in Req : s0.st[r2] \in {"wait", "done"} => ReqIdleInv(s0, pp, xx, sqq \o s0.held, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s0.st[r2] \in {"wait", "done"}
                         PROVE  ReqIdleInv(s0, pp, xx, sqq \o s0.held, <<>>, r2) OBVIOUS
            <6>0. ReqIdleInv(ss, pp, xx, sqq \o ss.held, <<>>, r2)
              BY ONLY <4>0, <4>s1, r2 \in Req, s0.st[r2] \in {"wait", "done"}, Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <5>0b, Zenon DEF ReqIdleInv
          <5>2. \A r2 \in Req : s0.st[r2] = "adm" => ReqAdmInv(s0, pp, xx, sqq \o s0.held, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s0.st[r2] = "adm"
                         PROVE  ReqAdmInv(s0, pp, xx, sqq \o s0.held, <<>>, r2) OBVIOUS
            <6>0. ReqAdmInv(ss, pp, xx, sqq \o ss.held, <<>>, r2)
              BY ONLY <4>0, <4>s1, r2 \in Req, s0.st[r2] = "adm", Zenon DEF OwnerInvAt
            <6> QED BY ONLY <6>0, <5>0b DEF ReqAdmInv
          <5>3. \A r2 \in Req : s0.st[r2] \in {"run", "drop"} => ReqRunInv(s0, pp, xx, sqq \o s0.held, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, s0.st[r2] \in {"run", "drop"}
                         PROVE  ReqRunInv(s0, pp, xx, sqq \o s0.held, <<>>, r2) OBVIOUS
            <6>0. ReqRunInv(ss, pp, xx, sqq \o ss.held, <<>>, r2)
              BY ONLY <4>0, <4>s1, r2 \in Req, s0.st[r2] \in {"run", "drop"}, Zenon DEF OwnerInvAt
            <6>1. End(s0, r2) = End(ss, r2) BY ONLY <5>0, r2 \in Req
            <6> QED BY ONLY <6>0, <6>1, <4>s1, <4>s2, <4>s5, Zenon DEF ReqRunInv
          <5> QED BY ONLY <4>0, <4>s1, <4>s2, <5>0, <5>1, <5>2, <5>3, Zenon DEF OwnerInvAt
        <4>4. StaleChooseAt(s0, pp, sqq, hh)
          <5>0. s0.vLive = ss.vLive /\ s0.vInst = ss.vInst /\ s0.vOrd = ss.vOrd /\ s0.vC = ss.vC
                /\ s0.vPin = ss.vPin /\ s0.st = ss.st /\ s0.exp = ss.exp /\ s0.know = ss.know
                /\ s0.stale = ss.stale /\ s0.avail = ss.avail /\ s0.held = ss.held
            BY ONLY <4>s1, <4>s3, <4>s4, <4>s5, Zenon
          <5>1. /\ s0.vLive = pp.inst
                /\ LastVictims(pp.inst, sqq \o s0.held) = s0.vInst
                /\ (\A q \in Elems(sqq \o s0.held) : q.t = "victims" => DistinctSeq(q.keys))
                /\ (\A i \in 2..Len(s0.held) : s0.held[i].t # "victims")
                /\ Elems(s0.vOrd) \subseteq s0.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(s0.vOrd) : \A r2 \in s0.vPin[k] : r2 \in pp.pins[k])
                /\ (\A q \in Elems(sqq \o s0.held) :
                      q.t = "pin" => \A j \in 0..(q.n - 1) :
                         q.r \in s0.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s0.vOrd))
                /\ (\A r2 \in Req : s0.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s0.vPin[k])
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s0.stale)
                /\ (\A r2 \in Req : s0.st[r2] = "adm" /\ s0.exp[r2] \in s0.know[r2] => hh.fullAt[r2] = 0)
            <6>0. /\ ss.vLive = pp.inst
                  /\ LastVictims(pp.inst, sqq \o ss.held) = ss.vInst
                  /\ (\A q \in Elems(sqq \o ss.held) : q.t = "victims" => DistinctSeq(q.keys))
                  /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
                  /\ Elems(ss.vOrd) \subseteq ss.vC
                  /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                  /\ (\A k \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k] : r2 \in pp.pins[k])
                  /\ (\A q \in Elems(sqq \o ss.held) :
                        q.t = "pin" => \A j \in 0..(q.n - 1) :
                           q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd))
                  /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k])
                  /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                  /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                  /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale)
                  /\ (\A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0)
              BY ONLY <4>0, Zenon DEF StaleChooseAt
            <6>1. /\ s0.vLive = pp.inst
                  /\ LastVictims(pp.inst, sqq \o s0.held) = s0.vInst
                  /\ (\A q \in Elems(sqq \o s0.held) : q.t = "victims" => DistinctSeq(q.keys))
                  /\ (\A i \in 2..Len(s0.held) : s0.held[i].t # "victims")
                  /\ Elems(s0.vOrd) \subseteq s0.vC
                  /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              BY ONLY <6>0, <5>0
            <6>2. /\ (\A k \in Elems(s0.vOrd) : \A r2 \in s0.vPin[k] : r2 \in pp.pins[k])
                  /\ (\A q \in Elems(sqq \o s0.held) :
                        q.t = "pin" => \A j \in 0..(q.n - 1) :
                           q.r \in s0.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s0.vOrd))
                  /\ (\A r2 \in Req : s0.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s0.vPin[k])
                  /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
              BY ONLY <6>0, <5>0
            <6>3. /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                  /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s0.stale)
                  /\ (\A r2 \in Req : s0.st[r2] = "adm" /\ s0.exp[r2] \in s0.know[r2] => hh.fullAt[r2] = 0)
              BY ONLY <6>0, <5>0
            <6> QED BY ONLY <6>1, <6>2, <6>3, Zenon
          <5>2. /\ (\A idx \in 1..Len(sqq) :
                      sqq[idx].t = "alloc" /\ FreshAt(s0, hh, sqq[idx].r) =>
                         LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                         /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                         /\ \A j \in 1..(idx - 1) :
                               sqq[j].t = "pin" =>
                                  \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o s0.held) :
                      (sqq \o s0.held)[idx].t = "alloc" /\ FreshAt(s0, hh, (sqq \o s0.held)[idx].r) =>
                         SumSeq(SubSeq(sqq \o s0.held, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(s0.vOrd) \cap Evictable(pp)))
                /\ ((s0.stale /\ s0.avail > 0) =>
                       s0.avail + SumSeq(sqq \o s0.held, AllocN)
                          <= pp.free + Cardinality(Elems(s0.vOrd) \cap Evictable(pp)))
            <6>0. /\ (\A idx \in 1..Len(sqq) :
                        sqq[idx].t = "alloc" /\ FreshAt(ss, hh, sqq[idx].r) =>
                           LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                           /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                              <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                           /\ \A j \in 1..(idx - 1) :
                                 sqq[j].t = "pin" =>
                                    \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                  /\ (\A idx \in (Len(sqq) + 1)..Len(sqq \o ss.held) :
                        (sqq \o ss.held)[idx].t = "alloc" /\ FreshAt(ss, hh, (sqq \o ss.held)[idx].r) =>
                           SumSeq(SubSeq(sqq \o ss.held, 1, idx), AllocN)
                              <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp)))
                  /\ ((ss.stale /\ ss.avail > 0) =>
                         ss.avail + SumSeq(sqq \o ss.held, AllocN)
                            <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp)))
              BY ONLY <4>0, Zenon DEF StaleChooseAt
            <6> QED BY ONLY <6>0, <5>0, Zenon DEF FreshAt
          <5> QED BY ONLY <5>1, <5>2, Zenon DEF StaleChooseAt
        <4> QED BY ONLY <4>0, <4>s1, <4>s3, <4>s4, <4>1, <4>2, <4>3, <4>4 DEF SchedChooseInvAt
      <3>2. s0.st[r] = "run" /\ s0.comp[r] \in Nat /\ s0.asked[r] \in Nat /\ s0.avail \in Nat
            /\ s0.comp[r] <= s0.asked[r]
        <4>1. s0.st[r] = "run" /\ s0.comp[r] \in 0..MaxT /\ s0.asked[r] \in 0..MaxT /\ s0.avail \in Nat /\ s0.know[r] \subseteq Pos
          BY ONLY <1>2, <3>1, r \in Req DEF SchedChooseInvAt, SchedTypeInvAt, SchedPosType, SchedCapType
        <4>2. ReqRunInv(s0, pp, xx, sqq \o s0.held, <<>>, r) BY ONLY <3>1, <4>1, r \in Req, Zenon DEF SchedChooseInvAt, OwnerInvAt
        <4>3. s0.comp[r] <= End(s0, r) /\ End(s0, r) <= s0.asked[r] /\ End(s0, r) \in 0..MaxT
          <5>1. s0.comp[r] <= End(s0, r) /\ End(s0, r) <= s0.asked[r] BY ONLY <4>2, Zenon DEF ReqRunInv
          <5>2. End(s0, r) \in 0..MaxT BY ONLY <4>1, r \in Req, EndProp
          <5> QED BY ONLY <5>1, <5>2
        <4> QED BY ONLY <4>1, <4>3, MaxTProp
      <3>3. CASE count <= 0 \/ HasAlloc(s0, r)
        BY ONLY <1>2, <2>2, <3>1, <3>3, Zenon DEF AheadOne, waits, s0, target, count, needed
      <3>4. CASE ~(count <= 0 \/ HasAlloc(s0, r)) /\ s0.avail >= count
        <4>1. count \in Nat /\ count >= 1 /\ s0.asked[r] + count <= Total[r]
          <5>h. HIDE DEF s0
          <5> QED BY ONLY <3>2, <3>4, r \in Req, ReqProp DEF target, count, Min, LW
        <4>2. AheadOne(ss, xx, pp, r) = <<Ask(s0, r, count), xx>>
          BY ONLY <1>2, <2>2, <3>4, Zenon DEF AheadOne, waits, s0, target, count, needed
        <4> QED BY ONLY <3>1, <3>2, <3>4, <4>1, <4>2, r \in Req, AskChoosePres
      <3>5. CASE ~(count <= 0 \/ HasAlloc(s0, r)) /\ ~(s0.avail >= count) /\ needed > 0 /\ s0.avail >= needed
        <4>1. needed \in Nat /\ needed >= 1 /\ s0.asked[r] + needed <= Total[r]
          <5>h. HIDE DEF s0
          <5> QED BY ONLY <3>2, <3>5, r \in Req, ReqProp DEF target, count, needed, Needed, Min, LW
        <4>2. AheadOne(ss, xx, pp, r) = <<Ask(s0, r, needed), xx>>
          BY ONLY <1>2, <2>2, <3>5, Zenon DEF AheadOne, waits, s0, target, count, needed
        <4> QED BY ONLY <3>1, <3>2, <3>5, <4>1, <4>2, r \in Req, AskChoosePres
      <3>6. CASE ~(count <= 0 \/ HasAlloc(s0, r)) /\ ~(s0.avail >= count) /\ ~(needed > 0 /\ s0.avail >= needed) /\ needed > 0
        <4>1. AheadOne(ss, xx, pp, r) = Preempt(s0, xx, r)
          BY ONLY <1>2, <2>2, <3>6, Zenon DEF AheadOne, waits, s0, target, count, needed
        <4> QED BY ONLY <3>1, <4>1, r \in Req, PreemptChoosePres
      <3>7. CASE ~(count <= 0 \/ HasAlloc(s0, r)) /\ ~(s0.avail >= count) /\ ~(needed > 0)
        BY ONLY <1>2, <2>2, <3>1, <3>7, Zenon DEF AheadOne, waits, s0, target, count, needed
      <3> QED BY ONLY <3>3, <3>4, <3>5, <3>6, <3>7, Zenon
    <2> QED BY <2>1, <2>2
  <1> QED BY <1>1, <1>2

THEOREM AheadAllPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh,
         SchedChooseInvAt(ss, pp, xx, sqq, hh)
  PROVE  LET ah == AheadAll(ss, xx, pp)
         IN  SchedChooseInvAt(ah[1], pp, ah[2], sqq, hh)
  <1> USE SchedAssumptions DEF Sizes
  <1> DEFINE StepF(acc, i) == AheadOne(acc[1], acc[2], pp, Order[i])
             Q(k) == k <= Len(Order) =>
               LET res == Fold(k, <<ss, xx>>, StepF)
               IN  SchedChooseInvAt(res[1], pp, res[2], sqq, hh)
  <1>1. Len(Order) \in Nat BY LenProperties
  <1>2. Q(0)
    <2>1. Fold(0, <<ss, xx>>, StepF) = <<ss, xx>> BY ONLY FoldZero, Isa
    <2> QED BY ONLY <2>1, SchedChooseInvAt(ss, pp, xx, sqq, hh), Isa DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(Order)
                 PROVE  LET res1 == Fold(k + 1, <<ss, xx>>, StepF)
                        IN  SchedChooseInvAt(res1[1], pp, res1[2], sqq, hh)
      BY Zenon DEF Q
    <2> DEFINE res == Fold(k, <<ss, xx>>, StepF)
               res1 == Fold(k + 1, <<ss, xx>>, StepF)
    <2>0. k <= Len(Order) /\ k + 1 \in 1..Len(Order) /\ Order[k + 1] \in Req
      BY <1>1, ElementOfSeq DEF Req
    <2>a. res1 = StepF(res, k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep, Isa
    <2>1. SchedChooseInvAt(res[1], pp, res[2], sqq, hh) BY ONLY <2>0, Q(k), Isa DEF Q
    <2>b. HIDE DEF StepF, res, res1, Q
    <2>2. res1 = AheadOne(res[1], res[2], pp, Order[k + 1]) BY ONLY <2>a DEF StepF
    <2> QED BY ONLY <2>0, <2>1, <2>2, AheadOnePres DEF res1
  <1>4. HIDE DEF Q
  <1>5. \A k \in Nat : Q(k) BY ONLY <1>2, <1>3, NatInduction, Isa
  <1>6. Fold(Len(Order), <<ss, xx>>, StepF) = AheadAll(ss, xx, pp)
    <2>1. \A i \in 1..Len(Order) : \A acc : StepF(acc, i) = AheadOne(acc[1], acc[2], pp, Order[i])
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF AheadAll
  <1>7. HIDE DEF StepF
  <1> QED BY ONLY <1>1, <1>5, <1>6, Isa DEF Q

-----------------------------------------------------------------------------
(* Stage 6: `AdmitAll` (`AdmitOne` round 1 and round 2 in arrival order).  *)

LEMMA AdmitOnePres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh, NEW r \in Req,
         SchedChooseInvAt(ss, pp, xx, sqq, hh)
  PROVE  SchedChooseInvAt(AdmitOne(ss, r)[1], pp, xx, sqq, hh)
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1>0. /\ SchedTypeInvAt(ss, pp, xx, sqq, <<>>, hh)
        /\ StampInvAt(ss, pp, xx, sqq) /\ ObsInvAt(ss, hh)
        /\ OutInvAt(ss, pp, sqq, <<>>) /\ StoreInvAt(ss, pp, sqq, <<>>, hh)
        /\ OwnerInvAt(ss, pp, xx, sqq, <<>>) /\ StaleChooseAt(ss, pp, sqq, hh)
        /\ ss.stores = pp.hstores /\ ss.wH = pp.hfree
    BY DEF SchedChooseInvAt
  <1>1. CASE ss.st[r] = "wait" /\ ss.det[r]
    <2>1. AdmitOne(ss, r) = <<ss, FALSE>> BY ONLY <1>1, Zenon DEF AdmitOne
    <2>2. AdmitOne(ss, r)[1] = ss BY ONLY <2>1
    <2> QED BY ONLY <2>2, SchedChooseInvAt(ss, pp, xx, sqq, hh), Zenon
  <1>2. CASE ss.st[r] = "wait" /\ ~ss.det[r]
    \* Round 1 admission.
    <2> DEFINE e == Lead(r, Reach(r), ss.vC)
               c == Min(Total[r], e + 1 + LW) - e
               pins == {KeyAt(r, j) : j \in 0..(e - 1)}
               ordered == pins \cap {k \in Keys : ss.vPin[k] = {}}
               fits == ss.avail >= c + Cardinality(ordered)
               pinQ == PinReq(r, e)
               alQ == Alloc(r, e, c)
               s1 == [ss EXCEPT !.st = [ss.st EXCEPT ![r] = "adm"],
                                !.exp = [ss.exp EXCEPT ![r] = e],
                                !.asked = [ss.asked EXCEPT ![r] = e + c],
                                !.pend = [ss.pend EXCEPT ![r] = IF e > 0 THEN 2 ELSE 1],
                                !.held = IF e > 0 THEN ss.held \o <<pinQ, alQ>> ELSE Append(ss.held, alQ),
                                !.avail = ss.avail - c - Cardinality(ordered),
                                !.vPin = [k \in Keys |-> IF k \in pins THEN ss.vPin[k] \cup {r} ELSE ss.vPin[k]],
                                !.vOrd = DropAll(ss.vOrd, pins)]
               pipe == sqq \o ss.held
               pipe2 == sqq \o s1.held
    <2>0. AdmitOne(ss, r) = AdmitRound1(ss, r, e)
      BY ONLY <1>2, Zenon DEF AdmitOne, e
    <2>1. CASE ~fits
      <3>1. AdmitRound1(ss, r, e) = <<ss, TRUE>>
        BY ONLY <2>1, Zenon DEF AdmitRound1, c, pins, ordered, fits
      <3>h. HIDE DEF e, c, pins, ordered, fits, pinQ, alQ, s1
      <3>2. AdmitOne(ss, r)[1] = ss BY ONLY <2>0, <3>1
      <3> QED BY ONLY <3>2, SchedChooseInvAt(ss, pp, xx, sqq, hh), Zenon
    <2>2. CASE fits
      <3>0a. AdmitRound1(ss, r, e) = <<s1, FALSE>>
        BY ONLY <2>2, Zenon DEF AdmitRound1, AdmitRound1Apply, c, pins, ordered, fits, pinQ, alQ, s1
      <3>a. /\ e \in 0..(Prompt[r] - 1) /\ c \in Nat /\ c >= 1 /\ e + c <= Total[r]
            /\ pins \subseteq Keys /\ ordered \subseteq Keys
            /\ IsFiniteSet(ordered) /\ Cardinality(ordered) \in Nat
            /\ ss.avail >= c + Cardinality(ordered) /\ ss.avail >= 1
            /\ alQ \in AllocReqs /\ alQ \in AllReqs /\ alQ.t = "alloc" /\ alQ.r = r
            /\ alQ.at = e /\ alQ.n = c /\ AllocN(alQ) = c /\ Positions(e, c) \subseteq Pos
            /\ (e > 0 => pinQ \in PinReqs /\ pinQ \in AllReqs /\ pinQ.t = "pin" /\ pinQ.r = r
                         /\ pinQ.n = e /\ AllocN(pinQ) = 0 /\ Positions(0, e) \subseteq Pos)
            /\ (\A j \in 0..(e - 1) : KeyAt(r, j) \in pins /\ KeyAt(r, j) \in Keys)
            /\ (\A k \in Keys : k \in pins /\ ss.vPin[k] = {} => k \in ordered)
        <4>1. Reach(r) \in 0..Prompt[r] BY ONLY r \in Req, ReqProp DEF Reach
        <4>2. e \in 0..(Prompt[r] - 1) BY ONLY <4>1, r \in Req, LeadProp DEF e, Reach
        <4>3. c \in Nat /\ c >= 1 /\ e + c <= Total[r]
          <5>1. HIDE DEF e, pins, ordered, fits, pinQ, alQ, s1
          <5> QED BY ONLY <4>2, r \in Req, ReqProp DEF c, Min, LW
        <4>4. pins \subseteq Keys /\ (\A j \in 0..(e - 1) : KeyAt(r, j) \in pins /\ KeyAt(r, j) \in Keys)
          <5>1. \A j \in 0..(e - 1) : KeyAt(r, j) \in Keys BY ONLY <4>2, r \in Req, ReqProp, KeyAtProp
          <5> QED BY ONLY <5>1 DEF pins
        <4>5. ordered \subseteq Keys /\ IsFiniteSet(ordered) /\ Cardinality(ordered) \in Nat
              /\ (\A k \in Keys : k \in pins /\ ss.vPin[k] = {} => k \in ordered)
          <5>1. ordered \subseteq Keys /\ (\A k \in Keys : k \in pins /\ ss.vPin[k] = {} => k \in ordered)
            BY ONLY <4>4 DEF ordered
          <5>2. HIDE DEF e, c, pins, ordered, fits, pinQ, alQ, s1
          <5> QED BY ONLY <5>1, SchedAssumptions, FS_Subset, FS_CardinalityType DEF Sizes
        <4>6. ss.avail >= c + Cardinality(ordered) /\ ss.avail >= 1
          <5>0. ss.avail >= c + Cardinality(ordered) BY ONLY <2>2 DEF fits
          <5>1. HIDE DEF e, c, pins, ordered, fits, pinQ, alQ, s1
          <5> QED BY ONLY <1>0, <4>3, <4>5, <5>0 DEF SchedTypeInvAt, SchedCapType
        <4>7. Positions(e, c) \subseteq Pos /\ Positions(0, e) \subseteq Pos
          <5>1. HIDE DEF e, c, pins, ordered, fits, pinQ, alQ, s1
          <5>2. e \in Nat /\ e + c <= MaxT /\ 0 + e <= MaxT BY ONLY <4>2, <4>3, r \in Req, ReqProp, MaxTProp
          <5>3. Positions(e, c) \subseteq Pos BY ONLY <4>3, <5>2, PositionsProp
          <5>4. Positions(0, e) \subseteq Pos BY ONLY <5>2, PositionsProp
          <5> QED BY ONLY <5>3, <5>4
        <4>8. alQ \in AllocReqs /\ alQ \in AllReqs /\ alQ.t = "alloc" /\ alQ.r = r
              /\ alQ.at = e /\ alQ.n = c /\ AllocN(alQ) = c
              /\ (e > 0 => pinQ \in PinReqs /\ pinQ \in AllReqs /\ pinQ.t = "pin" /\ pinQ.r = r
                           /\ pinQ.n = e /\ AllocN(pinQ) = 0)
          <5>1. HIDE DEF e, c, pins, ordered, fits, s1
          <5> QED BY ONLY <4>2, <4>3, r \in Req, ReqProp, MaxTProp
                  DEF pinQ, alQ, Alloc, AllocReqs, PinReq, PinReqs, AllReqs, AllocN
        <4> QED BY ONLY <4>2, <4>3, <4>4, <4>5, <4>6, <4>7, <4>8
      <3>h_pre. HIDE DEF e, c, pins, ordered, fits, pinQ, alQ
      <3>s1. s1.st = [ss.st EXCEPT ![r] = "adm"] /\ s1.comp = ss.comp
             /\ s1.asked = [ss.asked EXCEPT ![r] = e + c] /\ s1.exp = [ss.exp EXCEPT ![r] = e]
             /\ s1.hit = ss.hit /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2. s1.infl = ss.infl /\ s1.short = ss.short
             /\ s1.pend = [ss.pend EXCEPT ![r] = IF e > 0 THEN 2 ELSE 1]
             /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s3. s1.vC = ss.vC /\ s1.vPin = [k \in Keys |-> IF k \in pins THEN ss.vPin[k] \cup {r} ELSE ss.vPin[k]]
             /\ s1.vOrd = DropAll(ss.vOrd, pins) /\ s1.vInst = ss.vInst /\ s1.vLive = ss.vLive
             /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores /\ SchedCacheShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s4. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
             /\ s1.avail = ss.avail - c - Cardinality(ordered) /\ s1.seen = ss.seen /\ s1.stale = ss.stale
             /\ SchedCapShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s5. s1.held = (IF e > 0 THEN ss.held \o <<pinQ, alQ>> ELSE Append(ss.held, alQ))
             /\ s1.out = ss.out /\ s1.preempts = ss.preempts /\ s1.sched = ss.sched /\ s1.idle = ss.idle
             /\ SchedCtrlShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>h0. HIDE DEF s1
      <3>0. AdmitOne(ss, r)[1] = s1 BY ONLY <2>0, <3>0a
      <3>b. \* Request `r` is currently idle with `~det[r]`, so zero positions held and zero in-flight requests for `r`.
            /\ ss.comp[r] = 0 /\ ss.asked[r] = 0 /\ ss.exp[r] = 0 /\ ss.hit[r] = 0
            /\ ss.shr[r] = 0 /\ ss.know[r] = {} /\ ~ss.infl[r] /\ ss.pend[r] = 0
            /\ (\A i \in Pos : pp.pos[r][i] = None)
            /\ ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(qq, r)
            /\ CountAllocPinReq(pipe, r) = 0
        <4>1. ReqIdleInv(ss, pp, xx, pipe, <<>>, r) BY ONLY <1>0, <1>2, r \in Req, Zenon DEF OwnerInvAt, pipe
        <4>2. ~\E qq \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(qq, r)
          BY ONLY <1>2, <4>1, Zenon DEF ReqIdleInv
        <4>3. CountAllocPinReq(pipe, r) = 0
          <5>1. pipe \in Seq(AllReqs)
            BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
          <5>2. ~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r
            BY ONLY <4>2 DEF HasReq, Elems
          <5> QED BY ONLY <5>1, <5>2, r \in Req, CountAllocPinReqEqZero
        <4> QED BY ONLY <1>2, <4>1, <4>2, <4>3, Zenon DEF ReqIdleInv
      <3>c. \* `pipe2` shape, `Elems`, `SumSeq(pipe2, AllocN)`, `LastVictims`, `SubSeq`, `vOrd`.
            /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ Len(pipe) \in Nat
            /\ (e > 0 => /\ pipe2 = Append(Append(pipe, pinQ), alQ)
                         /\ Len(pipe2) = Len(pipe) + 2
                         /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i])
                         /\ pipe2[Len(pipe) + 1] = pinQ /\ pipe2[Len(pipe) + 2] = alQ
                         /\ Elems(pipe2) = Elems(pipe) \cup {pinQ, alQ}
                         /\ Elems(s1.held) = Elems(ss.held) \cup {pinQ, alQ})
            /\ (e = 0 => /\ pipe2 = Append(pipe, alQ)
                         /\ Len(pipe2) = Len(pipe) + 1
                         /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i])
                         /\ pipe2[Len(pipe) + 1] = alQ
                         /\ Elems(pipe2) = Elems(pipe) \cup {alQ}
                         /\ Elems(s1.held) = Elems(ss.held) \cup {alQ})
            /\ SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN) + c /\ SumSeq(pipe, AllocN) \in Nat
            /\ LastVictims(pp.inst, pipe2) = s1.vInst
            /\ (\A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m))
            /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
            /\ s1.vOrd \in Seq(Keys) /\ DistinctSeq(s1.vOrd) /\ Elems(s1.vOrd) = Elems(ss.vOrd) \ pins
        <4>0. LastVictims(pp.inst, pipe) = ss.vInst /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
          BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
        <4>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ pipe \in Seq(AllReqs) /\ Len(pipe) \in Nat
          BY ONLY <1>0, ConcatProperties, LenProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
        <4>2. s1.vOrd \in Seq(Keys) /\ DistinctSeq(s1.vOrd) /\ Elems(s1.vOrd) = Elems(ss.vOrd) \ pins
          BY ONLY <1>0, <3>s3, DropAllProp DEF SchedTypeInvAt, SchedCacheType
        <4>3. SumSeq(pipe, AllocN) \in Nat
          <5>1. HIDE DEF AllocN, pipe
          <5> QED BY ONLY <4>1, AllocNNat, SumSeqNat, Isa
        <4>4. CASE e > 0
          <5>1. s1.held = Append(Append(ss.held, pinQ), alQ)
                /\ pipe2 = Append(Append(pipe, pinQ), alQ)
            <6>1. s1.held = Append(Append(ss.held, pinQ), alQ) BY ONLY <3>s5, <3>a, <4>1, <4>4, ConcatPair
            <6>2. Append(ss.held, pinQ) \in Seq(AllReqs) BY ONLY <3>a, <4>1, <4>4, AppendProperties
            <6> QED BY ONLY <3>a, <4>1, <4>4, <6>1, <6>2, ConcatAppendAssoc DEF pipe, pipe2
          <5>2a. Append(ss.held, pinQ) \in Seq(AllReqs) /\ Append(pipe, pinQ) \in Seq(AllReqs)
                 /\ Len(ss.held) \in Nat /\ Len(Append(ss.held, pinQ)) = Len(ss.held) + 1
                 /\ (\A i \in 1..Len(ss.held) : Append(ss.held, pinQ)[i] = ss.held[i])
                 /\ Append(ss.held, pinQ)[Len(ss.held) + 1] = pinQ
                 /\ Len(Append(pipe, pinQ)) \in Nat /\ Len(Append(pipe, pinQ)) = Len(pipe) + 1
                 /\ (\A i \in 1..Len(pipe) : Append(pipe, pinQ)[i] = pipe[i])
                 /\ Append(pipe, pinQ)[Len(pipe) + 1] = pinQ
                 /\ Elems(Append(pipe, pinQ)) = Elems(pipe) \cup {pinQ}
                 /\ Elems(Append(ss.held, pinQ)) = Elems(ss.held) \cup {pinQ}
            BY ONLY <3>a, <4>1, <4>4, AppendProperties, LenProperties, ElemsAppend
          <5>2b. pipe2 \in Seq(AllReqs) /\ s1.held \in Seq(AllReqs)
                 /\ Len(pipe2) = Len(Append(pipe, pinQ)) + 1
                 /\ (\A i \in 1..Len(Append(pipe, pinQ)) : pipe2[i] = Append(pipe, pinQ)[i])
                 /\ pipe2[Len(Append(pipe, pinQ)) + 1] = alQ
                 /\ Len(s1.held) = Len(Append(ss.held, pinQ)) + 1
                 /\ (\A i \in 1..Len(Append(ss.held, pinQ)) : s1.held[i] = Append(ss.held, pinQ)[i])
                 /\ s1.held[Len(Append(ss.held, pinQ)) + 1] = alQ
                 /\ Elems(pipe2) = Elems(Append(pipe, pinQ)) \cup {alQ}
                 /\ Elems(s1.held) = Elems(Append(ss.held, pinQ)) \cup {alQ}
            BY ONLY <3>a, <5>1, <5>2a, AppendProperties, LenProperties, ElemsAppend
          <5>2. Append(pipe, pinQ) \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
                /\ Len(pipe2) = Len(pipe) + 2
                /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i])
                /\ pipe2[Len(pipe) + 1] = pinQ /\ pipe2[Len(pipe) + 2] = alQ
                /\ Elems(pipe2) = Elems(pipe) \cup {pinQ, alQ}
                /\ Elems(s1.held) = Elems(ss.held) \cup {pinQ, alQ}
            BY ONLY <4>1, <5>2a, <5>2b
          <5>3. SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN) + c
            <6>1. SumSeq(Append(pipe, pinQ), AllocN) = SumSeq(pipe, AllocN) + AllocN(pinQ)
              <7>0a. pipe \in Seq(AllReqs) BY ONLY <4>1
              <7>0b. pinQ \in AllReqs BY ONLY <3>a, <4>4
              <7>1. HIDE DEF AllocN, pipe, pinQ
              <7> QED BY ONLY <7>0a, <7>0b, SumSeqAppend, Isa
            <6>2. SumSeq(Append(Append(pipe, pinQ), alQ), AllocN) = SumSeq(Append(pipe, pinQ), AllocN) + AllocN(alQ)
              <7>0a. Append(pipe, pinQ) \in Seq(AllReqs) BY ONLY <5>2
              <7>0b. alQ \in AllReqs BY ONLY <3>a
              <7>1. HIDE DEF AllocN, pipe, pinQ, alQ
              <7> QED BY ONLY <7>0a, <7>0b, SumSeqAppend, Isa
            <6> QED BY ONLY <3>a, <4>3, <4>4, <5>1, <6>1, <6>2, Isa
          <5>4. LastVictims(pp.inst, pipe2) = s1.vInst
                /\ (\A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m))
                /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
            <6>1. LastVictims(pp.inst, Append(pipe, pinQ)) = ss.vInst
              BY ONLY <4>0, <3>a, <4>1, <4>4, LastVictimsAppend
            <6>2. LastVictims(pp.inst, pipe2) = s1.vInst
              BY ONLY <6>1, <3>s3, <3>a, <5>1, <5>2a, LastVictimsAppend
            <6>3. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
              <7> SUFFICES ASSUME NEW m \in 0..Len(pipe) PROVE SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m) OBVIOUS
              <7>1. SubSeq(pipe2, 1, m) = SubSeq(Append(pipe, pinQ), 1, m)
                BY ONLY <3>a, <4>1, <5>1, <5>2a, m \in 0..Len(pipe), SubSeqAppendPrefix
              <7>2. SubSeq(Append(pipe, pinQ), 1, m) = SubSeq(pipe, 1, m)
                BY ONLY <3>a, <4>1, <4>4, m \in 0..Len(pipe), SubSeqAppendPrefix
              <7> QED BY ONLY <7>1, <7>2
            <6>4. \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
              BY ONLY <4>0, <3>a, <4>4, <5>2a, <5>2b
            <6> QED BY ONLY <6>2, <6>3, <6>4
          <5> QED BY ONLY <4>1, <4>2, <4>3, <4>4, <5>1, <5>2, <5>3, <5>4
        <4>5. CASE e = 0
          <5>1. s1.held = Append(ss.held, alQ) /\ pipe2 = Append(pipe, alQ)
            BY ONLY <3>s5, <3>a, <4>1, <4>5, ConcatAppendAssoc DEF pipe, pipe2
          <5>2. pipe2 \in Seq(AllReqs) /\ Len(pipe2) = Len(pipe) + 1
                /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = alQ
                /\ Elems(pipe2) = Elems(pipe) \cup {alQ} /\ Elems(s1.held) = Elems(ss.held) \cup {alQ}
            BY ONLY <3>a, <4>1, <5>1, AppendProperties, LenProperties, ElemsAppend
          <5>3. SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN) + c
            <6>1. SumSeq(Append(pipe, alQ), AllocN) = SumSeq(pipe, AllocN) + AllocN(alQ)
              <7>0a. pipe \in Seq(AllReqs) BY ONLY <4>1
              <7>0b. alQ \in AllReqs BY ONLY <3>a
              <7>1. HIDE DEF AllocN, pipe, alQ
              <7> QED BY ONLY <7>0a, <7>0b, SumSeqAppend, Isa
            <6> QED BY ONLY <3>a, <4>3, <5>1, <6>1, Isa
          <5>4. LastVictims(pp.inst, pipe2) = s1.vInst
                /\ (\A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m))
                /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
            <6>1. LastVictims(pp.inst, pipe2) = s1.vInst BY ONLY <4>0, <3>s3, <3>a, <4>1, <5>1, LastVictimsAppend
            <6>2. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m) BY ONLY <3>a, <4>1, <5>1, SubSeqAppendPrefix
            <6>3. \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
              <7>1. Len(ss.held) \in Nat /\ Len(s1.held) = Len(ss.held) + 1
                    /\ (\A i \in 1..Len(ss.held) : s1.held[i] = ss.held[i])
                    /\ s1.held[Len(ss.held) + 1] = alQ
                BY ONLY <3>a, <4>1, <5>1, AppendProperties, LenProperties
              <7> QED BY ONLY <4>0, <3>a, <7>1
            <6> QED BY ONLY <6>1, <6>2, <6>3
          <5> QED BY ONLY <4>1, <4>2, <4>3, <4>5, <5>1, <5>2, <5>3, <5>4
        <4> QED BY ONLY <3>a, <4>4, <4>5
      <3>d. \A r2 \in Req :
              /\ End(s1, r2) = End(ss, r2)
              /\ (r2 # r => /\ ~HasReq(alQ, r2) /\ (e > 0 => ~HasReq(pinQ, r2))
                            /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                            /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
                            /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
              /\ AllocPipePos(pipe2, r) = Positions(e, c)
              /\ PinPipePos(pipe2, r) = IF e > 0 THEN Positions(0, e) ELSE {}
              /\ CountAllocPinReq(pipe2, r) = IF e > 0 THEN 2 ELSE 1
        <4> SUFFICES ASSUME NEW r2 \in Req PROVE
              /\ End(s1, r2) = End(ss, r2)
              /\ (r2 # r => /\ ~HasReq(alQ, r2) /\ (e > 0 => ~HasReq(pinQ, r2))
                            /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                            /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
                            /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
              /\ AllocPipePos(pipe2, r) = Positions(e, c)
              /\ PinPipePos(pipe2, r) = IF e > 0 THEN Positions(0, e) ELSE {}
              /\ CountAllocPinReq(pipe2, r) = IF e > 0 THEN 2 ELSE 1 OBVIOUS
        <4>0. End(s1, r2) = End(ss, r2) /\ (r2 # r => ~HasReq(alQ, r2) /\ (e > 0 => ~HasReq(pinQ, r2)))
          BY ONLY <3>s1, <3>a, EndCong, r2 \in Req DEF HasReq
        <4> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r2 THEN 1 ELSE 0
                   Fr(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
        <4>1. SumSeq(pipe, F) \in Nat
          <5>0. pipe \in Seq(AllReqs) BY ONLY <3>c
          <5>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
          <5>2. HIDE DEF F, pipe
          <5> QED BY ONLY <5>0, <5>1, SumSeqNat, Isa
        <4>2. CASE e > 0
          <5> DEFINE p1 == Append(pipe, pinQ)
          <5>1. p1 \in Seq(AllReqs) BY ONLY <3>a, <3>c, <4>2, AppendProperties DEF p1
          <5>2a. SumSeq(p1, F) = SumSeq(pipe, F) + F(pinQ)
                 /\ SumSeq(p1, Fr) = SumSeq(pipe, Fr) + Fr(pinQ)
            <6>0a. pipe \in Seq(AllReqs) BY ONLY <3>c
            <6>0b. pinQ \in AllReqs BY ONLY <3>a, <4>2
            <6>1. HIDE DEF F, Fr, pipe, pinQ
            <6> QED BY ONLY <6>0a, <6>0b, SumSeqAppend, Isa DEF p1
          <5>2b. SumSeq(Append(p1, alQ), F) = SumSeq(p1, F) + F(alQ)
                 /\ SumSeq(Append(p1, alQ), Fr) = SumSeq(p1, Fr) + Fr(alQ)
            <6>0c. alQ \in AllReqs BY ONLY <3>a
            <6>1. HIDE DEF F, Fr, p1, alQ
            <6> QED BY ONLY <5>1, <6>0c, SumSeqAppend, Isa
          <5>2. SumSeq(Append(pipe, pinQ), F) = SumSeq(pipe, F) + F(pinQ)
                /\ SumSeq(Append(Append(pipe, pinQ), alQ), F) = SumSeq(Append(pipe, pinQ), F) + F(alQ)
                /\ SumSeq(Append(pipe, pinQ), Fr) = SumSeq(pipe, Fr) + Fr(pinQ)
                /\ SumSeq(Append(Append(pipe, pinQ), alQ), Fr) = SumSeq(Append(pipe, pinQ), Fr) + Fr(alQ)
            <6>1. HIDE DEF F, Fr
            <6> QED BY ONLY <5>2a, <5>2b DEF p1
          <5>3. (r2 # r => F(pinQ) = 0 /\ F(alQ) = 0) /\ Fr(pinQ) = 1 /\ Fr(alQ) = 1
            BY ONLY <3>a, <4>2 DEF F, Fr
          <5>4. CountAllocPinReq(pipe2, r2) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r2) = SumSeq(pipe, F)
                /\ CountAllocPinReq(pipe2, r) = SumSeq(pipe2, Fr) /\ CountAllocPinReq(pipe, r) = SumSeq(pipe, Fr)
            BY ONLY Isa DEF CountAllocPinReq, F, Fr
          <5>5. (r2 # r => CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
                /\ CountAllocPinReq(pipe2, r) = 2
            BY ONLY <3>b, <3>c, <4>1, <4>2, <5>2, <5>3, <5>4, Isa
          <5>6. (r2 # r => AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                           /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2))
                /\ AllocPipePos(pipe2, r) = Positions(e, c)
                /\ PinPipePos(pipe2, r) = Positions(0, e)
            <6>0. HIDE DEF F, Fr
            <6>0b. \A j \in 1..Len(pipe) : ~(pipe[j].t \in {"alloc", "pin"} /\ pipe[j].r = r)
              BY ONLY <3>b DEF HasReq, Elems
            <6>1. r2 # r => {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r2}
                            = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r2}
                            /\ {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r2}
                               = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r2}
              BY ONLY <3>a, <3>c, <4>2
            <6>2. {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r} = {Len(pipe) + 2}
                  /\ {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r} = {Len(pipe) + 1}
              BY ONLY <3>a, <3>c, <4>2, <6>0b
            <6> QED BY ONLY <3>a, <3>c, <4>2, <6>1, <6>2 DEF AllocPipePos, PinPipePos
          <5> QED BY ONLY <4>0, <4>2, <5>5, <5>6
        <4>3. CASE e = 0
          <5>1. SumSeq(Append(pipe, alQ), F) = SumSeq(pipe, F) + F(alQ)
                /\ SumSeq(Append(pipe, alQ), Fr) = SumSeq(pipe, Fr) + Fr(alQ)
            <6>0a. pipe \in Seq(AllReqs) BY ONLY <3>c
            <6>0b. alQ \in AllReqs BY ONLY <3>a
            <6>1. HIDE DEF F, Fr, pipe, alQ
            <6> QED BY ONLY <6>0a, <6>0b, SumSeqAppend, Isa
          <5>2. (r2 # r => F(alQ) = 0) /\ Fr(alQ) = 1 BY ONLY <3>a DEF F, Fr
          <5>3. CountAllocPinReq(pipe2, r2) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r2) = SumSeq(pipe, F)
                /\ CountAllocPinReq(pipe2, r) = SumSeq(pipe2, Fr) /\ CountAllocPinReq(pipe, r) = SumSeq(pipe, Fr)
            BY ONLY Isa DEF CountAllocPinReq, F, Fr
          <5>4. (r2 # r => CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
                /\ CountAllocPinReq(pipe2, r) = 1
            BY ONLY <3>b, <3>c, <4>1, <4>3, <5>1, <5>2, <5>3, Isa
          <5>5. (r2 # r => AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                           /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2))
                /\ AllocPipePos(pipe2, r) = Positions(e, c)
                /\ PinPipePos(pipe2, r) = {}
            <6>0. HIDE DEF F, Fr
            <6>0b. \A j \in 1..Len(pipe) : ~(pipe[j].t \in {"alloc", "pin"} /\ pipe[j].r = r)
              BY ONLY <3>b DEF HasReq, Elems
            <6>1. r2 # r => {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r2}
                            = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r2}
                            /\ {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r2}
                               = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r2}
              BY ONLY <3>a, <3>c, <4>3
            <6>2. {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r} = {Len(pipe) + 1}
                  /\ {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r} = {}
              BY ONLY <3>a, <3>c, <4>3, <6>0b
            <6>3. r2 # r => AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2) /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              BY ONLY <3>c, <4>3, <6>1 DEF AllocPipePos, PinPipePos
            <6>4. AllocPipePos(pipe2, r) = Positions(e, c) /\ PinPipePos(pipe2, r) = {}
              <7>1. pipe2[Len(pipe) + 1].at = e /\ pipe2[Len(pipe) + 1].n = c BY ONLY <3>a, <3>c, <4>3
              <7> QED BY ONLY <6>2, <7>1 DEF AllocPipePos, PinPipePos
            <6> QED BY ONLY <6>3, <6>4
          <5> QED BY ONLY <4>0, <4>3, <5>4, <5>5
        <4> QED BY ONLY <3>a, <4>2, <4>3
      <3>1. SchedTypeInvAt(s1, pp, xx, sqq, <<>>, hh)
        <4>1. e \in 0..MaxT /\ e + c \in 0..MaxT /\ ss.avail - c - Cardinality(ordered) \in Nat
              /\ s1.held \in Seq(AllReqs)
          <5>1. ss.held \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType
          <5>2. e > 0 => s1.held = Append(Append(ss.held, pinQ), alQ) BY ONLY <3>s5, <3>a, <5>1, ConcatPair
          <5>3. s1.held \in Seq(AllReqs) BY ONLY <3>s5, <3>a, <5>1, <5>2, AppendProperties
          <5> QED BY ONLY <1>0, <3>a, <5>3, r \in Req, ReqProp, MaxTProp DEF SchedTypeInvAt, SchedCapType
        <4>2. SchedPosType(s1) BY ONLY <1>0, <3>s1, <4>1, r \in Req DEF SchedTypeInvAt, SchedPosType
        <4>3. SchedRunType(s1) BY ONLY <1>0, <3>s2, r \in Req DEF SchedTypeInvAt, SchedRunType
        <4>4. SchedCacheType(s1) BY ONLY <1>0, <3>s3, <3>c, r \in Req DEF SchedTypeInvAt, SchedCacheType
        <4>5. SchedCapType(s1) BY ONLY <1>0, <3>s4, <4>1 DEF SchedTypeInvAt, SchedCapType
        <4>6. SchedCtrlType(s1) BY ONLY <1>0, <3>s5, <4>1 DEF SchedTypeInvAt, SchedCtrlType
        <4>7. QueueType(s1, pp, xx, sqq, <<>>) BY ONLY <1>0, <3>s5, <3>a, <3>c DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7 DEF SchedTypeInvAt
      <3>1b. StampInvAt(s1, pp, xx, sqq) /\ ObsInvAt(s1, hh)
             /\ OutInvAt(s1, pp, sqq, <<>>) /\ StoreInvAt(s1, pp, sqq, <<>>, hh)
        <4>1. StampInvAt(s1, pp, xx, sqq)
          <5>0. StampInvAt(ss, pp, xx, sqq) BY ONLY <1>0, Zenon
          <5>1. \A q \in Elems(s1.held) : q.t \in Stamped => q \in Elems(ss.held)
            BY ONLY <3>a, <3>c DEF Stamped
          <5> QED BY ONLY <5>0, <5>1, <3>s5 DEF StampInvAt
        <4>2. ObsInvAt(s1, hh) BY ONLY <1>0, <3>s4, <3>s5 DEF ObsInvAt
        <4>3. OutInvAt(s1, pp, sqq, <<>>) BY ONLY <1>0, <3>s5, Zenon DEF OutInvAt
        <4>4. StoreInvAt(s1, pp, sqq, <<>>, hh)
          <5>1. \A i \in 1..Len(pipe2) :
                  pipe2[i].t = "store" /\ pipe2[i].again =>
                     /\ hh.storeAt[pipe2[i].k] # <<>>
                     /\ (pp.hstores > hh.storeAt[pipe2[i].k][1]
                         \/ (hh.storeAt[pipe2[i].k][2] = 0 /\ pp.hfree > 0))
                     /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe2[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k
            <6>0. \A i \in 1..Len(pipe) :
                    pipe[i].t = "store" /\ pipe[i].again =>
                       /\ hh.storeAt[pipe[i].k] # <<>>
                       /\ (pp.hstores > hh.storeAt[pipe[i].k][1]
                           \/ (hh.storeAt[pipe[i].k][2] = 0 /\ pp.hfree > 0))
                       /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe[i].k
                       /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
              BY ONLY <1>0, Zenon DEF StoreInvAt, pipe
            <6> QED BY ONLY <6>0, <3>a, <3>c
          <5> QED BY ONLY <1>0, <3>s3, <5>1, Zenon DEF StoreInvAt, pipe2
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>2. OwnerInvAt(s1, pp, xx, sqq, <<>>)
        <4>0. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"commit", "detach"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
          BY ONLY <3>a, <3>c
        <4>1. \A r2 \in Req : PipeAllocValid(pp, pipe2, r2) /\ CommitUnique(pp, xx, pipe2, r2)
          <5>0. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, xx, pipe, r2)
            BY ONLY <1>0, Zenon DEF OwnerInvAt, pipe
          <5>1. PipeAllocValid(pp, pipe2, r)
            <6>1. \A j \in 1..Len(pipe) : ~(pipe[j].t \in {"alloc", "pin"} /\ pipe[j].r = r)
              BY ONLY <3>b DEF HasReq, Elems
            <6>2. Positions(e, c) \cap Positions(0, e) = {}
                  /\ (\A pos \in Positions(e, c) : pp.pos[r][pos] = None)
                  /\ (e > 0 => \A pos \in Positions(0, e) : pp.pos[r][pos] = None)
              <7>1. Positions(e, c) \cap Positions(0, e) = {}
                    /\ Positions(e, c) \subseteq Pos /\ (e > 0 => Positions(0, e) \subseteq Pos)
                BY ONLY <3>a, r \in Req, ReqProp, MaxTProp, PositionsProp DEF Positions
              <7> QED BY ONLY <3>b, <7>1
            <6>3. CASE e > 0
              <7>1. \A i \in 1..Len(pipe2) : pipe2[i].t = "alloc" /\ pipe2[i].r = r => i = Len(pipe) + 2
                BY ONLY <3>a, <3>c, <6>1, <6>3
              <7>2. \A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => i = Len(pipe) + 1
                BY ONLY <3>a, <3>c, <6>1, <6>3
              <7> QED BY ONLY <3>a, <3>c, <6>2, <6>3, <7>1, <7>2 DEF PipeAllocValid, HasReq
            <6>4. CASE e = 0
              <7>1. \A i \in 1..Len(pipe2) : pipe2[i].t = "alloc" /\ pipe2[i].r = r => i = Len(pipe) + 1
                BY ONLY <3>a, <3>c, <6>1, <6>4
              <7>2. \A i \in 1..Len(pipe2) : ~(pipe2[i].t = "pin" /\ pipe2[i].r = r)
                BY ONLY <3>a, <3>c, <6>1, <6>4
              <7> QED BY ONLY <3>a, <3>c, <6>2, <6>4, <7>1, <7>2 DEF PipeAllocValid, HasReq
            <6> QED BY ONLY <3>a, <6>3, <6>4
          <5>2. \A r2 \in Req : r2 # r => PipeAllocValid(pp, pipe2, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, r2 # r PROVE PipeAllocValid(pp, pipe2, r2) OBVIOUS
            <6>1. PipeAllocValid(pp, pipe, r2) BY ONLY <5>0, r2 \in Req
            <6>2. \A j \in 1..Len(pipe2) : pipe2[j].t \in {"alloc", "pin"} /\ pipe2[j].r = r2 => j \in 1..Len(pipe) /\ pipe2[j] = pipe[j]
              BY ONLY <3>a, <3>c, r2 # r
            <6> QED BY ONLY <6>1, <6>2 DEF PipeAllocValid, HasReq
          <5>3. \A r2 \in Req : CommitUnique(pp, xx, pipe2, r2)
            BY ONLY <5>0, <4>0, <3>a, <3>c DEF CommitUnique
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4>2. ReqAdmInv(s1, pp, xx, pipe2, <<>>, r)
          <5>1. CountAllocPinAns(<<>>, r) = 0 BY ONLY SumSeqEmpty, Isa DEF CountAllocPinAns
          <5>2. AllocAnsPos(<<>>, r) = {} /\ PinAnsPos(<<>>, r) = {}
                /\ PinAnsFullPos(<<>>, r) = {} /\ FullAnsPos(<<>>, r) = {}
            BY ONLY EmptySeq DEF AllocAnsPos, PinAnsPos, PinAnsFullPos, FullAnsPos
          <5>3a. s1.det[r] = FALSE /\ s1.comp[r] = 0 /\ s1.shr[r] = 0 /\ ~s1.infl[r]
                 /\ s1.exp[r] = e /\ s1.hit[r] = 0 /\ s1.asked[r] = e + c /\ s1.know[r] = {}
            BY ONLY <1>0, <1>2, <3>s1, <3>s2, <3>b, r \in Req DEF SchedTypeInvAt, SchedPosType, SchedRunType
          <5>3b. s1.pend[r] = CountAllocPinReq(pipe2, r) + CountAllocPinAns(<<>>, r)
            BY ONLY <1>0, <3>s2, <3>d, <5>1, r \in Req DEF SchedTypeInvAt, SchedRunType
          <5>3. s1.det[r] = FALSE /\ s1.comp[r] = 0 /\ s1.shr[r] = 0 /\ ~s1.infl[r]
                /\ s1.exp[r] = e /\ s1.hit[r] = 0 /\ s1.asked[r] = e + c /\ s1.know[r] = {}
                /\ s1.pend[r] = CountAllocPinReq(pipe2, r) + CountAllocPinAns(<<>>, r)
            BY ONLY <5>3a, <5>3b
          <5>4. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
                /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = e)
                /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                       \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j)
            BY ONLY <3>a, <3>b, <3>c DEF HasReq, Elems
          <5>5. /\ s1.know[r] \subseteq 0..(s1.asked[r] - 1)
                /\ AllocPipePos(pipe2, r) \subseteq 0..(s1.asked[r] - 1)
                /\ PinPipePos(pipe2, r) \subseteq 0..(s1.asked[r] - 1)
                /\ (\A i \in s1.exp[r]..(s1.asked[r] - 1) : i \in s1.know[r] \cup AllocPipePos(pipe2, r) \cup AllocAnsPos(<<>>, r))
                /\ (s1.hit[r]..(s1.exp[r] - 1)) \cap (AllocPipePos(pipe2, r) \cup AllocAnsPos(<<>>, r)) = {}
            BY ONLY <3>a, <3>d, <5>2, <5>3 DEF Positions
          <5>5b. /\ s1.exp[r] <= Prompt[r] - 1 /\ s1.hit[r] <= s1.exp[r]
                 /\ s1.asked[r] >= s1.exp[r] + 1 /\ s1.asked[r] <= Total[r]
                 /\ s1.know[r] \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                     \cup AllocAnsPos(<<>>, r) \cup PinAnsFullPos(<<>>, r)) = {}
                 /\ AllocAnsPos(<<>>, r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                               \cup PinAnsFullPos(<<>>, r)) = {}
                 /\ PinAnsFullPos(<<>>, r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)) = {}
                 /\ (\A i \in 0..(s1.hit[r] - 1) : i \in s1.know[r])
                 /\ (\A i \in s1.hit[r]..(s1.exp[r] - 1) : i \notin s1.know[r])
            <6>1. s1.exp[r] <= Prompt[r] - 1 /\ s1.hit[r] <= s1.exp[r]
                  /\ s1.asked[r] >= s1.exp[r] + 1 /\ s1.asked[r] <= Total[r]
              BY ONLY <3>a, <5>3, r \in Req, ReqProp, MaxTProp
            <6>2. /\ s1.know[r] \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                      \cup AllocAnsPos(<<>>, r) \cup PinAnsFullPos(<<>>, r)) = {}
                  /\ AllocAnsPos(<<>>, r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                                \cup PinAnsFullPos(<<>>, r)) = {}
                  /\ PinAnsFullPos(<<>>, r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)) = {}
                  /\ (\A i \in 0..(s1.hit[r] - 1) : i \in s1.know[r])
                  /\ (\A i \in s1.hit[r]..(s1.exp[r] - 1) : i \notin s1.know[r])
              BY ONLY <5>2, <5>3
            <6> QED BY ONLY <6>1, <6>2
          <5>6. \A i \in Pos :
                  CASE i \in s1.know[r] ->
                         IF i < s1.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                    [] i \in AllocAnsPos(<<>>, r) -> pp.pos[r][i] = Priv
                    [] i \in PinAnsPos(<<>>, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                    [] OTHER -> pp.pos[r][i] = None
            BY ONLY <3>b, <5>2, <5>3
          <5> QED BY ONLY <5>2, <5>3, <5>4, <5>5, <5>5b, <5>6, EmptySeq, ElemsEmpty DEF ReqAdmInv
        <4>3. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"wait", "done"}
                       PROVE  ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
          <5>0a. r2 # r /\ ss.st[r2] \in {"wait", "done"}
            BY ONLY <1>0, <3>s1, r \in Req, r2 \in Req, s1.st[r2] \in {"wait", "done"} DEF SchedTypeInvAt, SchedPosType
          <5>0b. ReqIdleInv(ss, pp, xx, pipe, <<>>, r2) BY ONLY <1>0, <5>0a, r2 \in Req, Zenon DEF OwnerInvAt, pipe
          <5>0. r2 # r /\ ReqIdleInv(ss, pp, xx, pipe, <<>>, r2)
                /\ s1.comp[r2] = ss.comp[r2] /\ s1.asked[r2] = ss.asked[r2] /\ s1.exp[r2] = ss.exp[r2]
                /\ s1.hit[r2] = ss.hit[r2] /\ s1.shr[r2] = ss.shr[r2] /\ s1.know[r2] = ss.know[r2]
                /\ s1.infl[r2] = ss.infl[r2] /\ s1.pend[r2] = ss.pend[r2] /\ s1.det[r2] = ss.det[r2]
            BY ONLY <1>0, <3>s1, <3>s2, <5>0a, <5>0b, r \in Req, r2 \in Req DEF SchedTypeInvAt, SchedPosType, SchedRunType
          <5>1. CASE ~ss.det[r2]
            <6>0. ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r2)
              BY ONLY <5>0, <5>1, Zenon DEF ReqIdleInv
            <6>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : HasReq(q, r2)
              BY ONLY <6>0, <3>a, <3>c, <3>d, <5>0, r2 \in Req
            <6> QED BY ONLY <5>0, <5>1, <6>1, Zenon DEF ReqIdleInv
          <5>2. CASE ss.det[r2]
            <6>0. DetachLoc(pp, xx, pipe, <<>>, r2) /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
              BY ONLY <5>0, <5>2, Zenon DEF ReqIdleInv
            <6>0b. \A j \in (Len(pipe) + 1)..Len(pipe2) : ~HasReq(pipe2[j], r2) /\ pipe2[j].t # "detach"
              BY ONLY <3>a, <3>c, <3>d, <5>0, r2 \in Req
            <6>0c. Len(pipe) \in Nat /\ Len(pipe2) \in Nat /\ Len(pipe2) >= Len(pipe)
                   /\ (\A j \in 1..Len(pipe) : pipe2[j] = pipe[j])
                   /\ (\A q \in Elems(pipe2) : q \notin Elems(pipe) => ~HasReq(q, r2) /\ q.t # "detach" /\ ~(q.t = "pin" /\ q.r = r2))
              BY ONLY <3>a, <3>c, <3>d, <5>0, r2 \in Req
            <6>1. DetachLoc(pp, xx, pipe2, <<>>, r2) /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2)
              BY ONLY <6>0, <6>0b, <6>0c DEF DetachLoc
            <6> QED BY ONLY <5>0, <5>2, <6>1, Zenon DEF ReqIdleInv
          <5> QED BY ONLY <5>1, <5>2
        <4>4. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2)
          <5>1. \A r2 \in Req : r2 # r /\ s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, r2 # r, s1.st[r2] = "adm"
                         PROVE  ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
            <6>0a. ss.st[r2] = "adm" BY ONLY <1>0, <3>s1, r \in Req, r2 \in Req, r2 # r, s1.st[r2] = "adm" DEF SchedTypeInvAt, SchedPosType
            <6>0b. ReqAdmInv(ss, pp, xx, pipe, <<>>, r2) BY ONLY <1>0, <6>0a, r2 \in Req, Zenon DEF OwnerInvAt, pipe
            <6>0. ReqAdmInv(ss, pp, xx, pipe, <<>>, r2)
                  /\ s1.comp[r2] = ss.comp[r2] /\ s1.asked[r2] = ss.asked[r2] /\ s1.exp[r2] = ss.exp[r2]
                  /\ s1.hit[r2] = ss.hit[r2] /\ s1.shr[r2] = ss.shr[r2] /\ s1.know[r2] = ss.know[r2]
                  /\ s1.infl[r2] = ss.infl[r2] /\ s1.pend[r2] = ss.pend[r2] /\ s1.det[r2] = ss.det[r2]
              BY ONLY <1>0, <3>s1, <3>s2, <6>0b, r \in Req, r2 \in Req, r2 # r DEF SchedTypeInvAt, SchedPosType, SchedRunType
            <6>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                  /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 => pipe2[i].n = ss.exp[r2])
                  /\ ((\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2))
                  /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2) =>
                         (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2)
                         /\ (\A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r2 => i < j))
              <7>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                    /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 => pipe[i].n = ss.exp[r2])
                    /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2) =>
                           \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 /\ pipe[j].t = "alloc" /\ pipe[j].r = r2 => i < j)
                BY ONLY <6>0, Zenon DEF ReqAdmInv
              <7> QED BY ONLY <7>0, <4>0, <3>a, <3>c, r2 # r
            <6> QED BY ONLY <6>0, <6>1, <3>d, r2 \in Req, r2 # r, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <4>2, <5>1
        <4>5. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, pipe2, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"run", "drop"}
                       PROVE  ReqRunInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
          <5>0a. r2 # r /\ ss.st[r2] \in {"run", "drop"}
            BY ONLY <1>0, <3>s1, r \in Req, r2 \in Req, s1.st[r2] \in {"run", "drop"} DEF SchedTypeInvAt, SchedPosType
          <5>0b. ReqRunInv(ss, pp, xx, pipe, <<>>, r2) BY ONLY <1>0, <5>0a, r2 \in Req, Zenon DEF OwnerInvAt, pipe
          <5>0. r2 # r /\ ReqRunInv(ss, pp, xx, pipe, <<>>, r2)
                /\ s1.comp[r2] = ss.comp[r2] /\ s1.asked[r2] = ss.asked[r2] /\ s1.shr[r2] = ss.shr[r2]
                /\ s1.know[r2] = ss.know[r2] /\ s1.det[r2] = ss.det[r2]
            BY ONLY <1>0, <3>s1, <3>s2, <5>0a, <5>0b, r \in Req, r2 \in Req DEF SchedTypeInvAt, SchedPosType, SchedRunType
          <5>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2)
                /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                /\ (\A q \in Elems(pipe2) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
            <6>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                  /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
                  /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                  /\ (\A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
              BY ONLY <5>0, Zenon DEF ReqRunInv
            <6> QED BY ONLY <6>0, <3>a, <3>c, <5>0
          <5> QED BY ONLY <5>0, <5>1, <3>d, r2 \in Req, Zenon DEF ReqRunInv
        <4>6. \A r2 \in xx.batch :
                s1.st[r2] \in {"run", "drop"} /\ s1.comp[r2] >= 1
                /\ (s1.comp[r2] - 1) \in s1.know[r2] /\ (s1.comp[r2] - 1) >= s1.shr[r2]
          <5>0. \A r2 \in xx.batch : ss.st[r2] \in {"run", "drop"} /\ ss.comp[r2] >= 1
                                     /\ (ss.comp[r2] - 1) \in ss.know[r2] /\ (ss.comp[r2] - 1) >= ss.shr[r2]
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5>1. xx.batch \subseteq Req BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
          <5> QED BY ONLY <1>0, <5>0, <5>1, <1>2, <3>s1, r \in Req DEF SchedTypeInvAt, SchedPosType
        <4> QED BY ONLY <1>0, <3>s1, <3>s2, <4>1, <4>3, <4>4, <4>5, <4>6, Zenon DEF OwnerInvAt, pipe2
      <3>3. StaleChooseAt(s1, pp, sqq, hh)
        <4>1. \* Key cardinality inequality: dropping `pins` from `vOrd` removes at most `|ordered|` evictable keys!
              Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
              <= Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) + Cardinality(ordered)
          <5>1. (Elems(ss.vOrd) \cap Evictable(pp)) \cap pins \subseteq ordered
            <6> SUFFICES ASSUME NEW k \in Elems(ss.vOrd) \cap Evictable(pp), k \in pins
                         PROVE  k \in ordered OBVIOUS
            <6>1. k \in Keys /\ pp.pins[k] = {} BY ONLY <1>0, k \in Elems(ss.vOrd) \cap Evictable(pp) DEF Evictable, SchedTypeInvAt, PoolType
            <6>2. \A r2 \in ss.vPin[k] : r2 \in pp.pins[k]
              <7>0. \A k0 \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k0] : r2 \in pp.pins[k0]
                BY ONLY <1>0, Zenon DEF StaleChooseAt
              <7> QED BY ONLY <7>0, k \in Elems(ss.vOrd) \cap Evictable(pp)
            <6>3. ss.vPin[k] = {} BY ONLY <6>1, <6>2
            <6> QED BY ONLY <3>a, <6>1, <6>3, k \in pins
          <5>2. IsFiniteSet(Elems(ss.vOrd) \cap Evictable(pp))
            BY <1>0, ElemsSubset, FS_Subset DEF SchedTypeInvAt, SchedCacheType, PoolType, Evictable
          <5>3. (Elems(ss.vOrd) \cap Evictable(pp)) \ pins = Elems(s1.vOrd) \cap Evictable(pp)
            BY ONLY <3>c
          <5> QED BY ONLY <3>a, <5>1, <5>2, <5>3, CardDiffSubset
        <4>2. ss.stale =>
                s1.avail + SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
          <5> SUFFICES ASSUME ss.stale PROVE
                s1.avail + SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) OBVIOUS
          <5>1. ss.avail + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
            <6>0. (ss.stale /\ ss.avail > 0) =>
                    ss.avail + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
              BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
            <6>1. ss.avail \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType
            <6> QED BY ONLY <6>0, <6>1, ss.stale, <3>a
          <5>2. ss.avail \in Nat /\ pp.free \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, PoolType
          <5>3. Cardinality(Elems(ss.vOrd) \cap Evictable(pp)) \in Nat
                /\ Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) \in Nat
            <6>1. IsFiniteSet(Elems(ss.vOrd) \cap Evictable(pp)) /\ IsFiniteSet(Elems(s1.vOrd) \cap Evictable(pp))
              BY ONLY <1>0, <3>c, ElemsSubset, FS_Subset, SchedAssumptions DEF Sizes, SchedTypeInvAt, SchedCacheType, Evictable
            <6> QED BY ONLY <6>1, FS_CardinalityType
          <5> QED BY ONLY <3>s4, <3>a, <3>c, <4>1, <5>1, <5>2, <5>3
        <4>3. \A idx \in (Len(sqq) + 1)..Len(pipe2) :
                pipe2[idx].t = "alloc" /\ FreshAt(s1, hh, pipe2[idx].r) =>
                   SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
          <5> SUFFICES ASSUME NEW idx \in (Len(sqq) + 1)..Len(pipe2),
                              pipe2[idx].t = "alloc", FreshAt(s1, hh, pipe2[idx].r)
                       PROVE  SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                                 <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) OBVIOUS
          <5>0. pipe2[idx].r \in Req
            <6>1. idx \in 1..Len(pipe2) BY ONLY <1>0, <3>c, idx \in (Len(sqq) + 1)..Len(pipe2), LenProperties DEF SchedTypeInvAt, QueueType
            <6>2. pipe2[idx] \in AllReqs BY ONLY <3>c, <6>1, ElementOfSeq
            <6> QED BY ONLY <6>2, pipe2[idx].t = "alloc", AllReqsTag DEF AllocReqs
          <5>1. hh.fullAt[pipe2[idx].r] > 0 BY ONLY <1>0, FreshAt(s1, hh, pipe2[idx].r) DEF FreshAt, SchedTypeInvAt, HistStatType
          <5>2. ss.stale
            <6>0. (\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale BY ONLY <1>0, Zenon DEF StaleChooseAt
            <6> QED BY ONLY <6>0, <5>0, <5>1
          <5>3. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= SumSeq(pipe2, AllocN)
            <6>0. idx \in 0..Len(pipe2) BY ONLY <1>0, <3>c, idx \in (Len(sqq) + 1)..Len(pipe2), LenProperties DEF SchedTypeInvAt, QueueType
            <6>1. pipe2 \in Seq(AllReqs) BY ONLY <3>c
            <6>2. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>0, <6>1, AllocNNat, SubSeqPrefixLeSum, Isa
          <5>4. s1.avail \in Nat /\ SumSeq(pipe2, AllocN) \in Nat
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
                /\ pp.free \in Nat /\ Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) \in Nat
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs)
              BY ONLY <1>0, <3>c, idx \in (Len(sqq) + 1)..Len(pipe2), LenProperties, SubSeqProp DEF SchedTypeInvAt, QueueType
            <6>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
              <7>1. HIDE DEF AllocN, pipe2
              <7> QED BY ONLY <6>1, AllocNNat, SumSeqNat, Isa
            <6>3. IsFiniteSet(Elems(s1.vOrd) \cap Evictable(pp))
              BY ONLY <3>c, ElemsSubset, FS_Subset, SchedAssumptions DEF Sizes, Evictable
            <6>4. s1.avail \in Nat /\ pp.free \in Nat /\ Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) \in Nat
              BY ONLY <1>0, <3>1, <6>3, FS_CardinalityType DEF SchedTypeInvAt, SchedCapType, PoolType
            <6>5. SumSeq(pipe2, AllocN) \in Nat BY ONLY <3>a, <3>c
            <6> QED BY ONLY <6>2, <6>4, <6>5
          <5> QED BY ONLY <4>2, <5>2, <5>3, <5>4
        <4>4. \A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k]
          <5>0. \A k \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k] : r2 \in pp.pins[k]
            BY ONLY <1>0, Zenon DEF StaleChooseAt
          <5>1. Elems(s1.vOrd) \subseteq Keys BY ONLY <3>c, ElemsSubset
          <5> QED BY ONLY <5>0, <5>1, <3>s3, <3>c
        <4>5. \A qq \in Elems(pipe2) :
                qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                   qq.r \in s1.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s1.vOrd)
          <5>0. \A qq \in Elems(pipe) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in ss.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(ss.vOrd)
            BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
          <5>1. \A qq \in Elems(pipe) : qq.t = "pin" => \A j \in 0..(qq.n - 1) : KeyAt(qq.r, j) \in Keys
            <6> SUFFICES ASSUME NEW qq \in Elems(pipe), qq.t = "pin", NEW j \in 0..(qq.n - 1)
                         PROVE  KeyAt(qq.r, j) \in Keys OBVIOUS
            <6>1. qq \in PinReqs /\ qq.r \in Req /\ qq.n \in Nat
              BY ONLY <3>c, qq \in Elems(pipe), qq.t = "pin", ElemsSubset, AllReqsTag DEF PinReqs
            <6>2. PipeAllocValid(pp, pipe, qq.r) BY ONLY <1>0, <6>1, Zenon DEF OwnerInvAt, pipe
            <6>3. qq.n <= Prompt[qq.r] - 1 BY ONLY <6>1, <6>2, qq \in Elems(pipe), qq.t = "pin" DEF PipeAllocValid, Elems
            <6> QED BY ONLY <6>1, <6>3, j \in 0..(qq.n - 1), ReqProp, KeyAtProp
          <5> QED BY ONLY <5>0, <5>1, <3>s3, <3>a, <3>c
        <4>6. \A r2 \in Req : FreshAt(s1, hh, r2) <=> FreshAt(ss, hh, r2)
          BY ONLY <1>0, <1>2, <3>s1, r \in Req DEF FreshAt, SchedTypeInvAt, SchedPosType
        <4>7. /\ s1.vLive = pp.inst
              /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
              /\ Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
              /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
              /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
              /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
              /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
          <5>0. /\ ss.vLive = pp.inst
                /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
                /\ Elems(ss.vOrd) \subseteq ss.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k])
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale)
                /\ (\A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0)
            BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
          <5>1a1. \A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys)
            <6>0. \A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys) BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <3>a, <3>c
          <5>1a2. /\ s1.vLive = pp.inst
                  /\ Elems(s1.vOrd) \subseteq s1.vC
                  /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
            <6>0. ss.vLive = pp.inst /\ Elems(ss.vOrd) \subseteq ss.vC /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <3>s3, <3>c
          <5>1b. /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                 /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                 /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
            BY ONLY <5>0, <3>s4, Zenon
          <5>2a. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k]
            <6> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"wait", "done"}, NEW k \in Keys
                         PROVE  r2 \notin s1.vPin[k] OBVIOUS
            <6>0. \A r3 \in Req : ss.st[r3] \in {"wait", "done"} => \A k0 \in Keys : r3 \notin ss.vPin[k0]
              BY ONLY <5>0, Zenon
            <6>1. r2 # r /\ ss.st[r2] \in {"wait", "done"}
              BY ONLY <1>0, <3>s1, r \in Req, r2 \in Req, s1.st[r2] \in {"wait", "done"} DEF SchedTypeInvAt, SchedPosType
            <6> QED BY ONLY <6>0, <6>1, <3>s3, r2 \in Req, k \in Keys
          <5>2b. \A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0
            <6> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] = "adm", s1.exp[r2] \in s1.know[r2]
                         PROVE  hh.fullAt[r2] = 0 OBVIOUS
            <6>0. \A r3 \in Req : ss.st[r3] = "adm" /\ ss.exp[r3] \in ss.know[r3] => hh.fullAt[r3] = 0
              BY ONLY <5>0, Zenon
            <6>1. r2 # r /\ ss.st[r2] = "adm" /\ ss.exp[r2] = s1.exp[r2] /\ ss.know[r2] = s1.know[r2]
              BY ONLY <1>0, <3>s1, <3>b, r \in Req, r2 \in Req, s1.st[r2] = "adm", s1.exp[r2] \in s1.know[r2] DEF SchedTypeInvAt, SchedPosType
            <6> QED BY ONLY <6>0, <6>1, r2 \in Req, s1.exp[r2] \in s1.know[r2]
          <5> QED BY ONLY <5>1a1, <5>1a2, <5>1b, <5>2a, <5>2b, Zenon
        <4>8. \A idx \in 1..Len(sqq) :
                sqq[idx].t = "alloc" /\ FreshAt(s1, hh, sqq[idx].r) =>
                   LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                      <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                   /\ \A j \in 1..(idx - 1) :
                         sqq[j].t = "pin" =>
                            \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H)
          <5>0. \A idx \in 1..Len(sqq) :
                  sqq[idx].t = "alloc" /\ FreshAt(ss, hh, sqq[idx].r) =>
                     LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                        <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                     /\ \A j \in 1..(idx - 1) :
                           sqq[j].t = "pin" =>
                              \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H)
            BY ONLY <1>0, Zenon DEF StaleChooseAt
          <5>1. \A idx \in 1..Len(sqq) : sqq[idx].t = "alloc" => sqq[idx].r \in Req
            <6>1. sqq \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, QueueType
            <6>2. \A idx \in 1..Len(sqq) : sqq[idx] \in AllReqs BY ONLY <6>1, ElementOfSeq
            <6> QED BY ONLY <6>2, AllReqsTag DEF AllocReqs
          <5> QED BY ONLY <5>0, <5>1, <4>6
        <4> QED BY ONLY <3>s4, <3>c, <4>2, <4>3, <4>4, <4>5, <4>7, <4>8, Zenon DEF StaleChooseAt, pipe2
      <3> QED BY ONLY <1>0, <3>0, <3>s3, <3>s4, <3>1, <3>1b, <3>2, <3>3 DEF SchedChooseInvAt
    <2> QED BY <2>1, <2>2
  <1>3. CASE ss.st[r] = "adm" /\ ss.pend[r] = 0 /\ ~Admitted(ss, r)
    \* Round 2 admission: fill `ss.hit[r]..(ss.exp[r] - 1)` with `Alloc(r, ss.hit[r], gap)`.
    <2> DEFINE gap == ss.exp[r] - ss.hit[r]
               fits == ss.avail >= gap
               alQ == Alloc(r, ss.hit[r], gap)
               s1 == [ss EXCEPT !.held = Append(@, alQ), !.pend[r] = 1, !.exp[r] = ss.hit[r], !.avail = @ - gap]
               pipe == sqq \o ss.held
               pipe2 == sqq \o s1.held
    <2>1. CASE ~fits BY <1>3, <2>1 DEF AdmitOne
    <2>2. CASE fits
      <3>0. AdmitOne(ss, r)[1] = s1
        BY ONLY <1>3, <2>2 DEF AdmitOne
      <3>s1. s1.st = ss.st /\ s1.comp = ss.comp /\ s1.asked = ss.asked
             /\ s1.exp = [ss.exp EXCEPT ![r] = ss.hit[r]] /\ s1.hit = ss.hit
             /\ s1.shr = ss.shr /\ s1.know = ss.know /\ SchedPosShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
      <3>s2. s1.infl = ss.infl /\ s1.short = ss.short /\ s1.pend = [ss.pend EXCEPT ![r] = 1]
             /\ s1.adm = ss.adm /\ s1.det = ss.det /\ SchedRunShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
      <3>s3. s1.vC = ss.vC /\ s1.vPin = ss.vPin /\ s1.vOrd = ss.vOrd /\ s1.vInst = ss.vInst
             /\ s1.vLive = ss.vLive /\ s1.vH = ss.vH /\ s1.refused = ss.refused /\ s1.stores = ss.stores
             /\ SchedCacheShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
      <3>s4. s1.wA = ss.wA /\ s1.wE = ss.wE /\ s1.wH = ss.wH
             /\ s1.avail = ss.avail - gap /\ s1.seen = ss.seen /\ s1.stale = ss.stale /\ SchedCapShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
      <3>s5. s1.held = Append(ss.held, alQ) /\ s1.out = ss.out /\ s1.preempts = ss.preempts
             /\ s1.sched = ss.sched /\ s1.idle = ss.idle /\ SchedCtrlShape(s1)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
      <3>h0. HIDE DEF s1
      <3>a. /\ ReqAdmInv(ss, pp, xx, pipe, <<>>, r)
            /\ CountAllocPinReq(pipe, r) = 0
            /\ ~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r
            /\ AllocPipePos(pipe, r) = {} /\ PinPipePos(pipe, r) = {}
            /\ ss.hit[r] < ss.exp[r] /\ gap \in Nat /\ gap >= 1 /\ ss.avail >= 1
            /\ ss.hit[r] + gap <= Total[r]
            /\ alQ \in AllocReqs /\ alQ \in AllReqs /\ alQ.t = "alloc" /\ alQ.r = r
            /\ alQ.at = ss.hit[r] /\ alQ.n = gap /\ AllocN(alQ) = gap /\ Positions(ss.hit[r], gap) \subseteq Pos
            /\ \A pos \in Positions(ss.hit[r], gap) : pp.pos[r][pos] = None /\ pos \notin ss.know[r]
        <4>1. ReqAdmInv(ss, pp, xx, pipe, <<>>, r) BY ONLY <1>0, <1>3, r \in Req, Zenon DEF OwnerInvAt, pipe
        <4>1b. /\ ss.exp[r] <= Prompt[r] - 1 /\ ss.hit[r] <= ss.exp[r]
               /\ ss.asked[r] >= ss.exp[r] + 1 /\ ss.asked[r] <= Total[r]
               /\ ss.pend[r] = CountAllocPinReq(pipe, r) + CountAllocPinAns(<<>>, r)
               /\ (\A i \in 0..(ss.hit[r] - 1) : i \in ss.know[r])
               /\ ((~\E c \in Elems(<<>>) : c.t = "full" /\ c.q.r = r) =>
                      \A i \in ss.exp[r]..(ss.asked[r] - 1) : i \in ss.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(<<>>, r))
               /\ (\A i \in ss.hit[r]..(ss.exp[r] - 1) : i \notin ss.know[r])
               /\ \A i \in Pos :
                     CASE i \in ss.know[r] ->
                            IF i < ss.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
                       [] i \in AllocAnsPos(<<>>, r) -> pp.pos[r][i] = Priv
                       [] i \in PinAnsPos(<<>>, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
                       [] OTHER -> pp.pos[r][i] = None
          BY ONLY <4>1, Zenon DEF ReqAdmInv
        <4>2. CountAllocPinAns(<<>>, r) = 0 BY ONLY SumSeqEmpty, Isa DEF CountAllocPinAns
        <4>3. CountAllocPinReq(pipe, r) = 0
          <5>1. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
          <5> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
          <5>2. \A y \in AllReqs : F(y) \in Nat BY DEF F
          <5>3. SumSeq(pipe, F) \in Nat
            <6>1. HIDE DEF F, pipe
            <6> QED BY ONLY <5>1, <5>2, SumSeqNat, Isa
          <5>4. CountAllocPinReq(pipe, r) \in Nat BY ONLY <5>3, Isa DEF CountAllocPinReq, F
          <5> QED BY ONLY <1>3, <4>1b, <4>2, <5>4
        <4>4. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
        <4>5. (~\E i \in 1..Len(pipe) : pipe[i].t \in {"alloc", "pin"} /\ pipe[i].r = r)
              /\ AllocPipePos(pipe, r) = {} /\ PinPipePos(pipe, r) = {}
          BY ONLY <4>3, <4>4, r \in Req, CountAllocPinReqZero
        <4>6. AllocAnsPos(<<>>, r) = {} /\ PinAnsPos(<<>>, r) = {}
          BY ONLY EmptySeq DEF AllocAnsPos, PinAnsPos
        <4>7. ss.hit[r] < ss.exp[r]
          <5> SUFFICES ASSUME ~(ss.hit[r] < ss.exp[r]) PROVE FALSE OBVIOUS
          <5>0. ss.hit[r] \in 0..MaxT /\ ss.exp[r] \in 0..MaxT /\ ss.asked[r] \in 0..MaxT
            BY ONLY <1>0, r \in Req DEF SchedTypeInvAt, SchedPosType
          <5>1. ss.hit[r] = ss.exp[r] BY ONLY <5>0, <4>1b, ~(ss.hit[r] < ss.exp[r]), MaxTProp
          <5>1b. \A i \in ss.exp[r]..(ss.asked[r] - 1) : i \in ss.know[r]
            BY ONLY <4>1b, <4>5, <4>6, ElemsEmpty
          <5>2. \A i \in 0..(ss.asked[r] - 1) : i \in ss.know[r]
            BY ONLY <5>0, <4>1b, <5>1, <5>1b, MaxTProp
          <5> QED BY ONLY <1>3, <5>2 DEF Admitted
        <4>8. gap \in Nat /\ gap >= 1 /\ ss.hit[r] + gap = ss.exp[r] /\ ss.exp[r] < Total[r] /\ ss.hit[r] + gap <= Total[r]
          BY ONLY <1>0, <4>1b, <4>7, r \in Req, ReqProp, MaxTProp DEF SchedTypeInvAt, SchedPosType
        <4>9. Positions(ss.hit[r], gap) \subseteq Pos
              /\ \A pos \in Positions(ss.hit[r], gap) : pp.pos[r][pos] = None /\ pos \notin ss.know[r]
          <5>0. ss.hit[r] \in Nat /\ ss.hit[r] + gap <= MaxT
            BY ONLY <1>0, <4>8, r \in Req, ReqProp, MaxTProp DEF SchedTypeInvAt, SchedPosType
          <5>1. Positions(ss.hit[r], gap) \subseteq Pos
            BY ONLY <4>8, <5>0, PositionsProp
          <5>2. \A pos \in Positions(ss.hit[r], gap) : pos \in ss.hit[r]..(ss.exp[r] - 1)
            BY ONLY <1>0, <4>8, r \in Req, MaxTProp DEF Positions, SchedTypeInvAt, SchedPosType
          <5> QED BY ONLY <4>1b, <4>6, <5>1, <5>2
        <4>10. ss.avail >= 1 BY ONLY <1>0, <2>2, <4>8 DEF SchedTypeInvAt, SchedCapType
        <4>11. alQ \in AllocReqs /\ alQ \in AllReqs /\ alQ.t = "alloc" /\ alQ.r = r
               /\ alQ.at = ss.hit[r] /\ alQ.n = gap /\ AllocN(alQ) = gap
          BY ONLY <1>0, <4>8, r \in Req, ReqProp, MaxTProp DEF Alloc, AllocReqs, AllReqs, AllocN, SchedTypeInvAt, SchedPosType
        <4> QED BY ONLY <4>1, <4>3, <4>5, <4>7, <4>8, <4>9, <4>10, <4>11
      <3>b. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe2 = Append(pipe, alQ)
            /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
            /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = alQ
            /\ Elems(pipe2) = Elems(pipe) \cup {alQ} /\ Elems(s1.held) = Elems(ss.held) \cup {alQ}
            /\ SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN) + gap /\ SumSeq(pipe, AllocN) \in Nat
            /\ LastVictims(pp.inst, pipe2) = s1.vInst
            /\ (\A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m))
            /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
        <4>0. LastVictims(pp.inst, pipe) = ss.vInst /\ (\A i \in 2..Len(ss.held) : ss.held[i].t # "victims")
          BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
        <4>1. sqq \in Seq(AllReqs) /\ ss.held \in Seq(AllReqs) /\ s1.held = Append(ss.held, alQ) /\ pipe \in Seq(AllReqs)
          BY ONLY <1>0, <3>s5, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
        <4>2. pipe2 = Append(pipe, alQ) BY ONLY <3>a, <4>1, ConcatAppendAssoc DEF pipe, pipe2
        <4>2b. pipe2 \in Seq(AllReqs) /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
               /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i]) /\ pipe2[Len(pipe) + 1] = alQ
               /\ Elems(pipe2) = Elems(pipe) \cup {alQ} /\ Elems(s1.held) = Elems(ss.held) \cup {alQ}
          BY ONLY <3>a, <4>1, <4>2, AppendProperties, LenProperties, ElemsAppend
        <4>3. SumSeq(Append(pipe, alQ), AllocN) = SumSeq(pipe, AllocN) + AllocN(alQ)
              /\ SumSeq(pipe, AllocN) \in Nat
          <5>0a. pipe \in Seq(AllReqs) BY ONLY <4>1
          <5>0b. alQ \in AllReqs BY ONLY <3>a
          <5>1. HIDE DEF AllocN, pipe, alQ
          <5> QED BY ONLY <5>0a, <5>0b, AllocNNat, SumSeqAppend, SumSeqNat, Isa
        <4>4. SumSeq(pipe2, AllocN) = SumSeq(pipe, AllocN) + gap
          BY ONLY <3>a, <4>2, <4>3, Isa
        <4>5. LastVictims(pp.inst, pipe2) = s1.vInst
              /\ (\A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m))
              /\ (\A i \in 2..Len(s1.held) : s1.held[i].t # "victims")
          <5>1. LastVictims(pp.inst, pipe2) = s1.vInst BY ONLY <4>0, <3>s3, <3>a, <4>1, <4>2, LastVictimsAppend
          <5>2. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m) BY ONLY <3>a, <4>1, <4>2, SubSeqAppendPrefix
          <5>3. \A i \in 2..Len(s1.held) : s1.held[i].t # "victims"
            <6>1. Len(ss.held) \in Nat /\ Len(s1.held) = Len(ss.held) + 1
                  /\ (\A i \in 1..Len(ss.held) : s1.held[i] = ss.held[i])
                  /\ s1.held[Len(ss.held) + 1] = alQ
              BY ONLY <3>a, <4>1, AppendProperties, LenProperties
            <6> QED BY ONLY <4>0, <3>a, <6>1
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4> QED BY ONLY <4>1, <4>2, <4>2b, <4>3, <4>4, <4>5
      <3>c. \A r2 \in Req :
              /\ End(s1, r2) = End(ss, r2)
              /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              /\ (r2 # r => ~HasReq(alQ, r2) /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                            /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
              /\ AllocPipePos(pipe2, r) = Positions(ss.hit[r], gap)
              /\ CountAllocPinReq(pipe2, r) = 1
        <4> SUFFICES ASSUME NEW r2 \in Req PROVE
              /\ End(s1, r2) = End(ss, r2)
              /\ PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              /\ (r2 # r => ~HasReq(alQ, r2) /\ AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2)
                            /\ CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
              /\ AllocPipePos(pipe2, r) = Positions(ss.hit[r], gap)
              /\ CountAllocPinReq(pipe2, r) = 1 OBVIOUS
        <4>0. End(s1, r2) = End(ss, r2) /\ (r2 # r => ~HasReq(alQ, r2))
          BY ONLY <3>s1, <3>a, EndCong, r2 \in Req DEF HasReq
        <4> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r2 THEN 1 ELSE 0
                   Fr(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
        <4>1. SumSeq(Append(pipe, alQ), F) = SumSeq(pipe, F) + F(alQ)
              /\ SumSeq(Append(pipe, alQ), Fr) = SumSeq(pipe, Fr) + Fr(alQ)
              /\ SumSeq(pipe, F) \in Nat
          <5>0a. pipe \in Seq(AllReqs) BY ONLY <3>b
          <5>0b. alQ \in AllReqs BY ONLY <3>a
          <5>1. \A y \in AllReqs : F(y) \in Nat BY DEF F
          <5>2. HIDE DEF F, Fr, pipe, alQ
          <5> QED BY ONLY <5>0a, <5>0b, <5>1, SumSeqAppend, SumSeqNat, Isa
        <4>2. (r2 # r => F(alQ) = 0) /\ Fr(alQ) = 1 BY ONLY <3>a DEF F, Fr
        <4>3. CountAllocPinReq(pipe2, r2) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r2) = SumSeq(pipe, F)
              /\ CountAllocPinReq(pipe2, r) = SumSeq(pipe2, Fr) /\ CountAllocPinReq(pipe, r) = SumSeq(pipe, Fr)
          BY ONLY Isa DEF CountAllocPinReq, F, Fr
        <4>4. (r2 # r => CountAllocPinReq(pipe2, r2) = CountAllocPinReq(pipe, r2))
              /\ CountAllocPinReq(pipe2, r) = 1
          BY ONLY <3>a, <3>b, <4>1, <4>2, <4>3, Isa
        <4>5. PinPipePos(pipe2, r2) = PinPipePos(pipe, r2)
              /\ (r2 # r => AllocPipePos(pipe2, r2) = AllocPipePos(pipe, r2))
              /\ AllocPipePos(pipe2, r) = Positions(ss.hit[r], gap)
          <5>0. HIDE DEF F, Fr
          <5>1. {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r2}
                = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r2}
                /\ (r2 # r => {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r2}
                              = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r2})
                /\ {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r} = {Len(pipe) + 1}
            BY ONLY <3>a, <3>b
          <5> QED BY ONLY <3>a, <3>b, <5>1 DEF AllocPipePos, PinPipePos
        <4> QED BY ONLY <4>0, <4>4, <4>5
      <3>1. SchedTypeInvAt(s1, pp, xx, sqq, <<>>, hh)
        <4>1. ss.avail - gap \in Nat BY ONLY <1>0, <2>2, <3>a DEF SchedTypeInvAt, SchedCapType
        <4>2. SchedPosType(s1) BY ONLY <1>0, <3>s1, r \in Req DEF SchedTypeInvAt, SchedPosType
        <4>3. SchedRunType(s1) BY ONLY <1>0, <3>s2, r \in Req DEF SchedTypeInvAt, SchedRunType
        <4>4. SchedCacheType(s1) BY ONLY <1>0, <3>s3 DEF SchedTypeInvAt, SchedCacheType
        <4>5. SchedCapType(s1) BY ONLY <1>0, <3>s4, <4>1 DEF SchedTypeInvAt, SchedCapType
        <4>6. SchedCtrlType(s1) BY ONLY <1>0, <3>s5, <3>a, AppendProperties DEF SchedTypeInvAt, SchedCtrlType
        <4>7. QueueType(s1, pp, xx, sqq, <<>>) BY ONLY <1>0, <3>s5, <3>a, <3>b DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <4>2, <4>3, <4>4, <4>5, <4>6, <4>7 DEF SchedTypeInvAt
      <3>1b. StampInvAt(s1, pp, xx, sqq) /\ ObsInvAt(s1, hh)
             /\ OutInvAt(s1, pp, sqq, <<>>) /\ StoreInvAt(s1, pp, sqq, <<>>, hh)
        <4>1. StampInvAt(s1, pp, xx, sqq)
          <5>0. StampInvAt(ss, pp, xx, sqq) BY ONLY <1>0, Zenon
          <5> QED BY ONLY <5>0, <3>s5, <3>a, <3>b DEF StampInvAt, Stamped
        <4>2. ObsInvAt(s1, hh) BY ONLY <1>0, <3>s4, <3>s5 DEF ObsInvAt
        <4>3. OutInvAt(s1, pp, sqq, <<>>) BY ONLY <1>0, <3>s5, Zenon DEF OutInvAt
        <4>4. StoreInvAt(s1, pp, sqq, <<>>, hh)
          <5>1. \A i \in 1..Len(pipe2) :
                  pipe2[i].t = "store" /\ pipe2[i].again =>
                     /\ hh.storeAt[pipe2[i].k] # <<>>
                     /\ (pp.hstores > hh.storeAt[pipe2[i].k][1]
                         \/ (hh.storeAt[pipe2[i].k][2] = 0 /\ pp.hfree > 0))
                     /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe2[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k
            <6>0. \A i \in 1..Len(pipe) :
                    pipe[i].t = "store" /\ pipe[i].again =>
                       /\ hh.storeAt[pipe[i].k] # <<>>
                       /\ (pp.hstores > hh.storeAt[pipe[i].k][1]
                           \/ (hh.storeAt[pipe[i].k][2] = 0 /\ pp.hfree > 0))
                       /\ ~\E j \in 1..Len(<<>>) : <<>>[j].t = "stored" /\ <<>>[j].q.k = pipe[i].k
                       /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
              BY ONLY <1>0, Zenon DEF StoreInvAt, pipe
            <6> QED BY ONLY <6>0, <3>a, <3>b
          <5> QED BY ONLY <1>0, <3>s3, <5>1, Zenon DEF StoreInvAt, pipe2
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4
      <3>2. OwnerInvAt(s1, pp, xx, sqq, <<>>)
        <4>0. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"pin", "commit", "detach"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
          BY ONLY <3>a, <3>b
        <4>1. \A r2 \in Req : PipeAllocValid(pp, pipe2, r2) /\ CommitUnique(pp, xx, pipe2, r2)
          <5>0. \A r2 \in Req : PipeAllocValid(pp, pipe, r2) /\ CommitUnique(pp, xx, pipe, r2)
            BY ONLY <1>0, Zenon DEF OwnerInvAt, pipe
          <5>1. PipeAllocValid(pp, pipe2, r)
            <6>1. \A i \in 1..Len(pipe2) :
                    pipe2[i].t \in {"alloc", "pin"} /\ pipe2[i].r = r => i = Len(pipe) + 1 /\ pipe2[i] = alQ
              BY ONLY <3>a, <3>b
            <6> QED BY ONLY <3>a, <3>b, <6>1 DEF PipeAllocValid, HasReq
          <5>2. \A r2 \in Req : r2 # r => PipeAllocValid(pp, pipe2, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, r2 # r PROVE PipeAllocValid(pp, pipe2, r2) OBVIOUS
            <6>1. PipeAllocValid(pp, pipe, r2) BY ONLY <5>0, r2 \in Req
            <6>2. \A j \in 1..Len(pipe2) : pipe2[j].t \in {"alloc", "pin"} /\ pipe2[j].r = r2 => j \in 1..Len(pipe) /\ pipe2[j] = pipe[j]
              BY ONLY <3>a, <3>b, r2 # r
            <6> QED BY ONLY <6>1, <6>2 DEF PipeAllocValid, HasReq
          <5>3. \A r2 \in Req : CommitUnique(pp, xx, pipe2, r2)
            BY ONLY <5>0, <4>0, <3>a, <3>b DEF CommitUnique
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4>2. ReqAdmInv(s1, pp, xx, pipe2, <<>>, r)
          <5>1. CountAllocPinAns(<<>>, r) = 0 BY ONLY SumSeqEmpty, Isa DEF CountAllocPinAns
          <5>2. AllocAnsPos(<<>>, r) = {} /\ PinAnsPos(<<>>, r) = {}
                /\ PinAnsFullPos(<<>>, r) = {} /\ FullAnsPos(<<>>, r) = {}
            BY ONLY EmptySeq DEF AllocAnsPos, PinAnsPos, PinAnsFullPos, FullAnsPos
          <5>2b. /\ ss.exp[r] <= Prompt[r] - 1 /\ ss.hit[r] <= ss.exp[r]
                 /\ ss.asked[r] >= ss.exp[r] + 1 /\ ss.asked[r] <= Total[r]
                 /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
                 /\ ((~\E c \in Elems(<<>>) : c.t = "full" /\ c.q.r = r) =>
                        \A i \in ss.exp[r]..(ss.asked[r] - 1) : i \in ss.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(<<>>, r))
            BY ONLY <3>a, Zenon DEF ReqAdmInv
          <5>3a. /\ s1.exp[r] = ss.hit[r] /\ s1.hit[r] = ss.hit[r] /\ s1.asked[r] = ss.asked[r]
                 /\ s1.know[r] = ss.know[r] /\ s1.det[r] = ss.det[r] /\ s1.comp[r] = ss.comp[r]
                 /\ s1.shr[r] = ss.shr[r] /\ s1.infl[r] = ss.infl[r]
                 /\ s1.pend[r] = CountAllocPinReq(pipe2, r) + CountAllocPinAns(<<>>, r)
            BY ONLY <1>0, <3>s1, <3>s2, <3>c, <5>1, r \in Req DEF SchedTypeInvAt, SchedPosType, SchedRunType
          <5>3b. /\ s1.exp[r] <= Prompt[r] - 1 /\ s1.hit[r] <= s1.exp[r]
                 /\ s1.asked[r] >= s1.exp[r] + 1 /\ s1.asked[r] <= Total[r]
                 /\ AllocPipePos(pipe2, r) \subseteq 0..(s1.asked[r] - 1)
                 /\ PinPipePos(pipe2, r) = {}
                 /\ ss.know[r] \cap AllocPipePos(pipe2, r) = {}
                 /\ (\A i \in s1.hit[r]..(s1.exp[r] - 1) : i \notin s1.know[r])
                 /\ (s1.hit[r]..(s1.exp[r] - 1)) \cap (AllocPipePos(pipe2, r) \cup AllocAnsPos(<<>>, r)) = {}
            <6>1. ss.hit[r] \in 0..MaxT /\ ss.exp[r] \in 0..MaxT /\ ss.asked[r] \in 0..MaxT
              BY ONLY <1>0, r \in Req DEF SchedTypeInvAt, SchedPosType
            <6>2. s1.exp[r] <= Prompt[r] - 1 /\ s1.hit[r] <= s1.exp[r]
                  /\ s1.asked[r] >= s1.exp[r] + 1 /\ s1.asked[r] <= Total[r]
              BY ONLY <5>3a, <3>a, <5>2b, <6>1, r \in Req, ReqProp, MaxTProp
            <6>3. AllocPipePos(pipe2, r) \subseteq 0..(s1.asked[r] - 1)
                  /\ PinPipePos(pipe2, r) = {}
                  /\ ss.know[r] \cap AllocPipePos(pipe2, r) = {}
                  /\ (\A i \in s1.hit[r]..(s1.exp[r] - 1) : i \notin s1.know[r])
                  /\ (s1.hit[r]..(s1.exp[r] - 1)) \cap (AllocPipePos(pipe2, r) \cup AllocAnsPos(<<>>, r)) = {}
              BY ONLY <5>3a, <3>a, <3>c, <5>2, <5>2b, <6>1, r \in Req, MaxTProp DEF Positions
            <6> QED BY ONLY <6>2, <6>3
          <5>3c. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r)
                 /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r)
                 /\ (~\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r)
                 /\ (\A i \in s1.exp[r]..(s1.asked[r] - 1) : i \in s1.know[r] \cup AllocPipePos(pipe2, r) \cup AllocAnsPos(<<>>, r))
            <6>1. ss.hit[r] \in 0..MaxT /\ ss.exp[r] \in 0..MaxT /\ ss.asked[r] \in 0..MaxT
              BY ONLY <1>0, r \in Req DEF SchedTypeInvAt, SchedPosType
            <6>2. \A i \in ss.exp[r]..(ss.asked[r] - 1) : i \in ss.know[r]
              BY ONLY <3>a, <5>2, <5>2b, ElemsEmpty
            <6>3. \A i \in ss.hit[r]..(ss.exp[r] - 1) : i \in AllocPipePos(pipe2, r)
              BY ONLY <3>a, <3>c, <6>1, r \in Req, MaxTProp DEF Positions
            <6> QED BY ONLY <5>3a, <3>a, <3>b, <5>2b, <6>1, <6>2, <6>3, MaxTProp DEF Elems
          <5> QED BY ONLY <3>a, <5>2, <5>3a, <5>3b, <5>3c DEF ReqAdmInv
        <4>3. \A r2 \in Req : s1.st[r2] \in {"wait", "done"} => ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"wait", "done"}
                       PROVE  ReqIdleInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
          <5>0a. r2 # r /\ ss.st[r2] \in {"wait", "done"}
            BY ONLY <1>3, <3>s1, r \in Req, r2 \in Req, s1.st[r2] \in {"wait", "done"}
          <5>0b. ReqIdleInv(ss, pp, xx, pipe, <<>>, r2) BY ONLY <1>0, <5>0a, r2 \in Req, Zenon DEF OwnerInvAt, pipe
          <5>0. r2 # r /\ ReqIdleInv(ss, pp, xx, pipe, <<>>, r2)
                /\ s1.comp[r2] = ss.comp[r2] /\ s1.asked[r2] = ss.asked[r2] /\ s1.exp[r2] = ss.exp[r2]
                /\ s1.hit[r2] = ss.hit[r2] /\ s1.shr[r2] = ss.shr[r2] /\ s1.know[r2] = ss.know[r2]
                /\ s1.infl[r2] = ss.infl[r2] /\ s1.pend[r2] = ss.pend[r2] /\ s1.det[r2] = ss.det[r2]
            BY ONLY <1>0, <3>s1, <3>s2, <5>0a, <5>0b, r \in Req, r2 \in Req DEF SchedTypeInvAt, SchedPosType, SchedRunType
          <5>1. CASE ~ss.det[r2]
            <6>0. ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r2)
              BY ONLY <5>0, <5>1, Zenon DEF ReqIdleInv
            <6>1. ~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : HasReq(q, r2)
              BY ONLY <6>0, <3>a, <3>b, <3>c, <5>0, r2 \in Req
            <6> QED BY ONLY <5>0, <5>1, <6>1, Zenon DEF ReqIdleInv
          <5>2. CASE ss.det[r2]
            <6>0. DetachLoc(pp, xx, pipe, <<>>, r2) /\ ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2
              BY ONLY <5>0, <5>2, Zenon DEF ReqIdleInv
            <6>0b. \A j \in (Len(pipe) + 1)..Len(pipe2) : ~HasReq(pipe2[j], r2) /\ pipe2[j].t # "detach"
              BY ONLY <3>a, <3>b, <3>c, <5>0, r2 \in Req
            <6>1. DetachLoc(pp, xx, pipe2, <<>>, r2) /\ ~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2
              BY ONLY <6>0, <6>0b, <4>0, <3>a, <3>b, <3>c, <5>0, r2 \in Req DEF DetachLoc
            <6> QED BY ONLY <5>0, <5>2, <6>1, Zenon DEF ReqIdleInv
          <5> QED BY ONLY <5>1, <5>2
        <4>4. \A r2 \in Req : s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2)
          <5>1. \A r2 \in Req : r2 # r /\ s1.st[r2] = "adm" => ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2)
            <6> SUFFICES ASSUME NEW r2 \in Req, r2 # r, s1.st[r2] = "adm"
                         PROVE  ReqAdmInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
            <6>0a. ss.st[r2] = "adm" BY ONLY <3>s1, s1.st[r2] = "adm"
            <6>0b. ReqAdmInv(ss, pp, xx, pipe, <<>>, r2) BY ONLY <1>0, <6>0a, r2 \in Req, Zenon DEF OwnerInvAt, pipe
            <6>0. ReqAdmInv(ss, pp, xx, pipe, <<>>, r2)
                  /\ s1.comp[r2] = ss.comp[r2] /\ s1.asked[r2] = ss.asked[r2] /\ s1.exp[r2] = ss.exp[r2]
                  /\ s1.hit[r2] = ss.hit[r2] /\ s1.shr[r2] = ss.shr[r2] /\ s1.know[r2] = ss.know[r2]
                  /\ s1.infl[r2] = ss.infl[r2] /\ s1.pend[r2] = ss.pend[r2] /\ s1.det[r2] = ss.det[r2]
              BY ONLY <1>0, <3>s1, <3>s2, <6>0b, r \in Req, r2 \in Req, r2 # r DEF SchedTypeInvAt, SchedPosType, SchedRunType
            <6>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                  /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 => pipe2[i].n = ss.exp[r2])
                  /\ ((\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2) <=> (\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2))
                  /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2) =>
                         (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2)
                         /\ (\A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r2 /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r2 => i < j))
              <7>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t \in {"detach", "commit"} /\ q.r = r2)
                    /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 => pipe[i].n = ss.exp[r2])
                    /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2) =>
                           \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r2 /\ pipe[j].t = "alloc" /\ pipe[j].r = r2 => i < j)
                BY ONLY <6>0, Zenon DEF ReqAdmInv
              <7> QED BY ONLY <7>0, <4>0, <3>a, <3>b, r2 # r
            <6> QED BY ONLY <6>0, <6>1, <3>c, r2 \in Req, r2 # r, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <4>2, <5>1
        <4>5. \A r2 \in Req : s1.st[r2] \in {"run", "drop"} => ReqRunInv(s1, pp, xx, pipe2, <<>>, r2)
          <5> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] \in {"run", "drop"}
                       PROVE  ReqRunInv(s1, pp, xx, pipe2, <<>>, r2) OBVIOUS
          <5>0. r2 # r /\ ReqRunInv(ss, pp, xx, pipe, <<>>, r2)
                /\ s1.comp[r2] = ss.comp[r2] /\ s1.asked[r2] = ss.asked[r2] /\ s1.shr[r2] = ss.shr[r2]
                /\ s1.know[r2] = ss.know[r2] /\ s1.det[r2] = ss.det[r2]
            BY ONLY <1>0, <1>3, <3>s1, <3>s2, r \in Req, r2 \in Req, s1.st[r2] \in {"run", "drop"} DEF OwnerInvAt, pipe
          <5>1. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                /\ (~\E q \in Elems(pipe2) : q.t = "pin" /\ q.r = r2)
                /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                /\ (\A q \in Elems(pipe2) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
            <6>0. /\ (~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r2)
                  /\ (~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r2)
                  /\ (\A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "commit" /\ q.r = r2 => q.at < ss.shr[r2])
                  /\ (\A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r2 => q.at = End(ss, r2) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r2])
              BY ONLY <5>0, Zenon DEF ReqRunInv
            <6> QED BY ONLY <6>0, <3>a, <3>b, <5>0
          <5> QED BY ONLY <5>0, <5>1, <3>c, r2 \in Req, Zenon DEF ReqRunInv
        <4> QED BY ONLY <1>0, <3>s1, <3>s2, <4>1, <4>3, <4>4, <4>5, Zenon DEF OwnerInvAt, pipe2
      <3>3. StaleChooseAt(s1, pp, sqq, hh)
        <4>1. ss.stale => s1.avail + SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp))
          <5> SUFFICES ASSUME ss.stale PROVE s1.avail + SumSeq(pipe2, AllocN) <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)) OBVIOUS
          <5>1. ss.avail + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
            <6>0. (ss.stale /\ ss.avail > 0) =>
                    ss.avail + SumSeq(pipe, AllocN) <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp))
              BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
            <6>1. ss.avail \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType
            <6> QED BY ONLY <6>0, <6>1, ss.stale, <3>a
          <5>2. ss.avail \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCapType
          <5> QED BY ONLY <3>s3, <3>s4, <3>a, <3>b, <5>1, <5>2
        <4>2. s1.exp[r] \notin s1.know[r]
          <5>1. ss.hit[r] \in 0..MaxT /\ ss.hit[r] \in Positions(ss.hit[r], gap)
            BY ONLY <1>0, <3>a, r \in Req, MaxTProp DEF Positions, SchedTypeInvAt, SchedPosType
          <5> QED BY ONLY <1>0, <3>s1, <3>a, <5>1, r \in Req DEF SchedTypeInvAt, SchedPosType
        <4>3. \A r2 \in Req : FreshAt(s1, hh, r2) <=> FreshAt(ss, hh, r2)
          BY ONLY <3>s1 DEF FreshAt
        <4>4. /\ s1.vLive = pp.inst
              /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
              /\ Elems(s1.vOrd) \subseteq s1.vC
              /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
              /\ (\A k \in Elems(s1.vOrd) : \A r2 \in s1.vPin[k] : r2 \in pp.pins[k])
              /\ (\A q \in Elems(pipe2) :
                    q.t = "pin" => \A j \in 0..(q.n - 1) :
                       q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd))
              /\ (\A r2 \in Req : s1.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin s1.vPin[k])
              /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
              /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
              /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => s1.stale)
              /\ (\A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0)
          <5>0. /\ ss.vLive = pp.inst
                /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
                /\ Elems(ss.vOrd) \subseteq ss.vC
                /\ (\A k \in Keys : k \notin pp.cached => pp.pins[k] = {})
                /\ (\A k \in Elems(ss.vOrd) : \A r2 \in ss.vPin[k] : r2 \in pp.pins[k])
                /\ (\A q \in Elems(pipe) :
                      q.t = "pin" => \A j \in 0..(q.n - 1) :
                         q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd))
                /\ (\A r2 \in Req : ss.st[r2] \in {"wait", "done"} => \A k \in Keys : r2 \notin ss.vPin[k])
                /\ (\A r2 \in Req, i \in Pos : pp.pos[r2][i] \in Keys => r2 \in pp.pins[pp.pos[r2][i]])
                /\ (\A r2 \in Req : hh.fullAt[r2] <= hh.env + 1)
                /\ ((\E r2 \in Req : hh.fullAt[r2] > 0) => ss.stale)
                /\ (\A r2 \in Req : ss.st[r2] = "adm" /\ ss.exp[r2] \in ss.know[r2] => hh.fullAt[r2] = 0)
            BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
          <5>1a. \A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys)
            BY ONLY <5>0, <3>a, <3>b
          <5>1b. \A q \in Elems(pipe2) :
                   q.t = "pin" => \A j \in 0..(q.n - 1) :
                      q.r \in s1.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s1.vOrd)
            <6>0. \A q \in Elems(pipe) :
                    q.t = "pin" => \A j \in 0..(q.n - 1) :
                       q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd)
              BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <3>s3, <3>a, <3>b
          <5>1c. \A r2 \in Req : s1.st[r2] = "adm" /\ s1.exp[r2] \in s1.know[r2] => hh.fullAt[r2] = 0
            <6> SUFFICES ASSUME NEW r2 \in Req, s1.st[r2] = "adm", s1.exp[r2] \in s1.know[r2]
                         PROVE  hh.fullAt[r2] = 0 OBVIOUS
            <6>0. \A r3 \in Req : ss.st[r3] = "adm" /\ ss.exp[r3] \in ss.know[r3] => hh.fullAt[r3] = 0
              BY ONLY <5>0, Zenon
            <6>1. r2 # r /\ ss.st[r2] = "adm" /\ ss.exp[r2] = s1.exp[r2] /\ ss.know[r2] = s1.know[r2]
              BY ONLY <1>0, <3>s1, <4>2, r \in Req, r2 \in Req, s1.st[r2] = "adm", s1.exp[r2] \in s1.know[r2] DEF SchedTypeInvAt, SchedPosType
            <6> QED BY ONLY <6>0, <6>1, r2 \in Req, s1.exp[r2] \in s1.know[r2]
          <5> QED BY ONLY <5>0, <5>1a, <5>1b, <5>1c, <3>s1, <3>s3, <3>s4, Zenon
        <4>5. /\ (\A idx \in 1..Len(sqq) :
                    sqq[idx].t = "alloc" /\ FreshAt(s1, hh, sqq[idx].r) =>
                       LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                       /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                       /\ \A j \in 1..(idx - 1) :
                             sqq[j].t = "pin" =>
                                \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
              /\ (\A idx \in (Len(sqq) + 1)..Len(pipe2) :
                    pipe2[idx].t = "alloc" /\ FreshAt(s1, hh, pipe2[idx].r) =>
                       SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                          <= pp.free + Cardinality(Elems(s1.vOrd) \cap Evictable(pp)))
          <5>0. /\ (\A idx \in 1..Len(sqq) :
                      sqq[idx].t = "alloc" /\ FreshAt(ss, hh, sqq[idx].r) =>
                         LET H == LastVictims(pp.inst, SubSeq(sqq, 1, idx - 1)) IN
                         /\ SumSeq(SubSeq(sqq, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
                         /\ \A j \in 1..(idx - 1) :
                               sqq[j].t = "pin" =>
                                  \A m \in 0..(sqq[j].n - 1) : KeyAt(sqq[j].r, m) \notin Elems(H))
                /\ (\A idx \in (Len(sqq) + 1)..Len(pipe) :
                      pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
                         SumSeq(SubSeq(pipe, 1, idx), AllocN)
                            <= pp.free + Cardinality(Elems(ss.vOrd) \cap Evictable(pp)))
            BY ONLY <1>0, Zenon DEF StaleChooseAt, pipe
          <5>1. ~FreshAt(s1, hh, r) BY ONLY <1>3, <3>s1 DEF FreshAt
          <5>2. Len(sqq) \in Nat BY ONLY <1>0, LenProperties DEF SchedTypeInvAt, QueueType
          <5>3. \A idx \in (Len(sqq) + 1)..Len(pipe2) : pipe2[idx].t = "alloc" /\ FreshAt(s1, hh, pipe2[idx].r) =>
                  idx \in (Len(sqq) + 1)..Len(pipe) /\ pipe2[idx] = pipe[idx]
                  /\ SubSeq(pipe2, 1, idx) = SubSeq(pipe, 1, idx) /\ FreshAt(ss, hh, pipe[idx].r)
            BY ONLY <3>s1, <3>a, <3>b, <5>1, <5>2 DEF FreshAt
          <5> QED BY ONLY <5>0, <5>3, <3>s1, <3>s3, Zenon DEF FreshAt
        <4> QED BY ONLY <3>s4, <3>b, <4>1, <4>4, <4>5, Zenon DEF StaleChooseAt, pipe2
      <3> QED BY ONLY <1>0, <3>0, <3>s3, <3>s4, <3>1, <3>1b, <3>2, <3>3 DEF SchedChooseInvAt
    <2> QED BY <2>1, <2>2
  <1>4. CASE ~(ss.st[r] = "wait" /\ ss.det[r]) /\ ~(ss.st[r] = "wait" /\ ~ss.det[r])
             /\ ~(ss.st[r] = "adm" /\ ss.pend[r] = 0 /\ ~Admitted(ss, r))
    BY <1>4 DEF AdmitOne
  <1> QED BY <1>1, <1>2, <1>3, <1>4

THEOREM AdmitAllPres ==
  ASSUME NEW ss, NEW pp, NEW xx, NEW sqq, NEW hh,
         SchedChooseInvAt(ss, pp, xx, sqq, hh)
  PROVE  SchedChooseInvAt(AdmitAll(ss), pp, xx, sqq, hh)
  <1> USE SchedAssumptions DEF Sizes
  <1> DEFINE StepF(acc, i) == IF acc[2] THEN acc ELSE AdmitOne(acc[1], Order[i])
             Q(k) == k <= Len(Order) =>
               SchedChooseInvAt(Fold(k, <<ss, FALSE>>, StepF)[1], pp, xx, sqq, hh)
  <1>1. Len(Order) \in Nat BY LenProperties
  <1>2. Q(0)
    <2>1. Fold(0, <<ss, FALSE>>, StepF) = <<ss, FALSE>> BY ONLY FoldZero, Isa
    <2> QED BY ONLY <2>1, SchedChooseInvAt(ss, pp, xx, sqq, hh), Isa DEF Q
  <1>3. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= Len(Order)
                 PROVE  SchedChooseInvAt(Fold(k + 1, <<ss, FALSE>>, StepF)[1], pp, xx, sqq, hh)
      BY Zenon DEF Q
    <2> DEFINE res == Fold(k, <<ss, FALSE>>, StepF)
               res1 == Fold(k + 1, <<ss, FALSE>>, StepF)
    <2>0. k <= Len(Order) /\ k + 1 \in 1..Len(Order) /\ Order[k + 1] \in Req
      BY <1>1, ElementOfSeq DEF Req
    <2>a. res1 = StepF(res, k + 1)
      <3>1. HIDE DEF StepF
      <3> QED BY ONLY k \in Nat, FoldStep, Isa
    <2>1. SchedChooseInvAt(res[1], pp, xx, sqq, hh) BY ONLY <2>0, Q(k), Isa DEF Q
    <2>b. HIDE DEF StepF, res, res1, Q
    <2>2. CASE res[2]
      <3>1. res1 = res BY ONLY <2>a, <2>2 DEF StepF
      <3> QED BY ONLY <2>1, <3>1 DEF res1
    <2>3. CASE ~res[2]
      <3>1. res1 = AdmitOne(res[1], Order[k + 1]) BY ONLY <2>a, <2>3 DEF StepF
      <3> QED BY ONLY <2>0, <2>1, <3>1, AdmitOnePres DEF res1
    <2> QED BY ONLY <2>2, <2>3
  <1>4. HIDE DEF Q
  <1>5. \A k \in Nat : Q(k) BY ONLY <1>2, <1>3, NatInduction, Isa
  <1>6. Fold(Len(Order), <<ss, FALSE>>, StepF)[1] = AdmitAll(ss)
    <2>1. \A i \in 1..Len(Order) : \A acc :
             StepF(acc, i) = IF acc[2] THEN acc ELSE AdmitOne(acc[1], Order[i])
      BY DEF StepF
    <2>2. HIDE DEF StepF
    <2> QED BY <1>1, <2>1, FoldExt, Isa DEF AdmitAll
  <1>7. HIDE DEF StepF
  <1> QED BY ONLY <1>1, <1>5, <1>6, Isa DEF Q
=============================================================================
