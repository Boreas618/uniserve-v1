--------------------------- MODULE SchedStepPool ----------------------------
(***************************************************************************)
(* Inductive preservation of `SchedIndInv` by `PoolTake` (all 7 request    *)
(* kinds: stamped, `alloc`, `pin`, `evict`, `store`, `victims`, `list`)    *)
(* and `PoolDue` (`commit`, `detach`; `release` is excluded by invariant). *)
(***************************************************************************)
EXTENDS SchedBase

-----------------------------------------------------------------------------
(* Finite-set & sequence arithmetic helpers used by `PoolTake`/`PoolDue`.  *)

LEMMA CardDiffBound ==
  ASSUME NEW A, NEW B, IsFiniteSet(A), IsFiniteSet(B)
  PROVE  Cardinality(A) <= Cardinality(A \ B) + Cardinality(B)
  <1>1. A \subseteq (A \ B) \cup B OBVIOUS
  <1>2. IsFiniteSet(A \ B) BY FS_Subset
  <1>3. IsFiniteSet((A \ B) \cup B) BY <1>2, FS_Union
  <1>4. Cardinality(A) <= Cardinality((A \ B) \cup B) BY <1>1, <1>3, FS_Subset
  <1>5. Cardinality((A \ B) \cup B) = Cardinality(A \ B) + Cardinality(B) - Cardinality((A \ B) \cap B)
    BY <1>2, FS_Union
  <1>6. (A \ B) \cap B = {} OBVIOUS
  <1>7. Cardinality((A \ B) \cap B) = 0 BY <1>6, FS_EmptySet
  <1>8. Cardinality(A) \in Nat /\ Cardinality(A \ B) \in Nat
        /\ Cardinality(B) \in Nat /\ Cardinality((A \ B) \cup B) \in Nat
    BY <1>2, <1>3, FS_CardinalityType
  <1> QED BY <1>4, <1>5, <1>7, <1>8

LEMMA DistinctSubSeqCard ==
  ASSUME NEW S, NEW q \in Seq(S), DistinctSeq(q), NEW m \in 0..Len(q)
  PROVE  /\ SubSeq(q, 1, m) \in Seq(S)
         /\ DistinctSeq(SubSeq(q, 1, m))
         /\ IsFiniteSet(Elems(SubSeq(q, 1, m)))
         /\ Cardinality(Elems(SubSeq(q, 1, m))) = m
  <1>1. Len(q) \in Nat /\ 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(q) /\ m \in Nat BY LenProperties
  <1> DEFINE sub == SubSeq(q, 1, m)
  <1>2. sub \in Seq(S) /\ Len(sub) = m /\ \A i \in 1..m : sub[i] = q[i]
    <2>1. CASE m = 0 BY ONLY <1>1, <2>1, SubSeqEmpty, EmptySeq DEF sub
    <2>2. CASE m >= 1
      <3>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(q)
            /\ 1 <= m /\ m - 1 + 1 = m /\ \A i \in 1..m : 1 + i - 1 = i BY ONLY <1>1, <2>2
      <3> QED BY ONLY q \in Seq(S), <3>1, SubSeqProp DEF sub
    <2> QED BY ONLY <1>1, <2>1, <2>2
  <1>3. DistinctSeq(sub)
    BY ONLY <1>1, <1>2, DistinctSeq(q) DEF DistinctSeq
  <1>4. DEFINE T(xx) == TRUE
  <1>5. FilterSeq(sub, T) = sub
    <2> DEFINE StepF(acc, i) == IF T(sub[i]) THEN Append(acc, sub[i]) ELSE acc
               Q(k) == k <= m => Fold(k, <<>>, StepF) = SubSeq(sub, 1, k)
    <2>1. Q(0)
      <3>1. Fold(0, <<>>, StepF) = <<>> BY ONLY FoldZero, Isa
      <3>2. SubSeq(sub, 1, 0) = <<>> BY ONLY SubSeqEmpty
      <3> QED BY ONLY <3>1, <3>2, Isa DEF Q
    <2>2. \A k \in Nat : Q(k) => Q(k + 1)
      <3> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 <= m
                   PROVE  Fold(k + 1, <<>>, StepF) = SubSeq(sub, 1, k + 1)
        BY Zenon DEF Q
      <3> DEFINE v == Fold(k, <<>>, StepF)
                 v1 == Fold(k + 1, <<>>, StepF)
      <3>0. k <= m /\ k + 1 \in 1..m /\ sub[k + 1] \in S
        BY ONLY <1>1, <1>2, k \in Nat, k + 1 <= m, ElementOfSeq
      <3>1. v = SubSeq(sub, 1, k) BY ONLY <3>0, Q(k), Isa DEF Q
      <3>2. v1 = StepF(v, k + 1)
        <4>1. HIDE DEF StepF
        <4> QED BY ONLY k \in Nat, FoldStep, Isa
      <3>h. HIDE DEF StepF, v, v1, Q
      <3>3. v1 = Append(SubSeq(sub, 1, k), sub[k + 1])
        BY ONLY <3>1, <3>2 DEF StepF, T
      <3>4. SubSeq(sub, 1, k) \in Seq(S) /\ Len(SubSeq(sub, 1, k)) = k
            /\ (\A i \in 1..k : SubSeq(sub, 1, k)[i] = sub[i])
        <4>1. CASE k = 0 BY ONLY <4>1, SubSeqEmpty, EmptySeq
        <4>2. CASE k >= 1
          <5>1. 1 \in Int /\ k \in Int /\ 1 >= 1 /\ k <= m
                /\ 1 <= k /\ k - 1 + 1 = k /\ \A i \in 1..k : 1 + i - 1 = i
            BY ONLY <1>1, <3>0, <4>2, k \in Nat
          <5> QED BY ONLY <1>2, <5>1, SubSeqProp
        <4> QED BY ONLY <4>1, <4>2, k \in Nat
      <3>5. SubSeq(sub, 1, k + 1) \in Seq(S) /\ Len(SubSeq(sub, 1, k + 1)) = k + 1
            /\ (\A i \in 1..(k + 1) : SubSeq(sub, 1, k + 1)[i] = sub[i])
        <4>1. 1 \in Int /\ k + 1 \in Int /\ 1 >= 1 /\ k + 1 <= m
              /\ 1 <= k + 1 /\ (k + 1) - 1 + 1 = k + 1 /\ \A i \in 1..(k + 1) : 1 + i - 1 = i
          BY ONLY <1>1, k \in Nat, k + 1 <= m
        <4> QED BY ONLY <1>2, <4>1, SubSeqProp
      <3>6. Append(SubSeq(sub, 1, k), sub[k + 1]) = SubSeq(sub, 1, k + 1)
        <4>1. Append(SubSeq(sub, 1, k), sub[k + 1]) \in Seq(S)
              /\ Len(Append(SubSeq(sub, 1, k), sub[k + 1])) = k + 1
              /\ (\A i \in 1..k : Append(SubSeq(sub, 1, k), sub[k + 1])[i] = sub[i])
              /\ Append(SubSeq(sub, 1, k), sub[k + 1])[k + 1] = sub[k + 1]
          BY ONLY <3>0, <3>4, k \in Nat, AppendProperties
        <4> QED BY ONLY <3>5, <4>1, SeqEqual
      <3> QED BY ONLY <3>3, <3>6 DEF v1
    <2>3. HIDE DEF Q
    <2>4. \A k \in Nat : Q(k) BY ONLY <2>1, <2>2, NatInduction, Isa
    <2>5. Fold(m, <<>>, StepF) = SubSeq(sub, 1, m)
      <3>1. Q(m) BY ONLY <1>1, <2>4, Zenon
      <3>2. m <= m BY ONLY <1>1
      <3> QED BY ONLY <3>1, <3>2, Zenon DEF Q
    <2>6. SubSeq(sub, 1, m) = sub
      <3>1. CASE m = 0 BY ONLY <3>1, <1>2, SubSeqEmpty, EmptySeq, SeqEqual
      <3>2. CASE m >= 1
        <4>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= m
              /\ 1 <= m /\ m - 1 + 1 = m /\ \A i \in 1..m : 1 + i - 1 = i BY ONLY <1>1, <3>2
        <4>2. SubSeq(sub, 1, m) \in Seq(S) /\ Len(SubSeq(sub, 1, m)) = m
              /\ \A i \in 1..m : SubSeq(sub, 1, m)[i] = sub[i]
          BY ONLY <1>2, <4>1, SubSeqProp
        <4> QED BY ONLY <1>2, <4>2, SeqEqual
      <3> QED BY ONLY <1>1, <3>1, <3>2
    <2>7. Fold(m, <<>>, StepF) = FilterSeq(sub, T)
      <3>0. m \in Nat BY ONLY <1>1
      <3>1. \A i \in 1..m : \A v : StepF(v, i) = IF T(sub[i]) THEN Append(v, sub[i]) ELSE v
        BY DEF StepF
      <3>2. HIDE DEF StepF
      <3> QED BY <1>2, <3>0, <3>1, FoldExt, Isa DEF FilterSeq
    <2> QED BY ONLY <2>5, <2>6, <2>7, Isa
  <1>6. IsFiniteSet({xx \in Elems(sub) : T(xx)})
        /\ Len(FilterSeq(sub, T)) = Cardinality({xx \in Elems(sub) : T(xx)})
    <2>0. sub \in Seq(S) BY ONLY <1>2
    <2>1. HIDE DEF sub, T
    <2> QED BY ONLY <2>0, <1>3, FilterSeqProp, Isa
  <1>7. {xx \in Elems(sub) : T(xx)} = Elems(sub) BY DEF T
  <1> QED BY ONLY <1>2, <1>3, <1>5, <1>6, <1>7, Isa

LEMMA SubSeqTailShift ==
  ASSUME NEW S, NEW q \in Seq(S), q # <<>>, NEW k \in 1..Len(q)
  PROVE  /\ SubSeq(q, 1, k) = <<Head(q)>> \o SubSeq(Tail(q), 1, k - 1)
         /\ SubSeq(Tail(q), 1, k - 1) \in Seq(S)
         /\ SubSeq(q, 1, k) \in Seq(S)
  <1>1. Len(q) \in Nat /\ Len(q) >= 1 /\ Head(q) \in S /\ Tail(q) \in Seq(S)
        /\ Len(Tail(q)) = Len(q) - 1 /\ q[1] = Head(q)
        /\ \A i \in 1..(Len(q) - 1) : Tail(q)[i] = q[i + 1]
    BY ONLY q \in Seq(S), q # <<>>, HeadTailProperties, LenProperties
  <1>2. SubSeq(q, 1, k) \in Seq(S) /\ Len(SubSeq(q, 1, k)) = k
        /\ \A i \in 1..k : SubSeq(q, 1, k)[i] = q[i]
    <2>1. 1 \in Int /\ k \in Int /\ 1 >= 1 /\ k <= Len(q) /\ 1 <= k
          /\ k - 1 + 1 = k /\ \A i \in 1..k : 1 + i - 1 = i BY ONLY <1>1, k \in 1..Len(q)
    <2> QED BY ONLY q \in Seq(S), <2>1, SubSeqProp
  <1>3. SubSeq(Tail(q), 1, k - 1) \in Seq(S) /\ Len(SubSeq(Tail(q), 1, k - 1)) = k - 1
        /\ \A i \in 1..(k - 1) : SubSeq(Tail(q), 1, k - 1)[i] = q[i + 1]
    <2>1. 1 \in Int /\ k - 1 \in Int /\ 1 >= 1 /\ k - 1 <= Len(Tail(q)) BY ONLY <1>1, k \in 1..Len(q)
    <2>2. CASE k = 1 BY ONLY <1>1, <2>2, SubSeqEmpty, EmptySeq
    <2>3. CASE k > 1
      <3>1. 1 <= k - 1 /\ (k - 1) - 1 + 1 = k - 1 /\ \A i \in 1..(k - 1) : 1 + i - 1 = i
        BY ONLY <1>1, <2>3, k \in 1..Len(q)
      <3>2. SubSeq(Tail(q), 1, k - 1) \in Seq(S) /\ Len(SubSeq(Tail(q), 1, k - 1)) = k - 1
            /\ \A i \in 1..(k - 1) : SubSeq(Tail(q), 1, k - 1)[i] = Tail(q)[i]
        BY ONLY <1>1, <2>1, <3>1, SubSeqProp
      <3> QED BY ONLY <1>1, <3>2, k \in 1..Len(q)
    <2> QED BY ONLY <1>1, <2>2, <2>3, k \in 1..Len(q)
  <1>4. <<Head(q)>> \in Seq(S) /\ Len(<<Head(q)>>) = 1 /\ <<Head(q)>>[1] = Head(q)
    <2>1. <<Head(q)>> = Append(<<>>, Head(q)) /\ <<>> \in Seq(S) BY ONLY <1>1, EmptySeq, AppendProperties
    <2> QED BY ONLY <1>1, <2>1, EmptySeq, AppendProperties
  <1>5. <<Head(q)>> \o SubSeq(Tail(q), 1, k - 1) \in Seq(S)
        /\ Len(<<Head(q)>> \o SubSeq(Tail(q), 1, k - 1)) = k
    BY ONLY <1>1, <1>3, <1>4, k \in 1..Len(q), ConcatProperties
  <1>6. \A i \in 1..k : SubSeq(q, 1, k)[i] = (<<Head(q)>> \o SubSeq(Tail(q), 1, k - 1))[i]
    <2> SUFFICES ASSUME NEW i \in 1..k
                 PROVE  SubSeq(q, 1, k)[i] = (<<Head(q)>> \o SubSeq(Tail(q), 1, k - 1))[i] OBVIOUS
    <2>1. CASE i = 1 BY ONLY <2>1, <1>1, <1>2, <1>3, <1>4, ConcatProperties
    <2>2. CASE i > 1
      <3>1. i - 1 \in 1..(k - 1) /\ (i - 1) + 1 = i BY ONLY <2>2, <1>1, i \in 1..k, k \in 1..Len(q)
      <3>2. (<<Head(q)>> \o SubSeq(Tail(q), 1, k - 1))[i] = SubSeq(Tail(q), 1, k - 1)[i - 1]
        BY ONLY <2>2, <1>3, <1>4, i \in 1..k, k \in 1..Len(q), ConcatProperties
      <3> QED BY ONLY <1>2, <1>3, <3>1, <3>2
    <2> QED BY ONLY <2>1, <2>2, <1>1, i \in 1..k
  <1> QED BY ONLY <1>2, <1>3, <1>5, <1>6, SeqEqual

-----------------------------------------------------------------------------
(* Reusable accounting, `SumSeq`, `SubSeq`, and `OwnerInvAt` helpers.      *)

LEMMA PoolAllocNNat ==
  /\ \A y \in AllReqs : AllocN(y) \in Nat
  /\ \A c \in AllAns : AllocN(c.q) \in Nat
  <1>1. \A y \in AllReqs : AllocN(y) \in Nat
    BY ONLY AllReqsTag DEF AllocReqs, AllocN
  <1>2. \A c \in AllAns : c.q \in AllReqs
    BY ONLY Zenon DEF AllAns, AllReqs, StampedReqSet
  <1> QED BY ONLY <1>1, <1>2

LEMMA CountAnsPos ==
  ASSUME NEW S, NEW cqq \in Seq(S), NEW xx
  PROVE  CountAns(cqq, xx) \in Nat
  <1> DEFINE F(y) == IF y.q = xx THEN 1 ELSE 0
  <1>1. \A y \in S : F(y) \in Nat BY DEF F
  <1>2. SumSeq(cqq, F) \in Nat
    <2>1. HIDE DEF F
    <2> QED BY ONLY cqq \in Seq(S), <1>1, SumSeqNat, Isa
  <1>3. CountAns(cqq, xx) = SumSeq(cqq, F) BY ONLY Isa DEF CountAns, F
  <1> QED BY ONLY <1>2, <1>3, Isa

LEMMA AppendAnsPrefix ==
  ASSUME NEW cqq \in Seq(AllAns), NEW c \in AllAns
  PROVE  LET cq2 == Append(cqq, c) IN
         /\ \A i \in 1..Len(cqq) : SubSeq(cq2, 1, i - 1) = SubSeq(cqq, 1, i - 1)
         /\ \A i \in 1..Len(cq2) : SubSeq(cq2, 1, i - 1) = IF i <= Len(cqq) THEN SubSeq(cqq, 1, i - 1) ELSE cqq
  <1> DEFINE cq2 == Append(cqq, c)
  <1>0. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cq2) = Len(cqq) + 1
        /\ (\A j \in 1..Len(cqq) : cq2[j] = cqq[j])
    BY ONLY cqq \in Seq(AllAns), c \in AllAns, AppendProperties, LenProperties
  <1>1. \A i \in 1..Len(cqq) : SubSeq(cq2, 1, i - 1) = SubSeq(cqq, 1, i - 1)
    <2> SUFFICES ASSUME NEW i \in 1..Len(cqq) PROVE SubSeq(cq2, 1, i - 1) = SubSeq(cqq, 1, i - 1) OBVIOUS
    <2>1. CASE i = 1 BY ONLY <2>1, SubSeqEmpty
    <2>2. CASE i > 1
      <3>1. 1 \in Int /\ i - 1 \in Int /\ 1 >= 1 /\ i - 1 <= Len(cqq) /\ i - 1 <= Len(cq2)
            /\ 1 <= i - 1 /\ (i - 1) - 1 + 1 = i - 1 /\ \A j \in 1..(i - 1) : 1 + j - 1 = j
        BY ONLY <1>0, <2>2, i \in 1..Len(cqq)
      <3>2. SubSeq(cq2, 1, i - 1) \in Seq(AllAns) /\ Len(SubSeq(cq2, 1, i - 1)) = i - 1
            /\ \A j \in 1..(i - 1) : SubSeq(cq2, 1, i - 1)[j] = cq2[j]
        BY ONLY <1>0, <3>1, SubSeqProp
      <3>3. SubSeq(cqq, 1, i - 1) \in Seq(AllAns) /\ Len(SubSeq(cqq, 1, i - 1)) = i - 1
            /\ \A j \in 1..(i - 1) : SubSeq(cqq, 1, i - 1)[j] = cqq[j]
        BY ONLY cqq \in Seq(AllAns), <3>1, SubSeqProp
      <3> QED BY ONLY <1>0, <3>1, <3>2, <3>3, SeqEqual
    <2> QED BY ONLY <1>0, <2>1, <2>2, i \in 1..Len(cqq)
  <1>2. SubSeq(cq2, 1, Len(cqq)) = cqq
    <2>1. CASE Len(cqq) = 0 BY ONLY <1>0, <2>1, cqq \in Seq(AllAns), SubSeqEmpty, EmptySeq, SeqEqual
    <2>2. CASE Len(cqq) >= 1
      <3>1. 1 \in Int /\ Len(cqq) \in Int /\ 1 >= 1 /\ Len(cqq) <= Len(cq2)
            /\ 1 <= Len(cqq) /\ Len(cqq) - 1 + 1 = Len(cqq) /\ \A j \in 1..Len(cqq) : 1 + j - 1 = j
        BY ONLY <1>0, <2>2
      <3>2. SubSeq(cq2, 1, Len(cqq)) \in Seq(AllAns) /\ Len(SubSeq(cq2, 1, Len(cqq))) = Len(cqq)
            /\ \A j \in 1..Len(cqq) : SubSeq(cq2, 1, Len(cqq))[j] = cq2[j]
        BY ONLY <1>0, <3>1, SubSeqProp
      <3> QED BY ONLY cqq \in Seq(AllAns), <1>0, <3>2, SeqEqual
    <2> QED BY ONLY <1>0, <2>1, <2>2
  <1> QED BY ONLY <1>0, <1>1, <1>2

LEMMA SumSeqAllocNStep ==
  ASSUME NEW sqq \in Seq(AllReqs), sqq # <<>>, NEW cqq \in Seq(AllAns), NEW c \in AllAns, c.q = Head(sqq)
  PROVE  /\ SumSeq(sqq, AllocN) = AllocN(Head(sqq)) + SumSeq(Tail(sqq), AllocN)
         /\ SumSeq(Tail(sqq), AllocN) \in Nat
         /\ SumSeq(Append(cqq, c), LAMBDA a : AllocN(a.q))
            = SumSeq(cqq, LAMBDA a : AllocN(a.q)) + AllocN(Head(sqq))
         /\ SumSeq(cqq, LAMBDA a : AllocN(a.q)) \in Nat
         /\ SumSeq(Tail(sqq), AllocN) + SumSeq(Append(cqq, c), LAMBDA a : AllocN(a.q))
            = SumSeq(sqq, AllocN) + SumSeq(cqq, LAMBDA a : AllocN(a.q))
  <1> DEFINE F(a) == AllocN(a.q)
  <1>0. Head(sqq) \in AllReqs /\ Tail(sqq) \in Seq(AllReqs) /\ AllocN(Head(sqq)) \in Nat
    BY ONLY sqq \in Seq(AllReqs), sqq # <<>>, HeadTailProperties, PoolAllocNNat
  <1>1. SumSeq(sqq, AllocN) = AllocN(Head(sqq)) + SumSeq(Tail(sqq), AllocN)
    <2>0. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
    <2>1. HIDE DEF AllocN
    <2> QED BY ONLY sqq \in Seq(AllReqs), sqq # <<>>, <2>0, SumSeqTail, Isa
  <1>2. SumSeq(Tail(sqq), AllocN) \in Nat
    <2>0. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
    <2>1. HIDE DEF AllocN
    <2> QED BY ONLY <1>0, <2>0, SumSeqNat, Isa
  <1>3. SumSeq(Append(cqq, c), F) = SumSeq(cqq, F) + F(c)
    <2>1. HIDE DEF F
    <2> QED BY ONLY cqq \in Seq(AllAns), c \in AllAns, SumSeqAppend, Isa
  <1>4. SumSeq(cqq, F) \in Nat
    <2>0. \A a \in AllAns : F(a) \in Nat BY ONLY PoolAllocNNat DEF F
    <2>1. HIDE DEF F
    <2> QED BY ONLY cqq \in Seq(AllAns), <2>0, SumSeqNat, Isa
  <1>5. F(c) = AllocN(Head(sqq)) BY ONLY c.q = Head(sqq) DEF F
  <1>6. SumSeq(Append(cqq, c), F) = SumSeq(cqq, F) + AllocN(Head(sqq))
        /\ SumSeq(Tail(sqq), AllocN) + SumSeq(Append(cqq, c), F) = SumSeq(sqq, AllocN) + SumSeq(cqq, F)
    BY ONLY <1>0, <1>1, <1>2, <1>3, <1>4, <1>5
  <1>7. SumSeq(Append(cqq, c), LAMBDA a : AllocN(a.q)) = SumSeq(Append(cqq, c), F)
        /\ SumSeq(cqq, LAMBDA a : AllocN(a.q)) = SumSeq(cqq, F)
    BY ONLY Isa DEF F
  <1> QED BY ONLY <1>1, <1>2, <1>4, <1>6, <1>7, Isa

LEMMA SumSeqAllocNAppendZero ==
  ASSUME NEW cqq \in Seq(AllAns), NEW c \in AllAns, AllocN(c.q) = 0
  PROVE  SumSeq(Append(cqq, c), LAMBDA a : AllocN(a.q)) = SumSeq(cqq, LAMBDA a : AllocN(a.q))
  <1> DEFINE F(a) == AllocN(a.q)
  <1>1. SumSeq(Append(cqq, c), F) = SumSeq(cqq, F) + F(c)
    <2>1. HIDE DEF F
    <2> QED BY ONLY cqq \in Seq(AllAns), c \in AllAns, SumSeqAppend, Isa
  <1>2. SumSeq(cqq, F) \in Nat
    <2>0. \A a \in AllAns : F(a) \in Nat BY ONLY PoolAllocNNat DEF F
    <2>1. HIDE DEF F
    <2> QED BY ONLY cqq \in Seq(AllAns), <2>0, SumSeqNat, Isa
  <1>3. F(c) = 0 BY ONLY AllocN(c.q) = 0 DEF F
  <1>4. SumSeq(Append(cqq, c), F) = SumSeq(cqq, F) BY ONLY <1>1, <1>2, <1>3, Isa
  <1>5. SumSeq(Append(cqq, c), LAMBDA a : AllocN(a.q)) = SumSeq(Append(cqq, c), F)
        /\ SumSeq(cqq, LAMBDA a : AllocN(a.q)) = SumSeq(cqq, F)
    BY ONLY Isa DEF F
  <1> QED BY ONLY <1>4, <1>5, Isa

LEMMA SumSeqOkStoreAppend ==
  ASSUME NEW cqq \in Seq(AllAns), NEW c \in AllAns
  PROVE  SumSeq(Append(cqq, c), OkStore) = SumSeq(cqq, OkStore) + OkStore(c)
         /\ SumSeq(cqq, OkStore) \in Nat
  <1>1. \A a \in AllAns : OkStore(a) \in Nat BY DEF OkStore
  <1>2. HIDE DEF OkStore
  <1> QED BY ONLY cqq \in Seq(AllAns), c \in AllAns, <1>1, SumSeqAppend, SumSeqNat, Isa

LEMMA CountAllocPinReqTailNoOp ==
  ASSUME NEW pipe \in Seq(AllReqs), pipe # <<>>, NEW r \in Req,
         Head(pipe).t \notin {"alloc", "pin"}
  PROVE  CountAllocPinReq(Tail(pipe), r) = CountAllocPinReq(pipe, r)
  <1> DEFINE F1(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
  <1>0. Tail(pipe) \in Seq(AllReqs) /\ F1(Head(pipe)) = 0
    BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, Head(pipe).t \notin {"alloc", "pin"}, HeadTailProperties DEF F1
  <1>1. \A y \in AllReqs : F1(y) \in Nat BY DEF F1
  <1>2. SumSeq(pipe, F1) = F1(Head(pipe)) + SumSeq(Tail(pipe), F1) /\ SumSeq(Tail(pipe), F1) \in Nat
    <2>1. HIDE DEF F1
    <2> QED BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, <1>0, <1>1, SumSeqTail, SumSeqNat, Isa
  <1>3. CountAllocPinReq(pipe, r) = SumSeq(pipe, F1) /\ CountAllocPinReq(Tail(pipe), r) = SumSeq(Tail(pipe), F1)
    BY ONLY Isa DEF CountAllocPinReq, F1
  <1> QED BY ONLY <1>0, <1>2, <1>3, Isa

LEMMA CountAllocPinAnsNoOp ==
  ASSUME NEW cqq \in Seq(AllAns), NEW c \in AllAns, NEW r \in Req,
         c.t \notin {"allocated", "full", "pinned"}
  PROVE  CountAllocPinAns(Append(cqq, c), r) = CountAllocPinAns(cqq, r)
  <1> DEFINE F2(a) == IF a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r THEN 1 ELSE 0
  <1>0. F2(c) = 0 BY ONLY c.t \notin {"allocated", "full", "pinned"} DEF F2
  <1>1. \A a \in AllAns : F2(a) \in Nat BY DEF F2
  <1>2. SumSeq(Append(cqq, c), F2) = SumSeq(cqq, F2) + F2(c) /\ SumSeq(cqq, F2) \in Nat
    <2>1. HIDE DEF F2
    <2> QED BY ONLY cqq \in Seq(AllAns), c \in AllAns, <1>1, SumSeqAppend, SumSeqNat, Isa
  <1>3. CountAllocPinAns(Append(cqq, c), r) = SumSeq(Append(cqq, c), F2)
        /\ CountAllocPinAns(cqq, r) = SumSeq(cqq, F2)
    BY ONLY Isa DEF CountAllocPinAns, F2
  <1> QED BY ONLY <1>0, <1>2, <1>3, Isa

LEMMA CountAllocPinStep ==
  ASSUME NEW pipe \in Seq(AllReqs), pipe # <<>>, NEW cqq \in Seq(AllAns), NEW c \in AllAns, NEW r \in Req,
         (IF Head(pipe).t \in {"alloc", "pin"} /\ Head(pipe).r = r THEN 1 ELSE 0)
         = (IF c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r THEN 1 ELSE 0)
  PROVE  CountAllocPinReq(Tail(pipe), r) + CountAllocPinAns(Append(cqq, c), r)
         = CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq, r)
  <1> DEFINE F1(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
             F2(a) == IF a.t \in {"allocated", "full", "pinned"} /\ a.q.r = r THEN 1 ELSE 0
  <1>0. Tail(pipe) \in Seq(AllReqs) /\ F1(Head(pipe)) = F2(c) /\ F1(Head(pipe)) \in Nat
    BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, HeadTailProperties,
            (IF Head(pipe).t \in {"alloc", "pin"} /\ Head(pipe).r = r THEN 1 ELSE 0)
            = (IF c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r THEN 1 ELSE 0)
    DEF F1, F2
  <1>1. \A y \in AllReqs : F1(y) \in Nat BY DEF F1
  <1>2. \A a \in AllAns : F2(a) \in Nat BY DEF F2
  <1>3. SumSeq(pipe, F1) = F1(Head(pipe)) + SumSeq(Tail(pipe), F1) /\ SumSeq(Tail(pipe), F1) \in Nat
    <2>0. Tail(pipe) \in Seq(AllReqs) BY ONLY <1>0
    <2>1. HIDE DEF F1
    <2>2. SumSeq(pipe, F1) = F1(Head(pipe)) + SumSeq(Tail(pipe), F1)
      BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, <1>1, SumSeqTail, Isa
    <2>3. SumSeq(Tail(pipe), F1) \in Nat
      BY ONLY <2>0, <1>1, SumSeqNat, Isa
    <2> QED BY ONLY <2>2, <2>3
  <1>4. SumSeq(Append(cqq, c), F2) = SumSeq(cqq, F2) + F2(c) /\ SumSeq(cqq, F2) \in Nat
    <2>1. HIDE DEF F2
    <2> QED BY ONLY cqq \in Seq(AllAns), c \in AllAns, <1>2, SumSeqAppend, SumSeqNat, Isa
  <1>5. CountAllocPinReq(pipe, r) = SumSeq(pipe, F1) /\ CountAllocPinReq(Tail(pipe), r) = SumSeq(Tail(pipe), F1)
        /\ CountAllocPinAns(Append(cqq, c), r) = SumSeq(Append(cqq, c), F2)
        /\ CountAllocPinAns(cqq, r) = SumSeq(cqq, F2)
    BY ONLY Isa DEF CountAllocPinReq, CountAllocPinAns, F1, F2
  <1>6. HIDE DEF F1, F2
  <1> QED BY ONLY <1>0, <1>3, <1>4, <1>5

LEMMA AllocPinPipePosTail ==
  ASSUME NEW pipe \in Seq(AllReqs), pipe # <<>>, NEW r \in Req
  PROVE  /\ (Head(pipe).t = "alloc" /\ Head(pipe).r = r =>
               AllocPipePos(pipe, r) = Positions(Head(pipe).at, Head(pipe).n) \cup AllocPipePos(Tail(pipe), r))
         /\ (~(Head(pipe).t = "alloc" /\ Head(pipe).r = r) =>
               AllocPipePos(Tail(pipe), r) = AllocPipePos(pipe, r))
         /\ (Head(pipe).t = "pin" /\ Head(pipe).r = r =>
               PinPipePos(pipe, r) = Positions(0, Head(pipe).n) \cup PinPipePos(Tail(pipe), r))
         /\ (~(Head(pipe).t = "pin" /\ Head(pipe).r = r) =>
               PinPipePos(Tail(pipe), r) = PinPipePos(pipe, r))
  <1>1. Tail(pipe) \in Seq(AllReqs) /\ Len(pipe) \in Nat /\ Len(pipe) >= 1
        /\ Len(Tail(pipe)) = Len(pipe) - 1 /\ pipe[1] = Head(pipe)
        /\ \A i \in 1..Len(Tail(pipe)) : Tail(pipe)[i] = pipe[i + 1]
    BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, HeadTailProperties, LenProperties
  <1>2. \A p0 : p0 \in AllocPipePos(pipe, r) <=>
          ((Head(pipe).t = "alloc" /\ Head(pipe).r = r /\ p0 \in Positions(Head(pipe).at, Head(pipe).n))
           \/ p0 \in AllocPipePos(Tail(pipe), r))
    <2> SUFFICES ASSUME NEW p0 PROVE
          p0 \in AllocPipePos(pipe, r) <=>
            ((Head(pipe).t = "alloc" /\ Head(pipe).r = r /\ p0 \in Positions(Head(pipe).at, Head(pipe).n))
             \/ p0 \in AllocPipePos(Tail(pipe), r)) OBVIOUS
    <2>1. p0 \in AllocPipePos(pipe, r) =>
            ((Head(pipe).t = "alloc" /\ Head(pipe).r = r /\ p0 \in Positions(Head(pipe).at, Head(pipe).n))
             \/ p0 \in AllocPipePos(Tail(pipe), r))
      <3> SUFFICES ASSUME p0 \in AllocPipePos(pipe, r) PROVE
            ((Head(pipe).t = "alloc" /\ Head(pipe).r = r /\ p0 \in Positions(Head(pipe).at, Head(pipe).n))
             \/ p0 \in AllocPipePos(Tail(pipe), r)) OBVIOUS
      <3>1. PICK i \in 1..Len(pipe) : pipe[i].t = "alloc" /\ pipe[i].r = r /\ p0 \in Positions(pipe[i].at, pipe[i].n)
        BY ONLY p0 \in AllocPipePos(pipe, r) DEF AllocPipePos
      <3>2. CASE i = 1 BY ONLY <1>1, <3>1, <3>2
      <3>3. CASE i > 1
        <4>1. i - 1 \in 1..Len(Tail(pipe)) /\ Tail(pipe)[i - 1] = pipe[i] BY ONLY <1>1, <3>1, <3>3
        <4> QED BY ONLY <3>1, <4>1 DEF AllocPipePos
      <3> QED BY ONLY <1>1, <3>1, <3>2, <3>3
    <2>2. ((Head(pipe).t = "alloc" /\ Head(pipe).r = r /\ p0 \in Positions(Head(pipe).at, Head(pipe).n))
           \/ p0 \in AllocPipePos(Tail(pipe), r)) => p0 \in AllocPipePos(pipe, r)
      <3>1. CASE Head(pipe).t = "alloc" /\ Head(pipe).r = r /\ p0 \in Positions(Head(pipe).at, Head(pipe).n)
        <4>1. 1 \in 1..Len(pipe) /\ pipe[1] = Head(pipe) BY ONLY <1>1
        <4> QED BY ONLY <3>1, <4>1 DEF AllocPipePos
      <3>2. CASE p0 \in AllocPipePos(Tail(pipe), r)
        <4>1. PICK i \in 1..Len(Tail(pipe)) : Tail(pipe)[i].t = "alloc" /\ Tail(pipe)[i].r = r
                                              /\ p0 \in Positions(Tail(pipe)[i].at, Tail(pipe)[i].n)
          BY ONLY <3>2 DEF AllocPipePos
        <4>2. i + 1 \in 1..Len(pipe) /\ pipe[i + 1] = Tail(pipe)[i] BY ONLY <1>1, <4>1
        <4> QED BY ONLY <4>1, <4>2 DEF AllocPipePos
      <3> QED BY ONLY <3>1, <3>2
    <2> QED BY ONLY <2>1, <2>2
  <1>3. \A p0 : p0 \in PinPipePos(pipe, r) <=>
          ((Head(pipe).t = "pin" /\ Head(pipe).r = r /\ p0 \in Positions(0, Head(pipe).n))
           \/ p0 \in PinPipePos(Tail(pipe), r))
    <2> SUFFICES ASSUME NEW p0 PROVE
          p0 \in PinPipePos(pipe, r) <=>
            ((Head(pipe).t = "pin" /\ Head(pipe).r = r /\ p0 \in Positions(0, Head(pipe).n))
             \/ p0 \in PinPipePos(Tail(pipe), r)) OBVIOUS
    <2>1. p0 \in PinPipePos(pipe, r) =>
            ((Head(pipe).t = "pin" /\ Head(pipe).r = r /\ p0 \in Positions(0, Head(pipe).n))
             \/ p0 \in PinPipePos(Tail(pipe), r))
      <3> SUFFICES ASSUME p0 \in PinPipePos(pipe, r) PROVE
            ((Head(pipe).t = "pin" /\ Head(pipe).r = r /\ p0 \in Positions(0, Head(pipe).n))
             \/ p0 \in PinPipePos(Tail(pipe), r)) OBVIOUS
      <3>1. PICK i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ p0 \in Positions(0, pipe[i].n)
        BY ONLY p0 \in PinPipePos(pipe, r) DEF PinPipePos
      <3>2. CASE i = 1 BY ONLY <1>1, <3>1, <3>2
      <3>3. CASE i > 1
        <4>1. i - 1 \in 1..Len(Tail(pipe)) /\ Tail(pipe)[i - 1] = pipe[i] BY ONLY <1>1, <3>1, <3>3
        <4> QED BY ONLY <3>1, <4>1 DEF PinPipePos
      <3> QED BY ONLY <1>1, <3>1, <3>2, <3>3
    <2>2. ((Head(pipe).t = "pin" /\ Head(pipe).r = r /\ p0 \in Positions(0, Head(pipe).n))
           \/ p0 \in PinPipePos(Tail(pipe), r)) => p0 \in PinPipePos(pipe, r)
      <3>1. CASE Head(pipe).t = "pin" /\ Head(pipe).r = r /\ p0 \in Positions(0, Head(pipe).n)
        <4>1. 1 \in 1..Len(pipe) /\ pipe[1] = Head(pipe) BY ONLY <1>1
        <4> QED BY ONLY <3>1, <4>1 DEF PinPipePos
      <3>2. CASE p0 \in PinPipePos(Tail(pipe), r)
        <4>1. PICK i \in 1..Len(Tail(pipe)) : Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r
                                              /\ p0 \in Positions(0, Tail(pipe)[i].n)
          BY ONLY <3>2 DEF PinPipePos
        <4>2. i + 1 \in 1..Len(pipe) /\ pipe[i + 1] = Tail(pipe)[i] BY ONLY <1>1, <4>1
        <4> QED BY ONLY <4>1, <4>2 DEF PinPipePos
      <3> QED BY ONLY <3>1, <3>2
    <2> QED BY ONLY <2>1, <2>2
  <1>4a. Head(pipe).t = "alloc" /\ Head(pipe).r = r =>
            AllocPipePos(pipe, r) = Positions(Head(pipe).at, Head(pipe).n) \cup AllocPipePos(Tail(pipe), r)
    <2> SUFFICES ASSUME Head(pipe).t = "alloc" /\ Head(pipe).r = r
                 PROVE  AllocPipePos(pipe, r) = Positions(Head(pipe).at, Head(pipe).n) \cup AllocPipePos(Tail(pipe), r) OBVIOUS
    <2>1. \A p0 : p0 \in AllocPipePos(pipe, r) <=> p0 \in Positions(Head(pipe).at, Head(pipe).n) \cup AllocPipePos(Tail(pipe), r)
      BY ONLY <1>2, Head(pipe).t = "alloc" /\ Head(pipe).r = r
    <2> QED BY ONLY <2>1
  <1>4b. ~(Head(pipe).t = "alloc" /\ Head(pipe).r = r) =>
            AllocPipePos(Tail(pipe), r) = AllocPipePos(pipe, r)
    <2> SUFFICES ASSUME ~(Head(pipe).t = "alloc" /\ Head(pipe).r = r)
                 PROVE  AllocPipePos(Tail(pipe), r) = AllocPipePos(pipe, r) OBVIOUS
    <2>1. \A p0 : p0 \in AllocPipePos(Tail(pipe), r) <=> p0 \in AllocPipePos(pipe, r)
      BY ONLY <1>2, ~(Head(pipe).t = "alloc" /\ Head(pipe).r = r)
    <2> QED BY ONLY <2>1, Zenon
  <1>5a. Head(pipe).t = "pin" /\ Head(pipe).r = r =>
            PinPipePos(pipe, r) = Positions(0, Head(pipe).n) \cup PinPipePos(Tail(pipe), r)
    <2> SUFFICES ASSUME Head(pipe).t = "pin" /\ Head(pipe).r = r
                 PROVE  PinPipePos(pipe, r) = Positions(0, Head(pipe).n) \cup PinPipePos(Tail(pipe), r) OBVIOUS
    <2>1. \A p0 : p0 \in PinPipePos(pipe, r) <=> p0 \in Positions(0, Head(pipe).n) \cup PinPipePos(Tail(pipe), r)
      BY ONLY <1>3, Head(pipe).t = "pin" /\ Head(pipe).r = r
    <2> QED BY ONLY <2>1, Zenon
  <1>5b. ~(Head(pipe).t = "pin" /\ Head(pipe).r = r) =>
            PinPipePos(Tail(pipe), r) = PinPipePos(pipe, r)
    <2> SUFFICES ASSUME ~(Head(pipe).t = "pin" /\ Head(pipe).r = r)
                 PROVE  PinPipePos(Tail(pipe), r) = PinPipePos(pipe, r) OBVIOUS
    <2>1. \A p0 : p0 \in PinPipePos(Tail(pipe), r) <=> p0 \in PinPipePos(pipe, r)
      BY ONLY <1>3, ~(Head(pipe).t = "pin" /\ Head(pipe).r = r)
    <2> QED BY ONLY <2>1, Zenon
  <1> QED BY ONLY <1>4a, <1>4b, <1>5a, <1>5b

LEMMA PipeTailPinEquiv ==
  ASSUME NEW pipe \in Seq(AllReqs), pipe # <<>>, NEW r \in Req,
         ~(Head(pipe).t = "pin" /\ Head(pipe).r = r)
  PROVE  /\ ((\E q0 \in Elems(Tail(pipe)) : q0.t = "pin" /\ q0.r = r)
             <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
         /\ ((\E i \in 1..Len(Tail(pipe)) : Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r)
             <=> (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r))
  <1>1. Tail(pipe) \in Seq(AllReqs) /\ Len(pipe) \in Nat /\ Len(pipe) >= 1
        /\ Len(Tail(pipe)) = Len(pipe) - 1 /\ pipe[1] = Head(pipe)
        /\ \A i \in 1..Len(Tail(pipe)) : Tail(pipe)[i] = pipe[i + 1]
    BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, HeadTailProperties, LenProperties
  <1>2. (\E i \in 1..Len(Tail(pipe)) : Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r)
        <=> (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
    <2>1. (\E i \in 1..Len(Tail(pipe)) : Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r)
          => (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
      <3> SUFFICES ASSUME NEW i \in 1..Len(Tail(pipe)), Tail(pipe)[i].t = "pin", Tail(pipe)[i].r = r
                   PROVE  \E j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r OBVIOUS
      <3>1. i + 1 \in 1..Len(pipe) /\ pipe[i + 1] = Tail(pipe)[i] BY ONLY <1>1, i \in 1..Len(Tail(pipe))
      <3> QED BY ONLY <3>1, Tail(pipe)[i].t = "pin", Tail(pipe)[i].r = r
    <2>2. (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
          => (\E i \in 1..Len(Tail(pipe)) : Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r)
      <3> SUFFICES ASSUME NEW i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r
                   PROVE  \E j \in 1..Len(Tail(pipe)) : Tail(pipe)[j].t = "pin" /\ Tail(pipe)[j].r = r OBVIOUS
      <3>1. i > 1 /\ i - 1 \in 1..Len(Tail(pipe)) /\ Tail(pipe)[i - 1] = pipe[i]
        BY ONLY <1>1, i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r, ~(Head(pipe).t = "pin" /\ Head(pipe).r = r)
      <3> QED BY ONLY <3>1, pipe[i].t = "pin", pipe[i].r = r
    <2> QED BY ONLY <2>1, <2>2
  <1> QED BY ONLY <1>2 DEF Elems

LEMMA PipeTailPinOrder ==
  ASSUME NEW pipe \in Seq(AllReqs), pipe # <<>>, NEW r \in Req,
         (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
            \A i, j \in 1..Len(pipe) :
               pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j
  PROVE  (\E i \in 1..Len(Tail(pipe)) : Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r) =>
            \A i, j \in 1..Len(Tail(pipe)) :
               Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r /\ Tail(pipe)[j].t = "alloc" /\ Tail(pipe)[j].r = r => i < j
  <1> SUFFICES ASSUME \E i0 \in 1..Len(Tail(pipe)) : Tail(pipe)[i0].t = "pin" /\ Tail(pipe)[i0].r = r,
                      NEW i \in 1..Len(Tail(pipe)), NEW j \in 1..Len(Tail(pipe)),
                      Tail(pipe)[i].t = "pin", Tail(pipe)[i].r = r,
                      Tail(pipe)[j].t = "alloc", Tail(pipe)[j].r = r
               PROVE  i < j OBVIOUS
  <1>1. Len(pipe) \in Nat /\ Len(pipe) >= 1 /\ Len(Tail(pipe)) = Len(pipe) - 1
        /\ \A k \in 1..Len(Tail(pipe)) : Tail(pipe)[k] = pipe[k + 1]
    BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, HeadTailProperties, LenProperties
  <1>2. i + 1 \in 1..Len(pipe) /\ j + 1 \in 1..Len(pipe)
        /\ pipe[i + 1].t = "pin" /\ pipe[i + 1].r = r
        /\ pipe[j + 1].t = "alloc" /\ pipe[j + 1].r = r
    BY ONLY <1>1, i \in 1..Len(Tail(pipe)), j \in 1..Len(Tail(pipe)),
            Tail(pipe)[i].t = "pin", Tail(pipe)[i].r = r, Tail(pipe)[j].t = "alloc", Tail(pipe)[j].r = r
  <1>3. i + 1 < j + 1 BY ONLY <1>2, (\E k \in 1..Len(pipe) : pipe[k].t = "pin" /\ pipe[k].r = r) =>
            \A a, b \in 1..Len(pipe) :
               pipe[a].t = "pin" /\ pipe[a].r = r /\ pipe[b].t = "alloc" /\ pipe[b].r = r => a < b
  <1> QED BY ONLY <1>1, <1>3, i \in 1..Len(Tail(pipe)), j \in 1..Len(Tail(pipe))

LEMMA PipeAllocValidMono ==
  ASSUME NEW pp, NEW pp2, NEW pipe \in Seq(AllReqs), NEW r \in Req,
         PipeAllocValid(pp, pipe, r),
         \A i \in Pos : pp.pos[r][i] = None => pp2.pos[r][i] = None
  PROVE  PipeAllocValid(pp2, pipe, r)
  <1>1. \A i \in 1..Len(pipe) :
          pipe[i].t = "alloc" /\ pipe[i].r = r =>
             /\ pipe[i].n >= 1 /\ pipe[i].at + pipe[i].n <= Total[r]
             /\ \A pos \in Positions(pipe[i].at, pipe[i].n) : pp2.pos[r][pos] = None
    <2> SUFFICES ASSUME NEW i \in 1..Len(pipe), pipe[i].t = "alloc", pipe[i].r = r
                 PROVE  pipe[i].n >= 1 /\ pipe[i].at + pipe[i].n <= Total[r]
                        /\ \A pos \in Positions(pipe[i].at, pipe[i].n) : pp2.pos[r][pos] = None OBVIOUS
    <2>1. pipe[i] \in AllocReqs /\ pipe[i].at \in Nat /\ pipe[i].n \in Nat
      BY ONLY pipe \in Seq(AllReqs), i \in 1..Len(pipe), pipe[i].t = "alloc", ElementOfSeq, AllReqsTag, PosProp DEF AllocReqs
    <2>2. pipe[i].n >= 1 /\ pipe[i].at + pipe[i].n <= Total[r]
          /\ \A pos \in Positions(pipe[i].at, pipe[i].n) : pp.pos[r][pos] = None
      BY ONLY PipeAllocValid(pp, pipe, r), i \in 1..Len(pipe), pipe[i].t = "alloc", pipe[i].r = r DEF PipeAllocValid
    <2>3. pipe[i].at + pipe[i].n <= MaxT BY ONLY <2>1, <2>2, r \in Req, ReqProp, MaxTProp
    <2>4. Positions(pipe[i].at, pipe[i].n) \subseteq Pos BY ONLY <2>1, <2>3, PositionsProp
    <2> QED BY ONLY <2>2, <2>4, \A p0 \in Pos : pp.pos[r][p0] = None => pp2.pos[r][p0] = None
  <1>2. \A i \in 1..Len(pipe) :
          pipe[i].t = "pin" /\ pipe[i].r = r =>
             /\ pipe[i].n >= 1 /\ pipe[i].n <= Prompt[r] - 1
             /\ \A pos \in Positions(0, pipe[i].n) : pp2.pos[r][pos] = None
    <2> SUFFICES ASSUME NEW i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r
                 PROVE  pipe[i].n >= 1 /\ pipe[i].n <= Prompt[r] - 1
                        /\ \A pos \in Positions(0, pipe[i].n) : pp2.pos[r][pos] = None OBVIOUS
    <2>1. pipe[i] \in PinReqs /\ pipe[i].n \in Nat
      BY ONLY pipe \in Seq(AllReqs), i \in 1..Len(pipe), pipe[i].t = "pin", ElementOfSeq, AllReqsTag DEF PinReqs
    <2>2. pipe[i].n >= 1 /\ pipe[i].n <= Prompt[r] - 1
          /\ \A pos \in Positions(0, pipe[i].n) : pp.pos[r][pos] = None
      BY ONLY PipeAllocValid(pp, pipe, r), i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r DEF PipeAllocValid
    <2>3. 0 + pipe[i].n <= MaxT BY ONLY <2>1, <2>2, r \in Req, ReqProp, MaxTProp
    <2>4. Positions(0, pipe[i].n) \subseteq Pos BY ONLY <2>1, <2>3, PositionsProp
    <2> QED BY ONLY <2>2, <2>4, \A p0 \in Pos : pp.pos[r][p0] = None => pp2.pos[r][p0] = None
  <1>3. \A i, j \in 1..Len(pipe) :
          i # j /\ HasReq(pipe[i], r) /\ HasReq(pipe[j], r) =>
             /\ (pipe[i].t = "alloc" /\ pipe[j].t = "alloc" =>
                    Positions(pipe[i].at, pipe[i].n) \cap Positions(pipe[j].at, pipe[j].n) = {})
             /\ (pipe[i].t = "alloc" /\ pipe[j].t = "pin" =>
                    Positions(pipe[i].at, pipe[i].n) \cap Positions(0, pipe[j].n) = {})
             /\ ~(pipe[i].t = "pin" /\ pipe[j].t = "pin")
    BY ONLY PipeAllocValid(pp, pipe, r), Zenon DEF PipeAllocValid
  <1> QED BY ONLY <1>1, <1>2, <1>3, Zenon DEF PipeAllocValid

LEMMA PipeAllocValidTail ==
  ASSUME NEW pp, NEW pp2, NEW pipe \in Seq(AllReqs), pipe # <<>>, NEW r \in Req,
         PipeAllocValid(pp, pipe, r),
         pp2.pos[r] = pp.pos[r]
  PROVE  PipeAllocValid(pp2, Tail(pipe), r)
  <1>1. Tail(pipe) \in Seq(AllReqs) /\ Len(pipe) \in Nat /\ Len(pipe) >= 1
        /\ Len(Tail(pipe)) = Len(pipe) - 1
        /\ \A i \in 1..Len(Tail(pipe)) : Tail(pipe)[i] = pipe[i + 1]
    BY ONLY pipe \in Seq(AllReqs), pipe # <<>>, HeadTailProperties, LenProperties
  <1>2. \A i \in 1..Len(Tail(pipe)) :
          Tail(pipe)[i].t = "alloc" /\ Tail(pipe)[i].r = r =>
             /\ Tail(pipe)[i].n >= 1 /\ Tail(pipe)[i].at + Tail(pipe)[i].n <= Total[r]
             /\ \A pos \in Positions(Tail(pipe)[i].at, Tail(pipe)[i].n) : pp2.pos[r][pos] = None
    <2> SUFFICES ASSUME NEW i \in 1..Len(Tail(pipe)), Tail(pipe)[i].t = "alloc", Tail(pipe)[i].r = r
                 PROVE  Tail(pipe)[i].n >= 1 /\ Tail(pipe)[i].at + Tail(pipe)[i].n <= Total[r]
                        /\ \A pos \in Positions(Tail(pipe)[i].at, Tail(pipe)[i].n) : pp2.pos[r][pos] = None OBVIOUS
    <2>1. i + 1 \in 1..Len(pipe) /\ pipe[i + 1] = Tail(pipe)[i] BY ONLY <1>1, i \in 1..Len(Tail(pipe))
    <2> QED BY ONLY PipeAllocValid(pp, pipe, r), pp2.pos[r] = pp.pos[r], <2>1, Tail(pipe)[i].t = "alloc", Tail(pipe)[i].r = r DEF PipeAllocValid
  <1>3. \A i \in 1..Len(Tail(pipe)) :
          Tail(pipe)[i].t = "pin" /\ Tail(pipe)[i].r = r =>
             /\ Tail(pipe)[i].n >= 1 /\ Tail(pipe)[i].n <= Prompt[r] - 1
             /\ \A pos \in Positions(0, Tail(pipe)[i].n) : pp2.pos[r][pos] = None
    <2> SUFFICES ASSUME NEW i \in 1..Len(Tail(pipe)), Tail(pipe)[i].t = "pin", Tail(pipe)[i].r = r
                 PROVE  Tail(pipe)[i].n >= 1 /\ Tail(pipe)[i].n <= Prompt[r] - 1
                        /\ \A pos \in Positions(0, Tail(pipe)[i].n) : pp2.pos[r][pos] = None OBVIOUS
    <2>1. i + 1 \in 1..Len(pipe) /\ pipe[i + 1] = Tail(pipe)[i] BY ONLY <1>1, i \in 1..Len(Tail(pipe))
    <2> QED BY ONLY PipeAllocValid(pp, pipe, r), pp2.pos[r] = pp.pos[r], <2>1, Tail(pipe)[i].t = "pin", Tail(pipe)[i].r = r DEF PipeAllocValid
  <1>4. \A i, j \in 1..Len(Tail(pipe)) :
          i # j /\ HasReq(Tail(pipe)[i], r) /\ HasReq(Tail(pipe)[j], r) =>
             /\ (Tail(pipe)[i].t = "alloc" /\ Tail(pipe)[j].t = "alloc" =>
                    Positions(Tail(pipe)[i].at, Tail(pipe)[i].n) \cap Positions(Tail(pipe)[j].at, Tail(pipe)[j].n) = {})
             /\ (Tail(pipe)[i].t = "alloc" /\ Tail(pipe)[j].t = "pin" =>
                    Positions(Tail(pipe)[i].at, Tail(pipe)[i].n) \cap Positions(0, Tail(pipe)[j].n) = {})
             /\ ~(Tail(pipe)[i].t = "pin" /\ Tail(pipe)[j].t = "pin")
    <2> SUFFICES ASSUME NEW i \in 1..Len(Tail(pipe)), NEW j \in 1..Len(Tail(pipe)),
                        i # j, HasReq(Tail(pipe)[i], r), HasReq(Tail(pipe)[j], r)
                 PROVE  /\ (Tail(pipe)[i].t = "alloc" /\ Tail(pipe)[j].t = "alloc" =>
                               Positions(Tail(pipe)[i].at, Tail(pipe)[i].n) \cap Positions(Tail(pipe)[j].at, Tail(pipe)[j].n) = {})
                        /\ (Tail(pipe)[i].t = "alloc" /\ Tail(pipe)[j].t = "pin" =>
                               Positions(Tail(pipe)[i].at, Tail(pipe)[i].n) \cap Positions(0, Tail(pipe)[j].n) = {})
                        /\ ~(Tail(pipe)[i].t = "pin" /\ Tail(pipe)[j].t = "pin") OBVIOUS
    <2>1. i + 1 \in 1..Len(pipe) /\ j + 1 \in 1..Len(pipe) /\ i + 1 # j + 1
          /\ pipe[i + 1] = Tail(pipe)[i] /\ pipe[j + 1] = Tail(pipe)[j]
      BY ONLY <1>1, i \in 1..Len(Tail(pipe)), j \in 1..Len(Tail(pipe)), i # j
    <2> QED BY ONLY PipeAllocValid(pp, pipe, r), <2>1, HasReq(Tail(pipe)[i], r), HasReq(Tail(pipe)[j], r) DEF PipeAllocValid
  <1> QED BY ONLY <1>2, <1>3, <1>4, Zenon DEF PipeAllocValid

LEMMA OutInvNoOpTake ==
  ASSUME NEW ss, NEW pp, NEW pp2, NEW sqq, NEW cqq, NEW c,
         OutInvAt(ss, pp, sqq, cqq),
         sqq \in Seq(AllReqs), sqq # <<>>,
         cqq \in Seq(AllAns), c \in AllAns, c.q = Head(sqq),
         pp2.defer = pp.defer
  PROVE  OutInvAt(ss, pp2, Tail(sqq), Append(cqq, c))
  <1> DEFINE sq2 == Tail(sqq)
             cq2 == Append(cqq, c)
             q == Head(sqq)
  <1>0. sq2 \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ Len(sqq) >= 1 /\ Len(sq2) = Len(sqq) - 1
        /\ q = sqq[1] /\ Elems(sq2) \subseteq Elems(sqq) /\ \A i \in 1..Len(sq2) : sq2[i] = sqq[i + 1]
    BY ONLY sqq \in Seq(AllReqs), sqq # <<>>, HeadTailProperties, LenProperties DEF Elems
  <1>1. \A r \in AllReqs :
          CountReq(ss.out, r) = CountReq(sq2, r) + (IF r \in pp2.defer THEN 1 ELSE 0) + CountAns(cq2, r)
    <2> SUFFICES ASSUME NEW r \in AllReqs PROVE
          CountReq(ss.out, r) = CountReq(sq2, r) + (IF r \in pp2.defer THEN 1 ELSE 0) + CountAns(cq2, r) OBVIOUS
    <2>1. CountReq(sqq, r) = (IF q = r THEN 1 ELSE 0) + CountReq(sq2, r)
          /\ CountReq(sq2, r) \in Nat
      BY ONLY sqq \in Seq(AllReqs), sqq # <<>>, <1>0, r \in AllReqs, CountReqTail, CountReqPos
    <2>2. CountAns(cq2, r) = CountAns(cqq, r) + (IF q = r THEN 1 ELSE 0)
          /\ CountAns(cqq, r) \in Nat
      BY ONLY cqq \in Seq(AllAns), c \in AllAns, c.q = q, r \in AllReqs, CountAnsAppend, CountAnsPos
    <2> QED BY ONLY OutInvAt(ss, pp, sqq, cqq), pp2.defer = pp.defer, r \in AllReqs, <2>1, <2>2 DEF OutInvAt
  <1>2. (\A r \in Elems(sq2) : r.t \in Stamped => r \notin pp2.defer)
        /\ (\A i, j \in 1..Len(sq2) : i # j /\ sq2[i].t \in Stamped => sq2[i] # sq2[j])
    BY ONLY OutInvAt(ss, pp, sqq, cqq), pp2.defer = pp.defer, <1>0 DEF OutInvAt
  <1>3. SumSeq(ss.out, AllocN) = SumSeq(sq2, AllocN) + SumSeq(cq2, LAMBDA a : AllocN(a.q))
    <2>1. SumSeq(ss.out, AllocN) = SumSeq(sqq, AllocN) + SumSeq(cqq, LAMBDA a : AllocN(a.q))
      BY ONLY OutInvAt(ss, pp, sqq, cqq), Zenon DEF OutInvAt
    <2>2. SumSeq(sq2, AllocN) + SumSeq(cq2, LAMBDA a : AllocN(a.q))
          = SumSeq(sqq, AllocN) + SumSeq(cqq, LAMBDA a : AllocN(a.q))
      BY ONLY sqq \in Seq(AllReqs), sqq # <<>>, cqq \in Seq(AllAns), c \in AllAns, c.q = q, SumSeqAllocNStep
    <2> QED BY ONLY <2>1, <2>2, Isa
  <1> QED BY ONLY <1>1, <1>2, <1>3, Zenon DEF OutInvAt

LEMMA StoreInvNoOpTake ==
  ASSUME NEW ss, NEW pp, NEW pp2, NEW sqq, NEW cqq, NEW hh, NEW c,
         StoreInvAt(ss, pp, sqq, cqq, hh),
         sqq \in Seq(AllReqs), sqq # <<>>, ss.held \in Seq(AllReqs),
         cqq \in Seq(AllAns), c \in AllAns,
         Head(sqq).t # "store", c.t # "stored",
         pp2.hstores = pp.hstores, pp2.hfree = pp.hfree
  PROVE  StoreInvAt(ss, pp2, Tail(sqq), Append(cqq, c), hh)
  <1> DEFINE sq2 == Tail(sqq)
             cq2 == Append(cqq, c)
             pipe == sqq \o ss.held
             pipe2 == sq2 \o ss.held
  <1>0. /\ sq2 \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ Len(sqq) >= 1 /\ Len(sq2) = Len(sqq) - 1
        /\ (\A i \in 1..Len(sq2) : sq2[i] = sqq[i + 1])
        /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
        /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) - 1
        /\ (\A i \in 1..Len(pipe2) : pipe2[i] = pipe[i + 1])
        /\ cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cq2) = Len(cqq) + 1
        /\ (\A i \in 1..Len(cqq) : cq2[i] = cqq[i]) /\ cq2[Len(cqq) + 1] = c
    <2>1. sq2 \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ Len(sqq) >= 1 /\ Len(sq2) = Len(sqq) - 1
          /\ (\A i \in 1..Len(sq2) : sq2[i] = sqq[i + 1])
      BY ONLY sqq \in Seq(AllReqs), sqq # <<>>, HeadTailProperties, LenProperties
    <2>2. Len(ss.held) \in Nat /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
          /\ Len(pipe) = Len(sqq) + Len(ss.held) /\ Len(pipe2) = Len(sq2) + Len(ss.held)
      BY ONLY sqq \in Seq(AllReqs), ss.held \in Seq(AllReqs), <2>1, ConcatProperties, LenProperties
    <2>3. \A i \in 1..Len(pipe2) : pipe2[i] = pipe[i + 1]
      BY ONLY sqq \in Seq(AllReqs), ss.held \in Seq(AllReqs), <2>1, <2>2, ConcatProperties
    <2>4. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cq2) = Len(cqq) + 1
          /\ (\A i \in 1..Len(cqq) : cq2[i] = cqq[i]) /\ cq2[Len(cqq) + 1] = c
      BY ONLY cqq \in Seq(AllAns), c \in AllAns, AppendProperties, LenProperties
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4
  <1>1. ss.stores + SumSeq(cq2, OkStore) = pp2.hstores
    <2>1. ss.stores + SumSeq(cqq, OkStore) = pp.hstores BY ONLY StoreInvAt(ss, pp, sqq, cqq, hh), Zenon DEF StoreInvAt
    <2>2. SumSeq(cq2, OkStore) = SumSeq(cqq, OkStore) + OkStore(c) /\ SumSeq(cqq, OkStore) \in Nat
      BY ONLY cqq \in Seq(AllAns), c \in AllAns, SumSeqOkStoreAppend
    <2>3. OkStore(c) = 0 BY ONLY c.t # "stored" DEF OkStore
    <2>4. SumSeq(cq2, OkStore) = SumSeq(cqq, OkStore) BY ONLY <2>2, <2>3, Isa
    <2> QED BY ONLY <2>1, <2>4, pp2.hstores = pp.hstores, Isa
  <1>2. \A i \in 1..Len(cqq) : SubSeq(cq2, 1, i - 1) = SubSeq(cqq, 1, i - 1)
    BY ONLY cqq \in Seq(AllAns), c \in AllAns, AppendAnsPrefix
  <1>3. /\ (\A i \in 1..Len(cq2) :
              cq2[i].t = "stored" /\ ~cq2[i].ok =>
                 /\ cq2[i].host[1] = ss.stores + SumSeq(SubSeq(cq2, 1, i - 1), OkStore)
                 /\ (cq2[i].full => cq2[i].host[2] = 0))
        /\ (\A k \in Keys : hh.storeAt[k] # <<>> => hh.storeAt[k][1] <= pp2.hstores)
        /\ (\A k \in Keys :
              ss.refused[k] # <<>> =>
                 /\ hh.storeAt[k] # <<>>
                 /\ ss.refused[k][1] = hh.storeAt[k][1]
                 /\ ss.refused[k][1] <= ss.stores
                 /\ (ss.refused[k][2] <= HostUnits => hh.storeAt[k][2] = 0))
        /\ (\A i \in 1..Len(pipe2) :
              pipe2[i].t = "store" /\ pipe2[i].again =>
                 /\ hh.storeAt[pipe2[i].k] # <<>>
                 /\ (pp2.hstores > hh.storeAt[pipe2[i].k][1]
                     \/ (hh.storeAt[pipe2[i].k][2] = 0 /\ pp2.hfree > 0))
                 /\ ~\E j \in 1..Len(cq2) : cq2[j].t = "stored" /\ cq2[j].q.k = pipe2[i].k
                 /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k)
        /\ (\A i \in 1..Len(cq2) :
              cq2[i].t = "stored" /\ cq2[i].q.again =>
                 /\ ~\E j \in 1..(i - 1) : cq2[j].t = "stored" /\ cq2[j].q.k = cq2[i].q.k
                 /\ (~cq2[i].ok => cq2[i].host # hh.storeAt[cq2[i].q.k]))
    <2>0. /\ (\A i \in 1..Len(cqq) :
                cqq[i].t = "stored" /\ ~cqq[i].ok =>
                   /\ cqq[i].host[1] = ss.stores + SumSeq(SubSeq(cqq, 1, i - 1), OkStore)
                   /\ (cqq[i].full => cqq[i].host[2] = 0))
          /\ (\A k \in Keys : hh.storeAt[k] # <<>> => hh.storeAt[k][1] <= pp.hstores)
          /\ (\A k \in Keys :
                ss.refused[k] # <<>> =>
                   /\ hh.storeAt[k] # <<>>
                   /\ ss.refused[k][1] = hh.storeAt[k][1]
                   /\ ss.refused[k][1] <= ss.stores
                   /\ (ss.refused[k][2] <= HostUnits => hh.storeAt[k][2] = 0))
          /\ (\A i \in 1..Len(pipe) :
                pipe[i].t = "store" /\ pipe[i].again =>
                   /\ hh.storeAt[pipe[i].k] # <<>>
                   /\ (pp.hstores > hh.storeAt[pipe[i].k][1]
                       \/ (hh.storeAt[pipe[i].k][2] = 0 /\ pp.hfree > 0))
                   /\ ~\E j \in 1..Len(cqq) : cqq[j].t = "stored" /\ cqq[j].q.k = pipe[i].k
                   /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k)
          /\ (\A i \in 1..Len(cqq) :
                cqq[i].t = "stored" /\ cqq[i].q.again =>
                   /\ ~\E j \in 1..(i - 1) : cqq[j].t = "stored" /\ cqq[j].q.k = cqq[i].q.k
                   /\ (~cqq[i].ok => cqq[i].host # hh.storeAt[cqq[i].q.k]))
      BY ONLY StoreInvAt(ss, pp, sqq, cqq, hh), Zenon DEF StoreInvAt
    <2> QED BY ONLY <2>0, <1>0, <1>2, c.t # "stored", pp2.hstores = pp.hstores, pp2.hfree = pp.hfree
  <1> QED BY ONLY <1>1, <1>3, Zenon DEF StoreInvAt

LEMMA OwnerInvNoOpTake ==
  ASSUME NEW ss, NEW pp, NEW pp2, NEW xx, NEW sqq, NEW cqq, NEW c,
         OwnerInvAt(ss, pp, xx, sqq, cqq),
         sqq \in Seq(AllReqs), sqq # <<>>, ss.held \in Seq(AllReqs),
         cqq \in Seq(AllAns), c \in AllAns, c.q = Head(sqq),
         pp2.pos = pp.pos, pp2.defer = pp.defer,
         Head(sqq).t \notin {"alloc", "pin", "commit", "release", "detach"},
         c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"}
  PROVE  OwnerInvAt(ss, pp2, xx, Tail(sqq), Append(cqq, c))
  <1> DEFINE sq2 == Tail(sqq)
             cq2 == Append(cqq, c)
             q == Head(sqq)
             pipe == sqq \o ss.held
             pipe2 == sq2 \o ss.held
  <1>0. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs) /\ pipe # <<>>
        /\ Head(pipe) = q /\ Tail(pipe) = pipe2
        /\ Len(pipe) \in Nat /\ Len(pipe) >= 1 /\ Len(pipe2) = Len(pipe) - 1
        /\ pipe[1] = q /\ (\A i \in 1..Len(pipe2) : pipe2[i] = pipe[i + 1])
        /\ Elems(pipe2) \subseteq Elems(pipe)
        /\ cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cq2) = Len(cqq) + 1
        /\ (\A i \in 1..Len(cqq) : cq2[i] = cqq[i]) /\ cq2[Len(cqq) + 1] = c
        /\ Elems(cq2) = Elems(cqq) \cup {c}
    <2>1. sq2 \in Seq(AllReqs) /\ Len(sqq) \in Nat /\ Len(sqq) >= 1 /\ Len(sq2) = Len(sqq) - 1
          /\ q = sqq[1] /\ (\A i \in 1..Len(sq2) : sq2[i] = sqq[i + 1])
      BY ONLY sqq \in Seq(AllReqs), sqq # <<>>, HeadTailProperties, LenProperties
    <2>2. Len(ss.held) \in Nat /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
          /\ Len(pipe) = Len(sqq) + Len(ss.held) /\ Len(pipe2) = Len(sq2) + Len(ss.held)
          /\ pipe[1] = q /\ (\A i \in 1..Len(pipe2) : pipe2[i] = pipe[i + 1])
          /\ Elems(pipe2) \subseteq Elems(pipe)
      <3>1. Len(ss.held) \in Nat /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
            /\ Len(pipe) = Len(sqq) + Len(ss.held) /\ Len(pipe2) = Len(sq2) + Len(ss.held)
        BY ONLY sqq \in Seq(AllReqs), ss.held \in Seq(AllReqs), <2>1, ConcatProperties, LenProperties
      <3>2. pipe[1] = q BY ONLY sqq \in Seq(AllReqs), ss.held \in Seq(AllReqs), <2>1, <3>1, ConcatProperties
      <3>3. \A i \in 1..Len(pipe2) : pipe2[i] = pipe[i + 1]
        <4> SUFFICES ASSUME NEW i \in 1..Len(pipe2) PROVE pipe2[i] = pipe[i + 1] OBVIOUS
        <4>1. CASE i <= Len(sq2)
          <5>1. i + 1 \in 1..Len(sqq) BY ONLY <2>1, <3>1, <4>1, i \in 1..Len(pipe2)
          <5>2. pipe2[i] = sq2[i] /\ pipe[i + 1] = sqq[i + 1]
            BY ONLY sqq \in Seq(AllReqs), ss.held \in Seq(AllReqs), <2>1, <3>1, <4>1, <5>1, i \in 1..Len(pipe2), ConcatProperties
          <5> QED BY ONLY <2>1, <4>1, <5>2, i \in 1..Len(pipe2)
        <4>2. CASE i > Len(sq2)
          <5>1. i + 1 > Len(sqq) /\ i - Len(sq2) = (i + 1) - Len(sqq) BY ONLY <2>1, <3>1, <4>2, i \in 1..Len(pipe2)
          <5>2. pipe2[i] = ss.held[i - Len(sq2)] /\ pipe[i + 1] = ss.held[(i + 1) - Len(sqq)]
            BY ONLY sqq \in Seq(AllReqs), ss.held \in Seq(AllReqs), <2>1, <3>1, <4>2, <5>1, i \in 1..Len(pipe2), ConcatProperties
          <5> QED BY ONLY <5>1, <5>2
        <4> QED BY ONLY <2>1, <3>1, <4>1, <4>2, i \in 1..Len(pipe2)
      <3>4. Elems(pipe2) \subseteq Elems(pipe) BY ONLY <2>1, <3>1, <3>3 DEF Elems
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4
    <2>3. pipe # <<>> /\ Head(pipe) = q /\ Tail(pipe) = pipe2
      <3>1. pipe # <<>> BY ONLY <2>1, <2>2, EmptySeq
      <3>2. Head(pipe) = pipe[1] /\ Tail(pipe) \in Seq(AllReqs) /\ Len(Tail(pipe)) = Len(pipe) - 1
            /\ \A i \in 1..Len(Tail(pipe)) : Tail(pipe)[i] = pipe[i + 1]
        BY ONLY <2>2, <3>1, HeadTailProperties
      <3> QED BY ONLY <2>1, <2>2, <3>1, <3>2, SeqEqual
    <2>4. cq2 \in Seq(AllAns) /\ Len(cqq) \in Nat /\ Len(cq2) = Len(cqq) + 1
          /\ (\A i \in 1..Len(cqq) : cq2[i] = cqq[i]) /\ cq2[Len(cqq) + 1] = c
          /\ Elems(cq2) = Elems(cqq) \cup {c}
      BY ONLY cqq \in Seq(AllAns), c \in AllAns, AppendProperties, LenProperties, ElemsAppend
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4
  <1>1. \A r \in Req :
          /\ ~HasReq(q, r)
          /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
          /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
          /\ AllocAnsPos(cq2, r) = AllocAnsPos(cqq, r)
          /\ PinAnsPos(cq2, r) = PinAnsPos(cqq, r)
          /\ PinAnsFullPos(cq2, r) = PinAnsFullPos(cqq, r)
          /\ FullAnsPos(cq2, r) = FullAnsPos(cqq, r)
          /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
          /\ CountAllocPinAns(cq2, r) = CountAllocPinAns(cqq, r)
    <2> SUFFICES ASSUME NEW r \in Req PROVE
          /\ ~HasReq(q, r)
          /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
          /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
          /\ AllocAnsPos(cq2, r) = AllocAnsPos(cqq, r)
          /\ PinAnsPos(cq2, r) = PinAnsPos(cqq, r)
          /\ PinAnsFullPos(cq2, r) = PinAnsFullPos(cqq, r)
          /\ FullAnsPos(cq2, r) = FullAnsPos(cqq, r)
          /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
          /\ CountAllocPinAns(cq2, r) = CountAllocPinAns(cqq, r) OBVIOUS
    <2>1. CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
          /\ CountAllocPinAns(cq2, r) = CountAllocPinAns(cqq, r)
          /\ ~HasReq(q, r)
      BY ONLY <1>0, cqq \in Seq(AllAns), c \in AllAns, r \in Req,
              q.t \notin {"alloc", "pin", "commit", "release", "detach"},
              c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"},
              CountAllocPinReqTailNoOp, CountAllocPinAnsNoOp DEF HasReq
    <2>2. AllocPipePos(pipe2, r) = AllocPipePos(pipe, r) /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
      BY ONLY <1>0, r \in Req, q.t \notin {"alloc", "pin", "commit", "release", "detach"}, AllocPinPipePosTail
    <2>3. AllocAnsPos(cq2, r) = AllocAnsPos(cqq, r) /\ PinAnsPos(cq2, r) = PinAnsPos(cqq, r)
          /\ PinAnsFullPos(cq2, r) = PinAnsFullPos(cqq, r) /\ FullAnsPos(cq2, r) = FullAnsPos(cqq, r)
      <3>1. \A p0 : p0 \in AllocAnsPos(cq2, r) <=> p0 \in AllocAnsPos(cqq, r)
        BY ONLY <1>0, c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"} DEF AllocAnsPos
      <3>2. \A p0 : p0 \in PinAnsPos(cq2, r) <=> p0 \in PinAnsPos(cqq, r)
        BY ONLY <1>0, c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"} DEF PinAnsPos
      <3>3. \A p0 : p0 \in PinAnsFullPos(cq2, r) <=> p0 \in PinAnsFullPos(cqq, r)
        BY ONLY <1>0, c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"} DEF PinAnsFullPos
      <3>4. \A p0 : p0 \in FullAnsPos(cq2, r) <=> p0 \in FullAnsPos(cqq, r)
        BY ONLY <1>0, c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"} DEF FullAnsPos
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, Zenon
    <2> QED BY ONLY <2>1, <2>2, <2>3
  <1>2. \A r \in Req : PipeAllocValid(pp2, pipe2, r) /\ CommitUnique(pp2, xx, pipe2, r)
    <2> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(pp2, pipe2, r) /\ CommitUnique(pp2, xx, pipe2, r) OBVIOUS
    <2>0. PipeAllocValid(pp, pipe, r) /\ CommitUnique(pp, xx, pipe, r)
      BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), r \in Req, Zenon DEF OwnerInvAt
    <2>1. PipeAllocValid(pp2, pipe2, r)
      BY ONLY <2>0, <1>0, pp2.pos = pp.pos, r \in Req, PipeAllocValidTail
    <2>2. CommitUnique(pp2, xx, pipe2, r)
      BY ONLY <2>0, <1>0, pp2.defer = pp.defer DEF CommitUnique
    <2> QED BY ONLY <2>1, <2>2
  <1>3. \A r \in Req : ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp2, xx, pipe2, cq2, r)
    <2> SUFFICES ASSUME NEW r \in Req, ss.st[r] \in {"wait", "done"}
                 PROVE  ReqIdleInv(ss, pp2, xx, pipe2, cq2, r) OBVIOUS
    <2>0. ReqIdleInv(ss, pp, xx, pipe, cqq, r)
      BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), r \in Req, ss.st[r] \in {"wait", "done"}, Zenon DEF OwnerInvAt
    <2>1. CASE ~ss.det[r]
      <3>0. (~\E q0 \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q0, r))
            /\ (~\E c0 \in Elems(cqq) : HasReq(c0.q, r))
        BY ONLY <2>0, <2>1, Zenon DEF ReqIdleInv
      <3>1. (~\E q0 \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp2.defer : HasReq(q0, r))
            /\ (~\E c0 \in Elems(cq2) : HasReq(c0.q, r))
        BY ONLY <3>0, <1>0, <1>1, r \in Req, c.q = q, pp2.defer = pp.defer
      <3> QED BY ONLY <2>0, <2>1, <3>1, pp2.pos = pp.pos, Zenon DEF ReqIdleInv
    <2>2. CASE ss.det[r]
      <3>0. DetachLoc(pp, xx, pipe, cqq, r) /\ (~\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r)
            /\ (~\E c0 \in Elems(cqq) : c0.t = "pinned" /\ c0.q.r = r)
        BY ONLY <2>0, <2>2, Zenon DEF ReqIdleInv
      <3>1. DetachLoc(pp2, xx, pipe2, cq2, r)
        <4>1. CASE \E d \in 1..Len(pipe) :
                     /\ pipe[d].t = "detach" /\ pipe[d].r = r
                     /\ ~\E q0 \in Elems(xx.stamping) : HasReq(q0, r)
                     /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                     /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                     /\ ~\E q0 \in pp.defer : q0.t = "detach" /\ q0.r = r
                     /\ ~\E c0 \in Elems(cqq) : c0.q.t = "detach" /\ c0.q.r = r
                     /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                     /\ \A q0 \in pp.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
          <5>1. PICK d \in 1..Len(pipe) :
                     /\ pipe[d].t = "detach" /\ pipe[d].r = r
                     /\ ~\E q0 \in Elems(xx.stamping) : HasReq(q0, r)
                     /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                     /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                     /\ ~\E q0 \in pp.defer : q0.t = "detach" /\ q0.r = r
                     /\ ~\E c0 \in Elems(cqq) : c0.q.t = "detach" /\ c0.q.r = r
                     /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                     /\ \A q0 \in pp.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
            BY ONLY <4>1
          <5>2. d > 1 /\ d - 1 \in 1..Len(pipe2) /\ pipe2[d - 1] = pipe[d]
            BY ONLY <5>1, <1>0, q.t \notin {"alloc", "pin", "commit", "release", "detach"}
          <5> QED BY ONLY <5>1, <5>2, <1>0, c.q = q, pp2.defer = pp.defer,
                          q.t \notin {"alloc", "pin", "commit", "release", "detach"} DEF DetachLoc
        <4>2. CASE ~(\E d \in 1..Len(pipe) :
                     /\ pipe[d].t = "detach" /\ pipe[d].r = r
                     /\ ~\E q0 \in Elems(xx.stamping) : HasReq(q0, r)
                     /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                     /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                     /\ ~\E q0 \in pp.defer : q0.t = "detach" /\ q0.r = r
                     /\ ~\E c0 \in Elems(cqq) : c0.q.t = "detach" /\ c0.q.r = r
                     /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                     /\ \A q0 \in pp.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s)
          BY ONLY <3>0, <4>2, <1>0, <1>1, r \in Req, c.q = q, pp2.pos = pp.pos, pp2.defer = pp.defer,
                  q.t \notin {"alloc", "pin", "commit", "release", "detach"} DEF DetachLoc
        <4> QED BY ONLY <4>1, <4>2
      <3>2. (~\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r)
            /\ (~\E c0 \in Elems(cq2) : c0.t = "pinned" /\ c0.q.r = r)
        BY ONLY <3>0, <1>0, c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"}
      <3> QED BY ONLY <2>0, <2>2, <3>1, <3>2, Zenon DEF ReqIdleInv
    <2> QED BY ONLY <2>1, <2>2
  <1>4. \A r \in Req : ss.st[r] = "adm" => ReqAdmInv(ss, pp2, xx, pipe2, cq2, r)
    <2> SUFFICES ASSUME NEW r \in Req, ss.st[r] = "adm"
                 PROVE  ReqAdmInv(ss, pp2, xx, pipe2, cq2, r) OBVIOUS
    <2>0. ReqAdmInv(ss, pp, xx, pipe, cqq, r)
      BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), r \in Req, ss.st[r] = "adm", Zenon DEF OwnerInvAt
    <2>0p. ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
           /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) <=> (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r))
      BY ONLY <1>0, r \in Req, q.t \notin {"alloc", "pin", "commit", "release", "detach"}, PipeTailPinEquiv
    <2>1. /\ (~\E q0 \in Elems(xx.stamping) \cup Elems(pipe2) \cup pp2.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
          /\ (~\E c0 \in Elems(cq2) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
          /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = ss.exp[r])
          /\ (\A i \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r => cq2[i].q.n = ss.exp[r] /\ cq2[i].m <= cq2[i].q.n)
          /\ (~\E i, j \in 1..Len(cq2) : i # j /\ cq2[i].t = "pinned" /\ cq2[j].t = "pinned" /\ cq2[i].q.r = r /\ cq2[j].q.r = r)
          /\ ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
          /\ ((\E c0 \in Elems(cq2) : c0.t = "pinned" /\ c0.q.r = r) <=> (\E c0 \in Elems(cqq) : c0.t = "pinned" /\ c0.q.r = r))
          /\ ((\E c0 \in Elems(cq2) : c0.t = "full" /\ c0.q.r = r) <=> (\E c0 \in Elems(cqq) : c0.t = "full" /\ c0.q.r = r))
      <3>0. /\ (~\E q0 \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
            /\ (~\E c0 \in Elems(cqq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
            /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = ss.exp[r])
            /\ (\A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r => cqq[i].q.n = ss.exp[r] /\ cqq[i].m <= cqq[i].q.n)
            /\ (~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned" /\ cqq[i].q.r = r /\ cqq[j].q.r = r)
        BY ONLY <2>0, Zenon DEF ReqAdmInv
      <3> QED BY ONLY <3>0, <1>0, <2>0p, c.q = q, pp2.defer = pp.defer,
                      q.t \notin {"alloc", "pin", "commit", "release", "detach"},
                      c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"}
    <2>2. /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                 /\ ~\E c0 \in Elems(cq2) : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                 /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j)
          /\ (\A i, j \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r /\ cq2[j].t \in {"allocated", "full"} /\ cq2[j].q.r = r => i < j)
          /\ (\A i, j \in 1..Len(cq2) :
                 i # j /\ cq2[i].t = "allocated" /\ cq2[j].t = "allocated" /\ cq2[i].q.r = r /\ cq2[j].q.r = r =>
                    Positions(cq2[i].q.at, cq2[i].q.n) \cap Positions(cq2[j].q.at, cq2[j].q.n) = {})
      <3>0. /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                   /\ ~\E c0 \in Elems(cqq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                   /\ \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
            /\ (\A i, j \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r => i < j)
            /\ (\A i, j \in 1..Len(cqq) :
                   i # j /\ cqq[i].t = "allocated" /\ cqq[j].t = "allocated" /\ cqq[i].q.r = r /\ cqq[j].q.r = r =>
                      Positions(cqq[i].q.at, cqq[i].q.n) \cap Positions(cqq[j].q.at, cqq[j].q.n) = {})
        BY ONLY <2>0, Zenon DEF ReqAdmInv
      <3>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
              /\ ~\E c0 \in Elems(cq2) : c0.t \in {"allocated", "full"} /\ c0.q.r = r
              /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
        <4>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                ~\E c0 \in Elems(cq2) : c0.t \in {"allocated", "full"} /\ c0.q.r = r
          BY ONLY <3>0, <1>0, <2>0p, c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"}
        <4>2. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
          BY ONLY <3>0, <1>0, r \in Req, PipeTailPinOrder
        <4> QED BY ONLY <4>1, <4>2
      <3>2. /\ (\A i, j \in 1..Len(cq2) : cq2[i].t = "pinned" /\ cq2[i].q.r = r /\ cq2[j].t \in {"allocated", "full"} /\ cq2[j].q.r = r => i < j)
            /\ (\A i, j \in 1..Len(cq2) :
                   i # j /\ cq2[i].t = "allocated" /\ cq2[j].t = "allocated" /\ cq2[i].q.r = r /\ cq2[j].q.r = r =>
                      Positions(cq2[i].q.at, cq2[i].q.n) \cap Positions(cq2[j].q.at, cq2[j].q.n) = {})
        BY ONLY <3>0, <1>0, c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"}
      <3> QED BY ONLY <3>1, <3>2
    <2>3. /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
          /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
          /\ AllocAnsPos(cq2, r) = AllocAnsPos(cqq, r)
          /\ PinAnsPos(cq2, r) = PinAnsPos(cqq, r)
          /\ PinAnsFullPos(cq2, r) = PinAnsFullPos(cqq, r)
          /\ FullAnsPos(cq2, r) = FullAnsPos(cqq, r)
          /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
          /\ CountAllocPinAns(cq2, r) = CountAllocPinAns(cqq, r)
      BY ONLY <1>1, r \in Req
    <2> QED BY ONLY <2>0, <2>1, <2>2, <2>3, pp2.pos = pp.pos, Zenon DEF ReqAdmInv
  <1>5. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp2, xx, pipe2, cq2, r)
    <2>0. \A r \in Req : ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r)
      BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), Zenon DEF OwnerInvAt
    <2> QED BY ONLY <2>0, <1>0, <1>1, c.q = q, pp2.pos = pp.pos, pp2.defer = pp.defer,
                    q.t \notin {"alloc", "pin", "commit", "release", "detach"},
                    c.t \notin {"allocated", "full", "pinned", "committed", "duplicate"}
            DEF ReqRunInv
  <1> QED BY ONLY OwnerInvAt(ss, pp, xx, sqq, cqq), <1>2, <1>3, <1>4, <1>5, Zenon DEF OwnerInvAt

-----------------------------------------------------------------------------
(* PoolTake preserves SchedIndInv.                                         *)

THEOREM PoolTakeStep == SchedIndInv /\ PoolTake => SchedIndInv'
  <1> SUFFICES ASSUME SchedIndInv, PoolTake PROVE SchedIndInv' OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes, PoolTake
  <1> DEFINE q == Head(sq)
             pipe == sq \o s.held
             pipe2 == sq' \o s'.held
  <1>0. /\ SchedTypeInvAt(s, p, x, sq, cq, h)
        /\ StampInvAt(s, p, x, sq)
        /\ ObsInvAt(s, h)
        /\ OutInvAt(s, p, sq, cq)
        /\ StoreInvAt(s, p, sq, cq, h)
        /\ OwnerInvAt(s, p, x, sq, cq)
        /\ StaleInvAt(s, p, sq, cq, h)
    BY DEF SchedIndInv, SchedIndInvAt
  <1>a. /\ sq \in Seq(AllReqs) /\ sq # <<>> /\ s.held \in Seq(AllReqs)
        /\ sq' = Tail(sq) /\ sq' \in Seq(AllReqs) /\ q \in AllReqs
        /\ Len(sq) \in Nat /\ Len(sq) >= 1 /\ Len(sq') = Len(sq) - 1
        /\ q = sq[1] /\ q \in Elems(sq) /\ Elems(sq') \subseteq Elems(sq)
        /\ \A i \in 1..Len(sq') : sq'[i] = sq[i + 1]
        /\ s' = s /\ x' = x
        /\ q.t # "release"
    <2>1. sq \in Seq(AllReqs) /\ s.held \in Seq(AllReqs) BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
    <2>2. q \in AllReqs /\ Tail(sq) \in Seq(AllReqs)
          /\ Len(sq) \in Nat /\ Len(sq) >= 1 /\ Len(Tail(sq)) = Len(sq) - 1
          /\ q = sq[1] /\ \A i \in 1..Len(Tail(sq)) : Tail(sq)[i] = sq[i + 1]
      BY ONLY <2>1, sq # <<>>, HeadTailProperties, LenProperties
    <2>3. q \in Elems(sq) /\ Elems(Tail(sq)) \subseteq Elems(sq) BY ONLY <2>2 DEF Elems
    <2>4. q.t # "release" BY ONLY <1>0, <2>3 DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, sq # <<>>, sq' = Tail(sq), s' = s, x' = x
  <1>b. /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
        /\ pipe # <<>> /\ Head(pipe) = q /\ Tail(pipe) = pipe2
        /\ Len(pipe) \in Nat /\ Len(pipe) >= 1 /\ Len(pipe2) = Len(pipe) - 1
        /\ pipe[1] = q /\ \A i \in 1..Len(pipe2) : pipe2[i] = pipe[i + 1]
        /\ Elems(pipe) = Elems(sq) \cup Elems(s.held)
        /\ Elems(pipe2) \subseteq Elems(pipe)
        /\ q \in Elems(pipe)
    <2>1. pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
          /\ Len(pipe) = Len(sq) + Len(s.held) /\ Len(pipe2) = Len(sq') + Len(s.held)
      BY ONLY <1>a, ConcatProperties, LenProperties
    <2>2. Len(s.held) \in Nat BY ONLY <1>a, LenProperties
    <2>3. pipe[1] = q BY ONLY <1>a, <2>1, <2>2, ConcatProperties
    <2>4. \A i \in 1..Len(pipe2) : pipe2[i] = pipe[i + 1]
      <3> SUFFICES ASSUME NEW i \in 1..Len(pipe2) PROVE pipe2[i] = pipe[i + 1] OBVIOUS
      <3>1. CASE i <= Len(sq')
        <4>1. i + 1 <= Len(sq) BY ONLY <1>a, <3>1, i \in 1..Len(pipe2)
        <4>2. pipe2[i] = sq'[i] /\ pipe[i + 1] = sq[i + 1]
          BY ONLY <1>a, <2>1, <2>2, <3>1, <4>1, i \in 1..Len(pipe2), ConcatProperties
        <4> QED BY ONLY <1>a, <3>1, <4>2, i \in 1..Len(pipe2)
      <3>2. CASE i > Len(sq')
        <4>1. i + 1 > Len(sq) /\ i - Len(sq') = (i + 1) - Len(sq) BY ONLY <1>a, <3>2, i \in 1..Len(pipe2)
        <4>2. pipe2[i] = s.held[i - Len(sq')] /\ pipe[i + 1] = s.held[(i + 1) - Len(sq)]
          BY ONLY <1>a, <2>1, <2>2, <3>2, <4>1, i \in 1..Len(pipe2), ConcatProperties
        <4> QED BY ONLY <4>1, <4>2
      <3> QED BY ONLY <3>1, <3>2, <1>a, <2>1, <2>2, i \in 1..Len(pipe2)
    <2>5. pipe # <<>> /\ Head(pipe) = q /\ Tail(pipe) = pipe2
      <3>1. pipe # <<>> BY ONLY <1>a, <2>1, <2>2, EmptySeq
      <3>2. Head(pipe) = pipe[1] /\ Tail(pipe) \in Seq(AllReqs)
            /\ Len(Tail(pipe)) = Len(pipe) - 1
            /\ \A i \in 1..Len(Tail(pipe)) : Tail(pipe)[i] = pipe[i + 1]
        BY ONLY <2>1, <3>1, HeadTailProperties
      <3>3. Tail(pipe) = pipe2 BY ONLY <1>a, <2>1, <2>2, <2>4, <3>2, SeqEqual
      <3> QED BY ONLY <2>3, <3>1, <3>2, <3>3
    <2>6. Elems(pipe) = Elems(sq) \cup Elems(s.held) BY ONLY <1>a, ElemsConcat
    <2>7. Elems(pipe2) \subseteq Elems(pipe) BY ONLY <1>a, <2>1, <2>2, <2>4 DEF Elems
    <2> QED BY ONLY <1>a, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7
  <1>c. \A idx \in 1..Len(pipe2) :
          /\ LastVictims(IF q.t = "victims" THEN q.keys ELSE p.inst, SubSeq(pipe2, 1, idx - 1))
             = LastVictims(p.inst, SubSeq(pipe, 1, idx))
          /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q)
             = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
    <2> SUFFICES ASSUME NEW idx \in 1..Len(pipe2)
                 PROVE  /\ LastVictims(IF q.t = "victims" THEN q.keys ELSE p.inst, SubSeq(pipe2, 1, idx - 1))
                           = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                        /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q)
                           = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
      OBVIOUS
    <2>1. idx \in 1..Len(pipe) /\ idx + 1 \in 1..Len(pipe) BY ONLY <1>b, idx \in 1..Len(pipe2)
    <2>2. SubSeq(pipe, 1, idx) = <<q>> \o SubSeq(pipe2, 1, idx - 1)
          /\ SubSeq(pipe2, 1, idx - 1) \in Seq(AllReqs) /\ SubSeq(pipe, 1, idx) \in Seq(AllReqs)
      BY ONLY <1>b, <2>1, SubSeqTailShift
    <2>3. SubSeq(pipe, 1, idx + 1) = <<q>> \o SubSeq(pipe2, 1, idx)
          /\ SubSeq(pipe2, 1, idx) \in Seq(AllReqs) /\ SubSeq(pipe, 1, idx + 1) \in Seq(AllReqs)
      BY ONLY <1>b, <2>1, SubSeqTailShift
    <2>4. <<q>> \in Seq(AllReqs) /\ <<q>> = Append(<<>>, q) /\ <<>> \in Seq(AllReqs)
      <3>1. <<q>> = Append(<<>>, q) /\ <<>> \in Seq(AllReqs) BY ONLY <1>a, EmptySeq, AppendProperties
      <3> QED BY ONLY <1>a, <3>1, EmptySeq, AppendProperties
    <2>5. LastVictims(p.inst, SubSeq(pipe, 1, idx))
          = LastVictims(IF q.t = "victims" THEN q.keys ELSE p.inst, SubSeq(pipe2, 1, idx - 1))
      <3>1. LastVictims(p.inst, <<q>>) = IF q.t = "victims" THEN q.keys ELSE p.inst
        BY ONLY <1>a, <2>4, LastVictimsAppend, LastVictimsEmpty
      <3>2. LastVictims(p.inst, <<q>> \o SubSeq(pipe2, 1, idx - 1))
            = LastVictims(LastVictims(p.inst, <<q>>), SubSeq(pipe2, 1, idx - 1))
        BY ONLY <2>2, <2>4, LastVictimsConcat
      <3> QED BY ONLY <2>2, <3>1, <3>2
    <2>6. SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
      <3>1a. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
      <3>1b. AllocN(q) \in Nat BY ONLY <1>a, <3>1a
      <3>2. SumSeq(<<q>>, AllocN) = AllocN(q)
        <4>1. SumSeq(Append(<<>>, q), AllocN) = SumSeq(<<>>, AllocN) + AllocN(q)
          <5>0a. <<>> \in Seq(AllReqs) BY ONLY <2>4
          <5>0b. q \in AllReqs BY ONLY <1>a
          <5>1. HIDE DEF AllocN, q
          <5> QED BY ONLY <5>0a, <5>0b, SumSeqAppend, Isa
        <4>2. SumSeq(<<>>, AllocN) = 0 BY ONLY SumSeqEmpty, Isa
        <4> QED BY ONLY <2>4, <3>1b, <4>1, <4>2
      <3>3. SumSeq(<<q>> \o SubSeq(pipe2, 1, idx), AllocN)
            = SumSeq(<<q>>, AllocN) + SumSeq(SubSeq(pipe2, 1, idx), AllocN)
        <4>0a. <<q>> \in Seq(AllReqs) BY ONLY <2>4
        <4>0b. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <2>3
        <4>1. HIDE DEF AllocN, q, pipe2
        <4> QED BY ONLY <4>0a, <4>0b, <3>1a, SumSeqConcat, Isa
      <3>4. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
        <4>0. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <2>3
        <4>1. HIDE DEF AllocN, pipe2
        <4> QED BY ONLY <4>0, <3>1a, SumSeqNat, Isa
      <3> QED BY ONLY <2>3, <3>1b, <3>2, <3>3, <3>4
    <2> QED BY ONLY <2>5, <2>6

  \* Case 1: Stamped request moved from `sq` into `p.defer`.
  <1>1. CASE q.t \in Stamped
    <2>1. p' = [p EXCEPT !.defer = @ \cup {q}] /\ cq' = cq /\ h' = h BY <1>1 DEF Stamped
    <2>2. q \in StampedReqSet /\ q.t \in {"commit", "detach"} /\ q \notin p.defer /\ AllocN(q) = 0
      BY ONLY <1>0, <1>a, <1>1, AllReqsTag DEF StampedReqSet, Stamped, OutInvAt, AllocN
    <2>p. /\ p'.defer = p.defer \cup {q} /\ p'.free = p.free /\ p'.pos = p.pos
          /\ p'.cached = p.cached /\ p'.pins = p.pins /\ p'.inst = p.inst
          /\ p'.hcached = p.hcached /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores
          /\ p'.otherPriv = p.otherPriv /\ Evictable(p') = Evictable(p)
      BY ONLY <1>0, <2>1 DEF SchedTypeInvAt, PoolType, PoolShape, Evictable
    <2>3. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. PoolType(p') BY ONLY <1>0, <2>1, <2>2, <2>p DEF SchedTypeInvAt, PoolType, PoolShape
      <3>2. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <2>1, <2>p DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>a, <2>1, <3>1, <3>2 DEF SchedTypeInvAt
    <2>4. StampInvAt(s', p', x', sq')
      BY ONLY <1>0, <1>a, <2>p DEF StampInvAt
    <2>5. ObsInvAt(s', h')
      BY ONLY <1>0, <1>a, <2>1 DEF ObsInvAt
    <2>6. OutInvAt(s', p', sq', cq')
      <3>1. \A r \in AllReqs :
              CountReq(sq, r) = (IF q = r THEN 1 ELSE 0) + CountReq(sq', r) /\ CountReq(sq', r) \in Nat
        BY ONLY <1>a, CountReqTail, CountReqPos
      <3>2. \A r \in AllReqs :
              CountReq(s'.out, r) =
                CountReq(sq', r) + (IF r \in p'.defer THEN 1 ELSE 0) + CountAns(cq', r)
        BY ONLY <1>0, <1>a, <2>1, <2>2, <2>p, <3>1 DEF OutInvAt
      <3>3. (\A r \in Elems(sq') : r.t \in Stamped => r \notin p'.defer)
            /\ (\A i, j \in 1..Len(sq') : i # j /\ sq'[i].t \in Stamped => sq'[i] # sq'[j])
        <4>1. \A r \in Elems(sq') : r.t \in Stamped => r \notin p'.defer
          <5> SUFFICES ASSUME NEW r \in Elems(sq'), r.t \in Stamped PROVE r \notin p'.defer OBVIOUS
          <5>1. PICK idx \in 1..Len(sq') : sq'[idx] = r BY ONLY r \in Elems(sq') DEF Elems
          <5>2. idx + 1 \in 1..Len(sq) /\ idx + 1 # 1 /\ sq[idx + 1] = r BY ONLY <1>a, <5>1
          <5>3. r # q BY ONLY <1>0, <1>a, <1>1, <5>2 DEF OutInvAt
          <5> QED BY ONLY <1>0, <1>a, <2>p, <5>3, r \in Elems(sq'), r.t \in Stamped DEF OutInvAt
        <4>2. \A i, j \in 1..Len(sq') : i # j /\ sq'[i].t \in Stamped => sq'[i] # sq'[j]
          BY ONLY <1>0, <1>a DEF OutInvAt
        <4> QED BY ONLY <4>1, <4>2
      <3>4. SumSeq(s'.out, AllocN) = SumSeq(sq', AllocN) + SumSeq(cq', LAMBDA a : AllocN(a.q))
        <4>0. SumSeq(s.out, AllocN) = SumSeq(sq, AllocN) + SumSeq(cq, LAMBDA a : AllocN(a.q))
          BY ONLY <1>0, Zenon DEF OutInvAt
        <4>1. SumSeq(sq, AllocN) = AllocN(q) + SumSeq(sq', AllocN) /\ SumSeq(sq', AllocN) \in Nat
          <5>0. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
          <5>1. sq \in Seq(AllReqs) /\ sq # <<>> /\ Tail(sq) \in Seq(AllReqs) BY ONLY <1>a
          <5>2. HIDE DEF AllocN
          <5>3. SumSeq(sq, AllocN) = AllocN(Head(sq)) + SumSeq(Tail(sq), AllocN) /\ SumSeq(Tail(sq), AllocN) \in Nat
            BY ONLY <5>0, <5>1, SumSeqTail, SumSeqNat, Isa
          <5> QED BY ONLY <1>a, <5>3
        <4>2. SumSeq(sq, AllocN) = SumSeq(sq', AllocN) BY ONLY <2>2, <4>1, Isa
        <4> QED BY ONLY <1>a, <2>1, <4>0, <4>2, Isa
      <3> QED BY ONLY <3>2, <3>3, <3>4, Zenon DEF OutInvAt
    <2>7. StoreInvAt(s', p', sq', cq', h')
      BY ONLY <1>0, <1>a, <1>b, <2>1, <2>2, <2>p DEF StoreInvAt
    <2>8. OwnerInvAt(s', p', x', sq', cq')
      <3>1. \A r \in Req :
              /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
              /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
              /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE
              /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
              /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
              /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r) OBVIOUS
        <4>1. q.t \notin {"alloc", "pin"} BY ONLY <2>2
        <4>2. AllocPipePos(pipe2, r) = AllocPipePos(pipe, r) /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
          <5>1. \A p0 : p0 \in AllocPipePos(pipe2, r) <=> p0 \in AllocPipePos(pipe, r)
            BY ONLY <1>b, <4>1 DEF AllocPipePos
          <5>2. \A p0 : p0 \in PinPipePos(pipe2, r) <=> p0 \in PinPipePos(pipe, r)
            BY ONLY <1>b, <4>1 DEF PinPipePos
          <5> QED BY ONLY <5>1, <5>2, Zenon
        <4>3. CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
          BY ONLY <1>b, <4>1, r \in Req, CountAllocPinReqTailNoOp
        <4> QED BY ONLY <4>2, <4>3
      <3>2. \A r \in Req : PipeAllocValid(p', pipe2, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(p', pipe2, r) OBVIOUS
        <4>0. PipeAllocValid(p, pipe, r) BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>b, <2>p, r \in Req, PipeAllocValidTail
      <3>3. \A r \in Req : CommitUnique(p', x', pipe2, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE CommitUnique(p', x', pipe2, r) OBVIOUS
        <4>1. CommitUnique(p, x, pipe, r) BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt
        <4>2. \A qb \in Elems(pipe2) : qb.t = "commit" /\ qb.r = r /\ q.t = "commit" /\ q.r = r => qb.at # q.at
          <5> SUFFICES ASSUME NEW qb \in Elems(pipe2), qb.t = "commit", qb.r = r, q.t = "commit", q.r = r
                       PROVE  qb.at # q.at OBVIOUS
          <5>1. PICK idx \in 1..Len(pipe2) : pipe2[idx] = qb BY ONLY qb \in Elems(pipe2) DEF Elems
          <5>2. idx + 1 \in 1..Len(pipe) /\ idx + 1 # 1 /\ pipe[idx + 1] = qb BY ONLY <1>b, <5>1
          <5> QED BY ONLY <1>b, <4>1, <5>2, qb.t = "commit", qb.r = r, q.t = "commit", q.r = r DEF CommitUnique
        <4> QED BY ONLY <1>a, <1>b, <2>p, <4>1, <4>2 DEF CommitUnique
      <3>4. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', pipe2, cq', r)
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s', p', x', pipe2, cq', r) OBVIOUS
        <4>1. ReqIdleInv(s, p, x, pipe, cq, r)
          <5>0. \A r2 \in Req : s.st[r2] \in {"wait", "done"} => ReqIdleInv(s, p, x, pipe, cq, r2)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, r \in Req, s'.st[r] \in {"wait", "done"}
        <4>2. CASE ~s.det[r]
          BY ONLY <4>1, <4>2, <1>a, <1>b, <2>1, <2>p DEF ReqIdleInv
        <4>3. CASE s.det[r]
          <5>1. DetachLoc(p, x, pipe, cq, r) BY ONLY <4>1, <4>3 DEF ReqIdleInv
          <5>2. CASE \E d \in 1..Len(pipe) :
                       /\ pipe[d].t = "detach" /\ pipe[d].r = r
                       /\ ~\E qq \in Elems(x.stamping) : HasReq(qq, r)
                       /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                       /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                       /\ ~\E qq \in p.defer : qq.t = "detach" /\ qq.r = r
                       /\ ~\E c \in Elems(cq) : c.q.t = "detach" /\ c.q.r = r
                       /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                       /\ \A qq \in p.defer : qq.t = "commit" /\ qq.r = r => qq.s <= pipe[d].s
            <6>1. PICK d \in 1..Len(pipe) :
                       /\ pipe[d].t = "detach" /\ pipe[d].r = r
                       /\ ~\E qq \in Elems(x.stamping) : HasReq(qq, r)
                       /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                       /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                       /\ ~\E qq \in p.defer : qq.t = "detach" /\ qq.r = r
                       /\ ~\E c \in Elems(cq) : c.q.t = "detach" /\ c.q.r = r
                       /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                       /\ \A qq \in p.defer : qq.t = "commit" /\ qq.r = r => qq.s <= pipe[d].s
              BY ONLY <5>2
            <6>2. CASE d = 1
              <7>1. q.t = "detach" /\ q.r = r /\ q \in p'.defer BY ONLY <6>1, <6>2, <1>b, <2>p
              <7>2. ~\E qq \in Elems(pipe2) : HasReq(qq, r)
                <8> SUFFICES ASSUME NEW qq \in Elems(pipe2), HasReq(qq, r) PROVE FALSE OBVIOUS
                <8>1. PICK j \in 1..Len(pipe2) : pipe2[j] = qq BY ONLY qq \in Elems(pipe2) DEF Elems
                <8>2. j + 1 \in 2..Len(pipe) /\ pipe[j + 1] = qq BY ONLY <1>b, <8>1
                <8> QED BY ONLY <6>1, <6>2, <8>2, HasReq(qq, r)
              <7>3. \A qq \in p'.defer : qq.t = "commit" /\ qq.r = r => qq.s <= q.s
                BY ONLY <6>1, <6>2, <1>b, <2>p, <7>1
              <7>4. DetachLoc(p', x', pipe2, cq', r)
                BY ONLY <6>1, <7>1, <7>2, <7>3, <1>a, <2>1, <2>p DEF DetachLoc
              <7> QED BY ONLY <4>1, <4>3, <7>4, <1>a, <1>b, <2>1 DEF ReqIdleInv
            <6>3. CASE d > 1
              <7>1. ~(q.t = "detach" /\ q.r = r) BY ONLY <6>1, <6>3, <1>b
              <7>2. q.t = "commit" /\ q.r = r => q.s <= pipe[d].s BY ONLY <6>1, <6>3, <1>b
              <7>3. LET d2 == d - 1 IN
                    /\ d2 \in 1..Len(pipe2)
                    /\ pipe2[d2].t = "detach" /\ pipe2[d2].r = r
                    /\ ~\E qq \in Elems(x'.stamping) : HasReq(qq, r)
                    /\ ~\E j \in 1..Len(pipe2) : j # d2 /\ pipe2[j].t = "detach" /\ pipe2[j].r = r
                    /\ ~\E j \in (d2 + 1)..Len(pipe2) : HasReq(pipe2[j], r)
                    /\ ~\E qq \in p'.defer : qq.t = "detach" /\ qq.r = r
                    /\ ~\E c \in Elems(cq') : c.q.t = "detach" /\ c.q.r = r
                    /\ \A j \in 1..(d2 - 1) : pipe2[j].t = "commit" /\ pipe2[j].r = r => pipe2[j].s <= pipe2[d2].s
                    /\ \A qq \in p'.defer : qq.t = "commit" /\ qq.r = r => qq.s <= pipe2[d2].s
                BY ONLY <6>1, <6>3, <7>1, <7>2, <1>a, <1>b, <2>1, <2>p
              <7> QED BY ONLY <7>3, <4>1, <4>3, <1>a, <1>b, <2>1 DEF DetachLoc, ReqIdleInv
            <6> QED BY ONLY <6>1, <6>2, <6>3, <1>b
          <5>3. CASE ~(\E d \in 1..Len(pipe) :
                       /\ pipe[d].t = "detach" /\ pipe[d].r = r
                       /\ ~\E qq \in Elems(x.stamping) : HasReq(qq, r)
                       /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                       /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                       /\ ~\E qq \in p.defer : qq.t = "detach" /\ qq.r = r
                       /\ ~\E c \in Elems(cq) : c.q.t = "detach" /\ c.q.r = r
                       /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                       /\ \A qq \in p.defer : qq.t = "commit" /\ qq.r = r => qq.s <= pipe[d].s)
            <6>1. DetachLoc(p', x', pipe2, cq', r)
              BY ONLY <5>1, <5>3, <1>a, <1>b, <2>1, <2>p DEF DetachLoc, HasReq
            <6> QED BY ONLY <4>1, <4>3, <6>1, <1>a, <1>b, <2>1 DEF ReqIdleInv
          <5> QED BY ONLY <5>2, <5>3
        <4> QED BY ONLY <4>2, <4>3
      <3>5. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', pipe2, cq', r)
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                     PROVE  ReqAdmInv(s', p', x', pipe2, cq', r) OBVIOUS
        <4>0. ReqAdmInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, <1>a, r \in Req, s'.st[r] = "adm", Zenon DEF OwnerInvAt
        <4>1p. ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
               /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) <=> (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r))
          BY ONLY <1>b, <2>2, r \in Req, PipeTailPinEquiv
        <4>1. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
              /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = s'.exp[r])
              /\ ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
              /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                    (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r)
                    /\ (\A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j))
          <5>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s.exp[r])
                /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                      \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
            BY ONLY <4>0, Zenon DEF ReqAdmInv
          <5>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                  \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
            BY ONLY <5>0, <1>b, r \in Req, PipeTailPinOrder
          <5> QED BY ONLY <5>0, <5>1, <1>a, <1>b, <2>2, <2>p, <4>1p
        <4>2. AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
              /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
              /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
              /\ s' = s /\ x' = x /\ cq' = cq /\ p'.pos = p.pos
          BY ONLY <3>1, <1>a, <2>1, <2>p, r \in Req
        <4> QED BY ONLY <4>0, <4>1, <4>2 DEF ReqAdmInv
      <3>6. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', pipe2, cq', r)
        <4>0. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>1. p'.defer = p.defer \cup {q} /\ p'.pos = p.pos BY ONLY <2>p
        <4> QED BY ONLY <4>0, <4>1, <1>a, <1>b, <2>1, <2>2, <3>1 DEF ReqRunInv
      <3> QED BY ONLY <1>0, <1>a, <3>2, <3>3, <3>4, <3>5, <3>6, Zenon DEF OwnerInvAt
    <2>9. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastVictims(p'.inst, pipe2) = s'.vInst
        <4>0. LastVictims(p.inst, pipe) = s.vInst BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>b, <2>2, <2>p, LastVictimsTail
      <3>2. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe2[j].t = "pin" =>
                          \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                            pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                     PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe2[j].t = "pin" =>
                                     \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sq') =>
                                   /\ H = s'.vOrd
                                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                         AnsDropsKey(cq'[j], k) =>
                                            \E j2 \in (j + 1)..Len(cq') :
                                               /\ cq'[j2].t = "committed"
                                               /\ cq'[j2].q.k = k
                                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
          BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
        <4>2. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
          <5>1. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <2>2, <2>p, idx \in 1..Len(pipe2)
          <5>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
              BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5> QED BY ONLY <2>2, <5>1, <5>2, Isa
        <4> QED BY ONLY <4>0, <1>a, <1>b, <2>1, <2>p, <4>1, <4>2, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
      <3>3. /\ LastDoneVictims(s'.vLive, cq') = p'.inst
            /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A c \in Elems(cq') : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A c \in Elems(cq') :
                  c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                     c.q.r \in s'.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
            /\ (\A c \in Elems(cq') :
                  c.t = "committed" /\ s'.st[c.q.r] \in {"run", "drop"} => c.q.r \in p'.pins[c.q.k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A c \in Elems(cq') : c.t = "full" => ~FreshAt(s', h', c.q.r))
        <4>0. /\ LastDoneVictims(s.vLive, cq) = p.inst
              /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A c \in Elems(cq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A c \in Elems(cq) :
                    c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                       c.q.r \in s.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
              /\ (\A c \in Elems(cq) :
                    c.t = "committed" /\ s.st[c.q.r] \in {"run", "drop"} => c.q.r \in p.pins[c.q.k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A c \in Elems(cq) : c.t = "full" => ~FreshAt(s, h, c.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1. (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A qq \in Elems(pipe2) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
          BY ONLY <4>0, <1>a, <1>b
        <4>2. p'.inst = p.inst /\ p'.cached = p.cached /\ p'.pins = p.pins /\ p'.pos = p.pos
              /\ s' = s /\ cq' = cq /\ h' = h
          BY ONLY <1>a, <2>1, <2>p
        <4> QED BY ONLY <4>0, <4>1, <4>2, Zenon
      <3> QED BY ONLY <3>1, <3>2, <3>3, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9 DEF SchedIndInv, SchedIndInvAt

  \* Case 2: `alloc` (`TakeAlloc`).
  <1>2. CASE q.t = "alloc"
    <2>0. TakeAlloc(q) BY <1>2 DEF Stamped
    <2> DEFINE r0 == q.r
               evictable == FilterSeq(p.inst, LAMBDA k : k \in Evictable(p))
               obtain == p.free + Len(evictable)
    <2>1. q \in AllocReqs /\ r0 \in Req /\ q.at \in Nat /\ q.n \in Nat /\ q.n >= 1
          /\ q.at + q.n <= Total[r0] /\ Positions(q.at, q.n) \subseteq Pos
          /\ \A pos \in Positions(q.at, q.n) : p.pos[r0][pos] = None
      <3>1. q \in AllocReqs /\ r0 \in Req /\ q.at \in Nat /\ q.n \in Nat
        BY ONLY <1>a, <1>2, AllReqsTag DEF AllocReqs
      <3>2. PipeAllocValid(p, pipe, r0) BY ONLY <1>0, <3>1, Zenon DEF OwnerInvAt
      <3>3. q.n >= 1 /\ q.at + q.n <= Total[r0] /\ \A pos \in Positions(q.at, q.n) : p.pos[r0][pos] = None
        BY ONLY <1>b, <1>2, <3>2 DEF PipeAllocValid
      <3>4. Positions(q.at, q.n) \subseteq Pos
        BY ONLY <3>1, <3>3, ReqProp, MaxTProp, PositionsProp
      <3> QED BY ONLY <3>1, <3>3, <3>4
    <2>2. ~(\E i \in Positions(q.at, q.n) : i \notin Pos \/ p.pos[r0][i] # None)
      BY ONLY <2>1
    <2>3. /\ evictable \in Seq(Keys) /\ DistinctSeq(evictable)
          /\ Elems(evictable) = Elems(p.inst) \cap Evictable(p)
          /\ IsFiniteSet(Elems(p.inst) \cap Evictable(p))
          /\ Len(evictable) = Cardinality(Elems(p.inst) \cap Evictable(p))
          /\ obtain = p.free + Cardinality(Elems(p.inst) \cap Evictable(p))
      <3>1. p.inst \in Seq(Keys) /\ DistinctSeq(p.inst) BY ONLY <1>0 DEF SchedTypeInvAt, PoolType
      <3>2. DEFINE Test(k) == k \in Evictable(p)
      <3>3. /\ FilterSeq(p.inst, Test) \in Seq(Keys)
            /\ Elems(FilterSeq(p.inst, Test)) = {k \in Elems(p.inst) : Test(k)}
            /\ DistinctSeq(FilterSeq(p.inst, Test))
            /\ IsFiniteSet({k \in Elems(p.inst) : Test(k)})
            /\ Len(FilterSeq(p.inst, Test)) = Cardinality({k \in Elems(p.inst) : Test(k)})
        <4>0. p.inst \in Seq(Keys) BY ONLY <3>1
        <4>1. HIDE DEF Test
        <4> QED BY ONLY <4>0, <3>1, FilterSeqProp, Isa
      <3>4. {k \in Elems(p.inst) : Test(k)} = Elems(p.inst) \cap Evictable(p) BY DEF Test
      <3>5. FilterSeq(p.inst, Test) = evictable BY ONLY Isa DEF evictable, Test
      <3> QED BY ONLY <3>3, <3>4, <3>5, Isa DEF obtain
    <2>h_ev. HIDE DEF evictable
    <2>4. CASE obtain < q.n
      \* Subcase 2a: Pool answers `full`.
      <3> DEFINE c == [t |-> "full", q |-> q]
      <3>1. p' = p /\ h' = h /\ cq' = Append(cq, c) /\ c \in AllAns
        BY ONLY <2>0, <2>1, <2>2, <2>4 DEF TakeAlloc, Answer, AllAns, evictable, obtain
      <3>2. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
            /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
            /\ Elems(cq') = Elems(cq) \cup {c}
        BY ONLY <1>0, <3>1, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
      <3>3. ~FreshAt(s, h, r0)
        <4> SUFFICES ASSUME FreshAt(s, h, r0) PROVE FALSE OBVIOUS
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   SumSeq(SubSeq(pipe, 1, idx), AllocN) <= p.free + Cardinality(Elems(H) \cap Evictable(p))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1. 1 \in 1..Len(pipe) /\ pipe[1] = q BY ONLY <1>b
        <4>2. SubSeq(pipe, 1, 0) = <<>> /\ SubSeq(pipe, 1, 1) = <<q>>
          <5>1. SubSeq(pipe, 1, 0) = <<>> BY ONLY SubSeqEmpty
          <5>2. 1 \in Int /\ 1 >= 1 /\ 1 <= Len(pipe) /\ 1 <= 1 /\ 1 - 1 + 1 = 1 /\ 1 + 1 - 1 = 1 BY ONLY <1>b
          <5>3. SubSeq(pipe, 1, 1) \in Seq(AllReqs) /\ Len(SubSeq(pipe, 1, 1)) = 1
                /\ SubSeq(pipe, 1, 1)[1] = q
            BY ONLY <1>b, <5>2, SubSeqProp
          <5>4. <<q>> = Append(<<>>, q) /\ <<>> \in Seq(AllReqs) BY ONLY <1>a, EmptySeq, AppendProperties
          <5>5. <<q>> \in Seq(AllReqs) /\ Len(<<q>>) = 1 /\ <<q>>[1] = q
            BY ONLY <1>a, <5>4, EmptySeq, AppendProperties
          <5> QED BY ONLY <5>1, <5>3, <5>5, SeqEqual
        <4>3. LastVictims(p.inst, SubSeq(pipe, 1, 0)) = p.inst BY ONLY <4>2, LastVictimsEmpty
        <4>4. SumSeq(SubSeq(pipe, 1, 1), AllocN) = q.n
          <5>1. <<q>> = Append(<<>>, q) /\ <<>> \in Seq(AllReqs) BY ONLY <1>a, EmptySeq, AppendProperties
          <5>2. SumSeq(Append(<<>>, q), AllocN) = SumSeq(<<>>, AllocN) + AllocN(q)
            <6>0a. <<>> \in Seq(AllReqs) BY ONLY <5>1
            <6>0b. q \in AllReqs BY ONLY <1>a
            <6>1. HIDE DEF AllocN, q
            <6> QED BY ONLY <6>0a, <6>0b, SumSeqAppend, Isa
          <5>3. SumSeq(<<>>, AllocN) = 0 BY ONLY SumSeqEmpty, Isa
          <5>4. AllocN(q) = q.n BY ONLY <1>2 DEF AllocN
          <5> QED BY ONLY <2>1, <4>2, <5>1, <5>2, <5>3, <5>4, Isa
        <4>5. q.n <= obtain BY ONLY <4>0, <1>2, <2>3, <4>1, <4>3, <4>4, FreshAt(s, h, r0)
        <4>6. obtain \in Nat BY ONLY <1>0, <2>3, FS_CardinalityType DEF SchedTypeInvAt, PoolType
        <4> QED BY ONLY <2>1, <2>4, <4>5, <4>6
      <3>4. SchedTypeInvAt(s', p', x', sq', cq', h')
        <4>1. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <3>1, <3>2 DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <1>a, <3>1, <4>1 DEF SchedTypeInvAt
      <3>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
        BY ONLY <1>0, <1>a, <3>1 DEF StampInvAt, ObsInvAt
      <3>7. OutInvAt(s', p', sq', cq')
        BY ONLY <1>0, <1>a, <3>1, <3>2, OutInvNoOpTake
      <3>8. StoreInvAt(s', p', sq', cq', h')
        BY ONLY <1>0, <1>a, <1>2, <3>1, <3>2, StoreInvNoOpTake
      <3>9. OwnerInvAt(s', p', x', sq', cq')
        <4>1. \A r \in Req :
                /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
                /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
                /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                /\ (r # r0 => /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
                              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r))
                /\ AllocPipePos(pipe2, r0) \subseteq AllocPipePos(pipe, r0)
                /\ FullAnsPos(cq', r0) = FullAnsPos(cq, r0) \cup Positions(q.at, q.n)
          <5> SUFFICES ASSUME NEW r \in Req PROVE
                /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
                /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
                /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                /\ (r # r0 => /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
                              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r))
                /\ AllocPipePos(pipe2, r0) \subseteq AllocPipePos(pipe, r0)
                /\ FullAnsPos(cq', r0) = FullAnsPos(cq, r0) \cup Positions(q.at, q.n) OBVIOUS
          <5>1. \A p0 : p0 \in AllocAnsPos(cq', r) <=> p0 \in AllocAnsPos(cq, r) BY ONLY <3>2 DEF AllocAnsPos
          <5>2. \A p0 : p0 \in PinAnsPos(cq', r) <=> p0 \in PinAnsPos(cq, r) BY ONLY <3>2 DEF PinAnsPos
          <5>3. \A p0 : p0 \in PinAnsFullPos(cq', r) <=> p0 \in PinAnsFullPos(cq, r) BY ONLY <3>2 DEF PinAnsFullPos
          <5>4. PinPipePos(pipe2, r) = PinPipePos(pipe, r)
            BY ONLY <1>b, <1>2, r \in Req, AllocPinPipePosTail
          <5>5. (r # r0 => AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
                           /\ FullAnsPos(cq', r) = FullAnsPos(cq, r))
                /\ AllocPipePos(pipe2, r0) \subseteq AllocPipePos(pipe, r0)
                /\ FullAnsPos(cq', r0) = FullAnsPos(cq, r0) \cup Positions(q.at, q.n)
            <6>1. (r # r0 => AllocPipePos(pipe2, r) = AllocPipePos(pipe, r))
                  /\ AllocPipePos(pipe2, r0) \subseteq AllocPipePos(pipe, r0)
              BY ONLY <1>b, <1>2, <2>1, r \in Req, AllocPinPipePosTail
            <6>2a. r # r0 => FullAnsPos(cq', r) = FullAnsPos(cq, r)
              <7> SUFFICES ASSUME r # r0 PROVE FullAnsPos(cq', r) = FullAnsPos(cq, r) OBVIOUS
              <7>1. \A p0 : p0 \in FullAnsPos(cq', r) <=> p0 \in FullAnsPos(cq, r)
                BY ONLY <3>2, r # r0 DEF FullAnsPos
              <7> QED BY ONLY <7>1
            <6>2b. FullAnsPos(cq', r0) = FullAnsPos(cq, r0) \cup Positions(q.at, q.n)
              <7>1. \A p0 : p0 \in FullAnsPos(cq', r0) <=> p0 \in FullAnsPos(cq, r0) \cup Positions(q.at, q.n)
                BY ONLY <3>2 DEF FullAnsPos
              <7> QED BY ONLY <7>1
            <6> QED BY ONLY <6>1, <6>2a, <6>2b
          <5> QED BY ONLY <5>1, <5>2, <5>3, <5>4, <5>5, Zenon
        <4>2. \A r \in Req :
                CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r)
                = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r)
          <5> SUFFICES ASSUME NEW r \in Req PROVE
                CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r)
                = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r) OBVIOUS
          <5>1. (IF Head(pipe).t \in {"alloc", "pin"} /\ Head(pipe).r = r THEN 1 ELSE 0)
                = (IF c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r THEN 1 ELSE 0)
            BY ONLY <1>b, <1>2
          <5> QED BY ONLY <1>b, <3>1, <3>2, <5>1, r \in Req, CountAllocPinStep
        <4>3. \A r \in Req : PipeAllocValid(p', pipe2, r) /\ CommitUnique(p', x', pipe2, r)
          <5> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(p', pipe2, r) /\ CommitUnique(p', x', pipe2, r) OBVIOUS
          <5>0. PipeAllocValid(p, pipe, r) /\ CommitUnique(p, x, pipe, r)
            BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt
          <5>1. PipeAllocValid(p', pipe2, r) BY ONLY <5>0, <1>b, <3>1, r \in Req, PipeAllocValidTail
          <5>2. CommitUnique(p', x', pipe2, r) BY ONLY <5>0, <1>a, <1>b, <3>1 DEF CommitUnique
          <5> QED BY ONLY <5>1, <5>2
        <4>4. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', pipe2, cq', r)
          <5>0. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, pipe, cq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"wait", "done"}
                       PROVE  ReqIdleInv(s', p', x', pipe2, cq', r) OBVIOUS
          <5>1. ReqIdleInv(s, p, x, pipe, cq, r) BY ONLY <5>0, <1>a, r \in Req, s'.st[r] \in {"wait", "done"}
          <5>2. CASE ~s.det[r]
            <6>1. ~HasReq(q, r) BY ONLY <5>1, <5>2, <1>b DEF ReqIdleInv
            <6> QED BY ONLY <5>1, <5>2, <6>1, <1>a, <1>b, <3>1, <3>2 DEF ReqIdleInv
          <5>3. CASE s.det[r]
            <6>1. DetachLoc(p, x, pipe, cq, r) BY ONLY <5>1, <5>3 DEF ReqIdleInv
            <6>2. DetachLoc(p', x', pipe2, cq', r)
              <7>1. CASE \E d \in 1..Len(pipe) :
                           /\ pipe[d].t = "detach" /\ pipe[d].r = r
                           /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                           /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                           /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                           /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                           /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                           /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                           /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
                <8>1. PICK d \in 1..Len(pipe) :
                           /\ pipe[d].t = "detach" /\ pipe[d].r = r
                           /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                           /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                           /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                           /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                           /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                           /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                           /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
                  BY ONLY <7>1
                <8>2. d > 1 /\ d - 1 \in 1..Len(pipe2) /\ pipe2[d - 1] = pipe[d] BY ONLY <8>1, <1>b, <1>2
                <8> QED BY ONLY <8>1, <8>2, <1>a, <1>b, <1>2, <3>1, <3>2 DEF DetachLoc
              <7>2. CASE ~(\E d \in 1..Len(pipe) :
                           /\ pipe[d].t = "detach" /\ pipe[d].r = r
                           /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                           /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                           /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                           /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                           /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                           /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                           /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s)
                <8>1. CASE r = r0
                  <9>1. HasReq(q, r) /\ q \in Elems(pipe) BY ONLY <1>b, <1>2, <8>1 DEF HasReq
                  <9> QED BY ONLY <6>1, <7>2, <9>1, <1>a, <1>b, <1>2, <3>1, <3>2 DEF DetachLoc
                <8>2. CASE r # r0
                  <9>1. ~HasReq(q, r) BY ONLY <1>2, <8>2 DEF HasReq
                  <9> QED BY ONLY <6>1, <7>2, <9>1, <1>a, <1>b, <1>2, <3>1, <3>2 DEF DetachLoc
                <8> QED BY ONLY <8>1, <8>2
              <7> QED BY ONLY <7>1, <7>2
            <6> QED BY ONLY <5>1, <5>3, <6>2, <1>a, <1>b, <3>1, <3>2 DEF ReqIdleInv
          <5> QED BY ONLY <5>2, <5>3
        <4>5. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', pipe2, cq', r)
          <5>0. \A r \in Req : s.st[r] = "adm" => ReqAdmInv(s, p, x, pipe, cq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                       PROVE  ReqAdmInv(s', p', x', pipe2, cq', r) OBVIOUS
          <5>1. ReqAdmInv(s, p, x, pipe, cq, r) BY ONLY <5>0, <1>a, r \in Req, s'.st[r] = "adm"
          <5>2. Positions(q.at, q.n) \subseteq AllocPipePos(pipe, r0)
            BY ONLY <1>b, <1>2 DEF AllocPipePos
          <5>3. r = r0 => ~\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r
            <6> SUFFICES ASSUME r = r0, NEW i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r
                         PROVE  FALSE OBVIOUS
            <6>0. (\E i0 \in 1..Len(pipe) : pipe[i0].t = "pin" /\ pipe[i0].r = r) =>
                    \A i0, j0 \in 1..Len(pipe) : pipe[i0].t = "pin" /\ pipe[i0].r = r /\ pipe[j0].t = "alloc" /\ pipe[j0].r = r => i0 < j0
              BY ONLY <5>1, Zenon DEF ReqAdmInv
            <6>1. 1 \in 1..Len(pipe) /\ pipe[1].t = "alloc" /\ pipe[1].r = r BY ONLY <1>b, <1>2, r = r0
            <6>2. i < 1 BY ONLY <6>0, <6>1, i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r
            <6> QED BY ONLY <1>b, <6>2, i \in 1..Len(pipe)
          <5>3p. ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
                 /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) <=> (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r))
            BY ONLY <1>b, <1>2, r \in Req, PipeTailPinEquiv
          <5>4. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq') : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = s'.exp[r])
                /\ (\A i \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r => cq'[i].q.n = s'.exp[r] /\ cq'[i].m <= cq'[i].q.n)
                /\ (~\E i, j \in 1..Len(cq') : i # j /\ cq'[i].t = "pinned" /\ cq'[j].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].q.r = r)
                /\ ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
                /\ ((\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r))
            <6>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                  /\ (~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                  /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s.exp[r])
                  /\ (\A i \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r => cq[i].q.n = s.exp[r] /\ cq[i].m <= cq[i].q.n)
                  /\ (~\E i, j \in 1..Len(cq) : i # j /\ cq[i].t = "pinned" /\ cq[j].t = "pinned" /\ cq[i].q.r = r /\ cq[j].q.r = r)
              BY ONLY <5>1, Zenon DEF ReqAdmInv
            <6> QED BY ONLY <6>0, <1>a, <1>b, <1>2, <3>1, <3>2, <5>3p
          <5>5. /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                      /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                      /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j)
                /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
                /\ (\A i, j \in 1..Len(cq') :
                      i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                         Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
            <6>0. /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                        /\ ~\E c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                        /\ \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r /\ cq[j].t \in {"allocated", "full"} /\ cq[j].q.r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq) :
                        i # j /\ cq[i].t = "allocated" /\ cq[j].t = "allocated" /\ cq[i].q.r = r /\ cq[j].q.r = r =>
                           Positions(cq[i].q.at, cq[i].q.n) \cap Positions(cq[j].q.at, cq[j].q.n) = {})
              BY ONLY <5>1, Zenon DEF ReqAdmInv
            <6>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                    /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                    /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
              <7>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                      ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                BY ONLY <6>0, <3>2, <5>3, <5>3p
              <7>2. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                      \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
                BY ONLY <6>0, <1>b, r \in Req, PipeTailPinOrder
              <7> QED BY ONLY <7>1, <7>2
            <6>2. /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq') :
                        i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                           Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
              BY ONLY <6>0, <3>2
            <6> QED BY ONLY <6>1, <6>2
          <5>6. /\ AllocPipePos(pipe2, r) \subseteq 0..(s'.asked[r] - 1)
                /\ FullAnsPos(cq', r) \subseteq 0..(s'.asked[r] - 1)
                /\ s'.know[r] \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                    \cup AllocAnsPos(cq', r) \cup PinAnsFullPos(cq', r)) = {}
                /\ AllocAnsPos(cq', r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)
                                             \cup PinAnsFullPos(cq', r)) = {}
                /\ PinAnsFullPos(cq', r) \cap (AllocPipePos(pipe2, r) \cup PinPipePos(pipe2, r)) = {}
                /\ ((~\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r) =>
                      \A i \in s'.exp[r]..(s'.asked[r] - 1) :
                         i \in s'.know[r] \cup AllocPipePos(pipe2, r) \cup AllocAnsPos(cq', r))
                /\ (s'.hit[r]..(s'.exp[r] - 1)) \cap (AllocPipePos(pipe2, r) \cup AllocAnsPos(cq', r)) = {}
            <6>0. /\ AllocPipePos(pipe, r) \subseteq 0..(s.asked[r] - 1)
                  /\ FullAnsPos(cq, r) \subseteq 0..(s.asked[r] - 1)
                  /\ s.know[r] \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                     \cup AllocAnsPos(cq, r) \cup PinAnsFullPos(cq, r)) = {}
                  /\ AllocAnsPos(cq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                              \cup PinAnsFullPos(cq, r)) = {}
                  /\ PinAnsFullPos(cq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)) = {}
                  /\ ((~\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r) =>
                        \A i \in s.exp[r]..(s.asked[r] - 1) :
                           i \in s.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(cq, r))
                  /\ (s.hit[r]..(s.exp[r] - 1)) \cap (AllocPipePos(pipe, r) \cup AllocAnsPos(cq, r)) = {}
              BY ONLY <5>1, Zenon DEF ReqAdmInv
            <6>1. CASE r = r0
              <7>1. c \in Elems(cq') /\ c.t = "full" /\ c.q.r = r BY ONLY <3>2, <6>1
              <7> QED BY ONLY <6>0, <6>1, <7>1, <1>a, <4>1, <5>2, r \in Req
            <6>2. CASE r # r0
              BY ONLY <6>0, <6>2, <1>a, <3>2, <4>1, r \in Req
            <6> QED BY ONLY <6>1, <6>2
          <5>7. /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                /\ CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r) = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r)
            BY ONLY <4>1, <4>2, r \in Req
          <5> QED BY ONLY <5>1, <5>4, <5>5, <5>6, <5>7, <1>a, <3>1, Zenon DEF ReqAdmInv
        <4>6. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', pipe2, cq', r)
          <5>0. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>b, <1>2, <3>1, <3>2, <4>1, <4>2 DEF ReqRunInv
        <4> QED BY ONLY <1>0, <1>a, <3>1, <4>3, <4>4, <4>5, <4>6, Zenon DEF OwnerInvAt
      <3>10. StaleInvAt(s', p', sq', cq', h')
        <4>1. LastDoneVictims(s'.vLive, cq') = p'.inst /\ LastVictims(p'.inst, pipe2) = s'.vInst
          <5>0. LastDoneVictims(s.vLive, cq) = p.inst /\ LastVictims(p.inst, pipe) = s.vInst
            BY ONLY <1>0, Zenon DEF StaleInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>b, <1>2, <3>1, <3>2, LastDoneVictimsAppend, LastVictimsTail
        <4>2. \A idx \in 1..Len(pipe2) :
                pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                   LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                      <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                   /\ \A j \in 1..(idx - 1) :
                         pipe2[j].t = "pin" =>
                            \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq') =>
                          /\ H = s'.vOrd
                          /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                AnsDropsKey(cq'[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq') :
                                      /\ cq'[j2].t = "committed"
                                      /\ cq'[j2].q.k = k
                                      /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          <5>0. \A idx \in 1..Len(pipe) :
                  pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                     LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                        <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                     /\ \A j \in 1..(idx - 1) :
                           pipe[j].t = "pin" =>
                              \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sq) =>
                            /\ H = s.vOrd
                            /\ \A j \in 1..Len(cq), k \in p.cached :
                                  AnsDropsKey(cq[j], k) =>
                                     \E j2 \in (j + 1)..Len(cq) :
                                        /\ cq[j2].t = "committed"
                                        /\ cq[j2].q.k = k
                                        /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <1>0, Zenon DEF StaleInvAt
          <5> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                              pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                       PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                                 <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                              /\ \A j \in 1..(idx - 1) :
                                    pipe2[j].t = "pin" =>
                                       \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                              /\ (idx > Len(sq') =>
                                     /\ H = s'.vOrd
                                     /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                           AnsDropsKey(cq'[j], k) =>
                                              \E j2 \in (j + 1)..Len(cq') :
                                                 /\ cq'[j2].t = "committed"
                                                 /\ cq'[j2].q.k = k
                                                 /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
            OBVIOUS
          <5>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
            BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
          <5>2a. AllocN(q) = q.n BY ONLY <1>2 DEF AllocN
          <5>2. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + q.n = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <1>2, <3>1, <5>2a, idx \in 1..Len(pipe2)
          <5>3. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
              BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5>4. \A k \in Keys : ~AnsDropsKey(c, k) BY DEF AnsDropsKey
          <5>5. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <2>1, <5>2, <5>3
          <5> DEFINE H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1))
          <5>6. /\ SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                /\ (\A j \in 1..idx : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
                /\ (idx + 1 > Len(sq) =>
                      /\ H = s.vOrd
                      /\ \A j \in 1..Len(cq), k \in p.cached :
                            AnsDropsKey(cq[j], k) =>
                               \E j2 \in (j + 1)..Len(cq) :
                                  /\ cq[j2].t = "committed" /\ cq[j2].q.k = k
                                  /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <5>0, <1>a, <3>1, <5>1, <5>2, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
          <5>7. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
            <6>0. p.free \in Nat /\ IsFiniteSet(Elems(H) \cap Evictable(p)) /\ Cardinality(Elems(H) \cap Evictable(p)) \in Nat
                  /\ SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) \in Nat
              BY ONLY <1>0, <2>1, <5>2, <5>3, FS_Subset, FS_CardinalityType, SchedAssumptions DEF Sizes, SchedTypeInvAt, PoolType, Evictable
            <6> QED BY ONLY <3>1, <5>3, <5>5, <5>6, <6>0
          <5>8. \A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
            BY ONLY <1>b, <5>6, idx \in 1..Len(pipe2)
          <5>9. idx > Len(sq') =>
                  /\ H = s'.vOrd
                  /\ \A j \in 1..Len(cq'), k \in p'.cached :
                        AnsDropsKey(cq'[j], k) =>
                           \E j2 \in (j + 1)..Len(cq') :
                              /\ cq'[j2].t = "committed" /\ cq'[j2].q.k = k
                              /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
            BY ONLY <1>0, <1>a, <3>1, <3>2, <5>1, <5>4, <5>6 DEF SchedTypeInvAt, PoolType
          <5> QED BY ONLY <5>7, <5>8, <5>9
        <4>3. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
              /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s'.vOrd) \subseteq s'.vC
              /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
              /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
              /\ (\A qq \in Elems(pipe2) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
              /\ (\A a \in Elems(cq') :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
              /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
              /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
              /\ (\A a \in Elems(cq') :
                    a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
              /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
              /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
              /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
              /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
          <5>0. /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
                /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
                /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
                /\ Elems(s.vOrd) \subseteq s.vC
                /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
                /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
                /\ (\A qq \in Elems(pipe) :
                      qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                         qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
                /\ (\A a \in Elems(cq) :
                      a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                         a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
                /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
                /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
                /\ (\A a \in Elems(cq) :
                      a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k])
                /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
                /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
                /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
                /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
            BY ONLY <1>0, Zenon DEF StaleInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>b, <3>1, <3>2, <3>3
        <4> QED BY ONLY <4>1, <4>2, <4>3, Zenon DEF StaleInvAt
      <3> QED BY ONLY <3>4, <3>5, <3>7, <3>8, <3>9, <3>10 DEF SchedIndInv, SchedIndInvAt

    <2>5. CASE ~(obtain < q.n)
      \* Subcase 2b: Pool allocates `q.n` blocks (from `f` free + `q.n - f` evicted).
      <3> DEFINE f == Min(p.free, q.n)
                 needEv == q.n - f
                 evSeq == SubSeq(evictable, 1, needEv)
                 ev == Elems(evSeq)
                 c == [t |-> "allocated", q |-> q, ev |-> ev]
      <3>1. /\ p' = [p EXCEPT !.free = @ - f,
                              !.cached = @ \ ev,
                              !.pos[r0] = [i \in Pos |-> IF i \in Positions(q.at, q.n) THEN Priv ELSE @[i]]]
            /\ cq' = Append(cq, c) /\ h' = h
        BY ONLY <2>0, <2>2, <2>5 DEF TakeAlloc, Answer, evictable, obtain, f, needEv, evSeq, ev, c
      <3>2. /\ f \in Nat /\ f <= p.free /\ f <= q.n
            /\ needEv \in 0..Len(evictable)
            /\ ev \subseteq Elems(p.inst) \cap Evictable(p) /\ ev \subseteq p.cached /\ ev \subseteq Keys
            /\ IsFiniteSet(ev) /\ Cardinality(ev) = needEv
            /\ c \in AllAns
        <4>1. p.free \in Nat /\ Len(evictable) \in Nat BY ONLY <1>0, <2>3, LenProperties DEF SchedTypeInvAt, PoolType
        <4>2. f \in Nat /\ f <= p.free /\ f <= q.n /\ needEv \in 0..Len(evictable)
          BY ONLY <2>1, <2>5, <4>1 DEF obtain, f, needEv, Min
        <4>3. IsFiniteSet(ev) /\ Cardinality(ev) = needEv
          BY ONLY <2>3, <4>2, DistinctSubSeqCard DEF evSeq, ev
        <4>4. ev \subseteq Elems(evictable)
          <5>1. CASE needEv = 0 BY ONLY <5>1, SubSeqEmpty, ElemsEmpty DEF evSeq, ev
          <5>2. CASE needEv >= 1
            <6>1. 1 \in Int /\ needEv \in Int /\ 1 >= 1 /\ needEv <= Len(evictable)
                  /\ 1 <= needEv /\ needEv - 1 + 1 = needEv /\ \A j \in 1..needEv : 1 + j - 1 = j
              BY ONLY <4>1, <4>2, <5>2
            <6> QED BY ONLY <2>3, <6>1, SubSeqProp DEF evSeq, ev, Elems
          <5> QED BY ONLY <4>2, <5>1, <5>2
        <4>5. ev \subseteq Elems(p.inst) \cap Evictable(p) /\ ev \subseteq p.cached /\ ev \subseteq Keys
          BY ONLY <1>0, <2>3, <4>4 DEF Evictable, SchedTypeInvAt, PoolType
        <4> QED BY ONLY <2>1, <4>2, <4>3, <4>5 DEF AllAns, c
      <3>p. /\ p'.free = p.free - f /\ p'.cached = p.cached \ ev
            /\ p'.defer = p.defer /\ p'.pins = p.pins /\ p'.inst = p.inst
            /\ p'.hcached = p.hcached /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores
            /\ p'.otherPriv = p.otherPriv /\ Evictable(p') = Evictable(p) \ ev
            /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
            /\ (\A i \in Pos : p'.pos[r0][i] = IF i \in Positions(q.at, q.n) THEN Priv ELSE p.pos[r0][i])
        BY ONLY <1>0, <2>1, <3>1 DEF SchedTypeInvAt, PoolType, PoolShape, Evictable
      <3>3. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
            /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
            /\ Elems(cq') = Elems(cq) \cup {c}
        BY ONLY <1>0, <3>1, <3>2, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
      <3>4. SchedTypeInvAt(s', p', x', sq', cq', h')
        <4>1. PoolType(p') BY ONLY <1>0, <2>1, <3>1, <3>2, <3>p DEF SchedTypeInvAt, PoolType, PoolShape
        <4>2. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <3>1, <3>3, <3>p DEF SchedTypeInvAt, QueueType
        <4> QED BY ONLY <1>0, <1>a, <3>1, <4>1, <4>2 DEF SchedTypeInvAt
      <3>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
        <4>1. StampInvAt(s', p', x', sq') BY ONLY <1>0, <1>a, <3>p DEF StampInvAt
        <4>2. ObsInvAt(s', h') BY ONLY <1>0, <1>a, <3>1, Zenon DEF ObsInvAt
        <4> QED BY ONLY <4>1, <4>2
      <3>7. OutInvAt(s', p', sq', cq')
        BY ONLY <1>0, <1>a, <3>1, <3>2, <3>3, <3>p, OutInvNoOpTake
      <3>8. StoreInvAt(s', p', sq', cq', h')
        BY ONLY <1>0, <1>a, <1>2, <3>1, <3>2, <3>3, <3>p, StoreInvNoOpTake
      <3>9. OwnerInvAt(s', p', x', sq', cq')
        <4>1. p'.defer = p.defer /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
              /\ \A i \in Pos : p'.pos[r0][i] = IF i \in Positions(q.at, q.n) THEN Priv ELSE p.pos[r0][i]
          BY ONLY <3>p
        <4>2. \A r \in Req :
                /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
                /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
                /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                /\ (r # r0 => /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
                              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r))
                /\ AllocPipePos(pipe2, r0) \cup Positions(q.at, q.n) = AllocPipePos(pipe, r0)
                /\ AllocPipePos(pipe2, r0) \cap Positions(q.at, q.n) = {}
                /\ AllocAnsPos(cq', r0) = AllocAnsPos(cq, r0) \cup Positions(q.at, q.n)
          <5> SUFFICES ASSUME NEW r \in Req PROVE
                /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
                /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
                /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                /\ (r # r0 => /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
                              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r))
                /\ AllocPipePos(pipe2, r0) \cup Positions(q.at, q.n) = AllocPipePos(pipe, r0)
                /\ AllocPipePos(pipe2, r0) \cap Positions(q.at, q.n) = {}
                /\ AllocAnsPos(cq', r0) = AllocAnsPos(cq, r0) \cup Positions(q.at, q.n) OBVIOUS
          <5>1. \A i \in 1..Len(pipe2) :
                  pipe2[i].t = "alloc" /\ pipe2[i].r = r0 =>
                    Positions(pipe2[i].at, pipe2[i].n) \cap Positions(q.at, q.n) = {}
            <6>0. PipeAllocValid(p, pipe, r0) BY ONLY <1>0, <2>1, Zenon DEF OwnerInvAt
            <6> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0
                         PROVE  Positions(pipe2[i].at, pipe2[i].n) \cap Positions(q.at, q.n) = {} OBVIOUS
            <6>1. i + 1 \in 1..Len(pipe) /\ i + 1 # 1 /\ pipe[i + 1] = pipe2[i] BY ONLY <1>b, i \in 1..Len(pipe2)
            <6>2. HasReq(pipe[1], r0) /\ HasReq(pipe[i + 1], r0) BY ONLY <1>b, <1>2, <6>1, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF HasReq
            <6> QED BY ONLY <6>0, <1>b, <1>2, <6>1, <6>2, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF PipeAllocValid
          <5>2. \A p0 : p0 \in PinAnsPos(cq', r) <=> p0 \in PinAnsPos(cq, r) BY ONLY <3>3 DEF PinAnsPos
          <5>3. \A p0 : p0 \in PinAnsFullPos(cq', r) <=> p0 \in PinAnsFullPos(cq, r) BY ONLY <3>3 DEF PinAnsFullPos
          <5>4. \A p0 : p0 \in FullAnsPos(cq', r) <=> p0 \in FullAnsPos(cq, r) BY ONLY <3>3 DEF FullAnsPos
          <5>5. PinPipePos(pipe2, r) = PinPipePos(pipe, r)
            BY ONLY <1>b, <1>2, r \in Req, AllocPinPipePosTail
          <5>6. (r # r0 => AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
                           /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r))
                /\ AllocPipePos(pipe2, r0) \cup Positions(q.at, q.n) = AllocPipePos(pipe, r0)
                /\ AllocPipePos(pipe2, r0) \cap Positions(q.at, q.n) = {}
                /\ AllocAnsPos(cq', r0) = AllocAnsPos(cq, r0) \cup Positions(q.at, q.n)
            <6>1. (r # r0 => AllocPipePos(pipe2, r) = AllocPipePos(pipe, r))
                  /\ AllocPipePos(pipe2, r0) \cup Positions(q.at, q.n) = AllocPipePos(pipe, r0)
              BY ONLY <1>b, <1>2, <2>1, r \in Req, AllocPinPipePosTail
            <6>2. AllocPipePos(pipe2, r0) \cap Positions(q.at, q.n) = {}
              BY ONLY <5>1 DEF AllocPipePos
            <6>3a. r # r0 => AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
              <7> SUFFICES ASSUME r # r0 PROVE AllocAnsPos(cq', r) = AllocAnsPos(cq, r) OBVIOUS
              <7>1. \A p0 : p0 \in AllocAnsPos(cq', r) <=> p0 \in AllocAnsPos(cq, r)
                BY ONLY <3>3, r # r0 DEF AllocAnsPos
              <7> QED BY ONLY <7>1
            <6>3b. AllocAnsPos(cq', r0) = AllocAnsPos(cq, r0) \cup Positions(q.at, q.n)
              <7>1. \A p0 : p0 \in AllocAnsPos(cq', r0) <=> p0 \in AllocAnsPos(cq, r0) \cup Positions(q.at, q.n)
                BY ONLY <3>3 DEF AllocAnsPos
              <7> QED BY ONLY <7>1
            <6> QED BY ONLY <6>1, <6>2, <6>3a, <6>3b
          <5> QED BY ONLY <5>2, <5>3, <5>4, <5>5, <5>6, Zenon
        <4>3. \A r \in Req :
                CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r)
                = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r)
          <5> SUFFICES ASSUME NEW r \in Req PROVE
                CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r)
                = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r) OBVIOUS
          <5>1. (IF Head(pipe).t \in {"alloc", "pin"} /\ Head(pipe).r = r THEN 1 ELSE 0)
                = (IF c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r THEN 1 ELSE 0)
            BY ONLY <1>b, <1>2
          <5> QED BY ONLY <1>b, <3>1, <3>2, <3>3, <5>1, r \in Req, CountAllocPinStep
        <4>4. \A r \in Req : PipeAllocValid(p', pipe2, r) /\ CommitUnique(p', x', pipe2, r)
          <5>0. \A r \in Req : PipeAllocValid(p, pipe, r) /\ CommitUnique(p, x, pipe, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(p', pipe2, r) /\ CommitUnique(p', x', pipe2, r) OBVIOUS
          <5>1. CommitUnique(p', x', pipe2, r) BY ONLY <5>0, <1>a, <1>b, <4>1, r \in Req DEF CommitUnique
          <5>2. PipeAllocValid(p', pipe2, r)
            <6>0. PipeAllocValid(p, pipe, r) BY ONLY <5>0, r \in Req
            <6>1. CASE r # r0
              <7>1. p'.pos[r] = p.pos[r] BY ONLY <4>1, <6>1, r \in Req
              <7> QED BY ONLY <6>0, <1>b, <7>1, r \in Req, PipeAllocValidTail
            <6>2. CASE r = r0
              <7>1. \A i \in 1..Len(pipe2) :
                      pipe2[i].t = "alloc" /\ pipe2[i].r = r0 =>
                        Positions(pipe2[i].at, pipe2[i].n) \cap Positions(q.at, q.n) = {}
                <8> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0
                             PROVE  Positions(pipe2[i].at, pipe2[i].n) \cap Positions(q.at, q.n) = {} OBVIOUS
                <8>1. i + 1 \in 1..Len(pipe) /\ i + 1 # 1 /\ pipe[i + 1] = pipe2[i] BY ONLY <1>b, i \in 1..Len(pipe2)
                <8>2. HasReq(pipe[1], r0) /\ HasReq(pipe[i + 1], r0) BY ONLY <1>b, <1>2, <8>1, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF HasReq
                <8> QED BY ONLY <6>0, <6>2, <1>b, <1>2, <8>1, <8>2, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF PipeAllocValid
              <7>2. \A i \in 1..Len(pipe2) :
                      pipe2[i].t = "pin" /\ pipe2[i].r = r0 =>
                        Positions(0, pipe2[i].n) \cap Positions(q.at, q.n) = {}
                <8> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "pin", pipe2[i].r = r0
                             PROVE  Positions(0, pipe2[i].n) \cap Positions(q.at, q.n) = {} OBVIOUS
                <8>1. i + 1 \in 1..Len(pipe) /\ i + 1 # 1 /\ pipe[i + 1] = pipe2[i] BY ONLY <1>b, i \in 1..Len(pipe2)
                <8>2. HasReq(pipe[1], r0) /\ HasReq(pipe[i + 1], r0) BY ONLY <1>b, <1>2, <8>1, pipe2[i].t = "pin", pipe2[i].r = r0 DEF HasReq
                <8>3. Positions(q.at, q.n) \cap Positions(0, pipe2[i].n) = {}
                  BY ONLY <6>0, <6>2, <1>b, <1>2, <8>1, <8>2, pipe2[i].t = "pin", pipe2[i].r = r0 DEF PipeAllocValid
                <8> QED BY ONLY <8>3
              <7>3. \A i \in 1..Len(pipe2) :
                      pipe2[i].t = "alloc" /\ pipe2[i].r = r0 =>
                         pipe2[i].n >= 1 /\ pipe2[i].at + pipe2[i].n <= Total[r0]
                         /\ \A pos \in Positions(pipe2[i].at, pipe2[i].n) : p'.pos[r0][pos] = None
                <8> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0
                             PROVE  pipe2[i].n >= 1 /\ pipe2[i].at + pipe2[i].n <= Total[r0]
                                    /\ \A pos \in Positions(pipe2[i].at, pipe2[i].n) : p'.pos[r0][pos] = None OBVIOUS
                <8>1. pipe2[i] \in AllocReqs /\ pipe2[i].at \in Nat /\ pipe2[i].n \in Nat
                  BY ONLY <1>b, i \in 1..Len(pipe2), pipe2[i].t = "alloc", ElementOfSeq, AllReqsTag DEF AllocReqs
                <8>2. pipe2[i].n >= 1 /\ pipe2[i].at + pipe2[i].n <= Total[r0]
                      /\ \A pos \in Positions(pipe2[i].at, pipe2[i].n) : p.pos[r0][pos] = None
                  BY ONLY <6>0, <6>2, <1>b, i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0 DEF PipeAllocValid
                <8>3. Positions(pipe2[i].at, pipe2[i].n) \subseteq Pos
                  BY ONLY <2>1, <8>1, <8>2, ReqProp, MaxTProp, PositionsProp
                <8> QED BY ONLY <4>1, <7>1, <8>2, <8>3, i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0
              <7>4. \A i \in 1..Len(pipe2) :
                      pipe2[i].t = "pin" /\ pipe2[i].r = r0 =>
                         pipe2[i].n >= 1 /\ pipe2[i].n <= Prompt[r0] - 1
                         /\ \A pos \in Positions(0, pipe2[i].n) : p'.pos[r0][pos] = None
                <8> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "pin", pipe2[i].r = r0
                             PROVE  pipe2[i].n >= 1 /\ pipe2[i].n <= Prompt[r0] - 1
                                    /\ \A pos \in Positions(0, pipe2[i].n) : p'.pos[r0][pos] = None OBVIOUS
                <8>1. pipe2[i] \in PinReqs /\ pipe2[i].n \in Nat
                  BY ONLY <1>b, i \in 1..Len(pipe2), pipe2[i].t = "pin", ElementOfSeq, AllReqsTag DEF PinReqs
                <8>2. pipe2[i].n >= 1 /\ pipe2[i].n <= Prompt[r0] - 1
                      /\ \A pos \in Positions(0, pipe2[i].n) : p.pos[r0][pos] = None
                  BY ONLY <6>0, <6>2, <1>b, i \in 1..Len(pipe2), pipe2[i].t = "pin", pipe2[i].r = r0 DEF PipeAllocValid
                <8>3. Positions(0, pipe2[i].n) \subseteq Pos
                  <9>1. 0 + pipe2[i].n <= MaxT BY ONLY <2>1, <8>1, <8>2, ReqProp, MaxTProp
                  <9> QED BY ONLY <8>1, <9>1, PositionsProp
                <8> QED BY ONLY <4>1, <7>2, <8>2, <8>3, i \in 1..Len(pipe2), pipe2[i].t = "pin", pipe2[i].r = r0
              <7>5. \A i, j \in 1..Len(pipe2) :
                      i # j /\ HasReq(pipe2[i], r0) /\ HasReq(pipe2[j], r0) =>
                         /\ (pipe2[i].t = "alloc" /\ pipe2[j].t = "alloc" =>
                                Positions(pipe2[i].at, pipe2[i].n) \cap Positions(pipe2[j].at, pipe2[j].n) = {})
                         /\ (pipe2[i].t = "alloc" /\ pipe2[j].t = "pin" =>
                                Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, pipe2[j].n) = {})
                         /\ ~(pipe2[i].t = "pin" /\ pipe2[j].t = "pin")
                BY ONLY <6>0, <6>2, <1>b DEF PipeAllocValid
              <7> QED BY ONLY <6>2, <7>3, <7>4, <7>5, Zenon DEF PipeAllocValid
            <6> QED BY ONLY <6>1, <6>2
          <5> QED BY ONLY <5>1, <5>2
        <4>5. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', pipe2, cq', r)
          <5>0. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, pipe, cq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"wait", "done"}
                       PROVE  ReqIdleInv(s', p', x', pipe2, cq', r) OBVIOUS
          <5>1. ReqIdleInv(s, p, x, pipe, cq, r) BY ONLY <5>0, <1>a, r \in Req, s'.st[r] \in {"wait", "done"}
          <5>2. CASE ~s.det[r]
            <6>1. ~HasReq(q, r) /\ r # r0 BY ONLY <5>1, <5>2, <1>b, <1>2 DEF ReqIdleInv, HasReq
            <6> QED BY ONLY <5>1, <5>2, <6>1, <1>a, <1>b, <3>3, <4>1, r \in Req DEF ReqIdleInv
          <5>3. CASE s.det[r]
            <6>1. DetachLoc(p, x, pipe, cq, r) BY ONLY <5>1, <5>3 DEF ReqIdleInv
            <6>2. DetachLoc(p', x', pipe2, cq', r)
              <7>1. CASE \E d \in 1..Len(pipe) :
                           /\ pipe[d].t = "detach" /\ pipe[d].r = r
                           /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                           /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                           /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                           /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                           /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                           /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                           /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
                <8>1. PICK d \in 1..Len(pipe) :
                           /\ pipe[d].t = "detach" /\ pipe[d].r = r
                           /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                           /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                           /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                           /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                           /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                           /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                           /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
                  BY ONLY <7>1
                <8>2. d > 1 /\ d - 1 \in 1..Len(pipe2) /\ pipe2[d - 1] = pipe[d] BY ONLY <8>1, <1>b, <1>2
                <8> QED BY ONLY <8>1, <8>2, <1>a, <1>b, <1>2, <3>3, <4>1 DEF DetachLoc
              <7>2. CASE ~(\E d \in 1..Len(pipe) :
                           /\ pipe[d].t = "detach" /\ pipe[d].r = r
                           /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                           /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                           /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                           /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                           /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                           /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                           /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s)
                <8>1. CASE r = r0
                  <9>1. HasReq(q, r) /\ q \in Elems(pipe) BY ONLY <1>b, <1>2, <8>1 DEF HasReq
                  <9> QED BY ONLY <6>1, <7>2, <9>1, <1>a, <1>b, <1>2, <3>3, <4>1 DEF DetachLoc
                <8>2. CASE r # r0
                  <9>1. ~HasReq(q, r) /\ p'.pos[r] = p.pos[r] BY ONLY <1>2, <4>1, <8>2, r \in Req DEF HasReq
                  <9> QED BY ONLY <6>1, <7>2, <9>1, <1>a, <1>b, <1>2, <3>3, <4>1 DEF DetachLoc
                <8> QED BY ONLY <8>1, <8>2
              <7> QED BY ONLY <7>1, <7>2
            <6> QED BY ONLY <5>1, <5>3, <6>2, <1>a, <1>b, <3>3 DEF ReqIdleInv
          <5> QED BY ONLY <5>2, <5>3
        <4>6. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', pipe2, cq', r)
          <5>0. \A r \in Req : s.st[r] = "adm" => ReqAdmInv(s, p, x, pipe, cq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                       PROVE  ReqAdmInv(s', p', x', pipe2, cq', r) OBVIOUS
          <5>1. ReqAdmInv(s, p, x, pipe, cq, r) BY ONLY <5>0, <1>a, r \in Req, s'.st[r] = "adm"
          <5>2. CASE r # r0
            <6>0p. ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
                   /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) <=> (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r))
              BY ONLY <1>b, <1>2, r \in Req, PipeTailPinEquiv
            <6>1. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                  /\ (~\E c0 \in Elems(cq') : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                  /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = s'.exp[r])
                  /\ (\A i \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r => cq'[i].q.n = s'.exp[r] /\ cq'[i].m <= cq'[i].q.n)
                  /\ (~\E i, j \in 1..Len(cq') : i # j /\ cq'[i].t = "pinned" /\ cq'[j].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].q.r = r)
                  /\ ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
                  /\ ((\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r))
                  /\ ((\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r))
              <7>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                    /\ (~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                    /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s.exp[r])
                    /\ (\A i \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r => cq[i].q.n = s.exp[r] /\ cq[i].m <= cq[i].q.n)
                    /\ (~\E i, j \in 1..Len(cq) : i # j /\ cq[i].t = "pinned" /\ cq[j].t = "pinned" /\ cq[i].q.r = r /\ cq[j].q.r = r)
                BY ONLY <5>1, Zenon DEF ReqAdmInv
              <7> QED BY ONLY <7>0, <6>0p, <1>a, <1>b, <1>2, <3>3, <4>1, <5>2
            <6>2. /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                        /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                        /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq') :
                        i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                           Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
              <7>0. /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                          /\ ~\E c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                          /\ \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
                    /\ (\A i, j \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r /\ cq[j].t \in {"allocated", "full"} /\ cq[j].q.r = r => i < j)
                    /\ (\A i, j \in 1..Len(cq) :
                          i # j /\ cq[i].t = "allocated" /\ cq[j].t = "allocated" /\ cq[i].q.r = r /\ cq[j].q.r = r =>
                             Positions(cq[i].q.at, cq[i].q.n) \cap Positions(cq[j].q.at, cq[j].q.n) = {})
                BY ONLY <5>1, Zenon DEF ReqAdmInv
              <7>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                      /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                      /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
                <8>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                        ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                  BY ONLY <7>0, <6>0p, <3>3, <5>2
                <8>2. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                        \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
                  BY ONLY <7>0, <1>b, r \in Req, PipeTailPinOrder
                <8> QED BY ONLY <8>1, <8>2
              <7>2. /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
                    /\ (\A i, j \in 1..Len(cq') :
                          i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                             Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
                BY ONLY <7>0, <3>3, <5>2
              <7> QED BY ONLY <7>1, <7>2
            <6>3. /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r) /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                  /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                  /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
                  /\ CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r) = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r)
                  /\ p'.pos[r] = p.pos[r]
              BY ONLY <4>1, <4>2, <4>3, <5>2, r \in Req
            <6> QED BY ONLY <5>1, <6>1, <6>2, <6>3, <1>a, Zenon DEF ReqAdmInv
          <5>3. CASE r = r0
            <6>1. Positions(q.at, q.n) \subseteq AllocPipePos(pipe, r0) BY ONLY <1>b, <1>2 DEF AllocPipePos
            <6>2. Positions(q.at, q.n) \cap (s.know[r0] \cup AllocAnsPos(cq, r0) \cup PinAnsFullPos(cq, r0)
                                             \cup PinPipePos(pipe, r0)) = {}
              <7>0. /\ s.know[r0] \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                        \cup AllocAnsPos(cq, r0) \cup PinAnsFullPos(cq, r0)) = {}
                    /\ AllocAnsPos(cq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                                 \cup PinAnsFullPos(cq, r0)) = {}
                    /\ PinAnsFullPos(cq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)) = {}
                BY ONLY <5>1, <5>3, Zenon DEF ReqAdmInv
              <7>1. PinPipePos(pipe, r0) = {}
                <8>0. (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0) =>
                        \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0 /\ pipe[j].t = "alloc" /\ pipe[j].r = r0 => i < j
                  BY ONLY <5>1, <5>3, Zenon DEF ReqAdmInv
                <8>1. ~\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0 BY ONLY <8>0, <1>b, <1>2
                <8> QED BY ONLY <8>1 DEF PinPipePos
              <7> QED BY ONLY <7>0, <7>1, <6>1
            <6>3. ~\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0
              <7> SUFFICES ASSUME NEW i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r0 PROVE FALSE OBVIOUS
              <7>0. (\E i0 \in 1..Len(pipe) : pipe[i0].t = "pin" /\ pipe[i0].r = r0) =>
                      \A i0, j0 \in 1..Len(pipe) : pipe[i0].t = "pin" /\ pipe[i0].r = r0 /\ pipe[j0].t = "alloc" /\ pipe[j0].r = r0 => i0 < j0
                BY ONLY <5>1, <5>3, Zenon DEF ReqAdmInv
              <7>1. 1 \in 1..Len(pipe) /\ pipe[1].t = "alloc" /\ pipe[1].r = r0 BY ONLY <1>b, <1>2
              <7>2. i < 1 BY ONLY <7>0, <7>1, i \in 1..Len(pipe), pipe[i].t = "pin", pipe[i].r = r0
              <7> QED BY ONLY <1>b, <7>2, i \in 1..Len(pipe)
            <6>4. \A i \in 1..Len(cq) :
                    cq[i].t = "allocated" /\ cq[i].q.r = r0 =>
                      Positions(cq[i].q.at, cq[i].q.n) \cap Positions(q.at, q.n) = {}
              BY ONLY <6>2 DEF AllocAnsPos
            <6>5. \A i \in Pos :
                    CASE i \in s'.know[r0] ->
                           IF i < s'.hit[r0] THEN p'.pos[r0][i] = KeyAt(r0, i) ELSE p'.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cq', r0) -> p'.pos[r0][i] = Priv
                      [] i \in PinAnsPos(cq', r0) -> i < Prompt[r0] /\ p'.pos[r0][i] = KeyAt(r0, i)
                      [] OTHER -> p'.pos[r0][i] = None
              <7> SUFFICES ASSUME NEW i \in Pos PROVE
                    CASE i \in s'.know[r0] ->
                           IF i < s'.hit[r0] THEN p'.pos[r0][i] = KeyAt(r0, i) ELSE p'.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cq', r0) -> p'.pos[r0][i] = Priv
                      [] i \in PinAnsPos(cq', r0) -> i < Prompt[r0] /\ p'.pos[r0][i] = KeyAt(r0, i)
                      [] OTHER -> p'.pos[r0][i] = None OBVIOUS
              <7>1. PinAnsPos(cq, r0) \subseteq PinAnsFullPos(cq, r0)
                <8> SUFFICES ASSUME NEW x0 \in PinAnsPos(cq, r0) PROVE x0 \in PinAnsFullPos(cq, r0) OBVIOUS
                <8>0. \A j \in 1..Len(cq) : cq[j].t = "pinned" /\ cq[j].q.r = r0 => cq[j].m <= cq[j].q.n
                  BY ONLY <5>1, <5>3, Zenon DEF ReqAdmInv
                <8>1. \A j \in 1..Len(cq) : cq[j].t = "pinned" => cq[j].m \in Nat /\ cq[j].q.n \in Nat
                  BY ONLY <3>3, ElementOfSeq, AllAnsTag DEF PinReqs
                <8>2. PICK j \in 1..Len(cq) : cq[j].t = "pinned" /\ cq[j].q.r = r0 /\ x0 \in Positions(0, cq[j].m)
                  BY ONLY x0 \in PinAnsPos(cq, r0) DEF PinAnsPos
                <8>3. x0 \in Positions(0, cq[j].q.n) BY ONLY <8>0, <8>1, <8>2 DEF Positions
                <8> QED BY ONLY <8>2, <8>3 DEF PinAnsFullPos
              <7>2. CASE i \in Positions(q.at, q.n)
                BY ONLY <7>1, <7>2, <6>2, <4>1, <4>2, <1>a, i \in Pos, r \in Req, <5>3
              <7>3. CASE i \notin Positions(q.at, q.n)
                BY ONLY <7>3, <4>1, <4>2, <5>1, <5>3, <1>a, i \in Pos, r \in Req DEF ReqAdmInv
              <7> QED BY ONLY <7>2, <7>3
            <6>6p. (~\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r0)
                   /\ (~\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r0)
                   /\ (~\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0)
              BY ONLY <6>3, <1>b DEF Elems
            <6>6. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r0)
                  /\ (~\E c0 \in Elems(cq') : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r0)
                  /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0 => pipe2[i].n = s'.exp[r0])
                  /\ (\A i \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r0 => cq'[i].q.n = s'.exp[r0] /\ cq'[i].m <= cq'[i].q.n)
                  /\ (~\E i, j \in 1..Len(cq') : i # j /\ cq'[i].t = "pinned" /\ cq'[j].t = "pinned" /\ cq'[i].q.r = r0 /\ cq'[j].q.r = r0)
                  /\ (~\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r0)
                  /\ ((\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r0) <=> (\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r0))
                  /\ ((\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r0) <=> (\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r0))
                  /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0) =>
                        /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r0
                        /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0 /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r0 => i < j)
                  /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r0 /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r0 => i < j)
                  /\ (\A i, j \in 1..Len(cq') :
                        i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r0 /\ cq'[j].q.r = r0 =>
                           Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
              <7>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r0)
                    /\ (~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r0)
                    /\ (\A i \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r0 => cq[i].q.n = s.exp[r0] /\ cq[i].m <= cq[i].q.n)
                    /\ (~\E i, j \in 1..Len(cq) : i # j /\ cq[i].t = "pinned" /\ cq[j].t = "pinned" /\ cq[i].q.r = r0 /\ cq[j].q.r = r0)
                    /\ (\A i, j \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r0 /\ cq[j].t \in {"allocated", "full"} /\ cq[j].q.r = r0 => i < j)
                    /\ (\A i, j \in 1..Len(cq) :
                          i # j /\ cq[i].t = "allocated" /\ cq[j].t = "allocated" /\ cq[i].q.r = r0 /\ cq[j].q.r = r0 =>
                             Positions(cq[i].q.at, cq[i].q.n) \cap Positions(cq[j].q.at, cq[j].q.n) = {})
                BY ONLY <5>1, <5>3, Zenon DEF ReqAdmInv
              <7> QED BY ONLY <7>0, <6>6p, <1>a, <1>b, <1>2, <3>3, <4>1, <6>4
            <6>7. /\ AllocPipePos(pipe2, r0) \subseteq 0..(s'.asked[r0] - 1)
                  /\ AllocAnsPos(cq', r0) \subseteq 0..(s'.asked[r0] - 1)
                  /\ s'.know[r0] \cap (AllocPipePos(pipe2, r0) \cup PinPipePos(pipe2, r0)
                                       \cup AllocAnsPos(cq', r0) \cup PinAnsFullPos(cq', r0)) = {}
                  /\ AllocAnsPos(cq', r0) \cap (AllocPipePos(pipe2, r0) \cup PinPipePos(pipe2, r0)
                                                \cup PinAnsFullPos(cq', r0)) = {}
                  /\ PinAnsFullPos(cq', r0) \cap (AllocPipePos(pipe2, r0) \cup PinPipePos(pipe2, r0)) = {}
                  /\ ((~\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r0) =>
                        \A i \in s'.exp[r0]..(s'.asked[r0] - 1) :
                           i \in s'.know[r0] \cup AllocPipePos(pipe2, r0) \cup AllocAnsPos(cq', r0))
                  /\ (s'.hit[r0]..(s'.exp[r0] - 1)) \cap (AllocPipePos(pipe2, r0) \cup AllocAnsPos(cq', r0)) = {}
              <7>0. /\ AllocPipePos(pipe, r0) \subseteq 0..(s.asked[r0] - 1)
                    /\ AllocAnsPos(cq, r0) \subseteq 0..(s.asked[r0] - 1)
                    /\ s.know[r0] \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                        \cup AllocAnsPos(cq, r0) \cup PinAnsFullPos(cq, r0)) = {}
                    /\ AllocAnsPos(cq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                                 \cup PinAnsFullPos(cq, r0)) = {}
                    /\ PinAnsFullPos(cq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)) = {}
                    /\ ((~\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r0) =>
                          \A i \in s.exp[r0]..(s.asked[r0] - 1) :
                             i \in s.know[r0] \cup AllocPipePos(pipe, r0) \cup AllocAnsPos(cq, r0))
                    /\ (s.hit[r0]..(s.exp[r0] - 1)) \cap (AllocPipePos(pipe, r0) \cup AllocAnsPos(cq, r0)) = {}
                BY ONLY <5>1, <5>3, Zenon DEF ReqAdmInv
              <7>1. AllocPipePos(pipe2, r0) \cup AllocAnsPos(cq', r0) = AllocPipePos(pipe, r0) \cup AllocAnsPos(cq, r0)
                BY ONLY <4>2, <5>3, r \in Req
              <7> QED BY ONLY <7>0, <7>1, <1>a, <3>3, <4>2, <5>3, <6>1, <6>2, r \in Req
            <6>8. /\ PinAnsPos(cq', r0) = PinAnsPos(cq, r0) /\ PinAnsFullPos(cq', r0) = PinAnsFullPos(cq, r0)
                  /\ FullAnsPos(cq', r0) = FullAnsPos(cq, r0) /\ PinPipePos(pipe2, r0) = PinPipePos(pipe, r0)
                  /\ CountAllocPinReq(pipe2, r0) + CountAllocPinAns(cq', r0) = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cq, r0)
              BY ONLY <4>2, <4>3, <5>3, r \in Req
            <6>9. ReqAdmInv(s, p, x, pipe, cq, r0) BY ONLY <5>1, <5>3
            <6>10. ReqAdmInv(s', p', x', pipe2, cq', r0) BY ONLY <6>9, <6>5, <6>6, <6>7, <6>8, <1>a, Zenon DEF ReqAdmInv
            <6> QED BY ONLY <6>10, <5>3
          <5> QED BY ONLY <5>2, <5>3
        <4>7. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', pipe2, cq', r)
          <5>0. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r)
            BY ONLY <1>0, Zenon DEF OwnerInvAt
          <5> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"run", "drop"}
                       PROVE  ReqRunInv(s', p', x', pipe2, cq', r) OBVIOUS
          <5>1. ReqRunInv(s, p, x, pipe, cq, r) BY ONLY <5>0, <1>a, r \in Req, s'.st[r] \in {"run", "drop"}
          <5>2. CASE r # r0
            BY ONLY <1>a, <1>b, <1>2, <3>3, <4>1, <4>2, <4>3, <5>1, <5>2, r \in Req DEF ReqRunInv
          <5>3. CASE r = r0
            <6>1. q.at = End(s, r0) /\ q.n >= 1 /\ q.at + q.n = s.asked[r0]
                  /\ Positions(q.at, q.n) \cap s.know[r0] = {}
              <7>0. s.know[r0] = 0..(End(s, r0) - 1)
                    /\ \A qq \in Elems(pipe) : qq.t = "alloc" /\ qq.r = r0 =>
                          qq.at = End(s, r0) /\ qq.n >= 1 /\ qq.at + qq.n = s.asked[r0]
                BY ONLY <5>1, <5>3, Zenon DEF ReqRunInv
              <7> QED BY ONLY <7>0, <1>b, <1>2, <2>1 DEF Positions
            <6>2. \A i \in Pos :
                    CASE i \in s'.know[r0] ->
                           IF i < s'.shr[r0]
                           THEN p'.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                           ELSE p'.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cq', r0) -> p'.pos[r0][i] = Priv
                      [] OTHER -> p'.pos[r0][i] = None
              BY ONLY <1>a, <4>1, <4>2, <5>1, <5>3, <6>1, r \in Req DEF ReqRunInv
            <6> QED BY ONLY <1>a, <1>b, <1>2, <3>3, <4>1, <4>2, <4>3, <5>1, <5>3, <6>1, <6>2, r \in Req DEF ReqRunInv
          <5> QED BY ONLY <5>2, <5>3
        <4> QED BY ONLY <1>0, <1>a, <4>4, <4>5, <4>6, <4>7, Zenon DEF OwnerInvAt
      <3>10. StaleInvAt(s', p', sq', cq', h')
        <4>1. LastDoneVictims(s'.vLive, cq') = p'.inst /\ LastVictims(p'.inst, pipe2) = s'.vInst
          <5>0. LastDoneVictims(s.vLive, cq) = p.inst /\ LastVictims(p.inst, pipe) = s.vInst
            BY ONLY <1>0, Zenon DEF StaleInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>b, <1>2, <3>1, <3>2, <3>3, <3>p, LastDoneVictimsAppend, LastVictimsTail
        <4>2. \A k \in Keys : k \notin p'.cached => p'.pins[k] = {}
          <5>0. \A k \in Keys : k \notin p.cached => p.pins[k] = {} BY ONLY <1>0, Zenon DEF StaleInvAt
          <5> QED BY ONLY <5>0, <3>2, <3>p DEF Evictable
        <4>3. \A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]]
          <5>0. \A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]]
            BY ONLY <1>0, Zenon DEF StaleInvAt
          <5> QED BY ONLY <5>0, <3>p, Priv \notin Keys
        <4>4. \A idx \in 1..Len(pipe2) :
                pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                   LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                      <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                   /\ \A j \in 1..(idx - 1) :
                         pipe2[j].t = "pin" =>
                            \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq') =>
                          /\ H = s'.vOrd
                          /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                AnsDropsKey(cq'[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq') :
                                      /\ cq'[j2].t = "committed"
                                      /\ cq'[j2].q.k = k
                                      /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          <5>0. \A idx \in 1..Len(pipe) :
                  pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                     LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                        <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                     /\ \A j \in 1..(idx - 1) :
                           pipe[j].t = "pin" =>
                              \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sq) =>
                            /\ H = s.vOrd
                            /\ \A j \in 1..Len(cq), k \in p.cached :
                                  AnsDropsKey(cq[j], k) =>
                                     \E j2 \in (j + 1)..Len(cq) :
                                        /\ cq[j2].t = "committed"
                                        /\ cq[j2].q.k = k
                                        /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <1>0, Zenon DEF StaleInvAt
          <5> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                              pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                       PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                                 <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                              /\ \A j \in 1..(idx - 1) :
                                    pipe2[j].t = "pin" =>
                                       \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                              /\ (idx > Len(sq') =>
                                     /\ H = s'.vOrd
                                     /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                           AnsDropsKey(cq'[j], k) =>
                                              \E j2 \in (j + 1)..Len(cq') :
                                                 /\ cq'[j2].t = "committed"
                                                 /\ cq'[j2].q.k = k
                                                 /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
            OBVIOUS
          <5> DEFINE H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1))
          <5>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
            BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
          <5>2a. AllocN(q) = q.n BY ONLY <1>2 DEF AllocN
          <5>2. H = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + q.n = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <1>2, <3>p, <5>2a, idx \in 1..Len(pipe2)
          <5>3. SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) <= p.free + Cardinality(Elems(H) \cap Evictable(p))
            BY ONLY <5>0, <1>a, <3>1, <5>1, <5>2, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
          <5>4. Elems(H) \cap Evictable(p') = (Elems(H) \cap Evictable(p)) \ ev
            BY ONLY <3>p
          <5>5. IsFiniteSet(Elems(H) \cap Evictable(p))
            BY ONLY <1>0, FS_Subset, SchedAssumptions DEF Sizes, SchedTypeInvAt, PoolType, Evictable
          <5>6. Cardinality(Elems(H) \cap Evictable(p))
                <= Cardinality(Elems(H) \cap Evictable(p')) + Cardinality(ev)
            BY ONLY <3>2, <5>4, <5>5, CardDiffBound
          <5>7. Cardinality(Elems(H) \cap Evictable(p)) \in Nat
                /\ Cardinality(Elems(H) \cap Evictable(p')) \in Nat
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
                /\ p.free \in Nat
            <6>1. IsFiniteSet(Elems(H) \cap Evictable(p')) BY ONLY <5>4, <5>5, FS_Subset
            <6>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
              <7>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
                BY ONLY <1>b, idx \in 1..Len(pipe2)
              <7>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <7>0, SubSeqProp
              <7>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
              <7>3. HIDE DEF AllocN, pipe2
              <7> QED BY ONLY <7>1, <7>2, SumSeqNat, Isa
            <6> QED BY ONLY <1>0, <5>5, <6>1, <6>2, FS_CardinalityType DEF SchedTypeInvAt, PoolType
          <5>8. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
            BY ONLY <2>1, <3>2, <3>p, <5>2, <5>3, <5>6, <5>7 DEF needEv
          <5>9. \A k \in p'.cached : ~AnsDropsKey(c, k) BY ONLY <3>p DEF AnsDropsKey
          <5>10. (\A j \in 1..idx : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
                 /\ (idx + 1 > Len(sq) =>
                       /\ H = s.vOrd
                       /\ \A j \in 1..Len(cq), k \in p.cached :
                             AnsDropsKey(cq[j], k) =>
                                \E j2 \in (j + 1)..Len(cq) :
                                   /\ cq[j2].t = "committed" /\ cq[j2].q.k = k
                                   /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
            BY ONLY <5>0, <1>a, <3>1, <5>1, <5>2, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
          <5>11. \A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
            BY ONLY <1>b, <5>10, idx \in 1..Len(pipe2)
          <5>12. idx > Len(sq') =>
                   /\ H = s'.vOrd
                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                         AnsDropsKey(cq'[j], k) =>
                            \E j2 \in (j + 1)..Len(cq') :
                               /\ cq'[j2].t = "committed" /\ cq'[j2].q.k = k
                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
            BY ONLY <1>a, <3>1, <3>3, <3>p, <5>1, <5>9, <5>10
          <5> QED BY ONLY <5>8, <5>11, <5>12
        <4>5. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
              /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s'.vOrd) \subseteq s'.vC
              /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
              /\ (\A qq \in Elems(pipe2) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
              /\ (\A a \in Elems(cq') :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
              /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
              /\ (\A a \in Elems(cq') :
                    a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
              /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
              /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
              /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
              /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
          <5>0. /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
                /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
                /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
                /\ Elems(s.vOrd) \subseteq s.vC
                /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
                /\ (\A qq \in Elems(pipe) :
                      qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                         qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
                /\ (\A a \in Elems(cq) :
                      a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                         a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
                /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
                /\ (\A a \in Elems(cq) :
                      a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k])
                /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
                /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
                /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
                /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
            BY ONLY <1>0, Zenon DEF StaleInvAt
          <5>c. c.t = "allocated" BY ONLY Zenon DEF c
          <5>2. s' = s /\ h' = h /\ p'.pins = p.pins BY ONLY <1>a, <3>1, <3>p
          <5>1a1. \A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys)
            BY ONLY <5>0, <1>b
          <5>1a2. \A qq \in Elems(pipe2) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd)
            <6>0. \A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd)
              BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <5>2, <1>b
          <5>1a3. \A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
            <6>0. \A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
              BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <5>c, <3>3
          <5>1b1. \A a \in Elems(cq') :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd)
            <6>0. \A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd)
              BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <5>c, <5>2, <3>3
          <5>1b2. \A a \in Elems(cq') :
                    a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k]
            <6>0. \A a \in Elems(cq) :
                    a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k]
              BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <5>c, <5>2, <3>3
          <5>1b3. \A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r)
            <6>0. \A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r)
              BY ONLY <5>0, Zenon
            <6> QED BY ONLY <6>0, <5>c, <5>2, <3>3
          <5> QED BY ONLY <5>0, <5>1a1, <5>1a2, <5>1a3, <5>1b1, <5>1b2, <5>1b3, <5>2, Zenon
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, <4>5, Zenon DEF StaleInvAt
      <3> QED BY ONLY <3>4, <3>5, <3>7, <3>8, <3>9, <3>10 DEF SchedIndInv, SchedIndInvAt
    <2> QED BY ONLY <2>4, <2>5

  \* Case 3: `pin` (`TakePin`).
  <1>3. CASE q.t = "pin"
    <2>0. TakePin(q) BY <1>3 DEF Stamped
    <2> DEFINE r0 == q.r
               m0 == Lead(r0, q.n, p.cached)
               ks == {KeyAt(r0, i) : i \in 0..(m0 - 1)}
               c == [t |-> "pinned", q |-> q, m |-> m0]
    <2>1. /\ q \in PinReqs /\ r0 \in Req /\ q.n \in Nat /\ q.n >= 1 /\ q.n <= Prompt[r0] - 1
          /\ s.st[r0] = "adm" /\ q.n = s.exp[r0]
          /\ m0 \in 0..q.n /\ ks \subseteq p.cached /\ ks \subseteq Keys
          /\ \A pos \in Positions(0, q.n) : p.pos[r0][pos] = None
          /\ c \in AllAns /\ AllocN(q) = 0
      <3>1. q \in PinReqs /\ r0 \in Req /\ q.n \in Nat BY ONLY <1>a, <1>3, AllReqsTag DEF PinReqs
      <3>2. PipeAllocValid(p, pipe, r0) BY ONLY <1>0, <3>1, Zenon DEF OwnerInvAt
      <3>3. q.n >= 1 /\ q.n <= Prompt[r0] - 1 /\ \A pos \in Positions(0, q.n) : p.pos[r0][pos] = None
        BY ONLY <1>b, <1>3, <3>2 DEF PipeAllocValid
      <3>4. s.st[r0] = "adm"
        <4>1. s.st[r0] \in {"wait", "adm", "run", "drop", "done"}
          BY ONLY <1>0, <3>1 DEF SchedTypeInvAt, SchedPosType
        <4>2. s.st[r0] \notin {"wait", "done"}
          <5>0. s.st[r0] \in {"wait", "done"} => ReqIdleInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <3>1, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>b, <1>3 DEF ReqIdleInv, HasReq
        <4>3. s.st[r0] \notin {"run", "drop"}
          <5>0. s.st[r0] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <3>1, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>b, <1>3 DEF ReqRunInv
        <4> QED BY ONLY <4>1, <4>2, <4>3
      <3>5. q.n = s.exp[r0]
        <4>0. ReqAdmInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <3>1, <3>4, Zenon DEF OwnerInvAt
        <4>1. \A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0 => pipe[i].n = s.exp[r0]
          BY ONLY <4>0, Zenon DEF ReqAdmInv
        <4> QED BY ONLY <4>1, <1>b, <1>3
      <3>6. m0 \in 0..q.n /\ \A i \in 0..(m0 - 1) : KeyAt(r0, i) \in p.cached
        BY ONLY <3>1, <3>3, ReqProp, LeadProp
      <3>7. ks \subseteq p.cached /\ ks \subseteq Keys BY ONLY <1>0, <3>6 DEF SchedTypeInvAt, PoolType
      <3> QED BY ONLY <1>3, <3>1, <3>3, <3>4, <3>5, <3>6, <3>7 DEF AllAns, AllocN
    <2>2. /\ p' = [p EXCEPT !.pins = [k \in Keys |-> IF k \in ks THEN @[k] \cup {r0} ELSE @[k]],
                            !.pos[r0] = [i \in Pos |-> IF i < m0 THEN KeyAt(r0, i) ELSE @[i]]]
          /\ cq' = Append(cq, c) /\ h' = h
      BY ONLY <2>0 DEF TakePin, Answer, r0, m0, ks, c
    <2>p. /\ p'.free = p.free /\ p'.cached = p.cached /\ p'.inst = p.inst /\ p'.defer = p.defer
          /\ p'.hcached = p.hcached /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores /\ p'.otherPriv = p.otherPriv
          /\ (\A k \in Keys : p'.pins[k] = IF k \in ks THEN p.pins[k] \cup {r0} ELSE p.pins[k])
          /\ Evictable(p') = Evictable(p) \ ks
          /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
          /\ (\A i \in Pos : p'.pos[r0][i] = IF i < m0 THEN KeyAt(r0, i) ELSE p.pos[r0][i])
      BY ONLY <1>0, <2>1, <2>2 DEF SchedTypeInvAt, PoolType, PoolShape, Evictable
    <2>3. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
          /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
          /\ Elems(cq') = Elems(cq) \cup {c}
      BY ONLY <1>0, <2>1, <2>2, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
    <2>4. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. \A i \in Pos : i < m0 => KeyAt(r0, i) \in Keys
        BY ONLY <2>1, KeyAtProp DEF Pos
      <3>2. PoolType(p') BY ONLY <1>0, <2>1, <2>2, <2>p, <3>1 DEF SchedTypeInvAt, PoolType, PoolShape
      <3>3. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <2>2, <2>3, <2>p DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>a, <2>2, <3>2, <3>3 DEF SchedTypeInvAt
    <2>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
      <3>1. StampInvAt(s', p', x', sq') BY ONLY <1>0, <1>a, <2>p DEF StampInvAt
      <3>2. ObsInvAt(s', h') BY ONLY <1>0, <1>a, <2>2, Zenon DEF ObsInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2>7. OutInvAt(s', p', sq', cq')
      BY ONLY <1>0, <1>a, <2>1, <2>2, <2>3, <2>p, OutInvNoOpTake
    <2>8. StoreInvAt(s', p', sq', cq', h')
      BY ONLY <1>0, <1>a, <1>3, <2>1, <2>2, <2>3, <2>p, StoreInvNoOpTake
    <2>9. OwnerInvAt(s', p', x', sq', cq')
      <3>1. p'.defer = p.defer /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
            /\ \A i \in Pos : p'.pos[r0][i] = IF i < m0 THEN KeyAt(r0, i) ELSE p.pos[r0][i]
        BY ONLY <2>p
      <3>2. ~\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0
        <4>0. PipeAllocValid(p, pipe, r0) BY ONLY <1>0, <2>1, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "pin", pipe2[i].r = r0 PROVE FALSE OBVIOUS
        <4>1. i + 1 \in 1..Len(pipe) /\ i + 1 # 1 /\ pipe[i + 1] = pipe2[i] BY ONLY <1>b, i \in 1..Len(pipe2)
        <4>2. HasReq(pipe[1], r0) /\ HasReq(pipe[i + 1], r0) BY ONLY <1>b, <1>3, <4>1, pipe2[i].t = "pin", pipe2[i].r = r0 DEF HasReq
        <4> QED BY ONLY <4>0, <1>b, <1>3, <4>1, <4>2, pipe2[i].t = "pin", pipe2[i].r = r0 DEF PipeAllocValid
      <3>3. ~\E a \in Elems(cq) : a.t = "pinned" /\ a.q.r = r0
        <4>0. ReqAdmInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <2>1, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>b, <1>3 DEF ReqAdmInv
      <3>4. \A r \in Req :
              /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ (r # r0 => /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                            /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                            /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r))
              /\ PinPipePos(pipe2, r0) = {}
              /\ PinPipePos(pipe, r0) = Positions(0, q.n)
              /\ PinAnsPos(cq', r0) = Positions(0, m0)
              /\ PinAnsFullPos(cq', r0) = Positions(0, q.n)
              /\ PinAnsPos(cq, r0) = {} /\ PinAnsFullPos(cq, r0) = {}
        <4> SUFFICES ASSUME NEW r \in Req PROVE
              /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ (r # r0 => /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                            /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                            /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r))
              /\ PinPipePos(pipe2, r0) = {}
              /\ PinPipePos(pipe, r0) = Positions(0, q.n)
              /\ PinAnsPos(cq', r0) = Positions(0, m0)
              /\ PinAnsFullPos(cq', r0) = Positions(0, q.n)
              /\ PinAnsPos(cq, r0) = {} /\ PinAnsFullPos(cq, r0) = {} OBVIOUS
        <4>1. AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
          BY ONLY <1>b, <1>3, r \in Req, AllocPinPipePosTail
        <4>2. \A p0 : p0 \in AllocAnsPos(cq', r) <=> p0 \in AllocAnsPos(cq, r) BY ONLY <2>3 DEF AllocAnsPos
        <4>3. \A p0 : p0 \in FullAnsPos(cq', r) <=> p0 \in FullAnsPos(cq, r) BY ONLY <2>3 DEF FullAnsPos
        <4>4. r # r0 => PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                        /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                        /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
          <5> SUFFICES ASSUME r # r0 PROVE
                PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) OBVIOUS
          <5>1. PinPipePos(pipe2, r) = PinPipePos(pipe, r)
            BY ONLY <1>b, <1>3, r \in Req, r # r0, AllocPinPipePosTail
          <5>2. PinAnsPos(cq', r) = PinAnsPos(cq, r)
            <6>1. \A p0 : p0 \in PinAnsPos(cq', r) <=> p0 \in PinAnsPos(cq, r)
              BY ONLY <2>3, r # r0 DEF PinAnsPos
            <6> QED BY ONLY <6>1
          <5>3. PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
            <6>1. \A p0 : p0 \in PinAnsFullPos(cq', r) <=> p0 \in PinAnsFullPos(cq, r)
              BY ONLY <2>3, r # r0 DEF PinAnsFullPos
            <6> QED BY ONLY <6>1
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4>5. PinPipePos(pipe2, r0) = {}
              /\ PinPipePos(pipe, r0) = Positions(0, q.n)
              /\ PinAnsPos(cq', r0) = Positions(0, m0)
              /\ PinAnsFullPos(cq', r0) = Positions(0, q.n)
              /\ PinAnsPos(cq, r0) = {}
              /\ PinAnsFullPos(cq, r0) = {}
          <5>1. PinPipePos(pipe2, r0) = {} BY ONLY <3>2 DEF PinPipePos
          <5>2. PinPipePos(pipe, r0) = Positions(0, q.n)
            <6>1. PinPipePos(pipe, r0) = Positions(0, q.n) \cup PinPipePos(pipe2, r0)
              BY ONLY <1>b, <1>3, <2>1, AllocPinPipePosTail
            <6> QED BY ONLY <6>1, <5>1, Zenon
          <5>3a. PinAnsPos(cq, r0) = {}
            <6>1. \A p0 : p0 \in PinAnsPos(cq, r0) <=> p0 \in {} BY ONLY <3>3 DEF PinAnsPos, Elems
            <6> QED BY ONLY <6>1
          <5>3b. PinAnsFullPos(cq, r0) = {}
            <6>1. \A p0 : p0 \in PinAnsFullPos(cq, r0) <=> p0 \in {} BY ONLY <3>3 DEF PinAnsFullPos, Elems
            <6> QED BY ONLY <6>1
          <5>4a. PinAnsPos(cq', r0) = Positions(0, m0)
            <6>1. \A p0 : p0 \in PinAnsPos(cq', r0) <=> p0 \in Positions(0, m0) BY ONLY <2>3, <3>3 DEF PinAnsPos, Elems
            <6> QED BY ONLY <6>1, Zenon
          <5>4b. PinAnsFullPos(cq', r0) = Positions(0, q.n)
            <6>1. \A p0 : p0 \in PinAnsFullPos(cq', r0) <=> p0 \in Positions(0, q.n) BY ONLY <2>3, <3>3 DEF PinAnsFullPos, Elems
            <6> QED BY ONLY <6>1, Zenon
          <5> QED BY ONLY <5>1, <5>2, <5>3a, <5>3b, <5>4a, <5>4b
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, <4>5, Zenon
      <3>5. \A r \in Req :
              CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r)
              = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE
              CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r)
              = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r) OBVIOUS
        <4>1. (IF Head(pipe).t \in {"alloc", "pin"} /\ Head(pipe).r = r THEN 1 ELSE 0)
              = (IF c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r THEN 1 ELSE 0)
          BY ONLY <1>b, <1>3
        <4> QED BY ONLY <1>b, <2>1, <2>2, <2>3, <4>1, r \in Req, CountAllocPinStep
      <3>6. \A r \in Req : PipeAllocValid(p', pipe2, r) /\ CommitUnique(p', x', pipe2, r)
        <4>0. \A r \in Req : PipeAllocValid(p, pipe, r) /\ CommitUnique(p, x, pipe, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(p', pipe2, r) /\ CommitUnique(p', x', pipe2, r) OBVIOUS
        <4>1. CommitUnique(p', x', pipe2, r) BY ONLY <4>0, <1>a, <1>b, <3>1, r \in Req DEF CommitUnique
        <4>2. PipeAllocValid(p', pipe2, r)
          <5>1. CASE r # r0 BY ONLY <4>0, <1>b, <3>1, <5>1, r \in Req DEF PipeAllocValid
          <5>2. CASE r = r0
            <6>1. \A i \in 1..Len(pipe2) :
                    pipe2[i].t = "alloc" /\ pipe2[i].r = r0 =>
                      Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, q.n) = {}
              <7> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0
                           PROVE  Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, q.n) = {} OBVIOUS
              <7>1. i + 1 \in 1..Len(pipe) /\ i + 1 # 1 /\ pipe[i + 1] = pipe2[i] BY ONLY <1>b, i \in 1..Len(pipe2)
              <7>2. HasReq(pipe[1], r0) /\ HasReq(pipe[i + 1], r0) BY ONLY <1>b, <1>3, <7>1, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF HasReq
              <7> QED BY ONLY <4>0, <1>b, <1>3, <2>1, <7>1, <7>2, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF PipeAllocValid
            <6>2. \A i \in 1..Len(pipe2) :
                    pipe2[i].t = "alloc" /\ pipe2[i].r = r0 =>
                       pipe2[i].n >= 1 /\ pipe2[i].at + pipe2[i].n <= Total[r0]
                       /\ \A pos \in Positions(pipe2[i].at, pipe2[i].n) : p'.pos[r0][pos] = None
              <7> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0
                           PROVE  pipe2[i].n >= 1 /\ pipe2[i].at + pipe2[i].n <= Total[r0]
                                  /\ \A pos \in Positions(pipe2[i].at, pipe2[i].n) : p'.pos[r0][pos] = None OBVIOUS
              <7>1. pipe2[i] \in AllocReqs /\ pipe2[i].at \in Nat /\ pipe2[i].n \in Nat
                BY ONLY <1>b, i \in 1..Len(pipe2), pipe2[i].t = "alloc", ElementOfSeq, AllReqsTag DEF AllocReqs
              <7>2. pipe2[i].n >= 1 /\ pipe2[i].at + pipe2[i].n <= Total[r0]
                    /\ \A pos \in Positions(pipe2[i].at, pipe2[i].n) : p.pos[r0][pos] = None
                BY ONLY <4>0, <5>2, <1>b, i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0 DEF PipeAllocValid
              <7>3. Positions(pipe2[i].at, pipe2[i].n) \subseteq Pos
                BY ONLY <2>1, <7>1, <7>2, ReqProp, MaxTProp, PositionsProp
              <7>4. \A pos \in Positions(pipe2[i].at, pipe2[i].n) : ~(pos < m0)
                BY ONLY <2>1, <6>1, <7>3, i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0 DEF Positions, Pos
              <7> QED BY ONLY <3>1, <7>2, <7>3, <7>4
            <6>3a. \A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0 =>
                     pipe2[i].n >= 1 /\ pipe2[i].n <= Prompt[r0] - 1
                     /\ \A pos \in Positions(0, pipe2[i].n) : p'.pos[r0][pos] = None
              BY ONLY <3>2
            <6>3b. \A i, j \in 1..Len(pipe2) :
                     i # j /\ HasReq(pipe2[i], r0) /\ HasReq(pipe2[j], r0) =>
                        /\ (pipe2[i].t = "alloc" /\ pipe2[j].t = "alloc" =>
                               Positions(pipe2[i].at, pipe2[i].n) \cap Positions(pipe2[j].at, pipe2[j].n) = {})
                        /\ (pipe2[i].t = "alloc" /\ pipe2[j].t = "pin" =>
                               Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, pipe2[j].n) = {})
                        /\ ~(pipe2[i].t = "pin" /\ pipe2[j].t = "pin")
              <7> SUFFICES ASSUME NEW i \in 1..Len(pipe2), NEW j \in 1..Len(pipe2),
                                  i # j, HasReq(pipe2[i], r0), HasReq(pipe2[j], r0)
                           PROVE  /\ (pipe2[i].t = "alloc" /\ pipe2[j].t = "alloc" =>
                                         Positions(pipe2[i].at, pipe2[i].n) \cap Positions(pipe2[j].at, pipe2[j].n) = {})
                                  /\ (pipe2[i].t = "alloc" /\ pipe2[j].t = "pin" =>
                                         Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, pipe2[j].n) = {})
                                  /\ ~(pipe2[i].t = "pin" /\ pipe2[j].t = "pin") OBVIOUS
              <7>1. i + 1 \in 1..Len(pipe) /\ j + 1 \in 1..Len(pipe) /\ i + 1 # j + 1
                    /\ pipe[i + 1] = pipe2[i] /\ pipe[j + 1] = pipe2[j]
                BY ONLY <1>b, i \in 1..Len(pipe2), j \in 1..Len(pipe2), i # j
              <7> QED BY ONLY <4>0, <5>2, <7>1, HasReq(pipe2[i], r0), HasReq(pipe2[j], r0) DEF PipeAllocValid
            <6> QED BY ONLY <5>2, <6>2, <6>3a, <6>3b, Zenon DEF PipeAllocValid
          <5> QED BY ONLY <5>1, <5>2
        <4> QED BY ONLY <4>1, <4>2
      <3>7. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', pipe2, cq', r)
        <4>0. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s', p', x', pipe2, cq', r) OBVIOUS
        <4>1. r # r0 /\ ~HasReq(q, r) /\ p'.pos[r] = p.pos[r] /\ ReqIdleInv(s, p, x, pipe, cq, r)
          BY ONLY <4>0, <1>a, <1>3, <2>1, <3>1, r \in Req, s'.st[r] \in {"wait", "done"} DEF HasReq
        <4>2. CASE ~s.det[r]
          <5>0. (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : HasReq(q0, r))
                /\ (~\E c0 \in Elems(cq) : HasReq(c0.q, r))
            BY ONLY <4>1, <4>2, Zenon DEF ReqIdleInv
          <5>1. (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer : HasReq(q0, r))
                /\ (~\E c0 \in Elems(cq') : HasReq(c0.q, r))
            BY ONLY <5>0, <1>a, <1>b, <2>3, <3>1, <4>1
          <5> QED BY ONLY <4>1, <4>2, <5>1, <1>a, Zenon DEF ReqIdleInv
        <4>3. CASE s.det[r]
          <5>0. DetachLoc(p, x, pipe, cq, r) /\ (~\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r)
            BY ONLY <4>1, <4>3, Zenon DEF ReqIdleInv
          <5>1. DetachLoc(p', x', pipe2, cq', r)
            <6>1. CASE \E d \in 1..Len(pipe) :
                         /\ pipe[d].t = "detach" /\ pipe[d].r = r
                         /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                         /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                         /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                         /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                         /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                         /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                         /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
              <7>1. PICK d \in 1..Len(pipe) :
                         /\ pipe[d].t = "detach" /\ pipe[d].r = r
                         /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                         /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                         /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                         /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                         /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                         /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                         /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s
                BY ONLY <6>1
              <7>2. d > 1 /\ d - 1 \in 1..Len(pipe2) /\ pipe2[d - 1] = pipe[d] BY ONLY <7>1, <1>b, <1>3
              <7> QED BY ONLY <7>1, <7>2, <1>a, <1>b, <1>3, <2>3, <3>1 DEF DetachLoc
            <6>2. CASE ~(\E d \in 1..Len(pipe) :
                         /\ pipe[d].t = "detach" /\ pipe[d].r = r
                         /\ ~\E q0 \in Elems(x.stamping) : HasReq(q0, r)
                         /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
                         /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
                         /\ ~\E q0 \in p.defer : q0.t = "detach" /\ q0.r = r
                         /\ ~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r
                         /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
                         /\ \A q0 \in p.defer : q0.t = "commit" /\ q0.r = r => q0.s <= pipe[d].s)
              BY ONLY <5>0, <6>2, <1>a, <1>b, <1>3, <2>3, <3>1, <4>1 DEF DetachLoc
            <6> QED BY ONLY <6>1, <6>2
          <5>2. (~\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r)
            BY ONLY <5>0, <1>b, <2>3, <4>1
          <5> QED BY ONLY <4>1, <4>3, <5>1, <5>2, <1>a, Zenon DEF ReqIdleInv
        <4> QED BY ONLY <4>2, <4>3
      <3>8. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', pipe2, cq', r)
        <4>0. \A r \in Req : s.st[r] = "adm" => ReqAdmInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                     PROVE  ReqAdmInv(s', p', x', pipe2, cq', r) OBVIOUS
        <4>1. ReqAdmInv(s, p, x, pipe, cq, r) BY ONLY <4>0, <1>a, r \in Req, s'.st[r] = "adm"
        <4>2. CASE r # r0
          <5>0p. ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
                 /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) <=> (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r))
            BY ONLY <1>b, <1>3, <4>2, r \in Req, PipeTailPinEquiv
          <5>1. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq') : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r => pipe2[i].n = s'.exp[r])
                /\ (\A i \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r => cq'[i].q.n = s'.exp[r] /\ cq'[i].m <= cq'[i].q.n)
                /\ (~\E i, j \in 1..Len(cq') : i # j /\ cq'[i].t = "pinned" /\ cq'[j].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].q.r = r)
                /\ ((\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r) <=> (\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r))
                /\ ((\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r))
                /\ ((\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r))
            <6>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                  /\ (~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                  /\ (\A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = s.exp[r])
                  /\ (\A i \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r => cq[i].q.n = s.exp[r] /\ cq[i].m <= cq[i].q.n)
                  /\ (~\E i, j \in 1..Len(cq) : i # j /\ cq[i].t = "pinned" /\ cq[j].t = "pinned" /\ cq[i].q.r = r /\ cq[j].q.r = r)
              BY ONLY <4>1, Zenon DEF ReqAdmInv
            <6> QED BY ONLY <6>0, <5>0p, <1>a, <1>b, <1>3, <2>3, <3>1, <4>2
          <5>2. /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                      /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                      /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j)
                /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
                /\ (\A i, j \in 1..Len(cq') :
                      i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                         Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
            <6>0. /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                        /\ ~\E c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                        /\ \A i, j \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r /\ cq[j].t \in {"allocated", "full"} /\ cq[j].q.r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq) :
                        i # j /\ cq[i].t = "allocated" /\ cq[j].t = "allocated" /\ cq[i].q.r = r /\ cq[j].q.r = r =>
                           Positions(cq[i].q.at, cq[i].q.n) \cap Positions(cq[j].q.at, cq[j].q.n) = {})
              BY ONLY <4>1, Zenon DEF ReqAdmInv
            <6>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                    /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                    /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
              <7>1. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                      ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r
                BY ONLY <6>0, <5>0p, <2>3, <4>2
              <7>2. (\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r) =>
                      \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r => i < j
                BY ONLY <6>0, <1>b, r \in Req, PipeTailPinOrder
              <7> QED BY ONLY <7>1, <7>2
            <6>2. /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
                  /\ (\A i, j \in 1..Len(cq') :
                        i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                           Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
              BY ONLY <6>0, <2>3, <4>2
            <6> QED BY ONLY <6>1, <6>2
          <5>3. /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r) /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
                /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
                /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
                /\ CountAllocPinReq(pipe2, r) + CountAllocPinAns(cq', r) = CountAllocPinReq(pipe, r) + CountAllocPinAns(cq, r)
                /\ p'.pos[r] = p.pos[r]
            BY ONLY <3>1, <3>4, <3>5, <4>2, r \in Req
          <5> QED BY ONLY <4>1, <5>1, <5>2, <5>3, <1>a, Zenon DEF ReqAdmInv
        <4>3. CASE r = r0
          <5>1. \A i \in Pos : i \in Positions(0, m0) <=> i < m0 BY ONLY <2>1 DEF Positions, Pos
          <5>2. Positions(0, m0) \subseteq Positions(0, q.n) BY ONLY <2>1 DEF Positions
          <5>3. Positions(0, q.n) \cap (s.know[r0] \cup AllocAnsPos(cq, r0)) = {}
            <6>0. /\ s.know[r0] \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                      \cup AllocAnsPos(cq, r0) \cup PinAnsFullPos(cq, r0)) = {}
                  /\ AllocAnsPos(cq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                               \cup PinAnsFullPos(cq, r0)) = {}
              BY ONLY <4>1, <4>3, Zenon DEF ReqAdmInv
            <6> QED BY ONLY <6>0, <3>4, r \in Req
          <5>4. \A i \in Pos :
                  CASE i \in s'.know[r0] ->
                         IF i < s'.hit[r0] THEN p'.pos[r0][i] = KeyAt(r0, i) ELSE p'.pos[r0][i] = Priv
                    [] i \in AllocAnsPos(cq', r0) -> p'.pos[r0][i] = Priv
                    [] i \in PinAnsPos(cq', r0) -> i < Prompt[r0] /\ p'.pos[r0][i] = KeyAt(r0, i)
                    [] OTHER -> p'.pos[r0][i] = None
            <6>0. \A i \in Pos :
                    CASE i \in s.know[r0] ->
                           IF i < s.hit[r0] THEN p.pos[r0][i] = KeyAt(r0, i) ELSE p.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cq, r0) -> p.pos[r0][i] = Priv
                      [] i \in PinAnsPos(cq, r0) -> i < Prompt[r0] /\ p.pos[r0][i] = KeyAt(r0, i)
                      [] OTHER -> p.pos[r0][i] = None
              BY ONLY <4>1, <4>3, Zenon DEF ReqAdmInv
            <6> SUFFICES ASSUME NEW i \in Pos PROVE
                  CASE i \in s'.know[r0] ->
                         IF i < s'.hit[r0] THEN p'.pos[r0][i] = KeyAt(r0, i) ELSE p'.pos[r0][i] = Priv
                    [] i \in AllocAnsPos(cq', r0) -> p'.pos[r0][i] = Priv
                    [] i \in PinAnsPos(cq', r0) -> i < Prompt[r0] /\ p'.pos[r0][i] = KeyAt(r0, i)
                    [] OTHER -> p'.pos[r0][i] = None OBVIOUS
            <6>1. CASE i < m0
              <7>1. i \in Positions(0, m0) /\ i \in Positions(0, q.n) /\ i < Prompt[r0]
                BY ONLY <6>1, <2>1, <5>1, <5>2, i \in Pos, SchedAssumptions, MaxTProp DEF Sizes, Pos
              <7>2. i \notin s'.know[r0] /\ i \notin AllocAnsPos(cq', r0)
                    /\ i \in PinAnsPos(cq', r0) /\ p'.pos[r0][i] = KeyAt(r0, i)
                BY ONLY <6>1, <7>1, <1>a, <3>1, <3>4, <4>3, <5>3, i \in Pos, r \in Req
              <7> QED BY ONLY <7>1, <7>2
            <6>2. CASE ~(i < m0) BY ONLY <6>0, <6>2, <1>a, <2>1, <3>1, <3>4, <4>3, <5>1, i \in Pos, r \in Req, PosProp DEF Positions
            <6> QED BY ONLY <6>1, <6>2
          <5>5. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r0)
                /\ (~\E c0 \in Elems(cq') : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r0)
                /\ (\A i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0 => pipe2[i].n = s'.exp[r0])
                /\ (\A i \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r0 => cq'[i].q.n = s'.exp[r0] /\ cq'[i].m <= cq'[i].q.n)
                /\ (~\E i, j \in 1..Len(cq') : i # j /\ cq'[i].t = "pinned" /\ cq'[j].t = "pinned" /\ cq'[i].q.r = r0 /\ cq'[j].q.r = r0)
                /\ (~\E q0 \in Elems(pipe2) : q0.t = "pin" /\ q0.r = r0)
                /\ ((\E i \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0) =>
                      /\ ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r0
                      /\ \A i, j \in 1..Len(pipe2) : pipe2[i].t = "pin" /\ pipe2[i].r = r0 /\ pipe2[j].t = "alloc" /\ pipe2[j].r = r0 => i < j)
                /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r0 /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r0 => i < j)
                /\ (\A i, j \in 1..Len(cq') :
                      i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r0 /\ cq'[j].q.r = r0 =>
                         Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
                /\ ((\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r0) <=> (\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r0))
                /\ s'.hit[r0] = 0
            <6>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r0)
                  /\ (~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r0)
                  /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r0) =>
                        ~\E c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r0)
                  /\ ((\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r0) => s.hit[r0] = 0)
                  /\ (\A i, j \in 1..Len(cq) :
                        i # j /\ cq[i].t = "allocated" /\ cq[j].t = "allocated" /\ cq[i].q.r = r0 /\ cq[j].q.r = r0 =>
                           Positions(cq[i].q.at, cq[i].q.n) \cap Positions(cq[j].q.at, cq[j].q.n) = {})
              BY ONLY <4>1, <4>3, Zenon DEF ReqAdmInv
            <6> QED BY ONLY <6>0, <1>a, <1>b, <1>3, <2>1, <2>3, <3>1, <3>2, <3>3 DEF Elems
          <5>6. /\ PinPipePos(pipe2, r0) \subseteq 0..(s'.asked[r0] - 1)
                /\ PinAnsFullPos(cq', r0) \subseteq 0..(s'.asked[r0] - 1)
                /\ s'.know[r0] \cap (AllocPipePos(pipe2, r0) \cup PinPipePos(pipe2, r0)
                                     \cup AllocAnsPos(cq', r0) \cup PinAnsFullPos(cq', r0)) = {}
                /\ AllocAnsPos(cq', r0) \cap (AllocPipePos(pipe2, r0) \cup PinPipePos(pipe2, r0)
                                              \cup PinAnsFullPos(cq', r0)) = {}
                /\ PinAnsFullPos(cq', r0) \cap (AllocPipePos(pipe2, r0) \cup PinPipePos(pipe2, r0)) = {}
            <6>0. /\ PinPipePos(pipe, r0) \subseteq 0..(s.asked[r0] - 1)
                  /\ s.know[r0] \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                      \cup AllocAnsPos(cq, r0) \cup PinAnsFullPos(cq, r0)) = {}
                  /\ AllocAnsPos(cq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                               \cup PinAnsFullPos(cq, r0)) = {}
                  /\ \A i \in 1..Len(pipe2) : pipe2[i].t = "alloc" /\ pipe2[i].r = r0 =>
                        Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, q.n) = {}
              <7>1. /\ PinPipePos(pipe, r0) \subseteq 0..(s.asked[r0] - 1)
                    /\ s.know[r0] \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                        \cup AllocAnsPos(cq, r0) \cup PinAnsFullPos(cq, r0)) = {}
                    /\ AllocAnsPos(cq, r0) \cap (AllocPipePos(pipe, r0) \cup PinPipePos(pipe, r0)
                                                 \cup PinAnsFullPos(cq, r0)) = {}
                BY ONLY <4>1, <4>3, Zenon DEF ReqAdmInv
              <7>2. PipeAllocValid(p, pipe, r0) BY ONLY <1>0, <2>1, Zenon DEF OwnerInvAt
              <7>3. \A i \in 1..Len(pipe2) : pipe2[i].t = "alloc" /\ pipe2[i].r = r0 =>
                      Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, q.n) = {}
                <8> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "alloc", pipe2[i].r = r0
                             PROVE  Positions(pipe2[i].at, pipe2[i].n) \cap Positions(0, q.n) = {} OBVIOUS
                <8>1. i + 1 \in 1..Len(pipe) /\ i + 1 # 1 /\ pipe[i + 1] = pipe2[i] BY ONLY <1>b, i \in 1..Len(pipe2)
                <8>2. HasReq(pipe[1], r0) /\ HasReq(pipe[i + 1], r0) BY ONLY <1>b, <1>3, <8>1, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF HasReq
                <8> QED BY ONLY <7>2, <1>b, <1>3, <8>1, <8>2, pipe2[i].t = "alloc", pipe2[i].r = r0 DEF PipeAllocValid
              <7> QED BY ONLY <7>1, <7>3
            <6>1. PinAnsFullPos(cq', r0) \cap AllocPipePos(pipe2, r0) = {}
              BY ONLY <6>0, <3>4, r \in Req DEF AllocPipePos
            <6> QED BY ONLY <6>0, <6>1, <1>a, <3>4, <4>3, r \in Req
          <5>7. /\ AllocPipePos(pipe2, r0) = AllocPipePos(pipe, r0)
                /\ AllocAnsPos(cq', r0) = AllocAnsPos(cq, r0)
                /\ FullAnsPos(cq', r0) = FullAnsPos(cq, r0)
                /\ CountAllocPinReq(pipe2, r0) + CountAllocPinAns(cq', r0) = CountAllocPinReq(pipe, r0) + CountAllocPinAns(cq, r0)
            BY ONLY <3>4, <3>5, <4>3, r \in Req
          <5>8. ReqAdmInv(s, p, x, pipe, cq, r0) BY ONLY <4>1, <4>3
          <5>9. ReqAdmInv(s', p', x', pipe2, cq', r0) BY ONLY <5>8, <5>4, <5>5, <5>6, <5>7, <1>a, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>9, <4>3
        <4> QED BY ONLY <4>2, <4>3
      <3>9. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', pipe2, cq', r)
        <4>0. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(s', p', x', pipe2, cq', r) OBVIOUS
        <4>1. r # r0 BY ONLY <1>a, <2>1, s'.st[r] \in {"run", "drop"}
        <4> QED BY ONLY <4>0, <1>a, <1>b, <1>3, <2>3, <3>1, <3>4, <3>5, <4>1, r \in Req, s'.st[r] \in {"run", "drop"} DEF ReqRunInv
      <3> QED BY ONLY <1>0, <1>a, <3>6, <3>7, <3>8, <3>9, Zenon DEF OwnerInvAt
    <2>10. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastDoneVictims(s'.vLive, cq') = p'.inst /\ LastVictims(p'.inst, pipe2) = s'.vInst
        <4>0. LastDoneVictims(s.vLive, cq) = p.inst /\ LastVictims(p.inst, pipe) = s.vInst
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>b, <1>3, <2>1, <2>2, <2>3, <2>p, LastDoneVictimsAppend, LastVictimsTail
      <3>2. \A k \in Keys : k \notin p'.cached => p'.pins[k] = {}
        <4>0. \A k \in Keys : k \notin p.cached => p.pins[k] = {} BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <2>1, <2>p
      <3>3. \A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]]
        <4>0. \A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]]
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <2>1, <2>p DEF Pos
      <3>4. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe2[j].t = "pin" =>
                          \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                            pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                     PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe2[j].t = "pin" =>
                                     \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sq') =>
                                   /\ H = s'.vOrd
                                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                         AnsDropsKey(cq'[j], k) =>
                                            \E j2 \in (j + 1)..Len(cq') :
                                               /\ cq'[j2].t = "committed"
                                               /\ cq'[j2].q.k = k
                                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4> DEFINE H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1))
        <4>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
          BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
        <4>2. H = LastVictims(p.inst, SubSeq(pipe, 1, idx))
              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
          <5>1. H = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <1>3, <2>p, idx \in 1..Len(pipe2)
          <5>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
              BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5> QED BY ONLY <2>1, <5>1, <5>2, Isa
        <4>3. \A m \in 0..(q.n - 1) : KeyAt(r0, m) \notin Elems(H)
          <5>1. 1 \in 1..idx /\ pipe[1] = q BY ONLY <1>b, idx \in 1..Len(pipe2)
          <5> QED BY ONLY <4>0, <1>a, <1>3, <2>2, <4>1, <4>2, <5>1, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
        <4>4. ks \cap Elems(H) = {} /\ Elems(H) \cap Evictable(p') = Elems(H) \cap Evictable(p)
          BY ONLY <2>1, <2>p, <4>3
        <4>5. \A k \in Keys : ~AnsDropsKey(c, k) BY DEF AnsDropsKey
        <4>6. /\ SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) <= p.free + Cardinality(Elems(H) \cap Evictable(p))
              /\ (\A j \in 1..idx : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
              /\ (idx + 1 > Len(sq) =>
                    /\ H = s.vOrd
                    /\ \A j \in 1..Len(cq), k \in p.cached :
                          AnsDropsKey(cq[j], k) =>
                             \E j2 \in (j + 1)..Len(cq) :
                                /\ cq[j2].t = "committed" /\ cq[j2].q.k = k
                                /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <4>0, <1>a, <2>2, <4>1, <4>2, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
        <4>7. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
          BY ONLY <2>p, <4>2, <4>4, <4>6
        <4>8. \A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
          BY ONLY <1>b, <4>6, idx \in 1..Len(pipe2)
        <4>9. idx > Len(sq') =>
                /\ H = s'.vOrd
                /\ \A j \in 1..Len(cq'), k \in p'.cached :
                      AnsDropsKey(cq'[j], k) =>
                         \E j2 \in (j + 1)..Len(cq') :
                            /\ cq'[j2].t = "committed" /\ cq'[j2].q.k = k
                            /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
          BY ONLY <1>0, <1>a, <2>2, <2>3, <2>p, <4>1, <4>5, <4>6 DEF SchedTypeInvAt, PoolType
        <4> QED BY ONLY <4>7, <4>8, <4>9
      <3>5. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
        <4>0. /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A a \in Elems(cq) :
                    a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1. \A k \in Keys : p.pins[k] \subseteq p'.pins[k] BY ONLY <2>p
        <4>2. \A a \in Elems(cq') : a.t = "committed" => a.q.k \in Keys
          BY ONLY <2>3, ElemsSubset, AllAnsTag DEF CommitReqs
        <4>3. Elems(s.vOrd) \subseteq Keys BY ONLY <1>0, ElemsSubset DEF SchedTypeInvAt, SchedCacheType
        <4> QED BY ONLY <4>0, <4>1, <4>2, <4>3, <1>a, <1>b, <1>3, <2>2, <2>3
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, <3>5, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>4, <2>5, <2>7, <2>8, <2>9, <2>10 DEF SchedIndInv, SchedIndInvAt

  \* Case 4: `evict` (`TakeEvict`).
  <1>4. CASE q.t = "evict"
    <2>0. TakeEvict(q) BY <1>4 DEF Stamped
    <2> DEFINE ev == q.keys \cap Evictable(p)
               c == [t |-> "evicted", q |-> q, keys |-> ev]
    <2>1. q \in EvictReqs /\ ev \subseteq p.cached /\ ev \subseteq Keys
          /\ IsFiniteSet(ev) /\ Cardinality(ev) \in Nat /\ c \in AllAns /\ AllocN(q) = 0
      <3>1. q \in EvictReqs BY ONLY <1>a, <1>4, AllReqsTag
      <3>2. ev \subseteq p.cached /\ ev \subseteq Keys BY ONLY <1>0 DEF Evictable, SchedTypeInvAt, PoolType
      <3>3. IsFiniteSet(ev) /\ Cardinality(ev) \in Nat BY ONLY <3>2, FS_Subset, FS_CardinalityType, SchedAssumptions DEF Sizes
      <3> QED BY ONLY <1>4, <3>1, <3>2, <3>3 DEF AllAns, AllocN
    <2>2. p' = [p EXCEPT !.cached = @ \ ev, !.free = @ + Cardinality(ev)]
          /\ cq' = Append(cq, c) /\ h' = h
      BY ONLY <2>0 DEF TakeEvict, Answer, ev, c
    <2>p. /\ p'.cached = p.cached \ ev /\ p'.free = p.free + Cardinality(ev)
          /\ p'.pos = p.pos /\ p'.pins = p.pins /\ p'.inst = p.inst /\ p'.defer = p.defer
          /\ p'.hcached = p.hcached /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores /\ p'.otherPriv = p.otherPriv
          /\ Evictable(p') = Evictable(p) \ ev
      BY ONLY <1>0, <2>2 DEF SchedTypeInvAt, PoolType, PoolShape, Evictable
    <2>3. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
          /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
          /\ Elems(cq') = Elems(cq) \cup {c}
      BY ONLY <1>0, <2>1, <2>2, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
    <2>4. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. PoolType(p') BY ONLY <1>0, <2>1, <2>2, <2>p DEF SchedTypeInvAt, PoolType, PoolShape
      <3>2. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <2>2, <2>3, <2>p DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>a, <2>2, <3>1, <3>2 DEF SchedTypeInvAt
    <2>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
      <3>1. StampInvAt(s', p', x', sq') BY ONLY <1>0, <1>a, <2>p DEF StampInvAt
      <3>2. ObsInvAt(s', h') BY ONLY <1>0, <1>a, <2>2, Zenon DEF ObsInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2>7. OutInvAt(s', p', sq', cq')
      BY ONLY <1>0, <1>a, <2>1, <2>2, <2>3, <2>p, OutInvNoOpTake
    <2>8. StoreInvAt(s', p', sq', cq', h')
      BY ONLY <1>0, <1>a, <1>4, <2>1, <2>2, <2>3, <2>p, StoreInvNoOpTake
    <2>9. OwnerInvAt(s', p', x', sq', cq')
      BY ONLY <1>0, <1>a, <1>4, <2>1, <2>2, <2>3, <2>p, OwnerInvNoOpTake
    <2>10. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastDoneVictims(s'.vLive, cq') = p'.inst /\ LastVictims(p'.inst, pipe2) = s'.vInst
        <4>0. LastDoneVictims(s.vLive, cq) = p.inst /\ LastVictims(p.inst, pipe) = s.vInst
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>b, <1>4, <2>1, <2>2, <2>3, <2>p, LastDoneVictimsAppend, LastVictimsTail
      <3>2. \A k \in Keys : k \notin p'.cached => p'.pins[k] = {}
        <4>0. \A k \in Keys : k \notin p.cached => p.pins[k] = {} BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <2>p DEF Evictable
      <3>3. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe2[j].t = "pin" =>
                          \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                            pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                     PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe2[j].t = "pin" =>
                                     \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sq') =>
                                   /\ H = s'.vOrd
                                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                         AnsDropsKey(cq'[j], k) =>
                                            \E j2 \in (j + 1)..Len(cq') :
                                               /\ cq'[j2].t = "committed"
                                               /\ cq'[j2].q.k = k
                                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4> DEFINE H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1))
        <4>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
          BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
        <4>2. H = LastVictims(p.inst, SubSeq(pipe, 1, idx))
              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
          <5>1. H = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <1>4, <2>p, idx \in 1..Len(pipe2)
          <5>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
              BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5> QED BY ONLY <2>1, <5>1, <5>2, Isa
        <4>3. Elems(H) \cap Evictable(p') = (Elems(H) \cap Evictable(p)) \ ev BY ONLY <2>p
        <4>4. IsFiniteSet(Elems(H) \cap Evictable(p))
          BY ONLY <1>0, FS_Subset, SchedAssumptions DEF Sizes, SchedTypeInvAt, PoolType, Evictable
        <4>5. Cardinality(Elems(H) \cap Evictable(p))
              <= Cardinality(Elems(H) \cap Evictable(p')) + Cardinality(ev)
          BY ONLY <2>1, <4>3, <4>4, CardDiffBound
        <4>6. Cardinality(Elems(H) \cap Evictable(p)) \in Nat
              /\ Cardinality(Elems(H) \cap Evictable(p')) \in Nat /\ p.free \in Nat /\ p'.free \in Nat
          <5>1. IsFiniteSet(Elems(H) \cap Evictable(p')) BY ONLY <4>3, <4>4, FS_Subset
          <5> QED BY ONLY <1>0, <2>1, <2>p, <4>4, <5>1, FS_CardinalityType DEF SchedTypeInvAt, PoolType
        <4>7. p.free + Cardinality(Elems(H) \cap Evictable(p))
              <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
          BY ONLY <2>1, <2>p, <4>5, <4>6
        <4>8. \A k \in p'.cached : ~AnsDropsKey(c, k) BY ONLY <2>p DEF AnsDropsKey
        <4>9. /\ SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) <= p.free + Cardinality(Elems(H) \cap Evictable(p))
              /\ (\A j \in 1..idx : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
              /\ (idx + 1 > Len(sq) =>
                    /\ H = s.vOrd
                    /\ \A j \in 1..Len(cq), k \in p.cached :
                          AnsDropsKey(cq[j], k) =>
                             \E j2 \in (j + 1)..Len(cq) :
                                /\ cq[j2].t = "committed" /\ cq[j2].q.k = k
                                /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <4>0, <1>a, <2>2, <4>1, <4>2, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
        <4>10. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
          <5>0. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5> QED BY ONLY <4>2, <4>6, <4>7, <4>9, <5>0
        <4>11. \A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
          BY ONLY <1>b, <4>9, idx \in 1..Len(pipe2)
        <4>12. idx > Len(sq') =>
                 /\ H = s'.vOrd
                 /\ \A j \in 1..Len(cq'), k \in p'.cached :
                       AnsDropsKey(cq'[j], k) =>
                          \E j2 \in (j + 1)..Len(cq') :
                             /\ cq'[j2].t = "committed" /\ cq'[j2].q.k = k
                             /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
          BY ONLY <1>a, <2>2, <2>3, <2>p, <4>1, <4>8, <4>9
        <4> QED BY ONLY <4>10, <4>11, <4>12
      <3>4. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
            /\ (\A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
        <4>0. /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
              /\ (\A a \in Elems(cq) :
                    a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>c. c.t = "evicted" BY ONLY Zenon DEF c
        <4>2. s' = s /\ h' = h /\ p'.pins = p.pins /\ p'.pos = p.pos
          BY ONLY <1>a, <2>2, <2>p
        <4>1a1. \A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys)
          BY ONLY <4>0, <1>b
        <4>1a2. \A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd)
          <5>0. \A qq \in Elems(pipe) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>2, <1>b
        <4>1a3. \A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
          <5>0. \A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <2>3
        <4>1b1. \A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd)
          <5>0. \A a \in Elems(cq) :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4>1b2. \A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k]
          <5>0. \A a \in Elems(cq) :
                  a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k]
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4>1b3. \A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r)
          <5>0. \A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4> QED BY ONLY <4>0, <4>1a1, <4>1a2, <4>1a3, <4>1b1, <4>1b2, <4>1b3, <4>2, Zenon
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>4, <2>5, <2>7, <2>8, <2>9, <2>10 DEF SchedIndInv, SchedIndInvAt

  \* Case 5: `store` (`TakeStore`).
  <1>5. CASE q.t = "store"
    <2>0. TakeStore(q) BY <1>5 DEF Stamped
    <2> DEFINE k0 == q.k
               fits == k0 \in p.cached /\ k0 \notin p.hcached /\ p.hfree > 0
               c == [t |-> "stored", q |-> q, ok |-> fits, host |-> <<p.hstores, p.hfree>>,
                     full |-> k0 \in p.cached /\ k0 \notin p.hcached /\ p.hfree = 0]
    <2>1. q \in StoreReqs /\ k0 \in Keys /\ c \in AllAns /\ AllocN(q) = 0
      <3>1. q \in StoreReqs /\ k0 \in Keys BY ONLY <1>a, <1>5, AllReqsTag DEF StoreReqs
      <3>2. <<p.hstores, p.hfree>> \in HostSnap /\ fits \in BOOLEAN /\ (k0 \in p.cached /\ k0 \notin p.hcached /\ p.hfree = 0) \in BOOLEAN
        BY ONLY <1>0 DEF HostSnap, SchedTypeInvAt, PoolType
      <3> QED BY ONLY <1>5, <3>1, <3>2 DEF AllAns, AllocN
    <2>2. /\ p' = IF fits THEN [p EXCEPT !.hcached = @ \cup {k0}, !.hfree = @ - 1, !.hstores = @ + 1] ELSE p
          /\ cq' = Append(cq, c) /\ h' = h
      BY ONLY <2>0 DEF TakeStore, Answer, k0, fits, c
    <2>p. /\ p'.free = p.free /\ p'.pos = p.pos /\ p'.cached = p.cached /\ p'.pins = p.pins
          /\ p'.inst = p.inst /\ p'.defer = p.defer /\ p'.otherPriv = p.otherPriv
          /\ Evictable(p') = Evictable(p)
          /\ (fits => p'.hcached = p.hcached \cup {k0} /\ p'.hfree = p.hfree - 1 /\ p'.hstores = p.hstores + 1)
          /\ (~fits => p'.hcached = p.hcached /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores)
      BY ONLY <1>0, <2>2 DEF SchedTypeInvAt, PoolType, PoolShape, Evictable
    <2>3. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
          /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
          /\ Elems(cq') = Elems(cq) \cup {c}
      BY ONLY <1>0, <2>1, <2>2, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
    <2>4. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. fits => p.hfree - 1 \in 0..HostUnits /\ (p.hfree - 1) + Cardinality(p.hcached \cup {k0}) = HostUnits
        <4> SUFFICES ASSUME fits PROVE
              p.hfree - 1 \in 0..HostUnits /\ (p.hfree - 1) + Cardinality(p.hcached \cup {k0}) = HostUnits OBVIOUS
        <4>1. IsFiniteSet(p.hcached) BY ONLY <1>0, FS_Subset, SchedAssumptions DEF Sizes, SchedTypeInvAt, PoolType
        <4>2. Cardinality(p.hcached \cup {k0}) = Cardinality(p.hcached) + 1 /\ Cardinality(p.hcached) \in Nat
          BY ONLY <4>1, fits, FS_AddElement, FS_CardinalityType
        <4> QED BY ONLY <1>0, <4>2, fits DEF SchedTypeInvAt, PoolType
      <3>2. PoolType(p') BY ONLY <1>0, <2>1, <2>2, <2>p, <3>1 DEF SchedTypeInvAt, PoolType, PoolShape
      <3>3. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <2>2, <2>3, <2>p DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>a, <2>2, <3>2, <3>3 DEF SchedTypeInvAt
    <2>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
      <3>1. StampInvAt(s', p', x', sq') BY ONLY <1>0, <1>a, <2>p DEF StampInvAt
      <3>2. ObsInvAt(s', h') BY ONLY <1>0, <1>a, <2>2, Zenon DEF ObsInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2>7. OutInvAt(s', p', sq', cq')
      BY ONLY <1>0, <1>a, <2>1, <2>2, <2>3, <2>p, OutInvNoOpTake
    <2>8. StoreInvAt(s', p', sq', cq', h')
      <3>1. s'.stores + SumSeq(cq', OkStore) = p'.hstores
        <4>0. s.stores + SumSeq(cq, OkStore) = p.hstores BY ONLY <1>0, Zenon DEF StoreInvAt
        <4>1. SumSeq(cq', OkStore) = SumSeq(cq, OkStore) + OkStore(c) /\ SumSeq(cq, OkStore) \in Nat
          BY ONLY <2>1, <2>2, <2>3, SumSeqOkStoreAppend
        <4>2. OkStore(c) = IF fits THEN 1 ELSE 0 BY DEF OkStore
        <4>3. s.stores \in Nat /\ p.hstores \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, PoolType
        <4>4. p'.hstores = p.hstores + (IF fits THEN 1 ELSE 0) BY ONLY <2>p, <4>3
        <4> QED BY ONLY <1>a, <4>0, <4>1, <4>2, <4>3, <4>4
      <3>2. \A i \in 1..Len(cq') : SubSeq(cq', 1, i - 1) = IF i <= Len(cq) THEN SubSeq(cq, 1, i - 1) ELSE cq
        BY ONLY <2>1, <2>2, <2>3, AppendAnsPrefix
      <3>3. \A i \in 1..Len(cq') :
              cq'[i].t = "stored" /\ ~cq'[i].ok =>
                 /\ cq'[i].host[1] = s'.stores + SumSeq(SubSeq(cq', 1, i - 1), OkStore)
                 /\ (cq'[i].full => cq'[i].host[2] = 0)
        <4>0. /\ s.stores + SumSeq(cq, OkStore) = p.hstores
              /\ \A i \in 1..Len(cq) :
                   cq[i].t = "stored" /\ ~cq[i].ok =>
                      /\ cq[i].host[1] = s.stores + SumSeq(SubSeq(cq, 1, i - 1), OkStore)
                      /\ (cq[i].full => cq[i].host[2] = 0)
          BY ONLY <1>0, Zenon DEF StoreInvAt
        <4> QED BY ONLY <4>0, <1>a, <2>2, <2>3, <3>2
      <3>4. (\A k \in Keys : h'.storeAt[k] # <<>> => h'.storeAt[k][1] <= p'.hstores)
            /\ (\A k \in Keys :
                  s'.refused[k] # <<>> =>
                     /\ h'.storeAt[k] # <<>>
                     /\ s'.refused[k][1] = h'.storeAt[k][1]
                     /\ s'.refused[k][1] <= s'.stores
                     /\ (s'.refused[k][2] <= HostUnits => h'.storeAt[k][2] = 0))
        <4>0. /\ (\A k \in Keys : h.storeAt[k] # <<>> => h.storeAt[k][1] <= p.hstores)
              /\ (\A k \in Keys :
                    s.refused[k] # <<>> =>
                       /\ h.storeAt[k] # <<>>
                       /\ s.refused[k][1] = h.storeAt[k][1]
                       /\ s.refused[k][1] <= s.stores
                       /\ (s.refused[k][2] <= HostUnits => h.storeAt[k][2] = 0))
          BY ONLY <1>0, Zenon DEF StoreInvAt
        <4>1. p.hstores \in Nat /\ p'.hstores \in Nat /\ p.hstores <= p'.hstores
              /\ \A k \in Keys : h.storeAt[k] # <<>> => h.storeAt[k][1] \in Nat
          BY ONLY <1>0, <2>p DEF SchedTypeInvAt, PoolType, HistStatType, HostSnap
        <4> QED BY ONLY <4>0, <4>1, <1>a, <2>2, <2>p
      <3>5. \A i \in 1..Len(pipe2) :
              pipe2[i].t = "store" /\ pipe2[i].again =>
                 /\ h'.storeAt[pipe2[i].k] # <<>>
                 /\ (p'.hstores > h'.storeAt[pipe2[i].k][1]
                     \/ (h'.storeAt[pipe2[i].k][2] = 0 /\ p'.hfree > 0))
                 /\ ~\E j \in 1..Len(cq') : cq'[j].t = "stored" /\ cq'[j].q.k = pipe2[i].k
                 /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k
        <4>0. /\ (\A k \in Keys : h.storeAt[k] # <<>> => h.storeAt[k][1] <= p.hstores)
              /\ \A i \in 1..Len(pipe) :
                   pipe[i].t = "store" /\ pipe[i].again =>
                      /\ h.storeAt[pipe[i].k] # <<>>
                      /\ (p.hstores > h.storeAt[pipe[i].k][1]
                          \/ (h.storeAt[pipe[i].k][2] = 0 /\ p.hfree > 0))
                      /\ ~\E j \in 1..Len(cq) : cq[j].t = "stored" /\ cq[j].q.k = pipe[i].k
                      /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
          BY ONLY <1>0, Zenon DEF StoreInvAt
        <4> SUFFICES ASSUME NEW i \in 1..Len(pipe2), pipe2[i].t = "store", pipe2[i].again
                     PROVE  /\ h'.storeAt[pipe2[i].k] # <<>>
                            /\ (p'.hstores > h'.storeAt[pipe2[i].k][1]
                                \/ (h'.storeAt[pipe2[i].k][2] = 0 /\ p'.hfree > 0))
                            /\ ~\E j \in 1..Len(cq') : cq'[j].t = "stored" /\ cq'[j].q.k = pipe2[i].k
                            /\ ~\E j \in 1..(i - 1) : pipe2[j].t = "store" /\ pipe2[j].k = pipe2[i].k
          OBVIOUS
        <4>1. i + 1 \in 1..Len(pipe) /\ pipe[i + 1] = pipe2[i] /\ pipe2[i].k \in Keys
          <5>1. i + 1 \in 1..Len(pipe) /\ pipe[i + 1] = pipe2[i] BY ONLY <1>b, i \in 1..Len(pipe2)
          <5>2. pipe2[i] \in AllReqs BY ONLY <1>b, i \in 1..Len(pipe2), ElementOfSeq
          <5> QED BY ONLY <5>1, <5>2, pipe2[i].t = "store", AllReqsTag DEF StoreReqs
        <4>2. pipe2[i].k # k0
          <5>1. 1 \in 1..i /\ pipe[1] = q BY ONLY <1>b, i \in 1..Len(pipe2)
          <5> QED BY ONLY <4>0, <1>5, <4>1, <5>1, pipe2[i].t = "store", pipe2[i].again
        <4>3. p.hstores \in Nat /\ (h.storeAt[pipe2[i].k] # <<>> => h.storeAt[pipe2[i].k][1] \in Nat)
          BY ONLY <1>0, <4>1 DEF SchedTypeInvAt, PoolType, HistStatType, HostSnap
        <4>4. CASE fits BY ONLY <4>0, <1>b, <2>2, <2>3, <2>p, <4>1, <4>2, <4>3, <4>4, pipe2[i].t = "store", pipe2[i].again
        <4>5. CASE ~fits BY ONLY <4>0, <1>b, <2>2, <2>3, <2>p, <4>1, <4>2, <4>3, <4>5, pipe2[i].t = "store", pipe2[i].again
        <4> QED BY ONLY <4>4, <4>5
      <3>6. \A i \in 1..Len(cq') :
              cq'[i].t = "stored" /\ cq'[i].q.again =>
                 /\ ~\E j \in 1..(i - 1) : cq'[j].t = "stored" /\ cq'[j].q.k = cq'[i].q.k
                 /\ (~cq'[i].ok => cq'[i].host # h'.storeAt[cq'[i].q.k])
        <4>0. /\ (\A i \in 1..Len(pipe) :
                    pipe[i].t = "store" /\ pipe[i].again =>
                       /\ h.storeAt[pipe[i].k] # <<>>
                       /\ (p.hstores > h.storeAt[pipe[i].k][1]
                           \/ (h.storeAt[pipe[i].k][2] = 0 /\ p.hfree > 0))
                       /\ ~\E j \in 1..Len(cq) : cq[j].t = "stored" /\ cq[j].q.k = pipe[i].k
                       /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k)
              /\ (\A i \in 1..Len(cq) :
                    cq[i].t = "stored" /\ cq[i].q.again =>
                       /\ ~\E j \in 1..(i - 1) : cq[j].t = "stored" /\ cq[j].q.k = cq[i].q.k
                       /\ (~cq[i].ok => cq[i].host # h.storeAt[cq[i].q.k]))
          BY ONLY <1>0, Zenon DEF StoreInvAt
        <4> SUFFICES ASSUME NEW i \in 1..Len(cq'), cq'[i].t = "stored", cq'[i].q.again
                     PROVE  /\ ~\E j \in 1..(i - 1) : cq'[j].t = "stored" /\ cq'[j].q.k = cq'[i].q.k
                            /\ (~cq'[i].ok => cq'[i].host # h'.storeAt[cq'[i].q.k]) OBVIOUS
        <4>1. CASE i <= Len(cq) BY ONLY <4>0, <2>2, <2>3, <4>1, i \in 1..Len(cq'), cq'[i].t = "stored", cq'[i].q.again
        <4>2. CASE i = Len(cq) + 1
          <5>1. 1 \in 1..Len(pipe) /\ pipe[1] = q /\ q.t = "store" /\ q.again
            BY ONLY <1>b, <1>5, <2>3, <4>2, cq'[i].q.again
          <5>2. h.storeAt[k0] # <<>>
                /\ (p.hstores > h.storeAt[k0][1] \/ (h.storeAt[k0][2] = 0 /\ p.hfree > 0))
                /\ ~\E j \in 1..Len(cq) : cq[j].t = "stored" /\ cq[j].q.k = k0
            BY ONLY <4>0, <5>1
          <5>3. c.host = <<p.hstores, p.hfree>> /\ c.host # h.storeAt[k0]
            BY ONLY <1>0, <2>1, <5>2 DEF SchedTypeInvAt, HistStatType, HostSnap
          <5> QED BY ONLY <2>2, <2>3, <4>2, <5>2, <5>3
        <4> QED BY ONLY <4>1, <4>2, <2>3, i \in 1..Len(cq')
      <3> QED BY ONLY <3>1, <3>3, <3>4, <3>5, <3>6, Zenon DEF StoreInvAt
    <2>9. OwnerInvAt(s', p', x', sq', cq')
      BY ONLY <1>0, <1>a, <1>5, <2>1, <2>2, <2>3, <2>p, OwnerInvNoOpTake
    <2>10. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastDoneVictims(s'.vLive, cq') = p'.inst /\ LastVictims(p'.inst, pipe2) = s'.vInst
        <4>0. LastDoneVictims(s.vLive, cq) = p.inst /\ LastVictims(p.inst, pipe) = s.vInst
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>b, <1>5, <2>1, <2>2, <2>3, <2>p, LastDoneVictimsAppend, LastVictimsTail
      <3>2. \A k \in Keys : ~AnsDropsKey(c, k) BY DEF AnsDropsKey
      <3>3. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe2[j].t = "pin" =>
                          \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                            pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                     PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe2[j].t = "pin" =>
                                     \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sq') =>
                                   /\ H = s'.vOrd
                                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                         AnsDropsKey(cq'[j], k) =>
                                            \E j2 \in (j + 1)..Len(cq') :
                                               /\ cq'[j2].t = "committed"
                                               /\ cq'[j2].q.k = k
                                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
          BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
        <4>2. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
          <5>1. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <1>5, <2>p, idx \in 1..Len(pipe2)
          <5>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
              BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5> QED BY ONLY <2>1, <5>1, <5>2, Isa
        <4>3. /\ SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) <= p.free + Cardinality(Elems(LastVictims(p.inst, SubSeq(pipe, 1, idx))) \cap Evictable(p))
              /\ (\A j \in 1..idx : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(LastVictims(p.inst, SubSeq(pipe, 1, idx))))
              /\ (idx + 1 > Len(sq) =>
                    /\ LastVictims(p.inst, SubSeq(pipe, 1, idx)) = s.vOrd
                    /\ \A j \in 1..Len(cq), k \in p.cached :
                          AnsDropsKey(cq[j], k) =>
                             \E j2 \in (j + 1)..Len(cq) :
                                /\ cq[j2].t = "committed" /\ cq[j2].q.k = k
                                /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <4>0, <1>a, <2>2, <4>1, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
        <4>4. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= p'.free + Cardinality(Elems(LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1))) \cap Evictable(p'))
              /\ \A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)))
          BY ONLY <1>b, <2>p, <4>2, <4>3, idx \in 1..Len(pipe2)
        <4>5. idx > Len(sq') =>
                /\ LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = s'.vOrd
                /\ \A j \in 1..Len(cq'), k \in p'.cached :
                      AnsDropsKey(cq'[j], k) =>
                         \E j2 \in (j + 1)..Len(cq') :
                            /\ cq'[j2].t = "committed" /\ cq'[j2].q.k = k
                            /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
          BY ONLY <1>0, <1>a, <2>2, <2>3, <2>p, <3>2, <4>1, <4>2, <4>3 DEF SchedTypeInvAt, PoolType
        <4> QED BY ONLY <4>4, <4>5
      <3>4. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
            /\ (\A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
        <4>0. /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
              /\ (\A a \in Elems(cq) :
                    a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>c. c.t = "stored" BY ONLY Zenon DEF c
        <4>2. s' = s /\ h' = h /\ p'.pins = p.pins /\ p'.pos = p.pos /\ p'.cached = p.cached
          BY ONLY <1>a, <2>2, <2>p
        <4>1a1. \A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys)
          BY ONLY <4>0, <1>b
        <4>1a2. \A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd)
          <5>0. \A qq \in Elems(pipe) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>2, <1>b
        <4>1a3. \A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
          <5>0. \A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <2>3
        <4>1b1. \A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd)
          <5>0. \A a \in Elems(cq) :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4>1b2. \A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k]
          <5>0. \A a \in Elems(cq) :
                  a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k]
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4>1b3. \A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r)
          <5>0. \A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4> QED BY ONLY <4>0, <4>1a1, <4>1a2, <4>1a3, <4>1b1, <4>1b2, <4>1b3, <4>2, Zenon
      <3> QED BY ONLY <3>1, <3>3, <3>4, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>4, <2>5, <2>7, <2>8, <2>9, <2>10 DEF SchedIndInv, SchedIndInvAt

  \* Case 6: `victims`.
  <1>6. CASE q.t = "victims"
    <2> DEFINE c == [t |-> "done", q |-> q]
    <2>1. q \in VictimsReqs /\ q.keys \in Seq(Keys) /\ DistinctSeq(q.keys) /\ c \in AllAns /\ AllocN(q) = 0
      <3>1. q \in VictimsReqs /\ q.keys \in Seq(Keys) BY ONLY <1>a, <1>6, AllReqsTag DEF VictimsReqs
      <3>2. DistinctSeq(q.keys)
        <4>0. \A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys) BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>b, <1>6
      <3> QED BY ONLY <1>6, <3>1, <3>2 DEF AllAns, AllocN
    <2>2. p' = [p EXCEPT !.inst = q.keys] /\ cq' = Append(cq, c) /\ h' = h
      BY <1>6 DEF Stamped, Answer
    <2>p. /\ p'.inst = q.keys /\ p'.free = p.free /\ p'.pos = p.pos /\ p'.cached = p.cached
          /\ p'.pins = p.pins /\ p'.defer = p.defer /\ p'.hcached = p.hcached
          /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores /\ p'.otherPriv = p.otherPriv
          /\ Evictable(p') = Evictable(p)
      BY ONLY <1>0, <2>2 DEF SchedTypeInvAt, PoolType, PoolShape, Evictable
    <2>3. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
          /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
          /\ Elems(cq') = Elems(cq) \cup {c}
      BY ONLY <1>0, <2>1, <2>2, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
    <2>4. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. PoolType(p') BY ONLY <1>0, <2>1, <2>2, <2>p DEF SchedTypeInvAt, PoolType, PoolShape
      <3>2. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <2>2, <2>3, <2>p DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>a, <2>2, <3>1, <3>2 DEF SchedTypeInvAt
    <2>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
      <3>1. StampInvAt(s', p', x', sq') BY ONLY <1>0, <1>a, <2>p DEF StampInvAt
      <3>2. ObsInvAt(s', h') BY ONLY <1>0, <1>a, <2>2, Zenon DEF ObsInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2>7. OutInvAt(s', p', sq', cq')
      BY ONLY <1>0, <1>a, <2>1, <2>2, <2>3, <2>p, OutInvNoOpTake
    <2>8. StoreInvAt(s', p', sq', cq', h')
      BY ONLY <1>0, <1>a, <1>6, <2>1, <2>2, <2>3, <2>p, StoreInvNoOpTake
    <2>9. OwnerInvAt(s', p', x', sq', cq')
      BY ONLY <1>0, <1>a, <1>6, <2>1, <2>2, <2>3, <2>p, OwnerInvNoOpTake
    <2>10. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastDoneVictims(s'.vLive, cq') = p'.inst /\ LastVictims(p'.inst, pipe2) = s'.vInst
        <4>0. LastDoneVictims(s.vLive, cq) = p.inst /\ LastVictims(p.inst, pipe) = s.vInst
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>b, <1>6, <2>1, <2>2, <2>3, <2>p, LastDoneVictimsAppend, LastVictimsTail
      <3>2. \A k \in Keys : ~AnsDropsKey(c, k) BY DEF AnsDropsKey
      <3>3. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe2[j].t = "pin" =>
                          \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                            pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                     PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe2[j].t = "pin" =>
                                     \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sq') =>
                                   /\ H = s'.vOrd
                                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                         AnsDropsKey(cq'[j], k) =>
                                            \E j2 \in (j + 1)..Len(cq') :
                                               /\ cq'[j2].t = "committed"
                                               /\ cq'[j2].q.k = k
                                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
          BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
        <4>2. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
          <5>1. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <1>6, <2>p, idx \in 1..Len(pipe2)
          <5>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
              BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5> QED BY ONLY <2>1, <5>1, <5>2, Isa
        <4>3. /\ SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) <= p.free + Cardinality(Elems(LastVictims(p.inst, SubSeq(pipe, 1, idx))) \cap Evictable(p))
              /\ (\A j \in 1..idx : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(LastVictims(p.inst, SubSeq(pipe, 1, idx))))
              /\ (idx + 1 > Len(sq) =>
                    /\ LastVictims(p.inst, SubSeq(pipe, 1, idx)) = s.vOrd
                    /\ \A j \in 1..Len(cq), k \in p.cached :
                          AnsDropsKey(cq[j], k) =>
                             \E j2 \in (j + 1)..Len(cq) :
                                /\ cq[j2].t = "committed" /\ cq[j2].q.k = k
                                /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <4>0, <1>a, <2>2, <4>1, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
        <4>4. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= p'.free + Cardinality(Elems(LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1))) \cap Evictable(p'))
              /\ \A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)))
          BY ONLY <1>b, <2>p, <4>2, <4>3, idx \in 1..Len(pipe2)
        <4>5. idx > Len(sq') =>
                /\ LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = s'.vOrd
                /\ \A j \in 1..Len(cq'), k \in p'.cached :
                      AnsDropsKey(cq'[j], k) =>
                         \E j2 \in (j + 1)..Len(cq') :
                            /\ cq'[j2].t = "committed" /\ cq'[j2].q.k = k
                            /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
          BY ONLY <1>0, <1>a, <2>2, <2>3, <2>p, <3>2, <4>1, <4>2, <4>3 DEF SchedTypeInvAt, PoolType
        <4> QED BY ONLY <4>4, <4>5
      <3>4. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
            /\ (\A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
        <4>0. /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
              /\ (\A a \in Elems(cq) :
                    a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>c. c.t = "done" BY ONLY Zenon DEF c
        <4>2. s' = s /\ h' = h /\ p'.pins = p.pins /\ p'.pos = p.pos /\ p'.cached = p.cached
          BY ONLY <1>a, <2>2, <2>p
        <4>1a. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
               /\ (\A qq \in Elems(pipe2) :
                     qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                        qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
               /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
          BY ONLY <4>0, <1>a, <1>b, <2>1, <2>3
        <4>1b1. \A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd)
          <5>0. \A a \in Elems(cq) :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4>1b2. \A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k]
          <5>0. \A a \in Elems(cq) :
                  a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k]
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4>1b3. \A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r)
          <5>0. \A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>c, <4>2, <2>3
        <4> QED BY ONLY <4>0, <4>1a, <4>1b1, <4>1b2, <4>1b3, <4>2, Zenon
      <3> QED BY ONLY <3>1, <3>3, <3>4, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>4, <2>5, <2>7, <2>8, <2>9, <2>10 DEF SchedIndInv, SchedIndInvAt

  \* Case 7: `list`.
  <1>7. CASE q.t = "list"
    <2> DEFINE c == [t |-> "listing", q |-> q, keys |-> p.cached]
    <2>1. q \in ListReqs /\ c \in AllAns /\ AllocN(q) = 0
      <3>1. q \in ListReqs BY ONLY <1>a, <1>7, AllReqsTag
      <3> QED BY ONLY <1>0, <1>7, <3>1 DEF AllAns, SchedTypeInvAt, PoolType, AllocN
    <2>2. p' = p /\ cq' = Append(cq, c) /\ h' = h BY <1>7 DEF Stamped, Answer
    <2>3. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
          /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
          /\ Elems(cq') = Elems(cq) \cup {c}
      BY ONLY <1>0, <2>1, <2>2, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
    <2>4. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a, <2>2, <2>3 DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>a, <2>2, <3>1 DEF SchedTypeInvAt
    <2>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
      BY ONLY <1>0, <1>a, <2>2 DEF StampInvAt, ObsInvAt
    <2>7. OutInvAt(s', p', sq', cq')
      BY ONLY <1>0, <1>a, <2>1, <2>2, <2>3, OutInvNoOpTake
    <2>8. StoreInvAt(s', p', sq', cq', h')
      BY ONLY <1>0, <1>a, <1>7, <2>1, <2>2, <2>3, StoreInvNoOpTake
    <2>9. OwnerInvAt(s', p', x', sq', cq')
      BY ONLY <1>0, <1>a, <1>7, <2>1, <2>2, <2>3, OwnerInvNoOpTake
    <2>10. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastDoneVictims(s'.vLive, cq') = p'.inst /\ LastVictims(p'.inst, pipe2) = s'.vInst
        <4>0. LastDoneVictims(s.vLive, cq) = p.inst /\ LastVictims(p.inst, pipe) = s.vInst
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>b, <1>7, <2>1, <2>2, <2>3, LastDoneVictimsAppend, LastVictimsTail
      <3>2. \A k \in p'.cached : ~AnsDropsKey(c, k) BY ONLY <2>2 DEF AnsDropsKey
      <3>3. \A idx \in 1..Len(pipe2) :
              pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe2[j].t = "pin" =>
                          \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                            pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                     PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                               <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe2[j].t = "pin" =>
                                     \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sq') =>
                                   /\ H = s'.vOrd
                                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                         AnsDropsKey(cq'[j], k) =>
                                            \E j2 \in (j + 1)..Len(cq') :
                                               /\ cq'[j2].t = "committed"
                                               /\ cq'[j2].q.k = k
                                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4>1. idx + 1 \in 1..Len(pipe) /\ pipe[idx + 1] = pipe2[idx] /\ (idx > Len(sq') <=> idx + 1 > Len(sq))
          BY ONLY <1>a, <1>b, idx \in 1..Len(pipe2)
        <4>2. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
              /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
          <5>1. LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) = LastVictims(p.inst, SubSeq(pipe, 1, idx))
                /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN) + AllocN(q) = SumSeq(SubSeq(pipe, 1, idx + 1), AllocN)
            BY ONLY <1>c, <1>7, <2>2, idx \in 1..Len(pipe2)
          <5>2. SumSeq(SubSeq(pipe2, 1, idx), AllocN) \in Nat
            <6>0. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe2) /\ 1 <= idx
              BY ONLY <1>b, idx \in 1..Len(pipe2)
            <6>1. SubSeq(pipe2, 1, idx) \in Seq(AllReqs) BY ONLY <1>b, <6>0, SubSeqProp
            <6>2. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>3. HIDE DEF AllocN, pipe2
            <6> QED BY ONLY <6>1, <6>2, SumSeqNat, Isa
          <5> QED BY ONLY <2>1, <5>1, <5>2, Isa
        <4> DEFINE H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1))
        <4>3. /\ SumSeq(SubSeq(pipe, 1, idx + 1), AllocN) <= p.free + Cardinality(Elems(H) \cap Evictable(p))
              /\ (\A j \in 1..idx : pipe[j].t = "pin" => \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H))
              /\ (idx + 1 > Len(sq) =>
                    /\ H = s.vOrd
                    /\ \A j \in 1..Len(cq), k \in p.cached :
                          AnsDropsKey(cq[j], k) =>
                             \E j2 \in (j + 1)..Len(cq) :
                                /\ cq[j2].t = "committed" /\ cq[j2].q.k = k
                                /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <4>0, <1>a, <2>2, <4>1, <4>2, pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
        <4>4. SumSeq(SubSeq(pipe2, 1, idx), AllocN) <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
          BY ONLY <2>2, <4>2, <4>3
        <4>5. \A j \in 1..(idx - 1) : pipe2[j].t = "pin" => \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
          BY ONLY <1>b, <4>3, idx \in 1..Len(pipe2)
        <4>6. idx > Len(sq') =>
                /\ H = s'.vOrd
                /\ \A j \in 1..Len(cq'), k \in p'.cached :
                      AnsDropsKey(cq'[j], k) =>
                         \E j2 \in (j + 1)..Len(cq') :
                            /\ cq'[j2].t = "committed"
                            /\ cq'[j2].q.k = k
                            /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
          BY ONLY <1>a, <2>2, <2>3, <3>2, <4>1, <4>3
        <4> QED BY ONLY <4>4, <4>5, <4>6
      <3>4. /\ (\A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
            /\ (\A a \in Elems(cq') :
                  a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
        <4>0. /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
              /\ (\A a \in Elems(cq) :
                    a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1a1. \A qq \in Elems(pipe2) : qq.t = "victims" => DistinctSeq(qq.keys)
          BY ONLY <4>0, <1>b
        <4>1a2. \A qq \in Elems(pipe2) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd)
          BY ONLY <4>0, <1>a, <1>b
        <4>1a3. \A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
          BY ONLY <4>0, <2>3 DEF c
        <4>1b. /\ (\A a \in Elems(cq') :
                     a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                        a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
               /\ (\A a \in Elems(cq') :
                     a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k])
               /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
          BY ONLY <4>0, <1>a, <2>2, <2>3
        <4>2. s' = s /\ h' = h /\ p' = p BY ONLY <1>a, <2>2
        <4> QED BY ONLY <4>0, <4>1a1, <4>1a2, <4>1a3, <4>1b, <4>2, Zenon
      <3> QED BY ONLY <3>1, <3>3, <3>4, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>4, <2>5, <2>7, <2>8, <2>9, <2>10 DEF SchedIndInv, SchedIndInvAt

  <1>8. q.t \in Stamped \/ q.t = "alloc" \/ q.t = "pin" \/ q.t = "evict" \/ q.t = "store" \/ q.t = "victims" \/ q.t = "list"
    BY ONLY <1>a, Zenon DEF AllReqs, AllocReqs, PinReqs, CommitReqs, ReleaseReqs, DetachReqs, VictimsReqs, EvictReqs, ListReqs, StoreReqs, StampedReqSet, Stamped
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8

-----------------------------------------------------------------------------
(* PoolDue preserves SchedIndInv.                                          *)

THEOREM PoolDueStep == SchedIndInv /\ PoolDue => SchedIndInv'
  <1> SUFFICES ASSUME SchedIndInv, PoolDue PROVE SchedIndInv' OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1>0. /\ SchedTypeInvAt(s, p, x, sq, cq, h)
        /\ StampInvAt(s, p, x, sq)
        /\ ObsInvAt(s, h)
        /\ OutInvAt(s, p, sq, cq)
        /\ StoreInvAt(s, p, sq, cq, h)
        /\ OwnerInvAt(s, p, x, sq, cq)
        /\ StaleInvAt(s, p, sq, cq, h)
    BY DEF SchedIndInv, SchedIndInvAt
  <1>a. PICK q \in p.defer :
          /\ x.done >= q.s
          /\ ~\E q2 \in p.defer : Before(q2, q)
          /\ LET p0 == [p EXCEPT !.defer = @ \ {q}] IN
             CASE q.t = "commit" ->
                    IF q.k \notin p0.cached /\ p0.pos[q.r][q.at] = Priv
                    THEN /\ p' = [p0 EXCEPT !.cached = @ \cup {q.k},
                                            !.pins[q.k] = {q.r},
                                            !.pos[q.r][q.at] = q.k]
                         /\ Answer([t |-> "committed", q |-> q])
                    ELSE /\ p' = p0
                         /\ Answer([t |-> "duplicate", q |-> q])
               [] q.t = "release" ->
                    /\ p' = ReleasePositions(p0, q.r, Positions(q.at, q.n))
                    /\ Answer([t |-> "done", q |-> q])
               [] q.t = "detach" ->
                    /\ p' = ReleasePositions(p0, q.r, Pos)
                    /\ Answer([t |-> "done", q |-> q])
          /\ UNCHANGED <<s, x, sq, h>>
    BY ONLY PoolDue, Zenon DEF PoolDue
  <1> DEFINE p0 == [p EXCEPT !.defer = @ \ {q}]
             pipe == sq \o s.held
  <1>b. /\ q \in StampedReqSet /\ q \in AllReqs /\ q.t \in {"commit", "detach"}
        /\ q.r \in Req /\ AllocN(q) = 0 /\ pipe \in Seq(AllReqs)
        /\ s' = s /\ x' = x /\ sq' = sq /\ h' = h
        /\ p0.defer = p.defer \ {q} /\ p0.cached = p.cached /\ p0.pos = p.pos
        /\ p0.free = p.free /\ p0.pins = p.pins /\ p0.inst = p.inst
        /\ p0.hcached = p.hcached /\ p0.hfree = p.hfree /\ p0.hstores = p.hstores
        /\ p0.otherPriv = p.otherPriv /\ PoolType(p0)
    <2>1. q \in StampedReqSet /\ q.t # "release" /\ pipe \in Seq(AllReqs)
      <3>1. q \in StampedReqSet BY ONLY <1>0, q \in p.defer DEF SchedTypeInvAt, PoolType
      <3>2. q.t # "release" BY ONLY <1>0, q \in p.defer DEF SchedTypeInvAt, QueueType
      <3>3. pipe \in Seq(AllReqs) BY ONLY <1>0, ConcatProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType, pipe
      <3> QED BY ONLY <3>1, <3>2, <3>3
    <2>2. q \in AllReqs /\ q.t \in {"commit", "detach"} /\ q.r \in Req /\ AllocN(q) = 0
      BY ONLY <2>1 DEF StampedReqSet, AllReqs, CommitReqs, ReleaseReqs, DetachReqs, AllocN
    <2>3. p0.defer = p.defer \ {q} /\ p0.cached = p.cached /\ p0.pos = p.pos
          /\ p0.free = p.free /\ p0.pins = p.pins /\ p0.inst = p.inst
          /\ p0.hcached = p.hcached /\ p0.hfree = p.hfree /\ p0.hstores = p.hstores
          /\ p0.otherPriv = p.otherPriv /\ PoolType(p0)
      BY ONLY <1>0 DEF SchedTypeInvAt, PoolType, PoolShape
    <2> QED BY ONLY <1>a, <2>1, <2>2, <2>3

  \* Case 1: `commit`.
  <1>1. CASE q.t = "commit"
    <2> DEFINE r0 == q.r
               at0 == q.at
               k0 == q.k
               cond == k0 \notin p.cached /\ p.pos[r0][at0] = Priv
               c == IF cond THEN [t |-> "committed", q |-> q] ELSE [t |-> "duplicate", q |-> q]
    <2>1. q \in CommitReqs /\ at0 < Prompt[r0] /\ at0 \in Pos /\ k0 = KeyAt(r0, at0) /\ k0 \in Keys /\ c \in AllAns
      <3>1. q \in CommitReqs /\ k0 \in Keys BY ONLY <1>b, <1>1 DEF StampedReqSet, CommitReqs, ReleaseReqs, DetachReqs
      <3>2. at0 < Prompt[r0] /\ k0 = KeyAt(r0, at0)
        <4>0. CommitUnique(p, x, pipe, r0) BY ONLY <1>0, <1>b, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <1>a, <1>1 DEF CommitUnique
      <3>3. at0 \in Pos BY ONLY <1>b, <3>1, <3>2, ReqProp, MaxTProp, PosProp DEF CommitReqs, Pos
      <3> QED BY ONLY <3>1, <3>2, <3>3 DEF AllAns
    <2>2. /\ p' = IF cond
                  THEN [p0 EXCEPT !.cached = @ \cup {k0}, !.pins[k0] = {r0}, !.pos[r0][at0] = k0]
                  ELSE p0
          /\ cq' = Append(cq, c)
      BY ONLY <1>a, <1>b, <1>1 DEF Answer, r0, at0, k0, cond, c
    <2>p. /\ p'.defer = p.defer \ {q} /\ p'.free = p.free /\ p'.inst = p.inst
          /\ p'.hcached = p.hcached /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores /\ p'.otherPriv = p.otherPriv
          /\ Evictable(p') = Evictable(p)
          /\ (cond => p'.cached = p.cached \cup {k0} /\ p'.pins = [p.pins EXCEPT ![k0] = {r0}])
          /\ (~cond => p'.cached = p.cached /\ p'.pins = p.pins)
          /\ (\A k \in Keys : p'.pins[k] = IF cond /\ k = k0 THEN {r0} ELSE p.pins[k])
          /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
          /\ (\A i \in Pos : p'.pos[r0][i] = IF cond /\ i = at0 THEN k0 ELSE p.pos[r0][i])
      BY ONLY <1>b, <2>1, <2>2 DEF PoolType, PoolShape, Evictable
    <2>3. cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
          /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
          /\ Elems(cq') = Elems(cq) \cup {c}
      BY ONLY <1>0, <2>1, <2>2, AppendProperties, LenProperties, ElemsAppend DEF SchedTypeInvAt, QueueType
    <2>4. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. PoolType(p') BY ONLY <1>b, <2>1, <2>2, <2>p DEF PoolType, PoolShape
      <3>2. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>b, <2>2, <2>3, <2>p DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>b, <3>1, <3>2 DEF SchedTypeInvAt
    <2>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
      <3>1. StampInvAt(s', p', x', sq') BY ONLY <1>0, <1>b, <2>p DEF StampInvAt
      <3>2. ObsInvAt(s', h') BY ONLY <1>0, <1>b, Zenon DEF ObsInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2>7. OutInvAt(s', p', sq', cq')
      <3>1. \A r \in AllReqs : CountAns(cq', r) = CountAns(cq, r) + (IF q = r THEN 1 ELSE 0) /\ CountAns(cq, r) \in Nat
            /\ CountReq(sq, r) \in Nat
        BY ONLY <1>0, <2>1, <2>2, <2>3, CountAnsAppend, CountAnsPos, CountReqPos DEF SchedTypeInvAt, QueueType
      <3>2. (\A r \in AllReqs :
               CountReq(s'.out, r) = CountReq(sq', r) + (IF r \in p'.defer THEN 1 ELSE 0) + CountAns(cq', r))
            /\ (\A r \in Elems(sq') : r.t \in Stamped => r \notin p'.defer)
            /\ (\A i, j \in 1..Len(sq') : i # j /\ sq'[i].t \in Stamped => sq'[i] # sq'[j])
        <4>1. \A r \in AllReqs : CountReq(s'.out, r) = CountReq(sq', r) + (IF r \in p'.defer THEN 1 ELSE 0) + CountAns(cq', r)
          <5> SUFFICES ASSUME NEW r \in AllReqs PROVE
                CountReq(s'.out, r) = CountReq(sq', r) + (IF r \in p'.defer THEN 1 ELSE 0) + CountAns(cq', r) OBVIOUS
          <5>0. CountReq(s.out, r) = CountReq(sq, r) + (IF r \in p.defer THEN 1 ELSE 0) + CountAns(cq, r)
            BY ONLY <1>0, r \in AllReqs, Zenon DEF OutInvAt
          <5>1. CASE r = q
            <6>1. r \in p.defer /\ r \notin p'.defer BY ONLY <1>a, <2>p, <5>1
            <6> QED BY ONLY <5>0, <5>1, <6>1, <1>b, <3>1, r \in AllReqs
          <5>2. CASE r # q
            <6>1. (r \in p'.defer <=> r \in p.defer) BY ONLY <2>p, <5>2
            <6> QED BY ONLY <5>0, <5>2, <6>1, <1>b, <3>1, r \in AllReqs
          <5> QED BY ONLY <5>1, <5>2
        <4>2. (\A r \in Elems(sq') : r.t \in Stamped => r \notin p'.defer)
              /\ (\A i, j \in 1..Len(sq') : i # j /\ sq'[i].t \in Stamped => sq'[i] # sq'[j])
          BY ONLY <1>0, <1>b, <2>p DEF OutInvAt
        <4> QED BY ONLY <4>1, <4>2
      <3>3. SumSeq(s'.out, AllocN) = SumSeq(sq', AllocN) + SumSeq(cq', LAMBDA a : AllocN(a.q))
        <4>0. SumSeq(s.out, AllocN) = SumSeq(sq, AllocN) + SumSeq(cq, LAMBDA a : AllocN(a.q))
          BY ONLY <1>0, Zenon DEF OutInvAt
        <4>1. SumSeq(cq', LAMBDA a : AllocN(a.q)) = SumSeq(cq, LAMBDA a : AllocN(a.q))
          BY ONLY <1>b, <2>1, <2>2, <2>3, SumSeqAllocNAppendZero
        <4> QED BY ONLY <1>b, <4>0, <4>1, Isa
      <3> QED BY ONLY <3>2, <3>3, Zenon DEF OutInvAt
    <2>8. StoreInvAt(s', p', sq', cq', h')
      <3>1. s'.stores + SumSeq(cq', OkStore) = p'.hstores
        <4>0. s.stores + SumSeq(cq, OkStore) = p.hstores BY ONLY <1>0, Zenon DEF StoreInvAt
        <4>1. SumSeq(cq', OkStore) = SumSeq(cq, OkStore) + OkStore(c) /\ SumSeq(cq, OkStore) \in Nat
          BY ONLY <2>1, <2>2, <2>3, SumSeqOkStoreAppend
        <4>2. OkStore(c) = 0 BY DEF OkStore
        <4>3. SumSeq(cq', OkStore) = SumSeq(cq, OkStore) BY ONLY <4>1, <4>2, Isa
        <4> QED BY ONLY <1>b, <2>p, <4>0, <4>3, Isa
      <3>2. \A i \in 1..Len(cq) : SubSeq(cq', 1, i - 1) = SubSeq(cq, 1, i - 1)
        BY ONLY <2>1, <2>2, <2>3, AppendAnsPrefix
      <3>3. /\ (\A i \in 1..Len(cq') :
                  cq'[i].t = "stored" /\ ~cq'[i].ok =>
                     /\ cq'[i].host[1] = s'.stores + SumSeq(SubSeq(cq', 1, i - 1), OkStore)
                     /\ (cq'[i].full => cq'[i].host[2] = 0))
            /\ (\A k \in Keys : h'.storeAt[k] # <<>> => h'.storeAt[k][1] <= p'.hstores)
            /\ (\A k \in Keys :
                  s'.refused[k] # <<>> =>
                     /\ h'.storeAt[k] # <<>>
                     /\ s'.refused[k][1] = h'.storeAt[k][1]
                     /\ s'.refused[k][1] <= s'.stores
                     /\ (s'.refused[k][2] <= HostUnits => h'.storeAt[k][2] = 0))
            /\ (\A i \in 1..Len(pipe) :
                  pipe[i].t = "store" /\ pipe[i].again =>
                     /\ h'.storeAt[pipe[i].k] # <<>>
                     /\ (p'.hstores > h'.storeAt[pipe[i].k][1]
                         \/ (h'.storeAt[pipe[i].k][2] = 0 /\ p'.hfree > 0))
                     /\ ~\E j \in 1..Len(cq') : cq'[j].t = "stored" /\ cq'[j].q.k = pipe[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k)
            /\ (\A i \in 1..Len(cq') :
                  cq'[i].t = "stored" /\ cq'[i].q.again =>
                     /\ ~\E j \in 1..(i - 1) : cq'[j].t = "stored" /\ cq'[j].q.k = cq'[i].q.k
                     /\ (~cq'[i].ok => cq'[i].host # h'.storeAt[cq'[i].q.k]))
        <4>0. /\ (\A i \in 1..Len(cq) :
                    cq[i].t = "stored" /\ ~cq[i].ok =>
                       /\ cq[i].host[1] = s.stores + SumSeq(SubSeq(cq, 1, i - 1), OkStore)
                       /\ (cq[i].full => cq[i].host[2] = 0))
              /\ (\A k \in Keys : h.storeAt[k] # <<>> => h.storeAt[k][1] <= p.hstores)
              /\ (\A k \in Keys :
                    s.refused[k] # <<>> =>
                       /\ h.storeAt[k] # <<>>
                       /\ s.refused[k][1] = h.storeAt[k][1]
                       /\ s.refused[k][1] <= s.stores
                       /\ (s.refused[k][2] <= HostUnits => h.storeAt[k][2] = 0))
              /\ (\A i \in 1..Len(pipe) :
                    pipe[i].t = "store" /\ pipe[i].again =>
                       /\ h.storeAt[pipe[i].k] # <<>>
                       /\ (p.hstores > h.storeAt[pipe[i].k][1]
                           \/ (h.storeAt[pipe[i].k][2] = 0 /\ p.hfree > 0))
                       /\ ~\E j \in 1..Len(cq) : cq[j].t = "stored" /\ cq[j].q.k = pipe[i].k
                       /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k)
              /\ (\A i \in 1..Len(cq) :
                    cq[i].t = "stored" /\ cq[i].q.again =>
                       /\ ~\E j \in 1..(i - 1) : cq[j].t = "stored" /\ cq[j].q.k = cq[i].q.k
                       /\ (~cq[i].ok => cq[i].host # h.storeAt[cq[i].q.k]))
          BY ONLY <1>0, Zenon DEF StoreInvAt
        <4>1. c.t # "stored" BY ONLY Zenon DEF c
        <4>a. \A i \in 1..Len(cq') :
                cq'[i].t = "stored" /\ ~cq'[i].ok =>
                   /\ cq'[i].host[1] = s'.stores + SumSeq(SubSeq(cq', 1, i - 1), OkStore)
                   /\ (cq'[i].full => cq'[i].host[2] = 0)
          <5>0. \A i \in 1..Len(cq) :
                  cq[i].t = "stored" /\ ~cq[i].ok =>
                     /\ cq[i].host[1] = s.stores + SumSeq(SubSeq(cq, 1, i - 1), OkStore)
                     /\ (cq[i].full => cq[i].host[2] = 0)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>1, <1>b, <2>3, <3>2
        <4>b. (\A k \in Keys : h'.storeAt[k] # <<>> => h'.storeAt[k][1] <= p'.hstores)
              /\ (\A k \in Keys :
                    s'.refused[k] # <<>> =>
                       /\ h'.storeAt[k] # <<>>
                       /\ s'.refused[k][1] = h'.storeAt[k][1]
                       /\ s'.refused[k][1] <= s'.stores
                       /\ (s'.refused[k][2] <= HostUnits => h'.storeAt[k][2] = 0))
          BY ONLY <4>0, <1>b, <2>p
        <4>c. \A i \in 1..Len(pipe) :
                pipe[i].t = "store" /\ pipe[i].again =>
                   /\ h'.storeAt[pipe[i].k] # <<>>
                   /\ (p'.hstores > h'.storeAt[pipe[i].k][1]
                       \/ (h'.storeAt[pipe[i].k][2] = 0 /\ p'.hfree > 0))
                   /\ ~\E j \in 1..Len(cq') : cq'[j].t = "stored" /\ cq'[j].q.k = pipe[i].k
                   /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
          <5>0. \A i \in 1..Len(pipe) :
                  pipe[i].t = "store" /\ pipe[i].again =>
                     /\ h.storeAt[pipe[i].k] # <<>>
                     /\ (p.hstores > h.storeAt[pipe[i].k][1]
                         \/ (h.storeAt[pipe[i].k][2] = 0 /\ p.hfree > 0))
                     /\ ~\E j \in 1..Len(cq) : cq[j].t = "stored" /\ cq[j].q.k = pipe[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>1, <1>b, <2>3, <2>p
        <4>d. \A i \in 1..Len(cq') :
                cq'[i].t = "stored" /\ cq'[i].q.again =>
                   /\ ~\E j \in 1..(i - 1) : cq'[j].t = "stored" /\ cq'[j].q.k = cq'[i].q.k
                   /\ (~cq'[i].ok => cq'[i].host # h'.storeAt[cq'[i].q.k])
          <5>0. \A i \in 1..Len(cq) :
                  cq[i].t = "stored" /\ cq[i].q.again =>
                     /\ ~\E j \in 1..(i - 1) : cq[j].t = "stored" /\ cq[j].q.k = cq[i].q.k
                     /\ (~cq[i].ok => cq[i].host # h.storeAt[cq[i].q.k])
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>1, <1>b, <2>3
        <4> QED BY ONLY <4>a, <4>b, <4>c, <4>d
      <3> QED BY ONLY <1>b, <3>1, <3>3, Zenon DEF StoreInvAt
    <2>9. OwnerInvAt(s', p', x', sq', cq')
      <3>1. p'.defer = p.defer \ {q}
            /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
            /\ \A i \in Pos : p'.pos[r0][i] = IF cond /\ i = at0 THEN k0 ELSE p.pos[r0][i]
        BY ONLY <2>p
      <3>2. \A r \in Req :
              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
              /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE
              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
              /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r) OBVIOUS
        <4>1. CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
          BY ONLY <2>1, <2>2, <2>3, r \in Req, CountAllocPinAnsNoOp
        <4>2. AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
          BY ONLY <2>3 DEF AllocAnsPos, PinAnsPos, PinAnsFullPos, FullAnsPos
        <4> QED BY ONLY <4>1, <4>2
      <3>3. \A r \in Req : PipeAllocValid(p', pipe, r) /\ CommitUnique(p', x', pipe, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(p', pipe, r) /\ CommitUnique(p', x', pipe, r) OBVIOUS
        <4>0. PipeAllocValid(p, pipe, r) /\ CommitUnique(p, x, pipe, r)
          BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt
        <4>1. \A i \in Pos : p.pos[r][i] = None => p'.pos[r][i] = None
          BY ONLY <2>1, <3>1, r \in Req, SchedAssumptions DEF Sizes
        <4>2. PipeAllocValid(p', pipe, r)
          BY ONLY <4>0, <4>1, <1>b, r \in Req, PipeAllocValidMono
        <4>3. CommitUnique(p', x', pipe, r) BY ONLY <4>0, <1>b, <3>1 DEF CommitUnique
        <4> QED BY ONLY <4>2, <4>3
      <3>4. s.st[r0] # "adm"
        <4>0. s.st[r0] = "adm" => ReqAdmInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <1>b, Zenon DEF OwnerInvAt
        <4>1. s.st[r0] = "adm" => ~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r0
          BY ONLY <4>0, Zenon DEF ReqAdmInv
        <4> QED BY ONLY <4>1, <1>a, <1>1
      <3>5. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', pipe, cq', r)
        <4>0. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s', p', x', pipe, cq', r) OBVIOUS
        <4>1. ReqIdleInv(s, p, x, pipe, cq, r) BY ONLY <4>0, <1>b, r \in Req, s'.st[r] \in {"wait", "done"}
        <4>2. CASE ~s.det[r]
          <5>0. (\A i \in Pos : p.pos[r][i] = None)
                /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : HasReq(q0, r))
                /\ (~\E c0 \in Elems(cq) : HasReq(c0.q, r))
            BY ONLY <4>1, <4>2, Zenon DEF ReqIdleInv
          <5>1. r # r0 /\ ~HasReq(q, r) /\ p'.pos[r] = p.pos[r]
            BY ONLY <5>0, <1>a, <1>1, <3>1, r \in Req DEF HasReq
          <5>2. (\A i \in Pos : p'.pos[r][i] = None)
                /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : HasReq(q0, r))
                /\ (~\E c0 \in Elems(cq') : HasReq(c0.q, r))
            BY ONLY <5>0, <5>1, <1>b, <2>3, <3>1
          <5> QED BY ONLY <4>1, <4>2, <5>2, <1>b, Zenon DEF ReqIdleInv
        <4>3. CASE s.det[r]
          <5>0. DetachLoc(p, x, pipe, cq, r) /\ (~\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r)
            BY ONLY <4>1, <4>3, Zenon DEF ReqIdleInv
          <5>1. DetachLoc(p', x', pipe, cq', r)
            <6>1. CASE r = r0
              <7>1. HasReq(q, r0) BY ONLY <1>1 DEF HasReq
              <7> QED BY ONLY <5>0, <6>1, <7>1, <1>a, <1>b, <1>1, <2>3, <3>1 DEF DetachLoc
            <6>2. CASE r # r0
              <7>1. ~HasReq(q, r) /\ p'.pos[r] = p.pos[r] BY ONLY <1>1, <3>1, <6>2, r \in Req DEF HasReq
              <7> QED BY ONLY <5>0, <6>2, <7>1, <1>b, <2>3, <3>1 DEF DetachLoc
            <6> QED BY ONLY <6>1, <6>2
          <5>2. ~\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r
            BY ONLY <5>0, <2>2, <2>3
          <5> QED BY ONLY <4>1, <4>3, <5>1, <5>2, <1>b, Zenon DEF ReqIdleInv
        <4> QED BY ONLY <4>2, <4>3
      <3>6. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', pipe, cq', r)
        <4>0. \A r \in Req : s.st[r] = "adm" => ReqAdmInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                     PROVE  ReqAdmInv(s', p', x', pipe, cq', r) OBVIOUS
        <4>1. r # r0 /\ p'.pos[r] = p.pos[r] /\ ReqAdmInv(s, p, x, pipe, cq, r)
          BY ONLY <4>0, <1>b, <3>1, <3>4, r \in Req, s'.st[r] = "adm"
        <4>2. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
              /\ (~\E c0 \in Elems(cq') : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
              /\ (\A i \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r => cq'[i].q.n = s'.exp[r] /\ cq'[i].m <= cq'[i].q.n)
              /\ (~\E i, j \in 1..Len(cq') : i # j /\ cq'[i].t = "pinned" /\ cq'[j].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].q.r = r)
              /\ ((\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r))
              /\ ((\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r))
              /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                    ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r)
              /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
              /\ (\A i, j \in 1..Len(cq') :
                    i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                       Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
          <5>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                /\ (\A i \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r => cq[i].q.n = s.exp[r] /\ cq[i].m <= cq[i].q.n)
                /\ (~\E i, j \in 1..Len(cq) : i # j /\ cq[i].t = "pinned" /\ cq[j].t = "pinned" /\ cq[i].q.r = r /\ cq[j].q.r = r)
                /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                      ~\E c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r)
                /\ (\A i, j \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r /\ cq[j].t \in {"allocated", "full"} /\ cq[j].q.r = r => i < j)
                /\ (\A i, j \in 1..Len(cq) :
                      i # j /\ cq[i].t = "allocated" /\ cq[j].t = "allocated" /\ cq[i].q.r = r /\ cq[j].q.r = r =>
                         Positions(cq[i].q.at, cq[i].q.n) \cap Positions(cq[j].q.at, cq[j].q.n) = {})
            BY ONLY <4>1, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>0, <1>b, <2>3, <3>1, <4>1
        <4>3. /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
          BY ONLY <3>2, r \in Req
        <4> QED BY ONLY <4>1, <4>2, <4>3, <1>b, Zenon DEF ReqAdmInv
      <3>7. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', pipe, cq', r)
        <4>0. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(s', p', x', pipe, cq', r) OBVIOUS
        <4>1. ReqRunInv(s, p, x, pipe, cq, r) BY ONLY <4>0, <1>b, r \in Req, s'.st[r] \in {"run", "drop"}
        <4>2. CASE r # r0
          <5>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t = "detach" /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r)
                /\ (\A q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t = "commit" /\ q0.r = r => q0.at < s.shr[r])
                /\ (\A c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r =>
                      c0.q.at = End(s, r) /\ c0.q.n >= 1 /\ c0.q.at + c0.q.n = s.asked[r])
            BY ONLY <4>1, Zenon DEF ReqRunInv
          <5>c. c.t \in {"committed", "duplicate"} /\ c.q = q BY DEF c
          <5>1. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t = "detach" /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq') : c0.q.t = "detach" /\ c0.q.r = r)
                /\ (~\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r)
                /\ (\A q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t = "commit" /\ q0.r = r => q0.at < s'.shr[r])
                /\ (\A c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r =>
                      c0.q.at = End(s', r) /\ c0.q.n >= 1 /\ c0.q.at + c0.q.n = s'.asked[r])
            BY ONLY <5>0, <5>c, <1>b, <1>1, <2>3, <3>1, <4>2
          <5>2. AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
                /\ p'.pos[r] = p.pos[r]
            BY ONLY <3>1, <3>2, <4>2, r \in Req
          <5> QED BY ONLY <4>1, <5>1, <5>2, <1>b, Zenon DEF ReqRunInv
        <4>3. CASE r = r0
          <5>1. at0 < s.shr[r0] /\ at0 \in s.know[r0] /\ at0 \notin AllocAnsPos(cq', r0)
            <6>0. /\ (\A qq \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : qq.t = "commit" /\ qq.r = r0 => qq.at < s.shr[r0])
                  /\ s.shr[r0] <= s.comp[r0] /\ s.comp[r0] <= End(s, r0)
                  /\ s.know[r0] = 0..(End(s, r0) - 1)
                  /\ (\A c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r0 =>
                        c0.q.at = End(s, r0) /\ c0.q.n >= 1 /\ c0.q.at + c0.q.n = s.asked[r0])
              BY ONLY <4>1, <4>3, Zenon DEF ReqRunInv
            <6>1a1. at0 \in Nat BY ONLY <2>1, MaxTProp DEF Pos
            <6>1a2. s.shr[r0] \in 0..MaxT /\ s.comp[r0] \in 0..MaxT /\ s.know[r0] \subseteq Pos
              BY ONLY <1>0, <1>b DEF SchedTypeInvAt, SchedPosType
            <6>1a. at0 \in Nat /\ s.shr[r0] \in 0..MaxT /\ s.comp[r0] \in 0..MaxT /\ s.know[r0] \subseteq Pos
              BY ONLY <6>1a1, <6>1a2
            <6>1b. End(s, r0) \in 0..MaxT BY ONLY <1>b, <6>1a, EndProp
            <6>1. at0 \in Nat /\ s.shr[r0] \in Nat /\ s.comp[r0] \in Nat /\ End(s, r0) \in 0..MaxT
              BY ONLY <6>1a, <6>1b, MaxTProp
            <6>2. at0 < s.shr[r0] /\ at0 \in s.know[r0] /\ at0 < End(s, r0)
              BY ONLY <6>0, <6>1, <1>a, <1>1
            <6>3. at0 \notin AllocAnsPos(cq, r0)
              BY ONLY <6>0, <6>1, <6>2 DEF AllocAnsPos, Positions, Elems
            <6> QED BY ONLY <6>2, <6>3, <3>2, <4>3, r \in Req
          <5>2. \A i \in Pos :
                  CASE i \in s'.know[r0] ->
                         IF i < s'.shr[r0]
                         THEN p'.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                         ELSE p'.pos[r0][i] = Priv
                    [] i \in AllocAnsPos(cq', r0) -> p'.pos[r0][i] = Priv
                    [] OTHER -> p'.pos[r0][i] = None
            <6>0. \A i \in Pos :
                    CASE i \in s.know[r0] ->
                           IF i < s.shr[r0]
                           THEN p.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                           ELSE p.pos[r0][i] = Priv
                      [] i \in AllocAnsPos(cq, r0) -> p.pos[r0][i] = Priv
                      [] OTHER -> p.pos[r0][i] = None
              BY ONLY <4>1, <4>3, Zenon DEF ReqRunInv
            <6> SUFFICES ASSUME NEW i \in Pos PROVE
                  CASE i \in s'.know[r0] ->
                         IF i < s'.shr[r0]
                         THEN p'.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                         ELSE p'.pos[r0][i] = Priv
                    [] i \in AllocAnsPos(cq', r0) -> p'.pos[r0][i] = Priv
                    [] OTHER -> p'.pos[r0][i] = None OBVIOUS
            <6>1. CASE i = at0
              <7>1. i \in s'.know[r0] /\ i < s'.shr[r0] /\ i < Prompt[r0] /\ i \notin AllocAnsPos(cq', r0)
                BY ONLY <6>1, <1>b, <2>1, <5>1
              <7>2. p'.pos[r0][i] \in {Priv} \cup (IF i < Prompt[r0] THEN {KeyAt(r0, i)} ELSE {})
                BY ONLY <6>0, <6>1, <7>1, <1>b, <2>1, <3>1, <3>2, <4>3, i \in Pos, r \in Req
              <7> QED BY ONLY <7>1, <7>2
            <6>2. CASE i # at0
              BY ONLY <6>0, <6>2, <1>b, <3>1, <3>2, <4>3, i \in Pos, r \in Req
            <6> QED BY ONLY <6>1, <6>2
          <5>3. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t = "detach" /\ q0.r = r0)
                /\ (~\E c0 \in Elems(cq') : c0.q.t = "detach" /\ c0.q.r = r0)
                /\ (~\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r0)
                /\ (\A q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t = "commit" /\ q0.r = r0 => q0.at < s'.shr[r0])
                /\ (\A c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r0 =>
                      c0.q.at = End(s', r0) /\ c0.q.n >= 1 /\ c0.q.at + c0.q.n = s'.asked[r0])
            <6>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t = "detach" /\ q0.r = r0)
                  /\ (~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r0)
                  /\ (~\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r0)
                  /\ (\A q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t = "commit" /\ q0.r = r0 => q0.at < s.shr[r0])
                  /\ (\A c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r0 =>
                        c0.q.at = End(s, r0) /\ c0.q.n >= 1 /\ c0.q.at + c0.q.n = s.asked[r0])
              BY ONLY <4>1, <4>3, Zenon DEF ReqRunInv
            <6> QED BY ONLY <6>0, <1>b, <1>1, <2>3, <3>1
          <5>4. CountAllocPinAns(cq', r0) = CountAllocPinAns(cq, r0) BY ONLY <3>2, <4>3, r \in Req
          <5> QED BY ONLY <4>1, <4>3, <5>2, <5>3, <5>4, <1>b, Zenon DEF ReqRunInv
        <4> QED BY ONLY <4>2, <4>3
      <3> QED BY ONLY <1>0, <1>b, <3>3, <3>5, <3>6, <3>7, Zenon DEF OwnerInvAt
    <2>10. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastDoneVictims(s'.vLive, cq') = p'.inst
        <4>0. LastDoneVictims(s.vLive, cq) = p.inst BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>b, <2>1, <2>2, <2>3, <2>p, LastDoneVictimsAppend
      <3>2. (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
            /\ (\A k \in Keys, r \in Req : r \in p.pins[k] => r \in p'.pins[k])
        <4>0. \A k \in Keys : k \notin p.cached => p.pins[k] = {} BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <2>1, <2>p
      <3>3. \A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]]
        <4>0. \A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]]
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <2>1, <2>p, <3>2
      <3>4. \A a \in Elems(cq') : a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k]
        <4>0. \A a \in Elems(cq) : a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k]
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1. \A a \in Elems(cq) : a.t = "committed" => a.q.r \in Req /\ a.q.k \in Keys
          BY ONLY <2>3, ElemsSubset, AllAnsTag DEF CommitReqs
        <4> QED BY ONLY <4>0, <4>1, <1>b, <2>1, <2>3, <2>p, <3>2
      <3>5. \A k \in Keys : ~AnsDropsKey(c, k) BY DEF AnsDropsKey
      <3>6. \A idx \in 1..Len(pipe) :
              pipe[idx].t = "alloc" /\ FreshAt(s', h', pipe[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe[j].t = "pin" =>
                          \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe),
                            pipe[idx].t = "alloc", FreshAt(s', h', pipe[idx].r),
                            idx > Len(sq'), NEW j \in 1..Len(cq'), NEW k \in p'.cached,
                            AnsDropsKey(cq'[j], k)
                     PROVE  \E j2 \in (j + 1)..Len(cq') :
                               /\ cq'[j2].t = "committed"
                               /\ cq'[j2].q.k = k
                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
          BY <4>0, <1>b, <2>p
        <4>1. j \in 1..Len(cq) /\ cq'[j] = cq[j] BY ONLY <2>3, <2>4, <3>5, j \in 1..Len(cq'), k \in p'.cached, AnsDropsKey(cq'[j], k) DEF SchedTypeInvAt, PoolType
        <4>2. CASE cond /\ k = k0
          <5>1. Len(cq') \in (j + 1)..Len(cq') /\ cq'[Len(cq')] = c
                /\ c.t = "committed" /\ c.q.k = k0 /\ k0 \notin Evictable(p')
            BY ONLY <2>1, <2>3, <2>p, <4>1, <4>2 DEF Evictable
          <5> QED BY ONLY <4>2, <5>1
        <4>3. CASE ~(cond /\ k = k0)
          <5>1. k \in p.cached BY ONLY <2>p, <4>3, k \in p'.cached
          <5>2. PICK j2 \in (j + 1)..Len(cq) :
                  cq[j2].t = "committed" /\ cq[j2].q.k = k
                  /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"})
            BY ONLY <4>0, <1>b, <4>1, <5>1, idx \in 1..Len(pipe), pipe[idx].t = "alloc",
                    FreshAt(s', h', pipe[idx].r), idx > Len(sq'), AnsDropsKey(cq'[j], k)
          <5>3. j2 \in (j + 1)..Len(cq') /\ cq'[j2] = cq[j2] BY ONLY <2>3, <5>2
          <5> QED BY ONLY <1>b, <2>p, <5>2, <5>3
        <4> QED BY ONLY <4>2, <4>3
      <3>7. /\ LastVictims(p'.inst, pipe) = s'.vInst
            /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A qq \in Elems(pipe) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
        <4>0. /\ LastVictims(p.inst, pipe) = s.vInst
              /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1. Elems(s.vOrd) \subseteq Keys /\ \A k \in Keys : s.vPin[k] \subseteq Req
          BY ONLY <1>0, ElemsSubset DEF SchedTypeInvAt, SchedCacheType
        <4>2a. \A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k]
          <5>0. \A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k] BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>1, <1>b, <3>2
        <4>2b1. \A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
          <5>0. \A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys) BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <2>3 DEF c
        <4>2b2. \A a \in Elems(cq') : a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                  a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd)
          <5>0. \A a \in Elems(cq) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                  a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd) BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <1>b, <2>3 DEF c
        <4>2b3. \A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r)
          <5>0. \A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r) BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <1>b, <2>3 DEF c
        <4>3. s' = s /\ h' = h /\ p'.inst = p.inst BY ONLY <1>b, <2>p
        <4> QED BY ONLY <4>0, <4>2a, <4>2b1, <4>2b2, <4>2b3, <4>3, Zenon
      <3>0. s' = s /\ sq' = sq /\ h' = h BY ONLY <1>b
      <3> QED BY ONLY <3>0, <3>1, <3>2, <3>3, <3>4, <3>6, <3>7, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>4, <2>5, <2>7, <2>8, <2>9, <2>10 DEF SchedIndInv, SchedIndInvAt

  \* Case 2: `detach`.
  <1>2. CASE q.t = "detach"
    <2> DEFINE r0 == q.r
               priv == {i \in Pos : p.pos[r0][i] = Priv}
               ks == {p.pos[r0][i] : i \in {j \in Pos : p.pos[r0][j] \notin {None, Priv}}}
               c == [t |-> "done", q |-> q]
    <2>1. q \in DetachReqs /\ c \in AllAns
          /\ s.st[r0] \in {"wait", "done"} /\ s.det[r0]
          /\ (~\E qq \in Elems(x.stamping) \cup Elems(pipe) : HasReq(qq, r0))
          /\ (~\E qq \in p.defer \ {q} : HasReq(qq, r0))
          /\ (~\E a \in Elems(cq) : a.q.t = "detach" /\ a.q.r = r0)
      <3>1. q \in DetachReqs BY ONLY <1>b, <1>2 DEF StampedReqSet, CommitReqs, ReleaseReqs, DetachReqs
      <3>2. s.st[r0] \in {"wait", "done"} /\ s.det[r0]
        <4>1. s.st[r0] \in {"wait", "adm", "run", "drop", "done"}
          BY ONLY <1>0, <1>b DEF SchedTypeInvAt, SchedPosType
        <4>2. s.st[r0] # "adm"
          <5>0. s.st[r0] = "adm" => ReqAdmInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <1>b, Zenon DEF OwnerInvAt
          <5>1. s.st[r0] = "adm" => ~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r0
            BY ONLY <5>0, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>1, <1>a, <1>2
        <4>3. s.st[r0] \notin {"run", "drop"}
          <5>0. s.st[r0] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <1>b, Zenon DEF OwnerInvAt
          <5> QED BY ONLY <5>0, <1>a, <1>2 DEF ReqRunInv
        <4>4. s.st[r0] \in {"wait", "done"} BY ONLY <4>1, <4>2, <4>3
        <4>5. s.det[r0]
          <5>0. ReqIdleInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <1>b, <4>4, Zenon DEF OwnerInvAt
          <5>1. ~s.det[r0] => ~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : HasReq(q0, r0)
            BY ONLY <5>0, Zenon DEF ReqIdleInv
          <5> QED BY ONLY <5>1, <1>a, <1>2 DEF HasReq
        <4> QED BY ONLY <4>4, <4>5
      <3>3. DetachLoc(p, x, pipe, cq, r0)
        <4>0. ReqIdleInv(s, p, x, pipe, cq, r0) BY ONLY <1>0, <1>b, <3>2, Zenon DEF OwnerInvAt
        <4> QED BY ONLY <4>0, <3>2 DEF ReqIdleInv
      <3>4. (~\E qq \in Elems(x.stamping) \cup Elems(pipe) : HasReq(qq, r0))
            /\ (\A qq \in p.defer : qq.t = "detach" /\ qq.r = r0 => qq = q)
            /\ (~\E a \in Elems(cq) : a.q.t = "detach" /\ a.q.r = r0)
            /\ (\A qq \in p.defer : qq.t = "commit" /\ qq.r = r0 => qq.s <= q.s)
        BY ONLY <1>a, <1>2, <3>3 DEF DetachLoc, HasReq
      <3>5. ~\E qq \in p.defer \ {q} : HasReq(qq, r0)
        <4> SUFFICES ASSUME NEW qq \in p.defer \ {q}, HasReq(qq, r0) PROVE FALSE OBVIOUS
        <4>1. qq \in StampedReqSet /\ qq.t # "release" /\ qq \in p.defer /\ qq # q /\ qq.r = r0
          BY ONLY <1>0, qq \in p.defer \ {q}, HasReq(qq, r0) DEF SchedTypeInvAt, PoolType, QueueType, HasReq
        <4>2. qq.t \in {"commit", "detach"} BY ONLY <4>1 DEF StampedReqSet, CommitReqs, ReleaseReqs, DetachReqs
        <4>3. qq.t # "detach" BY ONLY <3>4, <4>1
        <4>4. qq.t = "commit" /\ qq.s <= q.s BY ONLY <3>4, <4>1, <4>2, <4>3
        <4>5. Before(qq, q) BY ONLY <1>2, <4>1, <4>4 DEF Before
        <4> QED BY ONLY <1>a, <4>1, <4>5
      <3>6. c \in AllAns BY ONLY <3>1 DEF AllAns
      <3> QED BY ONLY <3>1, <3>2, <3>4, <3>5, <3>6
    <2>2. /\ p' = [p0 EXCEPT !.free = p0.free + Cardinality(priv),
                             !.pins = [k \in Keys |-> IF k \in ks THEN p0.pins[k] \ {r0} ELSE p0.pins[k]],
                             !.pos = [p0.pos EXCEPT ![r0] = [i \in Pos |-> None]]]
          /\ cq' = Append(cq, c)
      <3>1. [i \in Pos |-> IF i \in Pos THEN None ELSE p0.pos[r0][i]] = [i \in Pos |-> None] OBVIOUS
      <3>2. p0.pos = p.pos /\ p0.free = p.free /\ p0.pins = p.pins
            /\ {i \in Pos : p0.pos[r0][i] = Priv} = priv
            /\ {p0.pos[r0][i] : i \in {j \in Pos : p0.pos[r0][j] \notin {None, Priv}}} = ks
        BY ONLY <1>b DEF priv, ks
      <3>3. p' = ReleasePositions(p0, r0, Pos) /\ cq' = Append(cq, c)
        BY ONLY <1>a, <1>2 DEF Answer, r0, c
      <3> QED BY ONLY <1>b, <3>1, <3>2, <3>3 DEF ReleasePositions, PoolType, PoolShape
    <2>3. IsFiniteSet(priv) /\ Cardinality(priv) \in Nat
          /\ cq \in Seq(AllAns) /\ cq' \in Seq(AllAns) /\ Len(cq) \in Nat /\ Len(cq') = Len(cq) + 1
          /\ (\A i \in 1..Len(cq) : cq'[i] = cq[i]) /\ cq'[Len(cq) + 1] = c
          /\ Elems(cq') = Elems(cq) \cup {c}
      BY ONLY <1>0, <2>1, <2>2, FS_Subset, FS_CardinalityType, AppendProperties, LenProperties, ElemsAppend,
              PosProp DEF SchedTypeInvAt, QueueType
    <2>p. /\ p'.defer = p.defer \ {q} /\ p'.inst = p.inst /\ p'.cached = p.cached
          /\ p'.free = p.free + Cardinality(priv) /\ p'.free >= p.free
          /\ p'.hcached = p.hcached /\ p'.hfree = p.hfree /\ p'.hstores = p.hstores /\ p'.otherPriv = p.otherPriv
          /\ (\A k \in Keys : p'.pins[k] = IF k \in ks THEN p.pins[k] \ {r0} ELSE p.pins[k])
          /\ (\A k \in Keys : p'.pins[k] \subseteq p.pins[k] /\ (p.pins[k] \ {r0}) \subseteq p'.pins[k])
          /\ Evictable(p) \subseteq Evictable(p')
          /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
          /\ (\A i \in Pos : p'.pos[r0][i] = None)
      BY ONLY <1>b, <2>2, <2>3 DEF PoolType, PoolShape, Evictable
    <2>4. SchedTypeInvAt(s', p', x', sq', cq', h')
      <3>1. PoolType(p') BY ONLY <1>b, <2>2, <2>3, <2>p DEF PoolType, PoolShape
      <3>2. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>b, <2>2, <2>3, <2>p DEF SchedTypeInvAt, QueueType
      <3> QED BY ONLY <1>0, <1>b, <3>1, <3>2 DEF SchedTypeInvAt
    <2>5. StampInvAt(s', p', x', sq') /\ ObsInvAt(s', h')
      <3>1. StampInvAt(s', p', x', sq') BY ONLY <1>0, <1>b, <2>p DEF StampInvAt
      <3>2. ObsInvAt(s', h') BY ONLY <1>0, <1>b, Zenon DEF ObsInvAt
      <3> QED BY ONLY <3>1, <3>2
    <2>7. OutInvAt(s', p', sq', cq')
      <3>1. \A r \in AllReqs : CountAns(cq', r) = CountAns(cq, r) + (IF q = r THEN 1 ELSE 0) /\ CountAns(cq, r) \in Nat
            /\ CountReq(sq, r) \in Nat
        BY ONLY <1>0, <2>1, <2>2, <2>3, CountAnsAppend, CountAnsPos, CountReqPos DEF SchedTypeInvAt, QueueType
      <3>2. (\A r \in AllReqs :
               CountReq(s'.out, r) = CountReq(sq', r) + (IF r \in p'.defer THEN 1 ELSE 0) + CountAns(cq', r))
            /\ (\A r \in Elems(sq') : r.t \in Stamped => r \notin p'.defer)
            /\ (\A i, j \in 1..Len(sq') : i # j /\ sq'[i].t \in Stamped => sq'[i] # sq'[j])
        <4>1. \A r \in AllReqs : CountReq(s'.out, r) = CountReq(sq', r) + (IF r \in p'.defer THEN 1 ELSE 0) + CountAns(cq', r)
          <5> SUFFICES ASSUME NEW r \in AllReqs PROVE
                CountReq(s'.out, r) = CountReq(sq', r) + (IF r \in p'.defer THEN 1 ELSE 0) + CountAns(cq', r) OBVIOUS
          <5>0. CountReq(s.out, r) = CountReq(sq, r) + (IF r \in p.defer THEN 1 ELSE 0) + CountAns(cq, r)
            BY ONLY <1>0, r \in AllReqs, Zenon DEF OutInvAt
          <5>1. CASE r = q
            <6>1. r \in p.defer /\ r \notin p'.defer BY ONLY <1>a, <2>p, <5>1
            <6> QED BY ONLY <5>0, <5>1, <6>1, <1>b, <3>1, r \in AllReqs
          <5>2. CASE r # q
            <6>1. (r \in p'.defer <=> r \in p.defer) BY ONLY <2>p, <5>2
            <6> QED BY ONLY <5>0, <5>2, <6>1, <1>b, <3>1, r \in AllReqs
          <5> QED BY ONLY <5>1, <5>2
        <4>2. (\A r \in Elems(sq') : r.t \in Stamped => r \notin p'.defer)
              /\ (\A i, j \in 1..Len(sq') : i # j /\ sq'[i].t \in Stamped => sq'[i] # sq'[j])
          BY ONLY <1>0, <1>b, <2>p DEF OutInvAt
        <4> QED BY ONLY <4>1, <4>2
      <3>3. SumSeq(s'.out, AllocN) = SumSeq(sq', AllocN) + SumSeq(cq', LAMBDA a : AllocN(a.q))
        <4>0. SumSeq(s.out, AllocN) = SumSeq(sq, AllocN) + SumSeq(cq, LAMBDA a : AllocN(a.q))
          BY ONLY <1>0, Zenon DEF OutInvAt
        <4>1. SumSeq(cq', LAMBDA a : AllocN(a.q)) = SumSeq(cq, LAMBDA a : AllocN(a.q))
          BY ONLY <1>b, <2>1, <2>2, <2>3, SumSeqAllocNAppendZero
        <4> QED BY ONLY <1>b, <4>0, <4>1, Isa
      <3> QED BY ONLY <3>2, <3>3, Zenon DEF OutInvAt
    <2>8. StoreInvAt(s', p', sq', cq', h')
      <3>1. s'.stores + SumSeq(cq', OkStore) = p'.hstores
        <4>0. s.stores + SumSeq(cq, OkStore) = p.hstores BY ONLY <1>0, Zenon DEF StoreInvAt
        <4>1. SumSeq(cq', OkStore) = SumSeq(cq, OkStore) + OkStore(c) /\ SumSeq(cq, OkStore) \in Nat
          BY ONLY <2>1, <2>2, <2>3, SumSeqOkStoreAppend
        <4>2. OkStore(c) = 0 BY DEF OkStore
        <4>3. SumSeq(cq', OkStore) = SumSeq(cq, OkStore) BY ONLY <4>1, <4>2, Isa
        <4> QED BY ONLY <1>b, <2>p, <4>0, <4>3, Isa
      <3>2. \A i \in 1..Len(cq) : SubSeq(cq', 1, i - 1) = SubSeq(cq, 1, i - 1)
        BY ONLY <2>1, <2>2, <2>3, AppendAnsPrefix
      <3>3. /\ (\A i \in 1..Len(cq') :
                  cq'[i].t = "stored" /\ ~cq'[i].ok =>
                     /\ cq'[i].host[1] = s'.stores + SumSeq(SubSeq(cq', 1, i - 1), OkStore)
                     /\ (cq'[i].full => cq'[i].host[2] = 0))
            /\ (\A k \in Keys : h'.storeAt[k] # <<>> => h'.storeAt[k][1] <= p'.hstores)
            /\ (\A k \in Keys :
                  s'.refused[k] # <<>> =>
                     /\ h'.storeAt[k] # <<>>
                     /\ s'.refused[k][1] = h'.storeAt[k][1]
                     /\ s'.refused[k][1] <= s'.stores
                     /\ (s'.refused[k][2] <= HostUnits => h'.storeAt[k][2] = 0))
            /\ (\A i \in 1..Len(pipe) :
                  pipe[i].t = "store" /\ pipe[i].again =>
                     /\ h'.storeAt[pipe[i].k] # <<>>
                     /\ (p'.hstores > h'.storeAt[pipe[i].k][1]
                         \/ (h'.storeAt[pipe[i].k][2] = 0 /\ p'.hfree > 0))
                     /\ ~\E j \in 1..Len(cq') : cq'[j].t = "stored" /\ cq'[j].q.k = pipe[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k)
            /\ (\A i \in 1..Len(cq') :
                  cq'[i].t = "stored" /\ cq'[i].q.again =>
                     /\ ~\E j \in 1..(i - 1) : cq'[j].t = "stored" /\ cq'[j].q.k = cq'[i].q.k
                     /\ (~cq'[i].ok => cq'[i].host # h'.storeAt[cq'[i].q.k]))
        <4>0. /\ (\A i \in 1..Len(cq) :
                    cq[i].t = "stored" /\ ~cq[i].ok =>
                       /\ cq[i].host[1] = s.stores + SumSeq(SubSeq(cq, 1, i - 1), OkStore)
                       /\ (cq[i].full => cq[i].host[2] = 0))
              /\ (\A k \in Keys : h.storeAt[k] # <<>> => h.storeAt[k][1] <= p.hstores)
              /\ (\A k \in Keys :
                    s.refused[k] # <<>> =>
                       /\ h.storeAt[k] # <<>>
                       /\ s.refused[k][1] = h.storeAt[k][1]
                       /\ s.refused[k][1] <= s.stores
                       /\ (s.refused[k][2] <= HostUnits => h.storeAt[k][2] = 0))
              /\ (\A i \in 1..Len(pipe) :
                    pipe[i].t = "store" /\ pipe[i].again =>
                       /\ h.storeAt[pipe[i].k] # <<>>
                       /\ (p.hstores > h.storeAt[pipe[i].k][1]
                           \/ (h.storeAt[pipe[i].k][2] = 0 /\ p.hfree > 0))
                       /\ ~\E j \in 1..Len(cq) : cq[j].t = "stored" /\ cq[j].q.k = pipe[i].k
                       /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k)
              /\ (\A i \in 1..Len(cq) :
                    cq[i].t = "stored" /\ cq[i].q.again =>
                       /\ ~\E j \in 1..(i - 1) : cq[j].t = "stored" /\ cq[j].q.k = cq[i].q.k
                       /\ (~cq[i].ok => cq[i].host # h.storeAt[cq[i].q.k]))
          BY ONLY <1>0, Zenon DEF StoreInvAt
        <4>1. c.t # "stored" BY ONLY Zenon DEF c
        <4>a. \A i \in 1..Len(cq') :
                cq'[i].t = "stored" /\ ~cq'[i].ok =>
                   /\ cq'[i].host[1] = s'.stores + SumSeq(SubSeq(cq', 1, i - 1), OkStore)
                   /\ (cq'[i].full => cq'[i].host[2] = 0)
          <5>0. \A i \in 1..Len(cq) :
                  cq[i].t = "stored" /\ ~cq[i].ok =>
                     /\ cq[i].host[1] = s.stores + SumSeq(SubSeq(cq, 1, i - 1), OkStore)
                     /\ (cq[i].full => cq[i].host[2] = 0)
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>1, <1>b, <2>3, <3>2
        <4>b. (\A k \in Keys : h'.storeAt[k] # <<>> => h'.storeAt[k][1] <= p'.hstores)
              /\ (\A k \in Keys :
                    s'.refused[k] # <<>> =>
                       /\ h'.storeAt[k] # <<>>
                       /\ s'.refused[k][1] = h'.storeAt[k][1]
                       /\ s'.refused[k][1] <= s'.stores
                       /\ (s'.refused[k][2] <= HostUnits => h'.storeAt[k][2] = 0))
          BY ONLY <4>0, <1>b, <2>p
        <4>c. \A i \in 1..Len(pipe) :
                pipe[i].t = "store" /\ pipe[i].again =>
                   /\ h'.storeAt[pipe[i].k] # <<>>
                   /\ (p'.hstores > h'.storeAt[pipe[i].k][1]
                       \/ (h'.storeAt[pipe[i].k][2] = 0 /\ p'.hfree > 0))
                   /\ ~\E j \in 1..Len(cq') : cq'[j].t = "stored" /\ cq'[j].q.k = pipe[i].k
                   /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
          <5>0. \A i \in 1..Len(pipe) :
                  pipe[i].t = "store" /\ pipe[i].again =>
                     /\ h.storeAt[pipe[i].k] # <<>>
                     /\ (p.hstores > h.storeAt[pipe[i].k][1]
                         \/ (h.storeAt[pipe[i].k][2] = 0 /\ p.hfree > 0))
                     /\ ~\E j \in 1..Len(cq) : cq[j].t = "stored" /\ cq[j].q.k = pipe[i].k
                     /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>1, <1>b, <2>3, <2>p
        <4>d. \A i \in 1..Len(cq') :
                cq'[i].t = "stored" /\ cq'[i].q.again =>
                   /\ ~\E j \in 1..(i - 1) : cq'[j].t = "stored" /\ cq'[j].q.k = cq'[i].q.k
                   /\ (~cq'[i].ok => cq'[i].host # h'.storeAt[cq'[i].q.k])
          <5>0. \A i \in 1..Len(cq) :
                  cq[i].t = "stored" /\ cq[i].q.again =>
                     /\ ~\E j \in 1..(i - 1) : cq[j].t = "stored" /\ cq[j].q.k = cq[i].q.k
                     /\ (~cq[i].ok => cq[i].host # h.storeAt[cq[i].q.k])
            BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <4>1, <1>b, <2>3
        <4> QED BY ONLY <4>a, <4>b, <4>c, <4>d
      <3> QED BY ONLY <1>b, <3>1, <3>3, Zenon DEF StoreInvAt
    <2>9. OwnerInvAt(s', p', x', sq', cq')
      <3>1. p'.defer = p.defer \ {q}
            /\ (\A r \in Req : r # r0 => p'.pos[r] = p.pos[r])
            /\ (\A i \in Pos : p'.pos[r0][i] = None)
        BY ONLY <2>p
      <3>2. \A r \in Req :
              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
              /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE
              /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r)
              /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r)
              /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r) OBVIOUS
        <4>1. CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
          BY ONLY <2>1, <2>2, <2>3, r \in Req, CountAllocPinAnsNoOp
        <4>2. AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
          BY ONLY <2>3 DEF AllocAnsPos, PinAnsPos, PinAnsFullPos, FullAnsPos
        <4> QED BY ONLY <4>1, <4>2
      <3>3. \A r \in Req : PipeAllocValid(p', pipe, r) /\ CommitUnique(p', x', pipe, r)
        <4> SUFFICES ASSUME NEW r \in Req PROVE PipeAllocValid(p', pipe, r) /\ CommitUnique(p', x', pipe, r) OBVIOUS
        <4>0. PipeAllocValid(p, pipe, r) /\ CommitUnique(p, x, pipe, r)
          BY ONLY <1>0, r \in Req, Zenon DEF OwnerInvAt
        <4>1. \A i \in Pos : p.pos[r][i] = None => p'.pos[r][i] = None BY ONLY <3>1, r \in Req
        <4>2. PipeAllocValid(p', pipe, r) BY ONLY <4>0, <4>1, <1>b, r \in Req, PipeAllocValidMono
        <4>3. CommitUnique(p', x', pipe, r) BY ONLY <4>0, <1>b, <3>1 DEF CommitUnique
        <4> QED BY ONLY <4>2, <4>3
      <3>4. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', pipe, cq', r)
        <4>0. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"wait", "done"}
                     PROVE  ReqIdleInv(s', p', x', pipe, cq', r) OBVIOUS
        <4>1. ReqIdleInv(s, p, x, pipe, cq, r) BY ONLY <4>0, <1>b, r \in Req, s'.st[r] \in {"wait", "done"}
        <4>2. CASE r = r0
          <5>1. /\ Len(cq') \in 1..Len(cq')
                /\ cq'[Len(cq')].t = "done" /\ cq'[Len(cq')].q.t = "detach" /\ cq'[Len(cq')].q.r = r0
                /\ ~\E qq \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : HasReq(qq, r0)
                /\ ~\E j \in 1..Len(cq') : j # Len(cq') /\ cq'[j].q.t = "detach" /\ cq'[j].q.r = r0
                /\ ~\E j \in (Len(cq') + 1)..Len(cq') : HasReq(cq'[j].q, r0)
                /\ \A i \in Pos : p'.pos[r0][i] = None
            BY ONLY <1>b, <1>2, <2>1, <2>3, <3>1 DEF Elems, c
          <5>2. DetachLoc(p', x', pipe, cq', r0) BY ONLY <5>1 DEF DetachLoc
          <5>3. ~\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r0
            <6>0. ~\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r0 BY ONLY <4>1, <4>2, <2>1, Zenon DEF ReqIdleInv
            <6> QED BY ONLY <6>0, <2>3
          <5> QED BY ONLY <4>1, <4>2, <5>2, <5>3, <1>b, <2>1, Zenon DEF ReqIdleInv
        <4>3. CASE r # r0
          <5>1. ~HasReq(q, r) /\ p'.pos[r] = p.pos[r] BY ONLY <1>2, <3>1, <4>3, r \in Req DEF HasReq
          <5>2. CASE ~s.det[r]
            <6>0. (\A i \in Pos : p.pos[r][i] = None)
                  /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : HasReq(q0, r))
                  /\ (~\E c0 \in Elems(cq) : HasReq(c0.q, r))
              BY ONLY <4>1, <5>2, Zenon DEF ReqIdleInv
            <6>1. (\A i \in Pos : p'.pos[r][i] = None)
                  /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : HasReq(q0, r))
                  /\ (~\E c0 \in Elems(cq') : HasReq(c0.q, r))
              BY ONLY <6>0, <5>1, <1>b, <2>3, <3>1
            <6> QED BY ONLY <4>1, <5>2, <6>1, <1>b, Zenon DEF ReqIdleInv
          <5>3. CASE s.det[r]
            <6>0. DetachLoc(p, x, pipe, cq, r) /\ (~\E q0 \in Elems(pipe) : q0.t = "pin" /\ q0.r = r)
                  /\ (~\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r)
              BY ONLY <4>1, <5>3, Zenon DEF ReqIdleInv
            <6>1. DetachLoc(p', x', pipe, cq', r) /\ (~\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r)
              BY ONLY <6>0, <5>1, <1>b, <2>3, <3>1, <4>3 DEF DetachLoc, c
            <6> QED BY ONLY <4>1, <5>3, <6>1, <1>b, Zenon DEF ReqIdleInv
          <5> QED BY ONLY <5>2, <5>3
        <4> QED BY ONLY <4>2, <4>3
      <3>5. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', pipe, cq', r)
        <4>0. \A r \in Req : s.st[r] = "adm" => ReqAdmInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                     PROVE  ReqAdmInv(s', p', x', pipe, cq', r) OBVIOUS
        <4>1. r # r0 /\ p'.pos[r] = p.pos[r] /\ ReqAdmInv(s, p, x, pipe, cq, r)
          BY ONLY <4>0, <1>b, <2>1, <3>1, r \in Req, s'.st[r] = "adm"
        <4>2. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
              /\ (~\E c0 \in Elems(cq') : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
              /\ (\A i \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r => cq'[i].q.n = s'.exp[r] /\ cq'[i].m <= cq'[i].q.n)
              /\ (~\E i, j \in 1..Len(cq') : i # j /\ cq'[i].t = "pinned" /\ cq'[j].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].q.r = r)
              /\ ((\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r))
              /\ ((\E c0 \in Elems(cq') : c0.t = "full" /\ c0.q.r = r) <=> (\E c0 \in Elems(cq) : c0.t = "full" /\ c0.q.r = r))
              /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                    ~\E c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r)
              /\ (\A i, j \in 1..Len(cq') : cq'[i].t = "pinned" /\ cq'[i].q.r = r /\ cq'[j].t \in {"allocated", "full"} /\ cq'[j].q.r = r => i < j)
              /\ (\A i, j \in 1..Len(cq') :
                    i # j /\ cq'[i].t = "allocated" /\ cq'[j].t = "allocated" /\ cq'[i].q.r = r /\ cq'[j].q.r = r =>
                       Positions(cq'[i].q.at, cq'[i].q.n) \cap Positions(cq'[j].q.at, cq'[j].q.n) = {})
          <5>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t \in {"detach", "commit"} /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = r)
                /\ (\A i \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r => cq[i].q.n = s.exp[r] /\ cq[i].m <= cq[i].q.n)
                /\ (~\E i, j \in 1..Len(cq) : i # j /\ cq[i].t = "pinned" /\ cq[j].t = "pinned" /\ cq[i].q.r = r /\ cq[j].q.r = r)
                /\ ((\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
                      ~\E c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r)
                /\ (\A i, j \in 1..Len(cq) : cq[i].t = "pinned" /\ cq[i].q.r = r /\ cq[j].t \in {"allocated", "full"} /\ cq[j].q.r = r => i < j)
                /\ (\A i, j \in 1..Len(cq) :
                      i # j /\ cq[i].t = "allocated" /\ cq[j].t = "allocated" /\ cq[i].q.r = r /\ cq[j].q.r = r =>
                         Positions(cq[i].q.at, cq[i].q.n) \cap Positions(cq[j].q.at, cq[j].q.n) = {})
            BY ONLY <4>1, Zenon DEF ReqAdmInv
          <5> QED BY ONLY <5>0, <1>b, <2>3, <3>1, <4>1
        <4>3. /\ AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ PinAnsPos(cq', r) = PinAnsPos(cq, r)
              /\ PinAnsFullPos(cq', r) = PinAnsFullPos(cq, r) /\ FullAnsPos(cq', r) = FullAnsPos(cq, r)
              /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
          BY ONLY <3>2, r \in Req
        <4> QED BY ONLY <4>1, <4>2, <4>3, <1>b, Zenon DEF ReqAdmInv
      <3>6. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', pipe, cq', r)
        <4>0. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, pipe, cq, r)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"run", "drop"}
                     PROVE  ReqRunInv(s', p', x', pipe, cq', r) OBVIOUS
        <4>1. r # r0 /\ p'.pos[r] = p.pos[r] /\ ReqRunInv(s, p, x, pipe, cq, r)
          BY ONLY <4>0, <1>b, <2>1, <3>1, r \in Req, s'.st[r] \in {"run", "drop"}
        <4>2. /\ (~\E q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t = "detach" /\ q0.r = r)
              /\ (~\E c0 \in Elems(cq') : c0.q.t = "detach" /\ c0.q.r = r)
              /\ (~\E c0 \in Elems(cq') : c0.t = "pinned" /\ c0.q.r = r)
              /\ (\A q0 \in Elems(x'.stamping) \cup Elems(pipe) \cup p'.defer : q0.t = "commit" /\ q0.r = r => q0.at < s'.shr[r])
              /\ (\A c0 \in Elems(cq') : c0.t \in {"allocated", "full"} /\ c0.q.r = r =>
                    c0.q.at = End(s', r) /\ c0.q.n >= 1 /\ c0.q.at + c0.q.n = s'.asked[r])
          <5>0. /\ (~\E q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t = "detach" /\ q0.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.q.t = "detach" /\ c0.q.r = r)
                /\ (~\E c0 \in Elems(cq) : c0.t = "pinned" /\ c0.q.r = r)
                /\ (\A q0 \in Elems(x.stamping) \cup Elems(pipe) \cup p.defer : q0.t = "commit" /\ q0.r = r => q0.at < s.shr[r])
                /\ (\A c0 \in Elems(cq) : c0.t \in {"allocated", "full"} /\ c0.q.r = r =>
                      c0.q.at = End(s, r) /\ c0.q.n >= 1 /\ c0.q.at + c0.q.n = s.asked[r])
            BY ONLY <4>1, Zenon DEF ReqRunInv
          <5> QED BY ONLY <5>0, <1>b, <2>3, <3>1, <4>1
        <4>3. AllocAnsPos(cq', r) = AllocAnsPos(cq, r) /\ CountAllocPinAns(cq', r) = CountAllocPinAns(cq, r)
          BY ONLY <3>2, r \in Req
        <4> QED BY ONLY <4>1, <4>2, <4>3, <1>b, Zenon DEF ReqRunInv
      <3> QED BY ONLY <1>0, <1>b, <3>3, <3>4, <3>5, <3>6, Zenon DEF OwnerInvAt
    <2>10. StaleInvAt(s', p', sq', cq', h')
      <3>1. LastDoneVictims(s'.vLive, cq') = p'.inst
        <4>0. LastDoneVictims(s.vLive, cq) = p.inst BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>b, <1>2, <2>1, <2>2, <2>3, <2>p, LastDoneVictimsAppend
      <3>2. \A k \in Keys : r0 \notin s.vPin[k]
        <4>0. \A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k]
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> QED BY ONLY <4>0, <1>b, <2>1
      <3>3. (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
            /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
            /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
        <4>0. /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
              /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
              /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1. Elems(s.vOrd) \subseteq Keys BY ONLY <1>0, ElemsSubset DEF SchedTypeInvAt, SchedCacheType
        <4> QED BY ONLY <4>0, <4>1, <1>b, <2>p, <3>2, None \notin Keys
      <3>4. \A a \in Elems(cq') : a.t = "committed" /\ s'.st[a.q.r] \in {"run", "drop"} => a.q.r \in p'.pins[a.q.k]
        <4>0. \A a \in Elems(cq) : a.t = "committed" /\ s.st[a.q.r] \in {"run", "drop"} => a.q.r \in p.pins[a.q.k]
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1. \A a \in Elems(cq) : a.t = "committed" => a.q.r \in Req /\ a.q.k \in Keys
          BY ONLY <2>3, ElemsSubset, AllAnsTag DEF CommitReqs
        <4> QED BY ONLY <4>0, <4>1, <1>b, <2>1, <2>3, <2>p
      <3>5. \A k \in Keys : ~AnsDropsKey(c, k) BY DEF AnsDropsKey
      <3>6. \A idx \in 1..Len(pipe) :
              pipe[idx].t = "alloc" /\ FreshAt(s', h', pipe[idx].r) =>
                 LET H == LastVictims(p'.inst, SubSeq(pipe, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                    <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                 /\ \A j \in 1..(idx - 1) :
                       pipe[j].t = "pin" =>
                          \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq') =>
                        /\ H = s'.vOrd
                        /\ \A j \in 1..Len(cq'), k \in p'.cached :
                              AnsDropsKey(cq'[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq') :
                                    /\ cq'[j2].t = "committed"
                                    /\ cq'[j2].q.k = k
                                    /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        <4>0. \A idx \in 1..Len(pipe) :
                pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                   LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                      <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                   /\ \A j \in 1..(idx - 1) :
                         pipe[j].t = "pin" =>
                            \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq) =>
                          /\ H = s.vOrd
                          /\ \A j \in 1..Len(cq), k \in p.cached :
                                AnsDropsKey(cq[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq) :
                                      /\ cq[j2].t = "committed"
                                      /\ cq[j2].q.k = k
                                      /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4> SUFFICES ASSUME NEW idx \in 1..Len(pipe),
                            pipe[idx].t = "alloc", FreshAt(s', h', pipe[idx].r)
                     PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe, 1, idx - 1)) IN
                            /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                               <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                            /\ \A j \in 1..(idx - 1) :
                                  pipe[j].t = "pin" =>
                                     \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                            /\ (idx > Len(sq') =>
                                   /\ H = s'.vOrd
                                   /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                         AnsDropsKey(cq'[j], k) =>
                                            \E j2 \in (j + 1)..Len(cq') :
                                               /\ cq'[j2].t = "committed"
                                               /\ cq'[j2].q.k = k
                                               /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
          OBVIOUS
        <4> DEFINE H == LastVictims(p'.inst, SubSeq(pipe, 1, idx - 1))
        <4>1. Elems(H) \cap Evictable(p) \subseteq Elems(H) \cap Evictable(p')
              /\ IsFiniteSet(Elems(H) \cap Evictable(p'))
              /\ Cardinality(Elems(H) \cap Evictable(p)) <= Cardinality(Elems(H) \cap Evictable(p'))
              /\ Cardinality(Elems(H) \cap Evictable(p)) \in Nat
              /\ Cardinality(Elems(H) \cap Evictable(p')) \in Nat
              /\ p.free \in Nat /\ p'.free \in Nat
          <5>1. Elems(H) \cap Evictable(p') \subseteq Keys BY ONLY <2>4 DEF SchedTypeInvAt, PoolType, Evictable
          <5>2. IsFiniteSet(Elems(H) \cap Evictable(p')) BY ONLY <5>1, FS_Subset, SchedAssumptions DEF Sizes
          <5>3. IsFiniteSet(Elems(H) \cap Evictable(p)) BY ONLY <2>p, <5>2, FS_Subset
          <5> QED BY ONLY <1>0, <2>4, <2>p, <5>2, <5>3, FS_Subset, FS_CardinalityType DEF SchedTypeInvAt, PoolType
        <4>2. SumSeq(SubSeq(pipe, 1, idx), AllocN) <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
          <5>0. SumSeq(SubSeq(pipe, 1, idx), AllocN) \in Nat
            <6>0. pipe \in Seq(AllReqs) /\ Len(pipe) \in Nat
              BY ONLY <1>0, ConcatProperties, LenProperties DEF SchedTypeInvAt, SchedCtrlType, QueueType
            <6>1. 1 \in Int /\ idx \in Int /\ 1 >= 1 /\ idx <= Len(pipe) /\ 1 <= idx
              BY ONLY <6>0, idx \in 1..Len(pipe)
            <6>2. SubSeq(pipe, 1, idx) \in Seq(AllReqs) BY ONLY <6>0, <6>1, SubSeqProp
            <6>3. \A y \in AllReqs : AllocN(y) \in Nat BY ONLY PoolAllocNNat
            <6>4. HIDE DEF AllocN, pipe
            <6> QED BY ONLY <6>2, <6>3, SumSeqNat, Isa
          <5>1. SumSeq(SubSeq(pipe, 1, idx), AllocN) <= p.free + Cardinality(Elems(H) \cap Evictable(p))
            BY ONLY <4>0, <1>b, <2>p, idx \in 1..Len(pipe), pipe[idx].t = "alloc", FreshAt(s', h', pipe[idx].r)
          <5>2. p.free + Cardinality(Elems(H) \cap Evictable(p))
                <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
            BY ONLY <2>p, <4>1
          <5> QED BY ONLY <5>0, <5>1, <5>2, <4>1
        <4>3. ASSUME idx > Len(sq'), NEW j \in 1..Len(cq'), NEW k \in p'.cached, AnsDropsKey(cq'[j], k)
              PROVE  \E j2 \in (j + 1)..Len(cq') :
                        /\ cq'[j2].t = "committed"
                        /\ cq'[j2].q.k = k
                        /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})
          <5>1. j \in 1..Len(cq) /\ cq'[j] = cq[j] BY ONLY <2>3, <2>4, <3>5, j \in 1..Len(cq'), k \in p'.cached, AnsDropsKey(cq'[j], k) DEF SchedTypeInvAt, PoolType
          <5>2. PICK j2 \in (j + 1)..Len(cq) : cq[j2].t = "committed" /\ cq[j2].q.k = k
            BY ONLY <4>0, <1>b, <2>p, idx \in 1..Len(pipe), pipe[idx].t = "alloc",
                    FreshAt(s', h', pipe[idx].r), idx > Len(sq'), k \in p'.cached, AnsDropsKey(cq'[j], k), <5>1
          <5>3. j2 \in (j + 1)..Len(cq') /\ cq'[j2] = cq[j2] /\ cq'[j2] \in Elems(cq')
            BY ONLY <2>3, <5>2 DEF Elems
          <5>4. k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}
            <6> SUFFICES ASSUME k \in Evictable(p') PROVE s'.st[cq'[j2].q.r] \in {"wait", "done"} OBVIOUS
            <6>1. j2 \in 1..Len(cq) /\ cq[j2] \in AllAns /\ cq[j2].q \in CommitReqs /\ cq[j2].q.r \in Req
              <7>1. j2 \in 1..Len(cq) BY ONLY <2>3, <5>1, <5>2
              <7>2. cq[j2] \in AllAns BY ONLY <2>3, <7>1, ElementOfSeq
              <7>3. cq[j2] \in [t : {"committed", "duplicate"}, q : CommitReqs]
                BY ONLY <5>2, <7>2, AllAnsTag
              <7>3a. cq[j2].q \in CommitReqs BY ONLY <7>3
              <7>3b. cq[j2].q.r \in Req BY ONLY <7>3a DEF CommitReqs
              <7> QED BY ONLY <7>1, <7>2, <7>3a, <7>3b
            <6>2. s'.st[cq[j2].q.r] \in {"wait", "adm", "run", "drop", "done"}
              BY ONLY <1>0, <1>b, <6>1 DEF SchedTypeInvAt, SchedPosType
            <6>3. s'.st[cq[j2].q.r] # "adm"
              <7>0. s.st[cq[j2].q.r] = "adm" => ReqAdmInv(s, p, x, pipe, cq, cq[j2].q.r)
                BY ONLY <1>0, <6>1, Zenon DEF OwnerInvAt
              <7>1. s.st[cq[j2].q.r] = "adm" => ~\E c0 \in Elems(cq) : c0.q.t \in {"detach", "commit"} /\ c0.q.r = cq[j2].q.r
                BY ONLY <7>0, Zenon DEF ReqAdmInv
              <7>2. cq[j2] \in Elems(cq) BY ONLY <2>3, <5>1, <5>2 DEF Elems
              <7> QED BY ONLY <7>1, <7>2, <1>b, <5>2, <6>1 DEF CommitReqs
            <6>4. s'.st[cq[j2].q.r] \notin {"run", "drop"}
              BY ONLY <3>4, <5>2, <5>3, k \in Evictable(p') DEF Evictable
            <6> QED BY ONLY <5>3, <6>2, <6>3, <6>4
          <5> QED BY ONLY <5>2, <5>3, <5>4
        <4> QED BY ONLY <4>0, <1>b, <2>p, <4>2, <4>3, idx \in 1..Len(pipe), pipe[idx].t = "alloc", FreshAt(s', h', pipe[idx].r)
      <3>7. /\ LastVictims(p'.inst, pipe) = s'.vInst
            /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
            /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
            /\ (\A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
            /\ Elems(s'.vOrd) \subseteq s'.vC
            /\ (\A qq \in Elems(pipe) :
                  qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                     qq.r \in s'.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s'.vOrd))
            /\ (\A a \in Elems(cq') :
                  a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                     a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd))
            /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
            /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
            /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
            /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
            /\ (\A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r))
        <4>0. /\ LastVictims(p.inst, pipe) = s.vInst
              /\ (\A qq \in Elems(pipe) : qq.t = "victims" => DistinctSeq(qq.keys))
              /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
              /\ (\A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys))
              /\ Elems(s.vOrd) \subseteq s.vC
              /\ (\A qq \in Elems(pipe) :
                    qq.t = "pin" => \A j \in 0..(qq.n - 1) :
                       qq.r \in s.vPin[KeyAt(qq.r, j)] /\ KeyAt(qq.r, j) \notin Elems(s.vOrd))
              /\ (\A a \in Elems(cq) :
                    a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                       a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd))
              /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
              /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
              /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
              /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
              /\ (\A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r))
          BY ONLY <1>0, Zenon DEF StaleInvAt
        <4>1a. \A a \in Elems(cq') : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys)
          <5>0. \A a \in Elems(cq) : a.t = "done" /\ a.q.t = "victims" => DistinctSeq(a.q.keys) BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <1>2, <2>3 DEF c
        <4>1b. \A a \in Elems(cq') : a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                 a.q.r \in s'.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s'.vOrd)
          <5>0. \A a \in Elems(cq) : a.t = "pinned" => \A j \in 0..(a.q.n - 1) :
                  a.q.r \in s.vPin[KeyAt(a.q.r, j)] /\ KeyAt(a.q.r, j) \notin Elems(s.vOrd) BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <1>b, <2>3 DEF c
        <4>1c. \A a \in Elems(cq') : a.t = "full" => ~FreshAt(s', h', a.q.r)
          <5>0. \A a \in Elems(cq) : a.t = "full" => ~FreshAt(s, h, a.q.r) BY ONLY <4>0, Zenon
          <5> QED BY ONLY <5>0, <1>b, <2>3 DEF c
        <4>2. s' = s /\ h' = h /\ p'.inst = p.inst BY ONLY <1>b, <2>p
        <4> QED BY ONLY <4>0, <4>1a, <4>1b, <4>1c, <4>2, Zenon
      <3>0. s' = s /\ sq' = sq /\ h' = h BY ONLY <1>b
      <3> QED BY ONLY <3>0, <3>1, <3>3, <3>4, <3>6, <3>7, Zenon DEF StaleInvAt
    <2> QED BY ONLY <2>4, <2>5, <2>7, <2>8, <2>9, <2>10 DEF SchedIndInv, SchedIndInvAt

  <1> QED BY ONLY <1>1, <1>2, <1>b
=============================================================================
