-------------------------- MODULE ShortageReliefProof -------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `ShortageRelief` under `Design`         *)
(* (`Hazards = {}`) and `Sizes` (well-formed finite parameters):           *)
(*     Spec => []Safety                                                    *)
(* covering SR1 (`NoFalsePreempt`), SR2 (`CreditConservative`), SR3        *)
(* (`EvictChunked`), SR4 (`NoDupEvict`), and `UnitsConserved`.             *)
(***************************************************************************)
EXTENDS ShortageReliefProps, SeqOpsProof

Design == Hazards = {}

Sizes ==
    /\ IsFiniteSet(Reqs)
    /\ IsFiniteSet(Blocks)
    /\ Order \in Seq(Reqs) /\ DistinctSeq(Order)
    /\ BlockOrder \in Seq(Blocks) /\ DistinctSeq(BlockOrder)
    /\ Units \in Nat
    /\ Held \in [Reqs -> Nat]
    /\ Lack \in [Reqs -> Nat]
    /\ \A r \in Reqs : Held[r] >= 1 /\ Lack[r] >= 1
    /\ Reserve \in Nat
    /\ EvictChunk \in Nat /\ EvictChunk >= 1
    /\ Cardinality(Blocks) + SumReqs(LAMBDA r : TRUE, LAMBDA r : Held[r]) <= Units

ASSUME ReliefAssumptions == Design /\ Sizes

-----------------------------------------------------------------------------
(* Inductive invariant strengthening `Safety`.                             *)

States == {"run", "grow", "short", "yield", "placed", "releasing", "preempted", "done"}
ActiveStates == {"run", "grow", "short", "yield", "releasing"}

HeldActive(sMap) == SumReqs(LAMBDA u : sMap[u] \in ActiveStates, LAMBDA u : Held[u])
PlacedSum(sMap) == SumReqs(LAMBDA u : sMap[u] = "placed", LAMBDA u : Held[u] + Lack[u])

QueueInv ==
    /\ \A i \in 1..Len(sq) : sq[i].t = "release" => st[sq[i].r] = "releasing"
    /\ \A i, j \in 1..Len(sq) :
          i # j /\ sq[i].t = "release" /\ sq[j].t = "release" => sq[i].r # sq[j].r
    /\ \A i, j \in 1..Len(sq) :
          i # j /\ sq[i].t = "grow" /\ sq[j].t = "grow" => sq[i].r # sq[j].r
    /\ \A r \in Reqs :
          st[r] \in {"run", "short", "placed", "preempted", "done"} =>
             ~\E i \in 1..Len(sq) : sq[i].t = "grow" /\ sq[i].r = r
    /\ \A r \in Reqs :
          st[r] = "releasing" =>
             \E k \in 1..Len(sq) :
                /\ sq[k].t = "release" /\ sq[k].r = r
                /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = r)
    /\ \A r \in shortAns :
          /\ st[r] = "grow"
          /\ ~\E i \in 1..Len(sq) : sq[i].t = "grow" /\ sq[i].r = r

CreditMatchInv ==
    /\ \A r \in shortAns :
          credited[r] + claimedSinceDrain >= SqReliefUnits(sq) + Cardinality(pendingEvicts)
    /\ \A i \in 1..Len(sq) :
          sq[i].t = "grow" /\ st[sq[i].r] = "grow" =>
             credited[sq[i].r] + claimedSinceDrain
               >= SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) + Cardinality(pendingEvicts)

ReliefIndInv ==
    /\ TypeOK
    /\ Safety
    /\ QueueInv
    /\ CreditMatchInv

-----------------------------------------------------------------------------
(* Finite-set, sequence, and `SumSeq` arithmetic helpers.                  *)

LEMMA AllReqsTag ==
  \A q \in AllReqs :
    /\ (q.t = "grow" => q \in [t : {"grow"}, r : Reqs])
    /\ (q.t = "evict" => q \in [t : {"evict"}, keys : SUBSET Blocks])
    /\ (q.t = "release" => q \in [t : {"release"}, r : Reqs])
  BY ONLY Zenon DEF AllReqs

LEMMA CardSub ==
  ASSUME NEW S, S \subseteq Blocks
  PROVE  IsFiniteSet(S) /\ Cardinality(S) \in Nat
  BY ReliefAssumptions, FS_Subset, FS_CardinalityType DEF Sizes

LEMMA CardDisjointUnion ==
  ASSUME NEW A, NEW B, A \subseteq Blocks, B \subseteq Blocks, A \cap B = {}
  PROVE  Cardinality(A \cup B) = Cardinality(A) + Cardinality(B)
  <1>1. IsFiniteSet(A) /\ IsFiniteSet(B) /\ Cardinality(A) \in Nat /\ Cardinality(B) \in Nat
    BY CardSub
  <1>2. Cardinality(A \cup B) = Cardinality(A) + Cardinality(B) - Cardinality(A \cap B)
    BY <1>1, FS_Union
  <1>3. Cardinality(A \cap B) = 0 BY A \cap B = {}, FS_EmptySet
  <1> QED BY <1>1, <1>2, <1>3

LEMMA CardDiffSubset ==
  ASSUME NEW A, NEW B, A \subseteq Blocks, B \subseteq A
  PROVE  Cardinality(A \ B) + Cardinality(B) = Cardinality(A)
  <1>1. (A \ B) \subseteq Blocks /\ B \subseteq Blocks /\ (A \ B) \cap B = {} /\ (A \ B) \cup B = A
    BY A \subseteq Blocks, B \subseteq A
  <1> QED BY <1>1, CardDisjointUnion

LEMMA ReliefUnitNat ==
  \A q \in AllReqs : ReliefUnit(q) \in Nat
  <1> SUFFICES ASSUME NEW q \in AllReqs PROVE ReliefUnit(q) \in Nat OBVIOUS
  <1>1. CASE q.t = "evict"
    <2>1. q.keys \subseteq Blocks BY <1>1, AllReqsTag
    <2> QED BY <1>1, <2>1, CardSub DEF ReliefUnit
  <1>2. CASE q.t = "release"
    <2>1. q.r \in Reqs BY <1>2, AllReqsTag
    <2> QED BY <1>2, <2>1, ReliefAssumptions DEF Sizes, ReliefUnit
  <1>3. CASE q.t \notin {"evict", "release"}
    BY <1>3 DEF ReliefUnit
  <1> QED BY <1>1, <1>2, <1>3

LEMMA SqReliefNat ==
  ASSUME NEW q \in Seq(AllReqs)
  PROVE  SqReliefUnits(q) \in Nat
  <1>1. \A x \in AllReqs : ReliefUnit(x) \in Nat BY ReliefUnitNat
  <1>2. HIDE DEF ReliefUnit
  <1> QED BY ONLY q \in Seq(AllReqs), <1>1, SumSeqNat, Isa DEF SqReliefUnits

LEMMA SqReliefEmpty == SqReliefUnits(<<>>) = 0
  BY ONLY SumSeqEmpty, Isa DEF SqReliefUnits

LEMMA SqReliefAppend ==
  ASSUME NEW q \in Seq(AllReqs), NEW e \in AllReqs
  PROVE  SqReliefUnits(Append(q, e)) = SqReliefUnits(q) + ReliefUnit(e)
  <1>1. HIDE DEF ReliefUnit
  <1> QED BY ONLY q \in Seq(AllReqs), e \in AllReqs, SumSeqAppend, Isa DEF SqReliefUnits

LEMMA SqReliefTail ==
  ASSUME NEW q \in Seq(AllReqs), q # <<>>
  PROVE  SqReliefUnits(q) = ReliefUnit(Head(q)) + SqReliefUnits(Tail(q))
  <1>1. Head(q) \in AllReqs /\ Tail(q) \in Seq(AllReqs) /\ q = <<Head(q)>> \o Tail(q)
    BY HeadTailProperties
  <1>2. <<Head(q)>> = Append(<<>>, Head(q)) /\ <<>> \in Seq(AllReqs) /\ <<Head(q)>> \in Seq(AllReqs)
    BY <1>1, EmptySeq, AppendProperties
  <1>3. SqReliefUnits(<<Head(q)>>) = ReliefUnit(Head(q))
    <2>1. SqReliefUnits(Append(<<>>, Head(q))) = SqReliefUnits(<<>>) + ReliefUnit(Head(q))
      BY <1>1, <1>2, SqReliefAppend
    <2>2. ReliefUnit(Head(q)) \in Nat BY <1>1, ReliefUnitNat
    <2> QED BY <1>2, <2>1, <2>2, SqReliefEmpty
  <1>4. \A x \in AllReqs : ReliefUnit(x) \in Nat BY ReliefUnitNat
  <1>5. SqReliefUnits(<<Head(q)>> \o Tail(q)) = SqReliefUnits(<<Head(q)>>) + SqReliefUnits(Tail(q))
    <2> DEFINE hq == <<Head(q)>>
               tq == Tail(q)
    <2>0a. hq \in Seq(AllReqs) BY <1>2
    <2>0b. tq \in Seq(AllReqs) BY <1>1
    <2>1. HIDE DEF hq, tq, ReliefUnit
    <2>2. SumSeq(hq \o tq, ReliefUnit) = SumSeq(hq, ReliefUnit) + SumSeq(tq, ReliefUnit)
      BY ONLY <2>0a, <2>0b, <1>4, SumSeqConcat, Isa
    <2> QED BY ONLY <2>2, Isa DEF SqReliefUnits, hq, tq
  <1> QED BY <1>1, <1>3, <1>5

LEMMA SqReliefZero ==
  ASSUME NEW q \in Seq(AllReqs),
         ~\E i \in 1..Len(q) : q[i].t \in {"evict", "release"}
  PROVE  SqReliefUnits(q) = 0
  <1> DEFINE P(s) == (~\E i \in 1..Len(s) : s[i].t \in {"evict", "release"}) => SqReliefUnits(s) = 0
  <1>1. P(<<>>) BY SqReliefEmpty DEF P
  <1>2. \A s \in Seq(AllReqs), e \in AllReqs : P(s) => P(Append(s, e))
    <2> SUFFICES ASSUME NEW s \in Seq(AllReqs), NEW e \in AllReqs, P(s),
                        ~\E i \in 1..Len(Append(s, e)) : Append(s, e)[i].t \in {"evict", "release"}
                 PROVE  SqReliefUnits(Append(s, e)) = 0
      BY DEF P
    <2>1. Len(s) \in Nat /\ Len(Append(s, e)) = Len(s) + 1
          /\ (\A i \in 1..Len(s) : Append(s, e)[i] = s[i])
          /\ Append(s, e)[Len(s) + 1] = e
      BY LenProperties, AppendProperties
    <2>2. (~\E i \in 1..Len(s) : s[i].t \in {"evict", "release"}) /\ e.t \notin {"evict", "release"}
      BY <2>1
    <2>3. SqReliefUnits(s) = 0 /\ ReliefUnit(e) = 0 BY <2>2 DEF P, ReliefUnit
    <2> QED BY <2>3, SqReliefAppend
  <1>3. HIDE DEF P
  <1>4. \A s \in Seq(AllReqs) : P(s) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1> QED BY <1>4 DEF P

LEMMA SubSeqAppendTail ==
  ASSUME NEW q \in Seq(AllReqs), NEW e \in AllReqs, NEW i \in 1..Len(q)
  PROVE  SubSeq(Append(q, e), i + 1, Len(Append(q, e))) = Append(SubSeq(q, i + 1, Len(q)), e)
  <1>1. Len(q) \in Nat /\ Append(q, e) \in Seq(AllReqs) /\ Len(Append(q, e)) = Len(q) + 1
        /\ (\A j \in 1..Len(q) : Append(q, e)[j] = q[j])
        /\ Append(q, e)[Len(q) + 1] = e
    BY LenProperties, AppendProperties
  <1> DEFINE s1 == SubSeq(q, i + 1, Len(q))
             s2 == SubSeq(Append(q, e), i + 1, Len(q) + 1)
  <1>2. s1 \in Seq(AllReqs) /\ Len(s1) = Len(q) - i /\ \A j \in 1..(Len(q) - i) : s1[j] = q[i + j]
    <2>1. i + 1 \in Int /\ Len(q) \in Int /\ i + 1 >= 1 /\ Len(q) <= Len(q) BY <1>1
    <2>2. CASE i = Len(q) BY <2>1, <2>2, SubSeqProp, EmptySeq
    <2>3. CASE i < Len(q)
      <3>1. i + 1 <= Len(q) /\ Len(q) - (i + 1) + 1 = Len(q) - i
            /\ \A j \in 1..(Len(q) - i) : (i + 1) + j - 1 = i + j BY <1>1, <2>3
      <3> QED BY <2>1, <3>1, SubSeqProp
    <2> QED BY <1>1, <2>2, <2>3
  <1>3. s2 \in Seq(AllReqs) /\ Len(s2) = Len(q) - i + 1
        /\ \A j \in 1..(Len(q) - i + 1) : s2[j] = Append(q, e)[i + j]
    <2>1. i + 1 \in Int /\ Len(q) + 1 \in Int /\ i + 1 >= 1 /\ Len(q) + 1 <= Len(Append(q, e))
          /\ i + 1 <= Len(q) + 1 /\ (Len(q) + 1) - (i + 1) + 1 = Len(q) - i + 1
          /\ \A j \in 1..(Len(q) - i + 1) : (i + 1) + j - 1 = i + j
      BY <1>1
    <2> QED BY <1>1, <2>1, SubSeqProp
  <1>4. Append(s1, e) \in Seq(AllReqs) /\ Len(Append(s1, e)) = Len(q) - i + 1
        /\ (\A j \in 1..(Len(q) - i) : Append(s1, e)[j] = s1[j])
        /\ Append(s1, e)[Len(q) - i + 1] = e
    BY <1>1, <1>2, AppendProperties
  <1>5. \A j \in 1..(Len(q) - i + 1) : s2[j] = Append(s1, e)[j]
    <2> SUFFICES ASSUME NEW j \in 1..(Len(q) - i + 1) PROVE s2[j] = Append(s1, e)[j] OBVIOUS
    <2>1. CASE j <= Len(q) - i
      <3>1. i + j \in 1..Len(q) BY <1>1, <2>1
      <3> QED BY <1>1, <1>2, <1>3, <1>4, <2>1, <3>1
    <2>2. CASE j = Len(q) - i + 1
      <3>1. i + j = Len(q) + 1 BY <1>1, <2>2
      <3> QED BY <1>1, <1>3, <1>4, <2>2, <3>1
    <2> QED BY <1>1, <2>1, <2>2
  <1> QED BY <1>1, <1>3, <1>4, <1>5, SeqEqual

LEMMA SubSeqTailSuffix ==
  ASSUME NEW q \in Seq(AllReqs), q # <<>>, NEW i \in 2..Len(q)
  PROVE  SubSeq(Tail(q), i, Len(Tail(q))) = SubSeq(q, i + 1, Len(q))
  <1>1. Len(q) \in Nat /\ Tail(q) \in Seq(AllReqs) /\ Len(Tail(q)) = Len(q) - 1
        /\ \A j \in 1..(Len(q) - 1) : Tail(q)[j] = q[j + 1]
    BY HeadTailProperties, LenProperties
  <1>2. CASE i = Len(q)
    <2>1. i > Len(Tail(q)) /\ i + 1 > Len(q) BY <1>1, <1>2
    <2> QED BY <1>1, <2>1, SubSeqProp
  <1>3. CASE i < Len(q)
    <2>1. i \in Int /\ Len(Tail(q)) \in Int /\ i >= 1 /\ i <= Len(Tail(q))
          /\ Len(Tail(q)) - i + 1 = Len(q) - i
          /\ \A j \in 1..(Len(q) - i) : i + j - 1 \in 1..Len(Tail(q)) /\ (i + j - 1) + 1 = i + j
      BY <1>1, <1>3
    <2>2. i + 1 \in Int /\ Len(q) \in Int /\ i + 1 >= 1 /\ i + 1 <= Len(q)
          /\ Len(q) - (i + 1) + 1 = Len(q) - i
          /\ \A j \in 1..(Len(q) - i) : (i + 1) + j - 1 = i + j
      BY <1>1, <1>3
    <2>3. SubSeq(Tail(q), i, Len(Tail(q))) \in Seq(AllReqs)
          /\ Len(SubSeq(Tail(q), i, Len(Tail(q)))) = Len(q) - i
          /\ \A j \in 1..(Len(q) - i) : SubSeq(Tail(q), i, Len(Tail(q)))[j] = q[i + j]
      BY <1>1, <2>1, SubSeqProp
    <2>4. SubSeq(q, i + 1, Len(q)) \in Seq(AllReqs)
          /\ Len(SubSeq(q, i + 1, Len(q))) = Len(q) - i
          /\ \A j \in 1..(Len(q) - i) : SubSeq(q, i + 1, Len(q))[j] = q[i + j]
      BY <2>2, SubSeqProp
    <2> QED BY <2>3, <2>4, SeqEqual
  <1> QED BY <1>1, <1>2, <1>3

LEMMA SubSeqFromTwo ==
  ASSUME NEW q \in Seq(AllReqs), q # <<>>
  PROVE  SubSeq(q, 2, Len(q)) = Tail(q)
  <1>1. Len(q) \in Nat /\ Len(q) >= 1 /\ Tail(q) \in Seq(AllReqs) /\ Len(Tail(q)) = Len(q) - 1
        /\ \A j \in 1..(Len(q) - 1) : Tail(q)[j] = q[j + 1]
    BY HeadTailProperties, LenProperties
  <1>2. CASE Len(q) = 1
    BY <1>1, <1>2, SubSeqProp, EmptySeq, SeqEqual
  <1>3. CASE Len(q) >= 2
    <2>1. 2 \in Int /\ Len(q) \in Int /\ 2 >= 1 /\ 2 <= Len(q)
          /\ Len(q) - 2 + 1 = Len(q) - 1 /\ \A j \in 1..(Len(q) - 1) : 2 + j - 1 = j + 1
      BY <1>1, <1>3
    <2> QED BY <1>1, <2>1, SubSeqProp, SeqEqual
  <1> QED BY <1>1, <1>2, <1>3

LEMMA DistinctPrefixCard ==
  ASSUME NEW q \in Seq(Blocks), DistinctSeq(q), NEW m \in 0..Len(q)
  PROVE  /\ Elems(SubSeq(q, 1, m)) \subseteq Elems(q)
         /\ IsFiniteSet(Elems(SubSeq(q, 1, m)))
         /\ Cardinality(Elems(SubSeq(q, 1, m))) = m
  <1>1. Len(q) \in Nat /\ m \in Nat /\ m <= Len(q) BY LenProperties
  <1> DEFINE sub == SubSeq(q, 1, m)
  <1>2. sub \in Seq(Blocks) /\ Len(sub) = m /\ \A i \in 1..m : sub[i] = q[i]
    <2>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(q) BY <1>1
    <2>2. CASE m = 0 BY <2>1, <2>2, SubSeqProp, EmptySeq
    <2>3. CASE m >= 1
      <3>1. 1 <= m /\ m - 1 + 1 = m /\ \A i \in 1..m : 1 + i - 1 = i BY <1>1, <2>3
      <3> QED BY <2>1, <3>1, SubSeqProp
    <2> QED BY <1>1, <2>2, <2>3
  <1>3. DistinctSeq(sub) /\ Elems(sub) \subseteq Elems(q)
    BY <1>1, <1>2, DistinctSeq(q) DEF DistinctSeq, Elems
  <1>4. DEFINE T(x) == TRUE
  <1>5. FilterSeq(sub, T) = sub
    <2> DEFINE P(s) == FilterSeq(s, T) = s
    <2>1. P(<<>>)
      <3>1. Len(<<>>) = 0 BY EmptySeq
      <3> QED BY ONLY <3>1, FoldZero, Isa DEF FilterSeq, P
    <2>2. \A s \in Seq(Blocks), e \in Blocks : P(s) => P(Append(s, e))
      <3> SUFFICES ASSUME NEW s \in Seq(Blocks), NEW e \in Blocks, P(s)
                   PROVE  FilterSeq(Append(s, e), T) = Append(s, e)
        BY DEF P
      <3>1. Len(s) \in Nat /\ Len(Append(s, e)) = Len(s) + 1
            /\ (\A i \in 1..Len(s) : Append(s, e)[i] = s[i])
            /\ Append(s, e)[Len(s) + 1] = e
        BY LenProperties, AppendProperties
      <3> DEFINE G1(acc, i) == IF T(Append(s, e)[i]) THEN Append(acc, Append(s, e)[i]) ELSE acc
                 G2(acc, i) == IF T(s[i]) THEN Append(acc, s[i]) ELSE acc
      <3>2. Fold(Len(s) + 1, <<>>, G1) = G1(Fold(Len(s), <<>>, G1), Len(s) + 1)
        <4>0. Len(s) \in Nat BY <3>1
        <4>1. HIDE DEF G1
        <4> QED BY ONLY <4>0, FoldStep, Isa
      <3>3. Fold(Len(s), <<>>, G1) = Fold(Len(s), <<>>, G2)
        <4>0. Len(s) \in Nat BY <3>1
        <4>1. \A i \in 1..Len(s) : \A acc : G1(acc, i) = G2(acc, i) BY <3>1 DEF G1, G2
        <4>2. HIDE DEF G1, G2
        <4> QED BY ONLY <4>0, <4>1, FoldExt, Isa
      <3>4. FilterSeq(Append(s, e), T) = Fold(Len(s) + 1, <<>>, G1)
            /\ FilterSeq(s, T) = Fold(Len(s), <<>>, G2)
        <4>0. Len(s) \in Nat /\ Len(Append(s, e)) = Len(s) + 1 BY <3>1
        <4>1. \A i \in 1..(Len(s) + 1) : \A acc :
                 (IF T(Append(s, e)[i]) THEN Append(acc, Append(s, e)[i]) ELSE acc) = G1(acc, i)
          BY DEF G1
        <4>2. \A i \in 1..Len(s) : \A acc :
                 (IF T(s[i]) THEN Append(acc, s[i]) ELSE acc) = G2(acc, i)
          BY DEF G2
        <4>3. HIDE DEF G1, G2
        <4> QED BY ONLY <4>0, <4>1, <4>2, FoldExt, Isa DEF FilterSeq
      <3> QED BY ONLY <3>1, <3>2, <3>3, <3>4, P(s), Isa DEF G1, T, P
    <2>3. HIDE DEF P
    <2>4. \A s \in Seq(Blocks) : P(s) BY ONLY <2>1, <2>2, SequencesInductionAppend, Isa
    <2> QED BY <1>2, <2>4 DEF P
  <1>6. IsFiniteSet({x \in Elems(sub) : T(x)})
        /\ Len(FilterSeq(sub, T)) = Cardinality({x \in Elems(sub) : T(x)})
    <2>0. sub \in Seq(Blocks) BY <1>2
    <2>1. HIDE DEF sub, T
    <2> QED BY ONLY <2>0, <1>3, FilterSeqProp, Isa
  <1>7. {x \in Elems(sub) : T(x)} = Elems(sub) BY DEF T
  <1> QED BY <1>2, <1>3, <1>5, <1>6, <1>7

LEMMA TakeBlocksProp ==
  ASSUME NEW set, set \subseteq Blocks, NEW k \in Nat
  PROVE  /\ TakeBlocks(set, k) \subseteq set
         /\ IsFiniteSet(TakeBlocks(set, k))
         /\ Cardinality(TakeBlocks(set, k)) = Min(k, Cardinality(set))
  <1> DEFINE T(b) == b \in set
             ordered == FilterSeq(BlockOrder, T)
  <1>1. BlockOrder \in Seq(Blocks) /\ DistinctSeq(BlockOrder)
    BY ReliefAssumptions DEF Sizes
  <1>2. /\ ordered \in Seq(Blocks)
        /\ DistinctSeq(ordered)
        /\ Elems(ordered) = {b \in Elems(BlockOrder) : T(b)}
        /\ Len(ordered) = Cardinality({b \in Elems(BlockOrder) : T(b)})
    <2>1. HIDE DEF T
    <2> QED BY ONLY <1>1, FilterSeqProp, Isa DEF ordered
  <1>3. {b \in Elems(BlockOrder) : T(b)} = set
    BY set \subseteq Blocks DEF Blocks, T
  <1>4. Len(ordered) = Cardinality(set) /\ Elems(ordered) = set
    BY <1>2, <1>3
  <1>5. Min(k, Len(ordered)) \in 0..Len(ordered)
    BY <1>2, LenProperties DEF Min
  <1>6. /\ Elems(SubSeq(ordered, 1, Min(k, Len(ordered)))) \subseteq Elems(ordered)
        /\ IsFiniteSet(Elems(SubSeq(ordered, 1, Min(k, Len(ordered)))))
        /\ Cardinality(Elems(SubSeq(ordered, 1, Min(k, Len(ordered))))) = Min(k, Len(ordered))
    BY <1>2, <1>5, DistinctPrefixCard
  <1>7. TakeBlocks(set, k) = Elems(SubSeq(ordered, 1, Min(k, Len(ordered))))
    BY ONLY Isa DEF TakeBlocks, ordered, T
  <1> QED BY <1>4, <1>6, <1>7

-----------------------------------------------------------------------------
(* First-order `HeldActive`, `PlacedSum`, and `YieldingUnits` lemmas.      *)

LEMMA SumSeqEq ==
  ASSUME NEW S, NEW q \in Seq(S), NEW F1(_), NEW F2(_),
         \A x \in Elems(q) : F1(x) = F2(x)
  PROVE  SumSeq(q, F1) = SumSeq(q, F2)
  <1> DEFINE P(s) == (\A x \in Elems(s) : F1(x) = F2(x)) => SumSeq(s, F1) = SumSeq(s, F2)
  <1>1. P(<<>>) BY ONLY SumSeqEmpty, Isa DEF P
  <1>2. \A s \in Seq(S), e \in S : P(s) => P(Append(s, e))
    <2> SUFFICES ASSUME NEW s \in Seq(S), NEW e \in S, P(s),
                        \A x \in Elems(Append(s, e)) : F1(x) = F2(x)
                 PROVE  SumSeq(Append(s, e), F1) = SumSeq(Append(s, e), F2)
      BY DEF P
    <2>1. Elems(Append(s, e)) = Elems(s) \cup {e} BY ElemsAppend
    <2>2. SumSeq(s, F1) = SumSeq(s, F2) /\ F1(e) = F2(e) BY <2>1 DEF P
    <2>3. SumSeq(Append(s, e), F1) = SumSeq(s, F1) + F1(e)
          /\ SumSeq(Append(s, e), F2) = SumSeq(s, F2) + F2(e)
      BY ONLY s \in Seq(S), e \in S, SumSeqAppend, Isa
    <2> QED BY <2>2, <2>3
  <1>3. HIDE DEF P
  <1>4. \A s \in Seq(S) : P(s) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1> QED BY <1>4 DEF P

LEMMA SumSeqPointUpdate ==
  ASSUME NEW S, NEW q \in Seq(S), DistinctSeq(q), NEW r0 \in Elems(q),
         NEW F1(_), NEW F2(_),
         \A x \in S : F1(x) \in Nat,
         \A x \in S : F2(x) \in Nat,
         \A x \in Elems(q) : x # r0 => F1(x) = F2(x)
  PROVE  SumSeq(q, F2) + F1(r0) = SumSeq(q, F1) + F2(r0)
  <1> DEFINE P(s) == (DistinctSeq(s) /\ r0 \in Elems(s) /\ \A x \in Elems(s) : x # r0 => F1(x) = F2(x))
                     => SumSeq(s, F2) + F1(r0) = SumSeq(s, F1) + F2(r0)
  <1>1. P(<<>>) BY ElemsEmpty DEF P
  <1>2. \A s \in Seq(S), e \in S : P(s) => P(Append(s, e))
    <2> SUFFICES ASSUME NEW s \in Seq(S), NEW e \in S, P(s),
                        DistinctSeq(Append(s, e)), r0 \in Elems(Append(s, e)),
                        \A x \in Elems(Append(s, e)) : x # r0 => F1(x) = F2(x)
                 PROVE  SumSeq(Append(s, e), F2) + F1(r0) = SumSeq(Append(s, e), F1) + F2(r0)
      BY DEF P
    <2>1. Len(s) \in Nat /\ Len(Append(s, e)) = Len(s) + 1
          /\ (\A i \in 1..Len(s) : Append(s, e)[i] = s[i])
          /\ Append(s, e)[Len(s) + 1] = e
          /\ Elems(Append(s, e)) = Elems(s) \cup {e}
      BY LenProperties, AppendProperties, ElemsAppend
    <2>2. DistinctSeq(s) /\ e \notin Elems(s)
      <3>1. DistinctSeq(s) BY <2>1, DistinctSeq(Append(s, e)) DEF DistinctSeq
      <3>2. e \notin Elems(s)
        <4> SUFFICES ASSUME e \in Elems(s) PROVE FALSE OBVIOUS
        <4>1. PICK i \in 1..Len(s) : s[i] = e BY e \in Elems(s) DEF Elems
        <4>2. i \in 1..Len(Append(s, e)) /\ Len(s) + 1 \in 1..Len(Append(s, e))
              /\ i # Len(s) + 1 /\ Append(s, e)[i] = Append(s, e)[Len(s) + 1]
          BY <2>1, <4>1
        <4> QED BY <4>2, DistinctSeq(Append(s, e)) DEF DistinctSeq
      <3> QED BY <3>1, <3>2
    <2>3a. SumSeq(Append(s, e), F1) = SumSeq(s, F1) + F1(e)
      BY ONLY s \in Seq(S), e \in S, SumSeqAppend, Isa
    <2>3b. SumSeq(Append(s, e), F2) = SumSeq(s, F2) + F2(e)
      BY ONLY s \in Seq(S), e \in S, SumSeqAppend, Isa
    <2>3c. SumSeq(s, F1) \in Nat
      BY ONLY s \in Seq(S), \A x \in S : F1(x) \in Nat, SumSeqNat, Isa
    <2>3d. SumSeq(s, F2) \in Nat
      BY ONLY s \in Seq(S), \A x \in S : F2(x) \in Nat, SumSeqNat, Isa
    <2>3e. F1(r0) \in Nat /\ F2(r0) \in Nat /\ F1(e) \in Nat /\ F2(e) \in Nat
      <3>1. r0 \in S BY ElemsSubset
      <3> QED BY <3>1, e \in S, \A x \in S : F1(x) \in Nat, \A x \in S : F2(x) \in Nat
    <2>4. CASE e = r0
      <3>1. \A x \in Elems(s) : F1(x) = F2(x) BY <2>1, <2>2, <2>4
      <3>2. SumSeq(s, F1) = SumSeq(s, F2) BY <3>1, SumSeqEq
      <3> QED BY <2>3a, <2>3b, <2>3c, <2>3d, <2>3e, <2>4, <3>2
    <2>5. CASE e # r0
      <3>1. r0 \in Elems(s) /\ F1(e) = F2(e) /\ \A x \in Elems(s) : x # r0 => F1(x) = F2(x)
        BY <2>1, <2>5
      <3>2. SumSeq(s, F2) + F1(r0) = SumSeq(s, F1) + F2(r0) BY <2>2, <3>1 DEF P
      <3> QED BY <2>3a, <2>3b, <2>3c, <2>3d, <2>3e, <3>1, <3>2
    <2> QED BY <2>4, <2>5
  <1>3. HIDE DEF P
  <1>4. \A s \in Seq(S) : P(s) BY ONLY <1>1, <1>2, SequencesInductionAppend, Isa
  <1> QED BY <1>4 DEF P

LEMMA HeldAllNat == SumReqs(LAMBDA r : TRUE, LAMBDA r : Held[r]) \in Nat
  <1> DEFINE G(r) == IF TRUE THEN Held[r] ELSE 0
  <1>1. Order \in Seq(Reqs) /\ \A r \in Reqs : G(r) \in Nat
    BY ReliefAssumptions DEF Sizes, G
  <1>2. SumSeq(Order, G) \in Nat
    <2>1. HIDE DEF G
    <2> QED BY ONLY <1>1, SumSeqNat, Isa
  <1> QED BY ONLY <1>2, Isa DEF SumReqs, G

LEMMA HeldActiveNat ==
  ASSUME NEW sMap \in [Reqs -> States]
  PROVE  HeldActive(sMap) \in Nat
  <1> DEFINE G(u) == IF sMap[u] \in ActiveStates THEN Held[u] ELSE 0
  <1>1. Order \in Seq(Reqs) /\ \A u \in Reqs : G(u) \in Nat
    BY ReliefAssumptions DEF Sizes, G
  <1>2. SumSeq(Order, G) \in Nat
    <2>1. HIDE DEF G
    <2> QED BY ONLY <1>1, SumSeqNat, Isa
  <1> QED BY ONLY <1>2, Isa DEF HeldActive, SumReqs, G

LEMMA PlacedSumNat ==
  ASSUME NEW sMap \in [Reqs -> States]
  PROVE  PlacedSum(sMap) \in Nat
  <1> DEFINE G(u) == IF sMap[u] = "placed" THEN Held[u] + Lack[u] ELSE 0
  <1>1. Order \in Seq(Reqs) /\ \A u \in Reqs : G(u) \in Nat
    BY ReliefAssumptions DEF Sizes, G
  <1>2. SumSeq(Order, G) \in Nat
    <2>1. HIDE DEF G
    <2> QED BY ONLY <1>1, SumSeqNat, Isa
  <1> QED BY ONLY <1>2, Isa DEF PlacedSum, SumReqs, G

LEMMA YieldingUnitsNat ==
  ASSUME st \in [Reqs -> States]
  PROVE  YieldingUnits \in Nat
  <1> DEFINE G(u) == IF st[u] = "yield" THEN Held[u] ELSE 0
  <1>1. Order \in Seq(Reqs) /\ \A u \in Reqs : G(u) \in Nat
    BY ReliefAssumptions DEF Sizes, G
  <1>2. SumSeq(Order, G) \in Nat
    <2>1. HIDE DEF G
    <2> QED BY ONLY <1>1, SumSeqNat, Isa
  <1> QED BY ONLY <1>2, Isa DEF YieldingUnits, SumReqs, G

LEMMA HeldActiveUpdate ==
  ASSUME NEW sMap \in [Reqs -> States], NEW r0 \in Reqs, NEW v0 \in States
  PROVE  HeldActive([sMap EXCEPT ![r0] = v0]) + (IF sMap[r0] \in ActiveStates THEN Held[r0] ELSE 0)
         = HeldActive(sMap) + (IF v0 \in ActiveStates THEN Held[r0] ELSE 0)
  <1> DEFINE s2 == [sMap EXCEPT ![r0] = v0]
             G1(u) == IF sMap[u] \in ActiveStates THEN Held[u] ELSE 0
             G2(u) == IF s2[u] \in ActiveStates THEN Held[u] ELSE 0
  <1>1. Order \in Seq(Reqs) /\ DistinctSeq(Order) /\ r0 \in Elems(Order)
    BY ReliefAssumptions DEF Sizes, Reqs
  <1>2. \A u \in Reqs : G1(u) \in Nat BY ReliefAssumptions DEF Sizes, G1
  <1>3. \A u \in Reqs : G2(u) \in Nat BY ReliefAssumptions DEF Sizes, G2
  <1>4. \A u \in Elems(Order) : u # r0 => G1(u) = G2(u) BY DEF Reqs, s2, G1, G2
  <1>5. SumSeq(Order, G2) + G1(r0) = SumSeq(Order, G1) + G2(r0)
    <2>1. HIDE DEF G1, G2
    <2> QED BY ONLY <1>1, <1>2, <1>3, <1>4, SumSeqPointUpdate, Isa
  <1>6. G2(r0) = (IF v0 \in ActiveStates THEN Held[r0] ELSE 0)
    BY DEF s2, G2
  <1>7. SumSeq(Order, G1) = HeldActive(sMap) /\ SumSeq(Order, G2) = HeldActive(s2)
    BY ONLY Isa DEF HeldActive, SumReqs, G1, G2
  <1> QED BY <1>5, <1>6, <1>7 DEF G1, s2

LEMMA PlacedSumUpdate ==
  ASSUME NEW sMap \in [Reqs -> States], NEW r0 \in Reqs, NEW v0 \in States
  PROVE  PlacedSum([sMap EXCEPT ![r0] = v0]) + (IF sMap[r0] = "placed" THEN Held[r0] + Lack[r0] ELSE 0)
         = PlacedSum(sMap) + (IF v0 = "placed" THEN Held[r0] + Lack[r0] ELSE 0)
  <1> DEFINE s2 == [sMap EXCEPT ![r0] = v0]
             G1(u) == IF sMap[u] = "placed" THEN Held[u] + Lack[u] ELSE 0
             G2(u) == IF s2[u] = "placed" THEN Held[u] + Lack[u] ELSE 0
  <1>1. Order \in Seq(Reqs) /\ DistinctSeq(Order) /\ r0 \in Elems(Order)
    BY ReliefAssumptions DEF Sizes, Reqs
  <1>2. \A u \in Reqs : G1(u) \in Nat BY ReliefAssumptions DEF Sizes, G1
  <1>3. \A u \in Reqs : G2(u) \in Nat BY ReliefAssumptions DEF Sizes, G2
  <1>4. \A u \in Elems(Order) : u # r0 => G1(u) = G2(u) BY DEF Reqs, s2, G1, G2
  <1>5. SumSeq(Order, G2) + G1(r0) = SumSeq(Order, G1) + G2(r0)
    <2>1. HIDE DEF G1, G2
    <2> QED BY ONLY <1>1, <1>2, <1>3, <1>4, SumSeqPointUpdate, Isa
  <1>6. G2(r0) = (IF v0 = "placed" THEN Held[r0] + Lack[r0] ELSE 0)
    BY DEF s2, G2
  <1>7. SumSeq(Order, G1) = PlacedSum(sMap) /\ SumSeq(Order, G2) = PlacedSum(s2)
    BY ONLY Isa DEF PlacedSum, SumReqs, G1, G2
  <1> QED BY <1>5, <1>6, <1>7 DEF G1, s2

LEMMA UnitsConservedFrom ==
  ASSUME free + Cardinality(cached) + HeldActive(st) + PlacedSum(st) = Units
  PROVE  UnitsConserved
  BY ONLY free + Cardinality(cached) + HeldActive(st) + PlacedSum(st) = Units,
          Isa DEF UnitsConserved, HeldActive, PlacedSum, ActiveStates

LEMMA UnitsConservedTo ==
  ASSUME UnitsConserved
  PROVE  free + Cardinality(cached) + HeldActive(st) + PlacedSum(st) = Units
  BY ONLY UnitsConserved, Isa DEF UnitsConserved, HeldActive, PlacedSum, ActiveStates

LEMMA UnitsConservedPrimeFrom ==
  ASSUME free' + Cardinality(cached') + HeldActive(st') + PlacedSum(st') = Units
  PROVE  UnitsConserved'
  BY ONLY free' + Cardinality(cached') + HeldActive(st') + PlacedSum(st') = Units,
          Isa DEF UnitsConserved, HeldActive, PlacedSum, ActiveStates, SumReqs, SumSeq, Fold

LEMMA PlacedSumInitZero ==
  PlacedSum([r \in Reqs |-> "run"]) = 0
  <1> DEFINE s0 == [r \in Reqs |-> "run"]
             G(u) == IF s0[u] = "placed" THEN Held[u] + Lack[u] ELSE 0
             Z(u) == 0
  <1>1. Order \in Seq(Reqs) /\ \A u \in Elems(Order) : G(u) = Z(u)
    BY ReliefAssumptions DEF Sizes, Reqs, s0, G, Z
  <1>2. SumSeq(Order, G) = SumSeq(Order, Z) BY <1>1, SumSeqEq
  <1>3. \A s \in Seq(Reqs) : SumSeq(s, Z) = 0
    <2> DEFINE P(s) == SumSeq(s, Z) = 0
    <2>1. P(<<>>) BY ONLY SumSeqEmpty, Isa DEF P
    <2>2. \A s \in Seq(Reqs), e \in Reqs : P(s) => P(Append(s, e))
      <3> SUFFICES ASSUME NEW s \in Seq(Reqs), NEW e \in Reqs, P(s)
                   PROVE  SumSeq(Append(s, e), Z) = 0 BY DEF P
      <3>1. SumSeq(Append(s, e), Z) = SumSeq(s, Z) + Z(e) BY ONLY s \in Seq(Reqs), e \in Reqs, SumSeqAppend, Isa
      <3> QED BY <3>1, P(s) DEF P, Z
    <2>3. HIDE DEF P
    <2>4. \A s \in Seq(Reqs) : P(s) BY ONLY <2>1, <2>2, SequencesInductionAppend, Isa
    <2> QED BY <2>4 DEF P
  <1>4. SumSeq(Order, G) = PlacedSum(s0) BY ONLY Isa DEF PlacedSum, SumReqs, G
  <1> QED BY <1>1, <1>2, <1>3, <1>4 DEF s0

-----------------------------------------------------------------------------
(* Initiation: `Init => ReliefIndInv`.                                     *)

THEOREM ReliefInitInv == Init => ReliefIndInv
  <1> SUFFICES ASSUME Init PROVE ReliefIndInv OBVIOUS
  <1> USE ReliefAssumptions DEF Init, Design, Sizes
  <1>1. SumReqs(LAMBDA r : TRUE, LAMBDA r : Held[r]) \in Nat /\ Cardinality(Blocks) \in Nat
    BY CardSub, HeldAllNat
  <1>2. free \in 0..Units /\ st \in [Reqs -> States]
    BY <1>1 DEF States
  <1>3. TypeOK
    BY <1>2, EmptySeq DEF TypeOK, AllReqs, States
  <1>4. NoFalsePreempt /\ CreditConservative /\ EvictChunked /\ NoDupEvict
    BY EmptySeq DEF NoFalsePreempt, CreditConservative, EvictChunked, NoDupEvict
  <1>5. UnitsConserved
    <2>1. HeldActive(st) = SumReqs(LAMBDA r : TRUE, LAMBDA r : Held[r])
      <3> DEFINE G1(r) == IF st[r] \in ActiveStates THEN Held[r] ELSE 0
                 G2(r) == IF TRUE THEN Held[r] ELSE 0
      <3>1. \A r \in Elems(Order) : G1(r) = G2(r) BY DEF Reqs, ActiveStates, G1, G2
      <3>2. SumSeq(Order, G1) = SumSeq(Order, G2) BY <3>1, SumSeqEq
      <3> QED BY ONLY <3>2, Isa DEF HeldActive, SumReqs, G1, G2
    <2>2. PlacedSum(st) = 0 BY PlacedSumInitZero
    <2>3. free + Cardinality(cached) + HeldActive(st) + PlacedSum(st) = Units
      BY <1>1, <2>1, <2>2
    <2> QED BY <2>3, UnitsConservedFrom
  <1>6. QueueInv /\ CreditMatchInv
    BY EmptySeq DEF QueueInv, CreditMatchInv
  <1> QED BY <1>3, <1>4, <1>5, <1>6 DEF ReliefIndInv, Safety

-----------------------------------------------------------------------------
(* Preservation of `ReliefIndInv` by every action of `Next`.               *)

LEMMA BatchSteps ==
  ASSUME ReliefIndInv, \E r \in Reqs : StartBatch(r) \/ EndBatch(r)
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>1. PICK r \in Reqs : StartBatch(r) \/ EndBatch(r) OBVIOUS
  <1>2. /\ inflight' \in [Reqs -> BOOLEAN] /\ batched' \subseteq Reqs
        /\ UNCHANGED <<free, cached, unheld, pendingEvicts, sq, shortAns, st, credited,
                       totalFreed, totalRelieved, claimedSinceDrain,
                       falsePreempt, creditHits, multiChunk, yieldPreempts>>
    BY <1>1 DEF StartBatch, EndBatch, TypeOK
  <1>3. UnitsConserved'
    BY <1>2, UnitsConservedTo, UnitsConservedPrimeFrom
  <1>4. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict'
        /\ QueueInv' /\ CreditMatchInv'
    BY <1>2 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked,
                NoDupEvict, QueueInv, CreditMatchInv
  <1> QED BY <1>3, <1>4

LEMMA SubmitOrRetryStep ==
  ASSUME ReliefIndInv, \E r \in Reqs : SubmitGrow(r) \/ Retry(r)
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>1. PICK r \in Reqs : SubmitGrow(r) \/ Retry(r) OBVIOUS
  <1>2. /\ pendingEvicts = {} /\ sq' = Append(sq, GrowReq(r))
        /\ st[r] \in {"run", "short"}
        /\ st' = [st EXCEPT ![r] = "grow"]
        /\ credited' = [credited EXCEPT ![r] = 0]
        /\ UNCHANGED <<free, cached, unheld, pendingEvicts, shortAns, inflight, batched,
                       totalFreed, totalRelieved, claimedSinceDrain,
                       falsePreempt, creditHits, multiChunk, yieldPreempts>>
    BY <1>1 DEF SubmitGrow, Retry, NoReliefInFlight
  <1>3. /\ GrowReq(r) \in AllReqs /\ GrowReq(r).t = "grow" /\ GrowReq(r).r = r
        /\ ReliefUnit(GrowReq(r)) = 0
        /\ sq' \in Seq(AllReqs) /\ Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
        /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i])
        /\ sq'[Len(sq) + 1] = GrowReq(r)
    BY <1>2, AppendProperties, LenProperties DEF TypeOK, AllReqs, GrowReq, ReliefUnit
  <1>4. TypeOK' /\ NoFalsePreempt' /\ EvictChunked' /\ NoDupEvict' /\ CreditConservative'
    BY <1>2, <1>3 DEF TypeOK, NoFalsePreempt, EvictChunked, NoDupEvict, CreditConservative
  <1>5. UnitsConserved'
    <2>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] /\ "grow" \in States
      BY <1>2 DEF TypeOK, States
    <2>2. HeldActive(st') = HeldActive(st) /\ PlacedSum(st') = PlacedSum(st)
      BY <1>2, <2>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
    <2> QED BY <1>2, <2>2, UnitsConservedTo, UnitsConservedPrimeFrom
  <1>6. QueueInv'
    <2>1. (~\E i \in 1..Len(sq) : sq[i].t = "grow" /\ sq[i].r = r) /\ r \notin shortAns
      BY <1>2 DEF QueueInv
    <2>2. \A i \in 1..Len(sq') : sq'[i].t = "release" => st'[sq'[i].r] = "releasing"
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "release" PROVE st'[sq'[i].r] = "releasing" OBVIOUS
      <3>1. i \in 1..Len(sq) /\ sq'[i] = sq[i] /\ sq[i].r \in Reqs /\ st[sq[i].r] = "releasing"
        BY <1>3, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
      <3> QED BY <1>2, <3>1 DEF TypeOK
    <2>3. \A i, j \in 1..Len(sq') :
             i # j /\ sq'[i].t = "release" /\ sq'[j].t = "release" => sq'[i].r # sq'[j].r
      BY <1>3 DEF QueueInv
    <2>4. \A i, j \in 1..Len(sq') :
             i # j /\ sq'[i].t = "grow" /\ sq'[j].t = "grow" => sq'[i].r # sq'[j].r
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), NEW j \in 1..Len(sq'), i # j,
                          sq'[i].t = "grow", sq'[j].t = "grow"
                   PROVE  sq'[i].r # sq'[j].r OBVIOUS
      <3>1. CASE i <= Len(sq) /\ j <= Len(sq) BY <1>3, <3>1 DEF QueueInv
      <3>2. CASE i <= Len(sq) /\ j = Len(sq) + 1 BY <1>3, <2>1, <3>2
      <3>3. CASE j <= Len(sq) /\ i = Len(sq) + 1 BY <1>3, <2>1, <3>3
      <3> QED BY <1>3, <3>1, <3>2, <3>3
    <2>5. \A u \in Reqs :
             st'[u] \in {"run", "short", "placed", "preempted", "done"} =>
                ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
      <3> SUFFICES ASSUME NEW u \in Reqs, st'[u] \in {"run", "short", "placed", "preempted", "done"}
                   PROVE  ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u OBVIOUS
      <3>1. u # r /\ st[u] \in {"run", "short", "placed", "preempted", "done"} BY <1>2 DEF TypeOK
      <3> QED BY <1>3, <3>1 DEF QueueInv
    <2>6. \A u \in Reqs :
             st'[u] = "releasing" =>
                \E k \in 1..Len(sq') :
                   /\ sq'[k].t = "release" /\ sq'[k].r = u
                   /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u)
      <3> SUFFICES ASSUME NEW u \in Reqs, st'[u] = "releasing" PROVE
             \E k \in 1..Len(sq') :
                /\ sq'[k].t = "release" /\ sq'[k].r = u
                /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u) OBVIOUS
      <3>1. u # r /\ st[u] = "releasing" BY <1>2 DEF TypeOK
      <3>2. PICK k \in 1..Len(sq) :
               sq[k].t = "release" /\ sq[k].r = u
               /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
        BY <3>1 DEF QueueInv
      <3> QED BY <1>3, <3>1, <3>2
    <2>7. \A u \in shortAns' : st'[u] = "grow" /\ ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
      BY <1>2, <1>3, <2>1 DEF TypeOK, QueueInv
    <2> QED BY <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF QueueInv
  <1>7. CreditMatchInv'
    <2>1. SqReliefUnits(sq') = SqReliefUnits(sq)
      <3>1. SqReliefUnits(sq) \in Nat BY SqReliefNat DEF TypeOK
      <3> QED BY <1>2, <1>3, <3>1, SqReliefAppend DEF TypeOK
    <2>2. \A u \in shortAns' :
             credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
      <3>1. r \notin shortAns BY <1>2 DEF QueueInv
      <3> QED BY <1>2, <2>1, <3>1 DEF TypeOK, CreditMatchInv
    <2>3. \A i \in 1..Len(sq') :
             sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                credited'[sq'[i].r] + claimedSinceDrain'
                  >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "grow", st'[sq'[i].r] = "grow"
                   PROVE  credited'[sq'[i].r] + claimedSinceDrain'
                            >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
        OBVIOUS
      <3>1. CASE i = Len(sq) + 1
        <4>1. SubSeq(sq', i + 1, Len(sq')) = <<>> BY <1>3, <3>1, SubSeqProp
        <4>2. Cardinality(pendingEvicts') = 0 BY <1>2, FS_EmptySet
        <4> QED BY <1>2, <1>3, <3>1, <4>1, <4>2, SqReliefEmpty DEF TypeOK
      <3>2. CASE i \in 1..Len(sq)
        <4>1. sq'[i] = sq[i] /\ sq[i].r \in Reqs /\ sq[i].r # r
          BY <1>2, <1>3, <3>2, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
        <4>2. st[sq[i].r] = "grow" /\ credited'[sq[i].r] = credited[sq[i].r]
          BY <1>2, <4>1 DEF TypeOK
        <4>3. SubSeq(sq', i + 1, Len(sq')) = Append(SubSeq(sq, i + 1, Len(sq)), GrowReq(r))
          BY <1>2, <1>3, <3>2, SubSeqAppendTail DEF TypeOK
        <4>4. SubSeq(sq, i + 1, Len(sq)) \in Seq(AllReqs)
          BY <1>3, <3>2, SubSeqProp DEF TypeOK
        <4>5. SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) = SqReliefUnits(SubSeq(sq, i + 1, Len(sq)))
          BY <1>3, <4>3, <4>4, SqReliefAppend, SqReliefNat
        <4> QED BY <1>2, <3>2, <4>1, <4>2, <4>5 DEF CreditMatchInv
      <3> QED BY <1>3, <3>1, <3>2
    <2> QED BY <2>2, <2>3 DEF CreditMatchInv
  <1> QED BY <1>4, <1>5, <1>6, <1>7

LEMMA FinishPlacedStep ==
  ASSUME ReliefIndInv, \E r \in Reqs : FinishPlaced(r)
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>1. PICK r \in Reqs : FinishPlaced(r) OBVIOUS
  <1>2. /\ st[r] = "placed" /\ st' = [st EXCEPT ![r] = "done"] /\ free' = free + Held[r] + Lack[r]
        /\ UNCHANGED <<cached, unheld, pendingEvicts, sq, shortAns, inflight, batched, credited,
                       totalFreed, totalRelieved, claimedSinceDrain,
                       falsePreempt, creditHits, multiChunk, yieldPreempts>>
    BY <1>1 DEF FinishPlaced
  <1>3. UnitsConserved' /\ free' \in 0..Units
    <2>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] /\ "done" \in States
      BY <1>2 DEF TypeOK, States
    <2>2. HeldActive(st') = HeldActive(st)
          /\ PlacedSum(st') + (Held[r] + Lack[r]) = PlacedSum(st)
      BY <1>2, <2>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
    <2>3. Cardinality(cached) \in Nat /\ HeldActive(st') \in Nat /\ PlacedSum(st') \in Nat
      BY <2>1, CardSub, HeldActiveNat, PlacedSumNat DEF TypeOK
    <2>4. free' + Cardinality(cached') + HeldActive(st') + PlacedSum(st') = Units
          /\ free' \in 0..Units
      BY <1>2, <2>2, <2>3, UnitsConservedTo DEF TypeOK
    <2> QED BY <2>4, UnitsConservedPrimeFrom
  <1>4. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict'
    BY <1>2, <1>3 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked, NoDupEvict
  <1>5. QueueInv' /\ CreditMatchInv'
    <2>1. \A i \in 1..Len(sq) : sq[i].t = "release" => st'[sq[i].r] = "releasing"
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq), sq[i].t = "release" PROVE st'[sq[i].r] = "releasing" OBVIOUS
      <3>1. sq[i].r \in Reqs /\ st[sq[i].r] = "releasing"
        BY AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
      <3> QED BY <1>2, <3>1 DEF TypeOK
    <2>2. \A i \in 1..Len(sq) : sq[i].t = "grow" /\ st'[sq[i].r] = "grow" => st[sq[i].r] = "grow"
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq), sq[i].t = "grow", st'[sq[i].r] = "grow"
                   PROVE  st[sq[i].r] = "grow" OBVIOUS
      <3>1. sq[i].r \in Reqs BY AllReqsTag, ElementOfSeq DEF TypeOK
      <3> QED BY <1>2, <3>1 DEF TypeOK
    <2> QED BY <1>2, <2>1, <2>2 DEF TypeOK, QueueInv, CreditMatchInv
  <1> QED BY <1>3, <1>4, <1>5

LEMMA ReadmitStep ==
  ASSUME ReliefIndInv, \E r \in Reqs : Readmit(r)
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>1. PICK r \in Reqs : Readmit(r) OBVIOUS
  <1>2. /\ st[r] = "preempted" /\ free >= Held[r] + Lack[r]
        /\ st' = [st EXCEPT ![r] = "run"] /\ free' = free - Held[r]
        /\ UNCHANGED <<cached, unheld, pendingEvicts, sq, shortAns, inflight, batched, credited,
                       totalFreed, totalRelieved, claimedSinceDrain,
                       falsePreempt, creditHits, multiChunk, yieldPreempts>>
    BY <1>1 DEF Readmit
  <1>3. UnitsConserved'
    <2>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] /\ "run" \in States
      BY <1>2 DEF TypeOK, States
    <2>2. HeldActive(st') = HeldActive(st) + Held[r] /\ PlacedSum(st') = PlacedSum(st)
      BY <1>2, <2>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
    <2>3. Cardinality(cached) \in Nat /\ HeldActive(st) \in Nat /\ PlacedSum(st) \in Nat
      BY <2>1, CardSub, HeldActiveNat, PlacedSumNat DEF TypeOK
    <2>4. free' + Cardinality(cached') + HeldActive(st') + PlacedSum(st') = Units
      BY <1>2, <2>2, <2>3, UnitsConservedTo DEF TypeOK
    <2> QED BY <2>4, UnitsConservedPrimeFrom
  <1>4. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict'
    BY <1>2 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked, NoDupEvict
  <1>5. QueueInv' /\ CreditMatchInv'
    <2>1. \A i \in 1..Len(sq) : sq[i].t = "release" => st'[sq[i].r] = "releasing"
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq), sq[i].t = "release" PROVE st'[sq[i].r] = "releasing" OBVIOUS
      <3>1. sq[i].r \in Reqs /\ st[sq[i].r] = "releasing"
        BY AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
      <3> QED BY <1>2, <3>1 DEF TypeOK
    <2>2. \A i \in 1..Len(sq) : sq[i].t = "grow" /\ st'[sq[i].r] = "grow" => st[sq[i].r] = "grow"
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq), sq[i].t = "grow", st'[sq[i].r] = "grow"
                   PROVE  st[sq[i].r] = "grow" OBVIOUS
      <3>1. sq[i].r \in Reqs BY AllReqsTag, ElementOfSeq DEF TypeOK
      <3> QED BY <1>2, <3>1 DEF TypeOK
    <2> QED BY <1>2, <2>1, <2>2 DEF TypeOK, QueueInv, CreditMatchInv
  <1> QED BY <1>3, <1>4, <1>5

LEMMA FlushEvictStep ==
  ASSUME ReliefIndInv, FlushEvict
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1> DEFINE size == Min(Cardinality(pendingEvicts), EvictChunk)
             chunk == TakeBlocks(pendingEvicts, size)
             rest == pendingEvicts \ chunk
             eq == EvictReq(chunk)
  <1>0. ~On("OversizeEvict") BY DEF On
  <1>1. /\ pendingEvicts # {}
        /\ pendingEvicts' = rest
        /\ sq' = Append(sq, eq)
        /\ multiChunk' = (multiChunk \/ rest # {})
        /\ UNCHANGED <<free, cached, unheld, shortAns, st, inflight, batched, credited,
                       totalFreed, totalRelieved, claimedSinceDrain,
                       falsePreempt, creditHits, yieldPreempts>>
    BY <1>0, FlushEvict DEF FlushEvict
  <1>2. /\ Cardinality(pendingEvicts) \in Nat /\ Cardinality(pendingEvicts) >= 1
        /\ size \in Nat /\ size >= 1 /\ size <= EvictChunk /\ size <= Cardinality(pendingEvicts)
    <2>1. IsFiniteSet(pendingEvicts) /\ Cardinality(pendingEvicts) \in Nat BY CardSub DEF TypeOK
    <2>2. Cardinality(pendingEvicts) # 0 BY <1>1, <2>1, FS_EmptySet
    <2> QED BY <2>1, <2>2 DEF size, Min
  <1>3. /\ chunk \subseteq pendingEvicts /\ chunk \subseteq Blocks
        /\ Cardinality(chunk) = size
        /\ Cardinality(rest) + Cardinality(chunk) = Cardinality(pendingEvicts)
        /\ eq \in AllReqs /\ eq.t = "evict" /\ eq.keys = chunk /\ ReliefUnit(eq) = Cardinality(chunk)
    <2>1. pendingEvicts \subseteq Blocks BY DEF TypeOK
    <2>2. chunk \subseteq pendingEvicts /\ Cardinality(chunk) = Min(size, Cardinality(pendingEvicts))
      BY <1>2, <2>1, TakeBlocksProp DEF chunk
    <2>3. Min(size, Cardinality(pendingEvicts)) = size BY <1>2 DEF Min
    <2>4. Cardinality(rest) + Cardinality(chunk) = Cardinality(pendingEvicts)
      BY <2>1, <2>2, CardDiffSubset DEF rest
    <2> QED BY <2>1, <2>2, <2>3, <2>4 DEF eq, EvictReq, AllReqs, ReliefUnit
  <1>4. sq' \in Seq(AllReqs) /\ Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
        /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i]) /\ sq'[Len(sq) + 1] = eq
    BY <1>1, <1>3, AppendProperties, LenProperties DEF TypeOK
  <1>5. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ UnitsConserved' /\ QueueInv'
    <2>2. UnitsConserved' BY <1>1, UnitsConservedTo, UnitsConservedPrimeFrom
    <2>3. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked'
      BY <1>1, <1>2, <1>3, <1>4 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked
    <2>4. QueueInv' BY <1>1, <1>3, <1>4 DEF QueueInv
    <2> QED BY <2>2, <2>3, <2>4
  <1>6. NoDupEvict'
    <2>1. \A i \in 1..Len(sq) : sq[i].t = "evict" => sq[i].keys \cap chunk = {}
      BY <1>3 DEF NoDupEvict
    <2>2. \A i, j \in 1..Len(sq') :
             i # j /\ sq'[i].t = "evict" /\ sq'[j].t = "evict" => sq'[i].keys \cap sq'[j].keys = {}
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), NEW j \in 1..Len(sq'), i # j,
                          sq'[i].t = "evict", sq'[j].t = "evict"
                   PROVE  sq'[i].keys \cap sq'[j].keys = {} OBVIOUS
      <3>1. CASE i <= Len(sq) /\ j <= Len(sq) BY <1>4, <3>1 DEF NoDupEvict
      <3>2. CASE i <= Len(sq) /\ j = Len(sq) + 1 BY <1>3, <1>4, <2>1, <3>2
      <3>3. CASE j <= Len(sq) /\ i = Len(sq) + 1 BY <1>3, <1>4, <2>1, <3>3
      <3> QED BY <1>4, <3>1, <3>2, <3>3
    <2> QED BY <1>1, <1>3, <1>4, <2>2 DEF NoDupEvict
  <1>7. CreditMatchInv'
    <2>1. SqReliefUnits(sq') + Cardinality(pendingEvicts')
          = SqReliefUnits(sq) + Cardinality(pendingEvicts)
      <3>1. SqReliefUnits(sq') = SqReliefUnits(sq) + Cardinality(chunk)
        BY <1>1, <1>3, SqReliefAppend DEF TypeOK
      <3>2. SqReliefUnits(sq) \in Nat /\ Cardinality(rest) \in Nat /\ Cardinality(chunk) \in Nat
        BY <1>3, SqReliefNat, CardSub DEF TypeOK, rest
      <3> QED BY <1>1, <1>3, <3>1, <3>2
    <2>2. \A r \in shortAns' :
             credited'[r] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
      BY <1>1, <2>1 DEF CreditMatchInv
    <2>3. \A i \in 1..Len(sq') :
             sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                credited'[sq'[i].r] + claimedSinceDrain'
                  >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "grow", st'[sq'[i].r] = "grow"
                   PROVE  credited'[sq'[i].r] + claimedSinceDrain'
                            >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
        OBVIOUS
      <3>1. i \in 1..Len(sq) /\ sq'[i] = sq[i] BY <1>3, <1>4
      <3>2. SubSeq(sq', i + 1, Len(sq')) = Append(SubSeq(sq, i + 1, Len(sq)), eq)
        BY <1>1, <1>3, <3>1, SubSeqAppendTail DEF TypeOK
      <3>3. SubSeq(sq, i + 1, Len(sq)) \in Seq(AllReqs)
        BY <1>4, <3>1, SubSeqProp DEF TypeOK
      <3>4. SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
            = SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) + Cardinality(pendingEvicts)
        <4>1. SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) = SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) + Cardinality(chunk)
          BY <1>3, <3>2, <3>3, SqReliefAppend
        <4>2. SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) \in Nat /\ Cardinality(rest) \in Nat /\ Cardinality(chunk) \in Nat
          BY <1>3, <3>3, SqReliefNat, CardSub DEF TypeOK, rest
        <4> QED BY <1>1, <1>3, <4>1, <4>2
      <3> QED BY <1>1, <3>1, <3>4 DEF CreditMatchInv
    <2> QED BY <2>2, <2>3 DEF CreditMatchInv
  <1> QED BY <1>5, <1>6, <1>7

LEMMA PreemptYieldingStep ==
  ASSUME ReliefIndInv, \E v \in Reqs : PreemptYielding(v)
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>1. PICK v \in Reqs : PreemptYielding(v) OBVIOUS
  <1>0. ~On("NoCredit") BY DEF On
  <1> DEFINE rq == ReleaseReq(v)
  <1>2. /\ st[v] = "yield" /\ ~inflight[v]
        /\ st' = [st EXCEPT ![v] = "releasing"]
        /\ sq' = Append(sq, rq)
        /\ credited' = [u \in Reqs |-> IF st[u] = "grow" /\ u # v THEN credited[u] + Held[v] ELSE credited[u]]
        /\ totalFreed' = totalFreed + Held[v]
        /\ yieldPreempts' = yieldPreempts + 1
        /\ UNCHANGED <<free, cached, unheld, pendingEvicts, shortAns, inflight, batched,
                       totalRelieved, claimedSinceDrain, falsePreempt, creditHits, multiChunk>>
    BY <1>0, <1>1 DEF PreemptYielding
  <1>3. /\ rq \in AllReqs /\ rq.t = "release" /\ rq.r = v /\ ReliefUnit(rq) = Held[v]
        /\ sq' \in Seq(AllReqs) /\ Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
        /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i]) /\ sq'[Len(sq) + 1] = rq
    BY <1>2, AppendProperties, LenProperties DEF TypeOK, AllReqs, ReleaseReq, ReliefUnit
  <1>4. TypeOK' /\ NoFalsePreempt' /\ EvictChunked' /\ NoDupEvict' /\ CreditConservative'
    BY <1>2, <1>3 DEF TypeOK, NoFalsePreempt, EvictChunked, NoDupEvict, CreditConservative
  <1>5. UnitsConserved'
    <2>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] /\ "releasing" \in States
      BY <1>2 DEF TypeOK, States
    <2>2. HeldActive(st') = HeldActive(st) /\ PlacedSum(st') = PlacedSum(st)
      BY <1>2, <2>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
    <2> QED BY <1>2, <2>2, UnitsConservedTo, UnitsConservedPrimeFrom
  <1>6. QueueInv'
    <2>1. (~\E i \in 1..Len(sq) : sq[i].t = "release" /\ sq[i].r = v) /\ v \notin shortAns
      BY <1>2 DEF QueueInv
    <2>2. \A i \in 1..Len(sq') : sq'[i].t = "release" => st'[sq'[i].r] = "releasing"
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "release" PROVE st'[sq'[i].r] = "releasing" OBVIOUS
      <3>1. CASE i = Len(sq) + 1 BY <1>2, <1>3, <3>1 DEF TypeOK
      <3>2. CASE i \in 1..Len(sq)
        <4>1. sq'[i] = sq[i] /\ sq[i].r \in Reqs /\ st[sq[i].r] = "releasing"
          BY <1>3, <3>2, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
        <4> QED BY <1>2, <4>1 DEF TypeOK
      <3> QED BY <1>3, <3>1, <3>2
    <2>3. \A i, j \in 1..Len(sq') :
             i # j /\ sq'[i].t = "release" /\ sq'[j].t = "release" => sq'[i].r # sq'[j].r
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), NEW j \in 1..Len(sq'), i # j,
                          sq'[i].t = "release", sq'[j].t = "release"
                   PROVE  sq'[i].r # sq'[j].r OBVIOUS
      <3>1. CASE i <= Len(sq) /\ j <= Len(sq) BY <1>3, <3>1 DEF QueueInv
      <3>2. CASE i <= Len(sq) /\ j = Len(sq) + 1 BY <1>3, <2>1, <3>2
      <3>3. CASE j <= Len(sq) /\ i = Len(sq) + 1 BY <1>3, <2>1, <3>3
      <3> QED BY <1>3, <3>1, <3>2, <3>3
    <2>4. \A i, j \in 1..Len(sq') :
             i # j /\ sq'[i].t = "grow" /\ sq'[j].t = "grow" => sq'[i].r # sq'[j].r
      BY <1>3 DEF QueueInv
    <2>5. \A u \in Reqs :
             st'[u] \in {"run", "short", "placed", "preempted", "done"} =>
                ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
      <3> SUFFICES ASSUME NEW u \in Reqs, st'[u] \in {"run", "short", "placed", "preempted", "done"}
                   PROVE  ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u OBVIOUS
      <3>1. u # v /\ st[u] \in {"run", "short", "placed", "preempted", "done"} BY <1>2 DEF TypeOK
      <3> QED BY <1>3, <3>1 DEF QueueInv
    <2>6. \A u \in Reqs :
             st'[u] = "releasing" =>
                \E k \in 1..Len(sq') :
                   /\ sq'[k].t = "release" /\ sq'[k].r = u
                   /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u)
      <3> SUFFICES ASSUME NEW u \in Reqs, st'[u] = "releasing" PROVE
             \E k \in 1..Len(sq') :
                /\ sq'[k].t = "release" /\ sq'[k].r = u
                /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u) OBVIOUS
      <3>1. CASE u = v
        <4>1. Len(sq) + 1 \in 1..Len(sq') /\ sq'[Len(sq) + 1].t = "release" /\ sq'[Len(sq) + 1].r = v
              /\ \A i \in ((Len(sq) + 1) + 1)..Len(sq') : FALSE
          BY <1>3
        <4> QED BY <3>1, <4>1
      <3>2. CASE u # v
        <4>1. st[u] = "releasing" BY <1>2, <3>2 DEF TypeOK
        <4>2. PICK k \in 1..Len(sq) :
                 sq[k].t = "release" /\ sq[k].r = u
                 /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
          BY <4>1 DEF QueueInv
        <4> QED BY <1>3, <4>2
      <3> QED BY <3>1, <3>2
    <2>7. \A u \in shortAns' : st'[u] = "grow" /\ ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
      BY <1>2, <1>3, <2>1 DEF TypeOK, QueueInv
    <2> QED BY <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF QueueInv
  <1>7. CreditMatchInv'
    <2>1. SqReliefUnits(sq') = SqReliefUnits(sq) + Held[v]
      BY <1>2, <1>3, SqReliefAppend DEF TypeOK
    <2>2. \A r \in shortAns' :
             credited'[r] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW r \in shortAns' PROVE
             credited'[r] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts') OBVIOUS
      <3>1. r \in Reqs /\ st[r] = "grow" /\ r # v BY <1>2 DEF TypeOK, QueueInv
      <3>2. credited'[r] = credited[r] + Held[v] BY <1>2, <3>1
      <3>3. credited[r] \in Nat /\ claimedSinceDrain \in Nat
            /\ SqReliefUnits(sq) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <3>1, SqReliefNat, CardSub DEF TypeOK
      <3> QED BY <1>2, <2>1, <3>2, <3>3 DEF CreditMatchInv
    <2>3. \A i \in 1..Len(sq') :
             sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                credited'[sq'[i].r] + claimedSinceDrain'
                  >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "grow", st'[sq'[i].r] = "grow"
                   PROVE  credited'[sq'[i].r] + claimedSinceDrain'
                            >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
        OBVIOUS
      <3>1. i \in 1..Len(sq) /\ sq'[i] = sq[i] /\ sq[i].r \in Reqs /\ sq[i].r # v /\ st[sq[i].r] = "grow"
        BY <1>2, <1>3, AllReqsTag, ElementOfSeq DEF TypeOK
      <3>2. credited'[sq[i].r] = credited[sq[i].r] + Held[v] BY <1>2, <3>1
      <3>3. SubSeq(sq', i + 1, Len(sq')) = Append(SubSeq(sq, i + 1, Len(sq)), rq)
        BY <1>2, <1>3, <3>1, SubSeqAppendTail DEF TypeOK
      <3>4. SubSeq(sq, i + 1, Len(sq)) \in Seq(AllReqs)
        BY <1>3, <3>1, SubSeqProp DEF TypeOK
      <3>5. SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) = SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) + Held[v]
        BY <1>3, <3>3, <3>4, SqReliefAppend
      <3>6. credited[sq[i].r] \in Nat /\ claimedSinceDrain \in Nat
            /\ SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <3>1, <3>4, SqReliefNat, CardSub DEF TypeOK
      <3> QED BY <1>2, <3>1, <3>2, <3>5, <3>6 DEF CreditMatchInv
    <2> QED BY <2>2, <2>3 DEF CreditMatchInv
  <1> QED BY <1>4, <1>5, <1>6, <1>7

\* Shared credit-update preservation lemma for all four `Relieve*` actions.
LEMMA CreditAdjustPres ==
  ASSUME ReliefIndInv,
         NEW r \in Reqs, NEW st1 \in [Reqs -> States],
         NEW add \in Nat, NEW consumed \in Nat,
         st[r] = "grow",
         \A u \in Reqs : st1[u] = "grow" => st[u] = "grow" /\ u # r
  PROVE  LET c1 == AdjustCredited(st1, r, add, consumed)
             tf1 == totalFreed + add
             tr1 == totalRelieved + Min(SatSub(totalFreed, totalRelieved) + add, consumed)
         IN  /\ c1 \in [Reqs -> Nat]
             /\ tf1 \in Nat /\ tr1 \in Nat /\ tr1 <= tf1
             /\ (\A u \in Reqs : st1[u] # "grow" => c1[u] = 0)
             /\ (\A u \in Reqs : st1[u] = "grow" => c1[u] <= tf1 - tr1)
             /\ (\A u \in Reqs : st1[u] = "grow" =>
                   c1[u] + (claimedSinceDrain + consumed) >= credited[u] + claimedSinceDrain + add)
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>0. ~On("NoCredit") /\ ~On("NoDeduct") BY DEF On
  <1> DEFINE S == SatSub(totalFreed, totalRelieved)
             c1 == AdjustCredited(st1, r, add, consumed)
             tf1 == totalFreed + add
             tr1 == totalRelieved + Min(S + add, consumed)
  <1>1. totalFreed \in Nat /\ totalRelieved \in Nat /\ totalRelieved <= totalFreed
        /\ S = totalFreed - totalRelieved /\ S \in Nat
    BY DEF TypeOK, CreditConservative, SatSub
  <1>2. tf1 \in Nat /\ tr1 \in Nat /\ tr1 <= tf1 /\ tf1 - tr1 = SatSub(S + add, consumed)
    BY <1>1 DEF tf1, tr1, Min, SatSub
  <1>3. c1 \in [Reqs -> Nat] /\ \A u \in Reqs : st1[u] # "grow" => c1[u] = 0
    BY <1>0 DEF c1, AdjustCredited, SatSub, TypeOK
  <1>4. \A u \in Reqs : st1[u] = "grow" => c1[u] <= tf1 - tr1
    <2> SUFFICES ASSUME NEW u \in Reqs, st1[u] = "grow" PROVE c1[u] <= tf1 - tr1 OBVIOUS
    <2>1. st[u] = "grow" /\ u # r /\ credited[u] \in Nat /\ credited[u] <= S
      BY <1>1 DEF TypeOK, CreditConservative
    <2>2. c1[u] = SatSub(credited[u] + add, consumed) BY <1>0, <2>1 DEF c1, AdjustCredited
    <2> QED BY <1>1, <1>2, <2>1, <2>2 DEF SatSub
  <1>5. \A u \in Reqs : st1[u] = "grow" =>
           c1[u] + (claimedSinceDrain + consumed) >= credited[u] + claimedSinceDrain + add
    <2> SUFFICES ASSUME NEW u \in Reqs, st1[u] = "grow" PROVE
           c1[u] + (claimedSinceDrain + consumed) >= credited[u] + claimedSinceDrain + add OBVIOUS
    <2>1. st[u] = "grow" /\ u # r /\ credited[u] \in Nat /\ claimedSinceDrain \in Nat
      BY DEF TypeOK
    <2>2. c1[u] = SatSub(credited[u] + add, consumed) BY <1>0, <2>1 DEF c1, AdjustCredited
    <2> QED BY <2>1, <2>2 DEF SatSub
  <1> QED BY <1>2, <1>3, <1>4, <1>5

LEMMA RelieveNonPreemptSteps ==
  ASSUME ReliefIndInv,
         \E r \in Reqs : RelieveCovered(r) \/ RelieveUnheldEnough(r) \/ RelieveAlone(r)
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>0. ~On("NoCredit") /\ ~On("NoDeduct") /\ ~On("KeepUnheld") BY DEF On
  <1>1. PICK r \in Reqs : RelieveCovered(r) \/ RelieveUnheldEnough(r) \/ RelieveAlone(r) OBVIOUS
  <1> DEFINE freed0 == credited[r] + YieldingUnits
             target == Lack[r] + Reserve
             evNeed == SatSub(target, freed0)
             ev == IF RelieveCovered(r) THEN {} ELSE TakeBlocks(unheld, evNeed)
             evN == Cardinality(ev)
             st1 == [st EXCEPT ![r] = "short"]
  <1>1a. credited[r] \in Nat /\ YieldingUnits \in Nat /\ freed0 \in Nat
    BY YieldingUnitsNat DEF TypeOK, States, freed0
  <1>2. /\ r \in shortAns /\ st[r] = "grow"
        /\ shortAns' = shortAns \ {r}
        /\ st' = st1
        /\ unheld' = unheld \ ev
        /\ pendingEvicts' = pendingEvicts \cup ev
        /\ credited' = AdjustCredited(st1, r, evN, Lack[r])
        /\ totalFreed' = totalFreed + evN
        /\ totalRelieved' = totalRelieved + Min(SatSub(totalFreed, totalRelieved) + evN, Lack[r])
        /\ claimedSinceDrain' = claimedSinceDrain + Lack[r]
        /\ UNCHANGED <<free, cached, sq, inflight, batched, falsePreempt, multiChunk, yieldPreempts>>
        /\ creditHits' \in Nat
    <2>1. CASE RelieveCovered(r)
      <3>1. ev = {} /\ evN = 0 BY <2>1, FS_EmptySet DEF ev, evN
      <3>2. SatSub(totalFreed, totalRelieved) + 0 = SatSub(totalFreed, totalRelieved)
            /\ totalFreed + 0 = totalFreed
        BY DEF TypeOK, SatSub
      <3> QED BY <1>0, <2>1, <3>1, <3>2 DEF RelieveCovered, TypeOK, st1
    <2>2. CASE RelieveUnheldEnough(r)
      <3>1. ~RelieveCovered(r) BY <1>1a, <2>2 DEF RelieveCovered, RelieveUnheldEnough, freed0
      <3> QED BY <1>0, <2>2, <3>1 DEF RelieveUnheldEnough, TypeOK, st1, ev, evN, freed0, target, evNeed
    <2>3. CASE RelieveAlone(r)
      <3>1. ~RelieveCovered(r) BY <1>1a, <2>3 DEF RelieveCovered, RelieveAlone, freed0
      <3> QED BY <1>0, <2>3, <3>1 DEF RelieveAlone, TypeOK, st1, ev, evN, freed0, target, evNeed
    <2> QED BY <1>1, <2>1, <2>2, <2>3
  <1>3. /\ ev \subseteq unheld /\ ev \subseteq Blocks /\ evN \in Nat
        /\ pendingEvicts \cap ev = {}
        /\ Cardinality(pendingEvicts') = Cardinality(pendingEvicts) + evN
    <2>1. ev \subseteq unheld
      <3>1. CASE RelieveCovered(r) BY <3>1 DEF ev
      <3>2. CASE ~RelieveCovered(r)
        <4>1. unheld \subseteq Blocks /\ evNeed \in Nat BY <1>1a DEF TypeOK, evNeed, target, SatSub
        <4> QED BY <3>2, <4>1, TakeBlocksProp DEF ev
      <3> QED BY <3>1, <3>2
    <2>2. ev \subseteq Blocks /\ evN \in Nat /\ pendingEvicts \cap ev = {}
      BY <2>1, CardSub DEF TypeOK, NoDupEvict, evN
    <2>3. Cardinality(pendingEvicts') = Cardinality(pendingEvicts) + evN
      BY <1>2, <2>2, CardDisjointUnion DEF TypeOK, evN
    <2> QED BY <2>1, <2>2, <2>3
  <1>4. /\ credited' \in [Reqs -> Nat] /\ totalFreed' \in Nat /\ totalRelieved' \in Nat
        /\ CreditConservative'
        /\ \A u \in Reqs : st'[u] = "grow" =>
              credited'[u] + claimedSinceDrain' >= credited[u] + claimedSinceDrain + evN
    <2>1. st1 \in [Reqs -> States]
          /\ \A u \in Reqs : st1[u] = "grow" => st[u] = "grow" /\ u # r
      BY <1>2 DEF TypeOK, States, st1
    <2>2. evN \in Nat /\ Lack[r] \in Nat BY <1>3
    <2>3. LET c1 == AdjustCredited(st1, r, evN, Lack[r])
              tf1 == totalFreed + evN
              tr1 == totalRelieved + Min(SatSub(totalFreed, totalRelieved) + evN, Lack[r])
          IN  /\ c1 \in [Reqs -> Nat]
              /\ tf1 \in Nat /\ tr1 \in Nat /\ tr1 <= tf1
              /\ (\A u \in Reqs : st1[u] # "grow" => c1[u] = 0)
              /\ (\A u \in Reqs : st1[u] = "grow" => c1[u] <= tf1 - tr1)
              /\ (\A u \in Reqs : st1[u] = "grow" =>
                    c1[u] + (claimedSinceDrain + Lack[r]) >= credited[u] + claimedSinceDrain + evN)
      BY <1>2, <2>1, <2>2, CreditAdjustPres
    <2> QED BY <1>2, <2>3 DEF CreditConservative
  <1>5. TypeOK' /\ NoFalsePreempt' /\ EvictChunked' /\ NoDupEvict'
    <2>1. ev \subseteq cached /\ \A i \in 1..Len(sq) : sq[i].t = "evict" => sq[i].keys \cap ev = {}
      BY <1>3 DEF NoDupEvict
    <2>2. TypeOK' BY <1>2, <1>3, <1>4 DEF TypeOK, st1
    <2>3. NoFalsePreempt' /\ EvictChunked' BY <1>2 DEF NoFalsePreempt, EvictChunked
    <2>4. NoDupEvict' BY <1>2, <1>3, <2>1 DEF NoDupEvict
    <2> QED BY <2>2, <2>3, <2>4
  <1>6. UnitsConserved'
    <2>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] /\ "short" \in States
      BY <1>2 DEF TypeOK, States, st1
    <2>2. HeldActive(st') = HeldActive(st) /\ PlacedSum(st') = PlacedSum(st)
      BY <1>2, <2>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates, st1
    <2> QED BY <1>2, <2>2, UnitsConservedTo, UnitsConservedPrimeFrom
  <1>7. QueueInv'
    <2>1. ~\E i \in 1..Len(sq) : sq[i].t = "grow" /\ sq[i].r = r BY <1>2 DEF QueueInv
    <2>2. \A i \in 1..Len(sq') : sq'[i].t = "release" => st'[sq'[i].r] = "releasing"
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "release" PROVE st'[sq'[i].r] = "releasing" OBVIOUS
      <3>1. sq[i].r \in Reqs /\ st[sq[i].r] = "releasing"
        BY <1>2, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
      <3> QED BY <1>2, <3>1 DEF TypeOK, st1
    <2>3. \A u \in Reqs :
             st'[u] \in {"run", "short", "placed", "preempted", "done"} =>
                ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
      <3> SUFFICES ASSUME NEW u \in Reqs, st'[u] \in {"run", "short", "placed", "preempted", "done"}
                   PROVE  ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u OBVIOUS
      <3>1. CASE u = r BY <1>2, <2>1, <3>1
      <3>2. CASE u # r BY <1>2, <3>2 DEF TypeOK, QueueInv, st1
      <3> QED BY <3>1, <3>2
    <2>4. \A u \in Reqs :
             st'[u] = "releasing" =>
                \E k \in 1..Len(sq') :
                   /\ sq'[k].t = "release" /\ sq'[k].r = u
                   /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u)
      BY <1>2 DEF TypeOK, QueueInv, st1
    <2>5. \A u \in shortAns' : st'[u] = "grow" /\ ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
      BY <1>2 DEF TypeOK, QueueInv, st1
    <2> QED BY <1>2, <2>2, <2>3, <2>4, <2>5 DEF QueueInv
  <1>8. CreditMatchInv'
    <2>1. \A u \in shortAns' :
             credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW u \in shortAns' PROVE
             credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts') OBVIOUS
      <3>1. u \in shortAns /\ u \in Reqs /\ u # r /\ st'[u] = "grow" BY <1>2 DEF TypeOK, QueueInv, st1
      <3>2. credited[u] + claimedSinceDrain >= SqReliefUnits(sq) + Cardinality(pendingEvicts)
        BY <3>1 DEF CreditMatchInv
      <3>3. credited[u] \in Nat /\ claimedSinceDrain \in Nat /\ SqReliefUnits(sq) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <3>1, SqReliefNat, CardSub DEF TypeOK
      <3> QED BY <1>2, <1>3, <1>4, <3>1, <3>2, <3>3
    <2>2. \A i \in 1..Len(sq') :
             sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                credited'[sq'[i].r] + claimedSinceDrain'
                  >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "grow", st'[sq'[i].r] = "grow"
                   PROVE  credited'[sq'[i].r] + claimedSinceDrain'
                            >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
        OBVIOUS
      <3>1. sq[i].r \in Reqs /\ st[sq[i].r] = "grow"
        BY <1>2, AllReqsTag, ElementOfSeq DEF TypeOK, st1
      <3>2. SubSeq(sq, i + 1, Len(sq)) \in Seq(AllReqs)
        BY <1>2, SubSeqProp, LenProperties DEF TypeOK
      <3>3. credited[sq[i].r] \in Nat /\ claimedSinceDrain \in Nat
            /\ SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <3>1, <3>2, SqReliefNat, CardSub DEF TypeOK
      <3>4. credited[sq[i].r] + claimedSinceDrain
              >= SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) + Cardinality(pendingEvicts)
        BY <1>2, <3>1 DEF CreditMatchInv
      <3> QED BY <1>2, <1>3, <1>4, <3>1, <3>3, <3>4
    <2> QED BY <2>1, <2>2 DEF CreditMatchInv
  <1> QED BY <1>4, <1>5, <1>6, <1>7, <1>8

LEMMA RelievePreemptStep ==
  ASSUME ReliefIndInv, \E r, v \in Reqs : RelievePreempt(r, v)
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1>0. ~On("NoCredit") /\ ~On("NoDeduct") /\ ~On("KeepUnheld") /\ ~On("DoubleCountYield")
    BY DEF On
  <1>1. PICK r \in Reqs, v \in Reqs : RelievePreempt(r, v) OBVIOUS
  <1> DEFINE freed0 == credited[r] + YieldingUnits
             target == Lack[r] + Reserve
             evNeed == SatSub(target, freed0)
             ev == TakeBlocks(unheld, evNeed)
             evN == Cardinality(ev)
             immediate == ~inflight[v]
             selfGaveWay == (v = r) /\ immediate
             preemptN == IF immediate THEN Held[v] ELSE 0
             consumed == IF selfGaveWay THEN 0 ELSE Lack[r]
             stV == IF immediate THEN "releasing" ELSE "yield"
             st1 == IF v = r THEN [st EXCEPT ![r] = stV] ELSE [st EXCEPT ![r] = "short", ![v] = stV]
             rq == ReleaseReq(v)
  <1>1a. ev \subseteq unheld /\ ev \subseteq Blocks /\ evN \in Nat /\ preemptN \in Nat
    <2>1. unheld \subseteq Blocks /\ YieldingUnits \in Nat /\ credited[r] \in Nat
      BY YieldingUnitsNat DEF TypeOK, States
    <2>2. evNeed \in Nat BY <2>1 DEF evNeed, target, freed0, SatSub
    <2>3. ev \subseteq unheld BY <2>1, <2>2, TakeBlocksProp DEF ev
    <2> QED BY <2>1, <2>3, CardSub DEF evN, preemptN
  <1>2. /\ r \in shortAns /\ st[r] = "grow" /\ v \in VictimCands(r)
        /\ freed0 < Lack[r] /\ freed0 + evN < Lack[r]
        /\ shortAns' = shortAns \ {r, v}
        /\ st' = st1
        /\ unheld' = unheld \ ev
        /\ pendingEvicts' = pendingEvicts \cup ev
        /\ sq' = IF immediate THEN Append(sq, rq) ELSE sq
        /\ credited' = AdjustCredited(st1, r, evN + preemptN, consumed)
        /\ totalFreed' = totalFreed + evN + preemptN
        /\ totalRelieved' = totalRelieved + Min(SatSub(totalFreed, totalRelieved) + evN + preemptN, consumed)
        /\ claimedSinceDrain' = claimedSinceDrain + consumed
        /\ falsePreempt' = (falsePreempt \/ (ReliefSupply >= claimedSinceDrain + Lack[r]))
        /\ UNCHANGED <<free, cached, inflight, batched, creditHits, multiChunk, yieldPreempts>>
    BY <1>0, <1>1, <1>1a DEF RelievePreempt, freed0, target, evNeed, ev, evN,
                             immediate, selfGaveWay, preemptN, consumed, stV, st1, rq
  <1>3. /\ ev \subseteq unheld /\ ev \subseteq Blocks /\ evN \in Nat
        /\ evN = Cardinality(unheld)
        /\ pendingEvicts \cap ev = {}
        /\ Cardinality(pendingEvicts') = Cardinality(pendingEvicts) + evN
    <2>1. unheld \subseteq Blocks /\ YieldingUnits \in Nat /\ credited[r] \in Nat
      BY YieldingUnitsNat DEF TypeOK, States
    <2>2. evNeed \in Nat /\ evNeed = target - freed0 /\ evNeed >= Lack[r] - freed0
      BY <1>2, <2>1 DEF evNeed, target, freed0, SatSub
    <2>3. ev \subseteq unheld /\ evN = Min(evNeed, Cardinality(unheld))
      BY <2>1, <2>2, TakeBlocksProp DEF ev, evN
    <2>4. Cardinality(unheld) \in Nat BY <2>1, CardSub
    <2>5. evN = Cardinality(unheld)
      BY <1>2, <2>1, <2>2, <2>3, <2>4 DEF Min, target
    <2>6. ev \subseteq Blocks /\ pendingEvicts \cap ev = {}
      BY <2>1, <2>3 DEF NoDupEvict
    <2>7. Cardinality(pendingEvicts') = Cardinality(pendingEvicts) + evN
      BY <1>2, <2>6, CardDisjointUnion DEF TypeOK, evN
    <2> QED BY <2>3, <2>4, <2>5, <2>6, <2>7
  <1>4. \* Core SR1 proof: `ReliefSupply < claimedSinceDrain + Lack[r]`!
        NoFalsePreempt'
    <2>1. credited[r] + claimedSinceDrain >= SqReliefUnits(sq) + Cardinality(pendingEvicts)
      BY <1>2 DEF CreditMatchInv
    <2>2. credited[r] \in Nat /\ claimedSinceDrain \in Nat /\ YieldingUnits \in Nat
          /\ SqReliefUnits(sq) \in Nat /\ Cardinality(pendingEvicts) \in Nat
          /\ Cardinality(unheld) \in Nat /\ Lack[r] \in Nat
      BY SqReliefNat, CardSub, YieldingUnitsNat DEF TypeOK, States
    <2>3. ReliefSupply < claimedSinceDrain + Lack[r]
      BY <1>2, <1>3, <2>1, <2>2 DEF ReliefSupply, freed0
    <2>4. ~(ReliefSupply >= claimedSinceDrain + Lack[r])
      BY <2>2, <2>3 DEF ReliefSupply
    <2> QED BY <1>2, <2>4 DEF NoFalsePreempt
  <1>5. /\ credited' \in [Reqs -> Nat] /\ totalFreed' \in Nat /\ totalRelieved' \in Nat
        /\ CreditConservative'
        /\ \A u \in Reqs : st'[u] = "grow" =>
              credited'[u] + claimedSinceDrain' >= credited[u] + claimedSinceDrain + evN + preemptN
    <2>1. st1 \in [Reqs -> States]
          /\ \A u \in Reqs : st1[u] = "grow" => st[u] = "grow" /\ u # r
      BY <1>2 DEF TypeOK, States, st1, stV
    <2>2. evN + preemptN \in Nat /\ consumed \in Nat BY <1>3 DEF preemptN, consumed
    <2>3. LET c1 == AdjustCredited(st1, r, evN + preemptN, consumed)
              tf1 == totalFreed + (evN + preemptN)
              tr1 == totalRelieved + Min(SatSub(totalFreed, totalRelieved) + (evN + preemptN), consumed)
          IN  /\ c1 \in [Reqs -> Nat]
              /\ tf1 \in Nat /\ tr1 \in Nat /\ tr1 <= tf1
              /\ (\A u \in Reqs : st1[u] # "grow" => c1[u] = 0)
              /\ (\A u \in Reqs : st1[u] = "grow" => c1[u] <= tf1 - tr1)
              /\ (\A u \in Reqs : st1[u] = "grow" =>
                    c1[u] + (claimedSinceDrain + consumed) >= credited[u] + claimedSinceDrain + (evN + preemptN))
      BY <1>2, <2>1, <2>2, CreditAdjustPres
    <2>4. totalFreed' = totalFreed + (evN + preemptN)
          /\ totalRelieved' = totalRelieved + Min(SatSub(totalFreed, totalRelieved) + (evN + preemptN), consumed)
      BY <1>2, <1>3 DEF TypeOK, preemptN, SatSub
    <2> QED BY <1>1a, <1>2, <1>3, <2>3, <2>4 DEF TypeOK, CreditConservative, preemptN
  <1>6. /\ rq \in AllReqs /\ rq.t = "release" /\ rq.r = v /\ ReliefUnit(rq) = Held[v]
        /\ sq' \in Seq(AllReqs)
        /\ SqReliefUnits(sq') = SqReliefUnits(sq) + preemptN
    <2>1. rq \in AllReqs /\ rq.t = "release" /\ rq.r = v /\ ReliefUnit(rq) = Held[v]
      BY DEF rq, ReleaseReq, AllReqs, ReliefUnit
    <2>2. CASE immediate
      BY <1>2, <2>1, <2>2, AppendProperties, SqReliefAppend DEF TypeOK, preemptN
    <2>3. CASE ~immediate
      BY <1>2, <2>1, <2>3, SqReliefNat DEF TypeOK, preemptN
    <2> QED BY <2>2, <2>3
  <1>7. TypeOK' /\ EvictChunked' /\ NoDupEvict'
    <2>0. claimedSinceDrain' \in Nat BY <1>2 DEF TypeOK, consumed
    <2>1. CASE immediate
      <3>1. Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
            /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i]) /\ sq'[Len(sq) + 1] = rq
        BY <1>2, <1>6, <2>1, AppendProperties, LenProperties DEF TypeOK
      <3> QED BY <1>2, <1>3, <1>5, <1>6, <2>0, <2>1, <3>1 DEF TypeOK, EvictChunked, NoDupEvict, st1, stV
    <2>2. CASE ~immediate
      BY <1>2, <1>3, <1>5, <2>0, <2>2 DEF TypeOK, EvictChunked, NoDupEvict, st1, stV
    <2> QED BY <2>1, <2>2
  <1>8. UnitsConserved'
    <2>1. st[v] \in {"run", "grow", "short"} /\ st \in [Reqs -> States] /\ st' \in [Reqs -> States]
          /\ stV \in ActiveStates /\ stV \in States /\ stV # "placed" /\ "short" \in States
      BY <1>2 DEF VictimCands, TypeOK, States, ActiveStates, st1, stV
    <2>2. HeldActive(st') = HeldActive(st) /\ PlacedSum(st') = PlacedSum(st)
      <3>1. CASE v = r
        <4>1. st' = [st EXCEPT ![r] = stV] BY <1>2, <3>1 DEF st1
        <4> QED BY <1>2, <2>1, <4>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
      <3>2. CASE v # r
        <4> DEFINE stMid == [st EXCEPT ![r] = "short"]
        <4>1. stMid \in [Reqs -> States] /\ stMid[v] = st[v] /\ st' = [stMid EXCEPT ![v] = stV]
          BY <1>2, <2>1, <3>2 DEF st1
        <4>2. HeldActive(stMid) = HeldActive(st) /\ PlacedSum(stMid) = PlacedSum(st)
          BY <1>2, <2>1, <4>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
        <4>3. HeldActive(st') = HeldActive(stMid) /\ PlacedSum(st') = PlacedSum(stMid)
          <5>1. stMid[v] \in ActiveStates /\ stMid[v] # "placed"
            BY <2>1, <4>1 DEF ActiveStates
          <5>2. HeldActive(st') + Held[v] = HeldActive(stMid) + Held[v]
            BY <2>1, <4>1, <5>1, HeldActiveUpdate
          <5>3. PlacedSum(st') + 0 = PlacedSum(stMid) + 0
            BY <2>1, <4>1, <5>1, PlacedSumUpdate
          <5>4. HeldActive(st') \in Nat /\ HeldActive(stMid) \in Nat
                /\ PlacedSum(st') \in Nat /\ PlacedSum(stMid) \in Nat
            BY <2>1, <4>1, HeldActiveNat, PlacedSumNat
          <5> QED BY <5>2, <5>3, <5>4
        <4> QED BY <4>2, <4>3
      <3> QED BY <3>1, <3>2
    <2> QED BY <1>2, <2>2, UnitsConservedTo, UnitsConservedPrimeFrom
  <1>9. QueueInv'
    <2>1. st[v] \in {"run", "grow", "short"}
          /\ (~\E i \in 1..Len(sq) : sq[i].t = "release" /\ sq[i].r = v)
          /\ (~\E i \in 1..Len(sq) : sq[i].t = "grow" /\ sq[i].r = r)
      BY <1>2 DEF VictimCands, QueueInv
    <2>2. CASE immediate
      <3>1. Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
            /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i]) /\ sq'[Len(sq) + 1] = rq
        BY <1>2, <1>6, <2>2, AppendProperties, LenProperties DEF TypeOK
      <3>2. \A i \in 1..Len(sq') : sq'[i].t = "release" => st'[sq'[i].r] = "releasing"
        <4> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "release" PROVE st'[sq'[i].r] = "releasing" OBVIOUS
        <4>1. CASE i = Len(sq) + 1 BY <1>2, <1>6, <2>2, <3>1, <4>1 DEF TypeOK, st1, stV
        <4>2. CASE i \in 1..Len(sq)
          <5>1. sq'[i] = sq[i] /\ sq[i].r \in Reqs /\ st[sq[i].r] = "releasing"
            BY <3>1, <4>2, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
          <5> QED BY <1>2, <2>1, <5>1 DEF TypeOK, st1, stV
        <4> QED BY <3>1, <4>1, <4>2
      <3>3. \A i, j \in 1..Len(sq') :
               i # j /\ sq'[i].t = "release" /\ sq'[j].t = "release" => sq'[i].r # sq'[j].r
        <4> SUFFICES ASSUME NEW i \in 1..Len(sq'), NEW j \in 1..Len(sq'), i # j,
                            sq'[i].t = "release", sq'[j].t = "release"
                     PROVE  sq'[i].r # sq'[j].r OBVIOUS
        <4>1. CASE i <= Len(sq) /\ j <= Len(sq) BY <3>1, <4>1 DEF QueueInv
        <4>2. CASE i <= Len(sq) /\ j = Len(sq) + 1 BY <1>6, <2>1, <3>1, <4>2
        <4>3. CASE j <= Len(sq) /\ i = Len(sq) + 1 BY <1>6, <2>1, <3>1, <4>3
        <4> QED BY <3>1, <4>1, <4>2, <4>3
      <3>4. \A i, j \in 1..Len(sq') :
               i # j /\ sq'[i].t = "grow" /\ sq'[j].t = "grow" => sq'[i].r # sq'[j].r
        BY <1>6, <3>1 DEF QueueInv
      <3>5. \A u \in Reqs :
               st'[u] \in {"run", "short", "placed", "preempted", "done"} =>
                  ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
        <4> SUFFICES ASSUME NEW u \in Reqs, st'[u] \in {"run", "short", "placed", "preempted", "done"}
                     PROVE  ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u OBVIOUS
        <4>1. CASE u = r BY <1>6, <2>1, <3>1, <4>1
        <4>2. CASE u # r
          <5>1. u # v /\ st[u] \in {"run", "short", "placed", "preempted", "done"}
            BY <1>2, <2>2, <4>2 DEF TypeOK, st1, stV
          <5> QED BY <1>6, <3>1, <5>1 DEF QueueInv
        <4> QED BY <4>1, <4>2
      <3>6. \A u \in Reqs :
               st'[u] = "releasing" =>
                  \E k \in 1..Len(sq') :
                     /\ sq'[k].t = "release" /\ sq'[k].r = u
                     /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u)
        <4> SUFFICES ASSUME NEW u \in Reqs, st'[u] = "releasing" PROVE
               \E k \in 1..Len(sq') :
                  /\ sq'[k].t = "release" /\ sq'[k].r = u
                  /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u) OBVIOUS
        <4>1. CASE u = v
          <5>1. Len(sq) + 1 \in 1..Len(sq') /\ sq'[Len(sq) + 1].t = "release" /\ sq'[Len(sq) + 1].r = v
                /\ \A i \in ((Len(sq) + 1) + 1)..Len(sq') : FALSE
            BY <1>6, <3>1
          <5> QED BY <4>1, <5>1
        <4>2. CASE u # v
          <5>1. st[u] = "releasing" BY <1>2, <2>2, <4>2 DEF TypeOK, st1, stV
          <5>2. PICK k \in 1..Len(sq) :
                   sq[k].t = "release" /\ sq[k].r = u
                   /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
            BY <5>1 DEF QueueInv
          <5> QED BY <1>6, <3>1, <5>2
        <4> QED BY <4>1, <4>2
      <3>7. \A u \in shortAns' : st'[u] = "grow" /\ ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
        BY <1>2, <1>6, <3>1 DEF TypeOK, QueueInv, st1, stV
      <3> QED BY <3>2, <3>3, <3>4, <3>5, <3>6, <3>7 DEF QueueInv
    <2>3. CASE ~immediate
      <3>1. \A i \in 1..Len(sq') : sq'[i].t = "release" => st'[sq'[i].r] = "releasing"
        <4> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "release" PROVE st'[sq'[i].r] = "releasing" OBVIOUS
        <4>1. sq[i].r \in Reqs /\ st[sq[i].r] = "releasing"
          BY <1>2, <2>3, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
        <4> QED BY <1>2, <2>1, <2>3, <4>1 DEF TypeOK, st1, stV
      <3>2. \A u \in Reqs :
               st'[u] \in {"run", "short", "placed", "preempted", "done"} =>
                  ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
        <4> SUFFICES ASSUME NEW u \in Reqs, st'[u] \in {"run", "short", "placed", "preempted", "done"}
                     PROVE  ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u OBVIOUS
        <4>1. CASE u = r BY <1>2, <2>1, <2>3, <4>1
        <4>2. CASE u # r BY <1>2, <2>3, <4>2 DEF TypeOK, QueueInv, st1, stV
        <4> QED BY <4>1, <4>2
      <3>3. \A u \in Reqs :
               st'[u] = "releasing" =>
                  \E k \in 1..Len(sq') :
                     /\ sq'[k].t = "release" /\ sq'[k].r = u
                     /\ \A i \in (k + 1)..Len(sq') : ~(sq'[i].t = "grow" /\ sq'[i].r = u)
        BY <1>2, <2>3 DEF TypeOK, QueueInv, st1, stV
      <3>4. \A u \in shortAns' : st'[u] = "grow" /\ ~\E i \in 1..Len(sq') : sq'[i].t = "grow" /\ sq'[i].r = u
        BY <1>2, <2>3 DEF TypeOK, QueueInv, st1, stV
      <3> QED BY <1>2, <2>3, <3>1, <3>2, <3>3, <3>4 DEF QueueInv
    <2> QED BY <2>2, <2>3
  <1>10. CreditMatchInv'
    <2>1. \A u \in shortAns' :
             credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW u \in shortAns' PROVE
             credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts') OBVIOUS
      <3>1. u \in shortAns /\ u \in Reqs /\ u # r /\ u # v /\ st'[u] = "grow"
        BY <1>2 DEF TypeOK, QueueInv, st1
      <3>2. credited[u] + claimedSinceDrain >= SqReliefUnits(sq) + Cardinality(pendingEvicts)
        BY <3>1 DEF CreditMatchInv
      <3>3. credited[u] \in Nat /\ claimedSinceDrain \in Nat /\ SqReliefUnits(sq) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <3>1, SqReliefNat, CardSub DEF TypeOK
      <3> QED BY <1>2, <1>3, <1>5, <1>6, <3>1, <3>2, <3>3
    <2>2. \A i \in 1..Len(sq') :
             sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                credited'[sq'[i].r] + claimedSinceDrain'
                  >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), sq'[i].t = "grow", st'[sq'[i].r] = "grow"
                   PROVE  credited'[sq'[i].r] + claimedSinceDrain'
                            >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
        OBVIOUS
      <3>1. i \in 1..Len(sq) /\ sq'[i] = sq[i] /\ sq[i].r \in Reqs /\ st[sq[i].r] = "grow"
        <4>1. CASE immediate
          <5>1. Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
                /\ (\A j \in 1..Len(sq) : sq'[j] = sq[j]) /\ sq'[Len(sq) + 1] = rq
            BY <1>2, <1>6, <4>1, AppendProperties, LenProperties DEF TypeOK
          <5> QED BY <1>2, <1>6, <4>1, <5>1, AllReqsTag, ElementOfSeq DEF TypeOK, st1, stV
        <4>2. CASE ~immediate
          BY <1>2, <4>2, AllReqsTag, ElementOfSeq DEF TypeOK, st1, stV
        <4> QED BY <4>1, <4>2
      <3>2. SubSeq(sq, i + 1, Len(sq)) \in Seq(AllReqs)
        BY <3>1, SubSeqProp, LenProperties DEF TypeOK
      <3>3. SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) = SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) + preemptN
        <4>1. CASE immediate
          <5>1. SubSeq(sq', i + 1, Len(sq')) = Append(SubSeq(sq, i + 1, Len(sq)), rq)
            BY <1>2, <1>6, <3>1, <4>1, SubSeqAppendTail DEF TypeOK
          <5> QED BY <1>6, <3>2, <4>1, <5>1, SqReliefAppend DEF preemptN
        <4>2. CASE ~immediate
          BY <1>2, <3>2, <4>2, SqReliefNat DEF preemptN
        <4> QED BY <4>1, <4>2
      <3>4. credited[sq[i].r] \in Nat /\ claimedSinceDrain \in Nat
            /\ SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <3>1, <3>2, SqReliefNat, CardSub DEF TypeOK
      <3>5. credited[sq[i].r] + claimedSinceDrain
              >= SqReliefUnits(SubSeq(sq, i + 1, Len(sq))) + Cardinality(pendingEvicts)
        BY <3>1 DEF CreditMatchInv
      <3> QED BY <1>2, <1>3, <1>5, <3>1, <3>3, <3>4, <3>5
    <2> QED BY <2>1, <2>2 DEF CreditMatchInv
  <1> QED BY <1>4, <1>5, <1>7, <1>8, <1>9, <1>10

LEMMA PoolTakeStep ==
  ASSUME ReliefIndInv, PoolTake
  PROVE  ReliefIndInv'
  <1> USE ReliefAssumptions DEF ReliefIndInv, Design, Sizes, Safety
  <1> DEFINE q == Head(sq)
             rest == Tail(sq)
             drained == pendingEvicts = {} /\ ~\E i \in 1..Len(rest) : rest[i].t \in {"evict", "release"}
  <1>1. /\ sq # <<>> /\ sq' = rest
        /\ Len(sq) \in Nat /\ Len(sq) >= 1 /\ q \in AllReqs /\ rest \in Seq(AllReqs)
        /\ Len(rest) = Len(sq) - 1 /\ q = sq[1]
        /\ \A i \in 1..Len(rest) : rest[i] = sq[i + 1]
        /\ claimedSinceDrain' = IF drained THEN 0 ELSE claimedSinceDrain
        /\ UNCHANGED <<pendingEvicts, inflight, batched, totalFreed, totalRelieved,
                       falsePreempt, creditHits, multiChunk, yieldPreempts>>
    BY PoolTake, HeadTailProperties, LenProperties DEF PoolTake, TypeOK
  <1>2. SqReliefUnits(sq) = ReliefUnit(q) + SqReliefUnits(rest) /\ SqReliefUnits(rest) \in Nat
    BY <1>1, SqReliefTail, SqReliefNat DEF TypeOK
  <1>3. drained => SqReliefUnits(rest) = 0 /\ Cardinality(pendingEvicts) = 0
    <2> SUFFICES ASSUME drained PROVE SqReliefUnits(rest) = 0 /\ Cardinality(pendingEvicts) = 0 OBVIOUS
    <2>1. SqReliefUnits(rest) = 0 BY <1>1, SqReliefZero DEF drained
    <2>2. Cardinality(pendingEvicts) = 0 BY FS_EmptySet DEF drained
    <2> QED BY <2>1, <2>2
  <1>4. \A i \in 1..Len(rest) :
           /\ SubSeq(rest, i + 1, Len(rest)) = SubSeq(sq, i + 2, Len(sq))
           /\ (drained => SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) = 0)
    <2> SUFFICES ASSUME NEW i \in 1..Len(rest) PROVE
           /\ SubSeq(rest, i + 1, Len(rest)) = SubSeq(sq, i + 2, Len(sq))
           /\ (drained => SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) = 0) OBVIOUS
    <2>1. i + 1 \in 2..Len(sq) BY <1>1
    <2>2. SubSeq(rest, i + 1, Len(rest)) = SubSeq(sq, i + 2, Len(sq))
      BY <1>1, <2>1, SubSeqTailSuffix DEF TypeOK
    <2>3. drained => SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) = 0
      <3> SUFFICES ASSUME drained PROVE SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) = 0 OBVIOUS
      <3>0. rest \in Seq(AllReqs) /\ i + 1 \in Int /\ Len(rest) \in Int
            /\ i + 1 >= 1 /\ Len(rest) <= Len(rest)
        BY <1>1, LenProperties
      <3>1. SubSeq(rest, i + 1, Len(rest)) \in Seq(AllReqs)
            /\ Elems(SubSeq(rest, i + 1, Len(rest))) \subseteq Elems(rest)
        BY ONLY <3>0, SubSeqProp
      <3>2. ~\E j \in 1..Len(SubSeq(rest, i + 1, Len(rest))) :
               SubSeq(rest, i + 1, Len(rest))[j].t \in {"evict", "release"}
        BY <3>1 DEF Elems, drained
      <3> QED BY <3>1, <3>2, SqReliefZero
    <2> QED BY <2>2, <2>3
  <1>5. CASE q.t = "grow"
    <2>1. q.r \in Reqs /\ ReliefUnit(q) = 0 BY <1>1, <1>5, AllReqsTag DEF ReliefUnit
    <2>2. CASE st[q.r] # "grow"
      <3>1. UNCHANGED <<free, cached, unheld, shortAns, st, credited>>
        BY PoolTake, <1>5, <2>2 DEF PoolTake
      <3>2. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict' /\ UnitsConserved'
        <4>2. UnitsConserved' BY <3>1, UnitsConservedTo, UnitsConservedPrimeFrom
        <4> QED BY <1>1, <3>1, <4>2 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked, NoDupEvict
      <3>3. QueueInv'
        <4>1. \A i \in 1..Len(rest) : i + 1 \in 2..Len(sq) /\ rest[i] = sq[i + 1] BY <1>1
        <4>2. \A u \in Reqs : st'[u] = "releasing" =>
                 \E k \in 1..Len(rest) :
                    /\ rest[k].t = "release" /\ rest[k].r = u
                    /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
          <5> SUFFICES ASSUME NEW u \in Reqs, st[u] = "releasing" PROVE
                 \E k \in 1..Len(rest) :
                    /\ rest[k].t = "release" /\ rest[k].r = u
                    /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
            BY <3>1
          <5>1. PICK k \in 1..Len(sq) :
                   sq[k].t = "release" /\ sq[k].r = u
                   /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
            BY DEF QueueInv
          <5>2. k >= 2 /\ k - 1 \in 1..Len(rest) /\ rest[k - 1] = sq[k]
            BY <1>1, <1>5, <5>1
          <5> QED BY <1>1, <5>1, <5>2
        <4> QED BY <1>1, <3>1, <4>1, <4>2 DEF QueueInv
      <3>4. CreditMatchInv'
        <4>1. \A u \in shortAns' :
                 credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
          BY <1>1, <1>2, <1>3, <2>1, <3>1 DEF TypeOK, CreditMatchInv
        <4>2. \A i \in 1..Len(sq') :
                 sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                    credited'[sq'[i].r] + claimedSinceDrain'
                      >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
          <5> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "grow", st[rest[i].r] = "grow"
                       PROVE  credited[rest[i].r] + claimedSinceDrain'
                                >= SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) + Cardinality(pendingEvicts)
            BY <1>1, <3>1
          <5>1. i + 1 \in 2..Len(sq) /\ sq[i + 1] = rest[i] /\ rest[i].r \in Reqs
            BY <1>1, AllReqsTag, ElementOfSeq
          <5>2. CASE drained BY <1>1, <1>3, <1>4, <5>1, <5>2 DEF TypeOK
          <5>3. CASE ~drained BY <1>1, <1>4, <5>1, <5>3 DEF CreditMatchInv
          <5> QED BY <5>2, <5>3
        <4> QED BY <4>1, <4>2 DEF CreditMatchInv
      <3> QED BY <3>2, <3>3, <3>4
    <2>3. CASE st[q.r] = "grow" /\ free >= Lack[q.r]
      <3>1. /\ free' = free - Lack[q.r]
            /\ st' = [st EXCEPT ![q.r] = "placed"]
            /\ credited' = [credited EXCEPT ![q.r] = 0]
            /\ UNCHANGED <<cached, unheld, shortAns>>
        BY PoolTake, <1>5, <2>3 DEF PoolTake
      <3>2. q.r \notin shortAns /\ ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = q.r
        BY <1>1, <1>5 DEF QueueInv
      <3>3. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict'
        BY <1>1, <2>1, <2>3, <3>1 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked, NoDupEvict
      <3>4. UnitsConserved'
        <4>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] /\ "placed" \in States
          BY <2>1, <3>1 DEF TypeOK, States
        <4>2. HeldActive(st') + Held[q.r] = HeldActive(st)
              /\ PlacedSum(st') = PlacedSum(st) + (Held[q.r] + Lack[q.r])
          BY <2>1, <2>3, <3>1, <4>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
        <4>3. Cardinality(cached) \in Nat /\ HeldActive(st') \in Nat /\ PlacedSum(st) \in Nat
          BY <4>1, CardSub, HeldActiveNat, PlacedSumNat DEF TypeOK
        <4>4. free' + Cardinality(cached') + HeldActive(st') + PlacedSum(st') = Units
          BY <1>1, <2>1, <2>3, <3>1, <4>2, <4>3, UnitsConservedTo DEF TypeOK
        <4> QED BY <4>4, UnitsConservedPrimeFrom
      <3>5. QueueInv'
        <4>1. \A i \in 1..Len(rest) : i + 1 \in 2..Len(sq) /\ rest[i] = sq[i + 1] BY <1>1
        <4>2. \A i \in 1..Len(rest) : rest[i].t = "release" => st'[rest[i].r] = "releasing"
          <5> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "release" PROVE st'[rest[i].r] = "releasing" OBVIOUS
          <5>1. rest[i].r \in Reqs /\ st[rest[i].r] = "releasing"
            BY <4>1, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
          <5> QED BY <2>3, <3>1, <5>1 DEF TypeOK
        <4>3. \A u \in Reqs : st'[u] \in {"run", "short", "placed", "preempted", "done"} =>
                 ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = u
          <5> SUFFICES ASSUME NEW u \in Reqs, st'[u] \in {"run", "short", "placed", "preempted", "done"}
                       PROVE  ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = u OBVIOUS
          <5>1. CASE u = q.r BY <3>2, <5>1
          <5>2. CASE u # q.r BY <3>1, <4>1, <5>2 DEF TypeOK, QueueInv
          <5> QED BY <5>1, <5>2
        <4>4. \A u \in Reqs : st'[u] = "releasing" =>
                 \E k \in 1..Len(rest) :
                    /\ rest[k].t = "release" /\ rest[k].r = u
                    /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
          <5> SUFFICES ASSUME NEW u \in Reqs, st'[u] = "releasing" PROVE
                 \E k \in 1..Len(rest) :
                    /\ rest[k].t = "release" /\ rest[k].r = u
                    /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u) OBVIOUS
          <5>1. u # q.r /\ st[u] = "releasing" BY <3>1 DEF TypeOK
          <5>2. PICK k \in 1..Len(sq) :
                   sq[k].t = "release" /\ sq[k].r = u
                   /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
            BY <5>1 DEF QueueInv
          <5>3. k >= 2 /\ k - 1 \in 1..Len(rest) /\ rest[k - 1] = sq[k]
            BY <1>1, <1>5, <5>2
          <5> QED BY <1>1, <5>2, <5>3
        <4>5. \A u \in shortAns' : st'[u] = "grow" /\ ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = u
          BY <3>1, <3>2, <4>1 DEF TypeOK, QueueInv
        <4> QED BY <1>1, <4>1, <4>2, <4>3, <4>4, <4>5 DEF QueueInv
      <3>6. CreditMatchInv'
        <4>1. \A u \in shortAns' :
                 credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
          BY <1>1, <1>2, <1>3, <2>1, <3>1, <3>2 DEF TypeOK, CreditMatchInv
        <4>2. \A i \in 1..Len(sq') :
                 sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                    credited'[sq'[i].r] + claimedSinceDrain'
                      >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
          <5> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "grow", st'[rest[i].r] = "grow"
                       PROVE  credited'[rest[i].r] + claimedSinceDrain'
                                >= SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) + Cardinality(pendingEvicts)
            BY <1>1
          <5>1. i + 1 \in 2..Len(sq) /\ sq[i + 1] = rest[i] /\ rest[i].r \in Reqs
                /\ rest[i].r # q.r /\ st[rest[i].r] = "grow" /\ credited'[rest[i].r] = credited[rest[i].r]
            BY <1>1, <3>1, <3>2, AllReqsTag, ElementOfSeq DEF TypeOK
          <5>2. CASE drained BY <1>1, <1>3, <1>4, <5>1, <5>2 DEF TypeOK
          <5>3. CASE ~drained BY <1>1, <1>4, <5>1, <5>3 DEF CreditMatchInv
          <5> QED BY <5>2, <5>3
        <4> QED BY <4>1, <4>2 DEF CreditMatchInv
      <3> QED BY <3>3, <3>4, <3>5, <3>6
    <2>4. CASE st[q.r] = "grow" /\ free < Lack[q.r]
      <3>1. shortAns' = shortAns \cup {q.r} /\ UNCHANGED <<free, cached, unheld, st, credited>>
        BY PoolTake, <1>5, <2>1, <2>4 DEF PoolTake, TypeOK
      <3>2. ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = q.r
        BY <1>1, <1>5 DEF QueueInv
      <3>3. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict' /\ UnitsConserved'
        <4>2. UnitsConserved' BY <3>1, UnitsConservedTo, UnitsConservedPrimeFrom
        <4> QED BY <1>1, <2>1, <3>1, <4>2 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked, NoDupEvict
      <3>4. QueueInv'
        <4>1. \A i \in 1..Len(rest) : i + 1 \in 2..Len(sq) /\ rest[i] = sq[i + 1] BY <1>1
        <4>2. \A u \in Reqs : st'[u] = "releasing" =>
                 \E k \in 1..Len(rest) :
                    /\ rest[k].t = "release" /\ rest[k].r = u
                    /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
          <5> SUFFICES ASSUME NEW u \in Reqs, st[u] = "releasing" PROVE
                 \E k \in 1..Len(rest) :
                    /\ rest[k].t = "release" /\ rest[k].r = u
                    /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
            BY <3>1
          <5>1. PICK k \in 1..Len(sq) :
                   sq[k].t = "release" /\ sq[k].r = u
                   /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
            BY DEF QueueInv
          <5>2. k >= 2 /\ k - 1 \in 1..Len(rest) /\ rest[k - 1] = sq[k]
            BY <1>1, <1>5, <5>1
          <5> QED BY <1>1, <5>1, <5>2
        <4> QED BY <1>1, <2>4, <3>1, <3>2, <4>1, <4>2 DEF QueueInv
      <3>5. CreditMatchInv'
        <4>1. SubSeq(sq, 2, Len(sq)) = rest BY <1>1, SubSeqFromTwo DEF TypeOK
        <4>2. credited[q.r] + claimedSinceDrain >= SqReliefUnits(rest) + Cardinality(pendingEvicts)
          <5>1. 1 \in 1..Len(sq) /\ sq[1] = q /\ sq[1].t = "grow" /\ st[sq[1].r] = "grow"
            BY <1>1, <1>5, <2>4
          <5> QED BY <4>1, <5>1 DEF CreditMatchInv
        <4>3. \A u \in shortAns' :
                 credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
          <5> SUFFICES ASSUME NEW u \in shortAns' PROVE
                 credited[u] + claimedSinceDrain' >= SqReliefUnits(rest) + Cardinality(pendingEvicts)
            BY <1>1, <3>1
          <5>1. CASE drained BY <1>1, <1>3, <2>1, <3>1, <5>1 DEF TypeOK
          <5>2. CASE ~drained
            <6>1. CASE u = q.r BY <1>1, <4>2, <5>2, <6>1
            <6>2. CASE u \in shortAns BY <1>1, <1>2, <2>1, <5>2, <6>2 DEF CreditMatchInv
            <6> QED BY <3>1, <6>1, <6>2
          <5> QED BY <5>1, <5>2
        <4>4. \A i \in 1..Len(sq') :
                 sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                    credited'[sq'[i].r] + claimedSinceDrain'
                      >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
          <5> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "grow", st[rest[i].r] = "grow"
                       PROVE  credited[rest[i].r] + claimedSinceDrain'
                                >= SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) + Cardinality(pendingEvicts)
            BY <1>1, <3>1
          <5>1. i + 1 \in 2..Len(sq) /\ sq[i + 1] = rest[i] /\ rest[i].r \in Reqs
            BY <1>1, AllReqsTag, ElementOfSeq
          <5>2. CASE drained BY <1>1, <1>3, <1>4, <5>1, <5>2 DEF TypeOK
          <5>3. CASE ~drained BY <1>1, <1>4, <5>1, <5>3 DEF CreditMatchInv
          <5> QED BY <5>2, <5>3
        <4> QED BY <4>3, <4>4 DEF CreditMatchInv
      <3> QED BY <3>3, <3>4, <3>5
    <2> QED BY <2>1, <2>2, <2>3, <2>4 DEF TypeOK
  <1>6. CASE q.t = "evict"
    <2> DEFINE ev == q.keys \cap cached
    <2>1. /\ q.keys \subseteq cached /\ ev = q.keys
          /\ q.keys \cap unheld = {} /\ q.keys \cap pendingEvicts = {}
          /\ cached' = cached \ ev /\ unheld' = unheld /\ free' = free + Cardinality(ev)
          /\ UNCHANGED <<shortAns, st, credited>>
      <3>1. 1 \in 1..Len(sq) /\ sq[1] = q BY <1>1
      <3>2. q.keys \subseteq cached /\ q.keys \cap unheld = {} /\ q.keys \cap pendingEvicts = {}
        BY <1>6, <3>1 DEF NoDupEvict
      <3>3. ev = q.keys /\ unheld \ ev = unheld BY <3>2
      <3> QED BY PoolTake, <1>6, <3>2, <3>3 DEF PoolTake
    <2>2. Cardinality(cached') + Cardinality(ev) = Cardinality(cached)
          /\ Cardinality(ev) \in Nat /\ Cardinality(cached') \in Nat
      BY <2>1, CardDiffSubset, CardSub DEF TypeOK
    <2>3. UnitsConserved' /\ free' \in 0..Units
      <3>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] BY <2>1 DEF TypeOK, States
      <3>2. HeldActive(st') \in Nat /\ PlacedSum(st') \in Nat BY <3>1, HeldActiveNat, PlacedSumNat
      <3>3. free' + Cardinality(cached') + HeldActive(st') + PlacedSum(st') = Units
            /\ free' \in 0..Units
        BY <1>1, <2>1, <2>2, <3>2, UnitsConservedTo DEF TypeOK
      <3> QED BY <3>3, UnitsConservedPrimeFrom
    <2>4. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict' /\ QueueInv'
      <3>1. \A i \in 1..Len(rest) : i + 1 \in 2..Len(sq) /\ rest[i] = sq[i + 1] BY <1>1
      <3>2. \A i \in 1..Len(rest) : rest[i].t = "evict" => rest[i].keys \cap ev = {}
        <4> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "evict" PROVE rest[i].keys \cap ev = {} OBVIOUS
        <4>1. 1 \in 1..Len(sq) /\ i + 1 \in 1..Len(sq) /\ 1 # i + 1 /\ sq[1] = q /\ sq[i + 1] = rest[i]
          BY <1>1
        <4> QED BY <1>6, <2>1, <4>1 DEF NoDupEvict
      <3>3. \A u \in Reqs : st'[u] = "releasing" =>
               \E k \in 1..Len(rest) :
                  /\ rest[k].t = "release" /\ rest[k].r = u
                  /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
        <4> SUFFICES ASSUME NEW u \in Reqs, st[u] = "releasing" PROVE
               \E k \in 1..Len(rest) :
                  /\ rest[k].t = "release" /\ rest[k].r = u
                  /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
          BY <2>1
        <4>1. PICK k \in 1..Len(sq) :
                 sq[k].t = "release" /\ sq[k].r = u
                 /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
          BY DEF QueueInv
        <4>2. k >= 2 /\ k - 1 \in 1..Len(rest) /\ rest[k - 1] = sq[k]
          BY <1>1, <1>6, <4>1
        <4> QED BY <1>1, <4>1, <4>2
      <3>4a. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked'
        BY <1>1, <2>1, <2>3, <3>1 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked
      <3>4b. NoDupEvict'
        BY <1>1, <2>1, <3>1, <3>2 DEF NoDupEvict
      <3>5. QueueInv' BY <1>1, <2>1, <3>1, <3>3 DEF QueueInv
      <3> QED BY <3>4a, <3>4b, <3>5
    <2>5. CreditMatchInv'
      <3>1. ReliefUnit(q) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <1>1, ReliefUnitNat, CardSub DEF TypeOK
      <3>2. \A u \in shortAns' :
               credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
        <4> SUFFICES ASSUME NEW u \in shortAns PROVE
               credited[u] + claimedSinceDrain' >= SqReliefUnits(rest) + Cardinality(pendingEvicts)
          BY <1>1, <2>1
        <4>1. CASE drained BY <1>1, <1>3, <4>1 DEF TypeOK
        <4>2. CASE ~drained
          <5>1. u \in Reqs /\ credited[u] \in Nat /\ claimedSinceDrain \in Nat BY DEF TypeOK
          <5> QED BY <1>1, <1>2, <3>1, <4>2, <5>1 DEF CreditMatchInv
        <4> QED BY <4>1, <4>2
      <3>3. \A i \in 1..Len(sq') :
               sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                  credited'[sq'[i].r] + claimedSinceDrain'
                    >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
        <4> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "grow", st[rest[i].r] = "grow"
                     PROVE  credited[rest[i].r] + claimedSinceDrain'
                              >= SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) + Cardinality(pendingEvicts)
          BY <1>1, <2>1
        <4>1. i + 1 \in 2..Len(sq) /\ sq[i + 1] = rest[i] /\ rest[i].r \in Reqs
          BY <1>1, AllReqsTag, ElementOfSeq
        <4>2. CASE drained BY <1>1, <1>3, <1>4, <4>1, <4>2 DEF TypeOK
        <4>3. CASE ~drained BY <1>1, <1>4, <4>1, <4>3 DEF CreditMatchInv
        <4> QED BY <4>2, <4>3
      <3> QED BY <3>2, <3>3 DEF CreditMatchInv
    <2> QED BY <2>3, <2>4, <2>5
  <1>7. CASE q.t = "release"
    <2>1. /\ q.r \in Reqs /\ st[q.r] = "releasing"
          /\ free' = free + Held[q.r]
          /\ st' = [st EXCEPT ![q.r] = "preempted"]
          /\ UNCHANGED <<cached, unheld, shortAns, credited>>
      <3>1. 1 \in 1..Len(sq) /\ sq[1] = q BY <1>1
      <3>2. q.r \in Reqs /\ st[q.r] = "releasing" BY <1>1, <1>7, <3>1, AllReqsTag DEF QueueInv
      <3> QED BY PoolTake, <1>7, <3>2 DEF PoolTake
    <2>2. /\ q.r \notin shortAns
          /\ (~\E i \in 1..Len(rest) : rest[i].t = "release" /\ rest[i].r = q.r)
          /\ (~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = q.r)
      <3>1. q.r \notin shortAns BY <2>1 DEF QueueInv
      <3>2. ~\E i \in 1..Len(rest) : rest[i].t = "release" /\ rest[i].r = q.r
        BY <1>1, <1>7 DEF QueueInv
      <3>3. ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = q.r
        <4>1. PICK k \in 1..Len(sq) :
                 sq[k].t = "release" /\ sq[k].r = q.r
                 /\ \A j \in (k + 1)..Len(sq) : ~(sq[j].t = "grow" /\ sq[j].r = q.r)
          BY <2>1 DEF QueueInv
        <4>2. k = 1 BY <1>1, <1>7, <4>1 DEF QueueInv
        <4> QED BY <1>1, <4>1, <4>2
      <3> QED BY <3>1, <3>2, <3>3
    <2>3. UnitsConserved' /\ free' \in 0..Units
      <3>1. st \in [Reqs -> States] /\ st' \in [Reqs -> States] /\ "preempted" \in States
        BY <2>1 DEF TypeOK, States
      <3>2. HeldActive(st') + Held[q.r] = HeldActive(st) /\ PlacedSum(st') = PlacedSum(st)
        BY <2>1, <3>1, HeldActiveUpdate, PlacedSumUpdate, HeldActiveNat, PlacedSumNat DEF ActiveStates
      <3>3. Cardinality(cached) \in Nat /\ HeldActive(st') \in Nat /\ PlacedSum(st') \in Nat
        BY <3>1, CardSub, HeldActiveNat, PlacedSumNat DEF TypeOK
      <3>4. free' + Cardinality(cached') + HeldActive(st') + PlacedSum(st') = Units
            /\ free' \in 0..Units
        BY <1>1, <2>1, <3>2, <3>3, UnitsConservedTo DEF TypeOK
      <3> QED BY <3>4, UnitsConservedPrimeFrom
    <2>4. TypeOK' /\ NoFalsePreempt' /\ CreditConservative' /\ EvictChunked' /\ NoDupEvict'
      BY <1>1, <2>1, <2>3 DEF TypeOK, NoFalsePreempt, CreditConservative, EvictChunked, NoDupEvict
    <2>5. QueueInv'
      <3>0. \A i \in 1..Len(rest) : i + 1 \in 2..Len(sq) /\ rest[i] = sq[i + 1] BY <1>1
      <3>1. \A i \in 1..Len(rest) : rest[i].t = "release" => st'[rest[i].r] = "releasing"
        <4> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "release" PROVE st'[rest[i].r] = "releasing" OBVIOUS
        <4>1. rest[i].r \in Reqs /\ rest[i].r # q.r /\ st[rest[i].r] = "releasing"
          BY <2>2, <3>0, AllReqsTag, ElementOfSeq DEF TypeOK, QueueInv
        <4> QED BY <2>1, <4>1 DEF TypeOK
      <3>2. \A u \in Reqs : st'[u] \in {"run", "short", "placed", "preempted", "done"} =>
               ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = u
        <4> SUFFICES ASSUME NEW u \in Reqs, st'[u] \in {"run", "short", "placed", "preempted", "done"}
                     PROVE  ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = u OBVIOUS
        <4>1. CASE u = q.r BY <2>2, <4>1
        <4>2. CASE u # q.r BY <2>1, <3>0, <4>2 DEF TypeOK, QueueInv
        <4> QED BY <4>1, <4>2
      <3>3. \A u \in Reqs : st'[u] = "releasing" =>
               \E k \in 1..Len(rest) :
                  /\ rest[k].t = "release" /\ rest[k].r = u
                  /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u)
        <4> SUFFICES ASSUME NEW u \in Reqs, st'[u] = "releasing" PROVE
               \E k \in 1..Len(rest) :
                  /\ rest[k].t = "release" /\ rest[k].r = u
                  /\ \A i \in (k + 1)..Len(rest) : ~(rest[i].t = "grow" /\ rest[i].r = u) OBVIOUS
        <4>1. u # q.r /\ st[u] = "releasing" BY <2>1 DEF TypeOK
        <4>2. PICK k \in 1..Len(sq) :
                 sq[k].t = "release" /\ sq[k].r = u
                 /\ \A i \in (k + 1)..Len(sq) : ~(sq[i].t = "grow" /\ sq[i].r = u)
          BY <4>1 DEF QueueInv
        <4>3. k >= 2 /\ k - 1 \in 1..Len(rest) /\ rest[k - 1] = sq[k]
          BY <1>1, <4>1, <4>2
        <4> QED BY <1>1, <4>2, <4>3
      <3>4. \A u \in shortAns' : st'[u] = "grow" /\ ~\E i \in 1..Len(rest) : rest[i].t = "grow" /\ rest[i].r = u
        BY <2>1, <2>2, <3>0 DEF TypeOK, QueueInv
      <3> QED BY <1>1, <3>0, <3>1, <3>2, <3>3, <3>4 DEF QueueInv
    <2>6. CreditMatchInv'
      <3>1. ReliefUnit(q) \in Nat /\ Cardinality(pendingEvicts) \in Nat
        BY <1>1, ReliefUnitNat, CardSub DEF TypeOK
      <3>2. \A u \in shortAns' :
               credited'[u] + claimedSinceDrain' >= SqReliefUnits(sq') + Cardinality(pendingEvicts')
        <4> SUFFICES ASSUME NEW u \in shortAns PROVE
               credited[u] + claimedSinceDrain' >= SqReliefUnits(rest) + Cardinality(pendingEvicts)
          BY <1>1, <2>1
        <4>1. CASE drained BY <1>1, <1>3, <4>1 DEF TypeOK
        <4>2. CASE ~drained
          <5>1. u \in Reqs /\ credited[u] \in Nat /\ claimedSinceDrain \in Nat BY DEF TypeOK
          <5> QED BY <1>1, <1>2, <3>1, <4>2, <5>1 DEF CreditMatchInv
        <4> QED BY <4>1, <4>2
      <3>3. \A i \in 1..Len(sq') :
               sq'[i].t = "grow" /\ st'[sq'[i].r] = "grow" =>
                  credited'[sq'[i].r] + claimedSinceDrain'
                    >= SqReliefUnits(SubSeq(sq', i + 1, Len(sq'))) + Cardinality(pendingEvicts')
        <4> SUFFICES ASSUME NEW i \in 1..Len(rest), rest[i].t = "grow", st'[rest[i].r] = "grow"
                     PROVE  credited[rest[i].r] + claimedSinceDrain'
                              >= SqReliefUnits(SubSeq(rest, i + 1, Len(rest))) + Cardinality(pendingEvicts)
          BY <1>1, <2>1
        <4>1. i + 1 \in 2..Len(sq) /\ sq[i + 1] = rest[i] /\ rest[i].r \in Reqs
              /\ rest[i].r # q.r /\ st[rest[i].r] = "grow"
          BY <1>1, <2>1, AllReqsTag, ElementOfSeq DEF TypeOK
        <4>2. CASE drained BY <1>1, <1>3, <1>4, <4>1, <4>2 DEF TypeOK
        <4>3. CASE ~drained BY <1>1, <1>4, <4>1, <4>3 DEF CreditMatchInv
        <4> QED BY <4>2, <4>3
      <3> QED BY <3>2, <3>3 DEF CreditMatchInv
    <2> QED BY <2>3, <2>4, <2>5, <2>6
  <1>8. q.t \in {"grow", "evict", "release"} BY <1>1 DEF AllReqs
  <1> QED BY <1>5, <1>6, <1>7, <1>8

-----------------------------------------------------------------------------
(* Top-level unbounded safety theorem: `Spec => []Safety`.                 *)

THEOREM ReliefNextInv == ReliefIndInv /\ Next => ReliefIndInv'
  BY BatchSteps, SubmitOrRetryStep, FinishPlacedStep, ReadmitStep,
     FlushEvictStep, PreemptYieldingStep, RelieveNonPreemptSteps,
     RelievePreemptStep, PoolTakeStep
  DEF Next

THEOREM ReliefSafe == Spec => []Safety
  <1>1. Init => ReliefIndInv BY ReliefInitInv
  <1>2. ReliefIndInv /\ [Next]_vars => ReliefIndInv'
    <2> SUFFICES ASSUME ReliefIndInv, [Next]_vars PROVE ReliefIndInv' OBVIOUS
    <2>1. CASE Next BY <2>1, ReliefNextInv
    <2>2. CASE UNCHANGED vars
      <3>2. UnitsConserved'
        BY <2>2, UnitsConservedTo, UnitsConservedPrimeFrom DEF vars, ReliefIndInv, Safety
      <3> QED BY <2>2, <3>2 DEF vars, ReliefIndInv, TypeOK, Safety,
                                NoFalsePreempt, CreditConservative,
                                EvictChunked, NoDupEvict,
                                QueueInv, CreditMatchInv
    <2> QED BY <2>1, <2>2
  <1>3. Spec => []ReliefIndInv BY <1>1, <1>2, PTL DEF Spec
  <1>4. ReliefIndInv => Safety BY DEF ReliefIndInv
  <1> QED BY <1>3, <1>4, PTL

=============================================================================
