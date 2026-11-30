--------------------------- MODULE StorePacingProof ---------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `StorePacing` under `Design`            *)
(* (`Hazards = {}`) and `Sizes` (well-formed finite parameters):           *)
(*     Spec => []Safety                                                    *)
(* covering SP1 (`BudgetBounded`), SP2 (`InFlightExact`), SP3              *)
(* (`NoEvictWhileStoring`), and SP4 (`CarrierAndWaveBounded`).             *)
(***************************************************************************)
EXTENDS StorePacingProps, SeqOpsProof

LOCAL NI == INSTANCE NaturalsInduction

Design == Hazards = {}

Sizes ==
    /\ IsFiniteSet(Keys)
    /\ KeyOrder \in Seq(Keys) /\ DistinctSeq(KeyOrder)
    /\ BlockBytes \in Nat /\ BlockBytes >= 1
    /\ CopyBudget \in Nat /\ CopyBudget >= 1
    /\ MaxWave \in Nat /\ MaxWave >= 1
    /\ QueueDepth \in Nat /\ QueueDepth >= 1

ASSUME PacingAssumptions == Design /\ Sizes

-----------------------------------------------------------------------------
(* Inductive invariant strengthening `Safety`.                             *)

FlightPartitionInv ==
    /\ DistinctSeq(pendingQ)
    /\ storing \subseteq offered
    /\ failed \subseteq offered
    /\ behindStores \subseteq reclaimed
    /\ \A i \in 1..Len(sq) :
          /\ (sq[i].t = "evict" => sq[i].keys \subseteq reclaimed)
          /\ (sq[i].t \in {"store", "finish"} => sq[i].keys \subseteq inFlightKeys)
    /\ \A c \in uncarried \cup carried : c \subseteq inFlightKeys
    /\ \A i, j \in 1..Len(sq) :
          i # j /\ sq[i].t \in {"store", "finish"} /\ sq[j].t \in {"store", "finish"} =>
             sq[i].keys \cap sq[j].keys = {}
    /\ \A i \in 1..Len(sq), c \in uncarried \cup carried :
          sq[i].t \in {"store", "finish"} => sq[i].keys \cap c = {}
    /\ \A c1, c2 \in uncarried : c1 # c2 => c1 \cap c2 = {}
    /\ \A c1, c2 \in carried : c1 # c2 => c1 \cap c2 = {}
    /\ \A c1 \in uncarried, c2 \in carried : c1 \cap c2 = {}

PacingIndInv ==
    /\ TypeOK
    /\ Safety
    /\ FlightPartitionInv

-----------------------------------------------------------------------------
(* Finite-set, sequence, and integer-division helpers.                     *)

LEMMA AllReqsTag ==
  \A q \in AllReqs :
    /\ (q.t = "store" => q \in [t : {"store"}, keys : SUBSET Keys])
    /\ (q.t = "finish" => q \in [t : {"finish"}, keys : SUBSET Keys, ok : BOOLEAN])
    /\ (q.t = "evict" => q \in [t : {"evict"}, keys : SUBSET Keys])
  BY ONLY Zenon DEF AllReqs

LEMMA CardKeySub ==
  ASSUME NEW S, S \subseteq Keys
  PROVE  IsFiniteSet(S) /\ Cardinality(S) \in Nat
  BY PacingAssumptions, FS_Subset, FS_CardinalityType DEF Sizes

LEMMA CardKeyDisjointUnion ==
  ASSUME NEW A, NEW B, A \subseteq Keys, B \subseteq Keys, A \cap B = {}
  PROVE  Cardinality(A \cup B) = Cardinality(A) + Cardinality(B)
  <1>1. IsFiniteSet(A) /\ IsFiniteSet(B) /\ Cardinality(A) \in Nat /\ Cardinality(B) \in Nat
    BY CardKeySub
  <1>2. Cardinality(A \cup B) = Cardinality(A) + Cardinality(B) - Cardinality(A \cap B)
    BY <1>1, FS_Union
  <1>3. Cardinality(A \cap B) = 0 BY A \cap B = {}, FS_EmptySet
  <1> QED BY <1>1, <1>2, <1>3

LEMMA CardKeyDiffSubset ==
  ASSUME NEW A, NEW B, A \subseteq Keys, B \subseteq A
  PROVE  Cardinality(A \ B) + Cardinality(B) = Cardinality(A)
  <1>1. (A \ B) \subseteq Keys /\ B \subseteq Keys /\ (A \ B) \cap B = {} /\ (A \ B) \cup B = A
    BY A \subseteq Keys, B \subseteq A
  <1> QED BY <1>1, CardKeyDisjointUnion

LEMMA DivMulLe ==
  ASSUME NEW a \in Nat, NEW b \in Nat, b >= 1
  PROVE  (a \div b) \in Nat /\ (a \div b) * b <= a
  BY ONLY a \in Nat, b \in Nat, b >= 1

LEMMA MulDistAdd ==
  ASSUME NEW a \in Nat, NEW b \in Nat, NEW c \in Nat
  PROVE  (a + b) * c = a * c + b * c
  BY ONLY a \in Nat, b \in Nat, c \in Nat

LEMMA MulNat ==
  ASSUME NEW a \in Nat, NEW b \in Nat
  PROVE  a * b \in Nat
  <1> DEFINE P(k) == k * b \in Nat
  <1>1. P(0) BY ONLY b \in Nat
  <1>2. ASSUME NEW k \in Nat, P(k) PROVE P(k + 1)
    <2>1. (k + 1) * b = k * b + 1 * b BY ONLY k \in Nat, 1 \in Nat, b \in Nat, MulDistAdd
    <2>2. 1 * b = b BY ONLY b \in Nat
    <2> QED BY ONLY <1>2, <2>1, <2>2, b \in Nat
  <1>3. \A k \in Nat : P(k) BY <1>1, <1>2, NI!NatInduction
  <1> QED BY <1>3, a \in Nat

LEMMA MulMonotone ==
  ASSUME NEW a \in Nat, NEW b \in Nat, NEW c \in Nat, a <= b
  PROVE  a * c <= b * c
  <1> DEFINE d == b - a
  <1>1. d \in Nat /\ b = a + d BY ONLY a \in Nat, b \in Nat, a <= b
  <1>2. b * c = a * c + d * c BY ONLY <1>1, a \in Nat, c \in Nat, MulDistAdd
  <1>3. a * c \in Nat /\ d * c \in Nat BY ONLY <1>1, a \in Nat, c \in Nat, MulNat
  <1> QED BY ONLY <1>2, <1>3

LEMMA DistinctAppend ==
  ASSUME NEW q \in Seq(Keys), DistinctSeq(q), NEW k \in Keys, k \notin Elems(q)
  PROVE  DistinctSeq(Append(q, k))
  <1>1. Len(q) \in Nat /\ Len(Append(q, k)) = Len(q) + 1
        /\ (\A i \in 1..Len(q) : Append(q, k)[i] = q[i])
        /\ Append(q, k)[Len(q) + 1] = k
    BY LenProperties, AppendProperties
  <1> SUFFICES ASSUME NEW i \in 1..Len(Append(q, k)), NEW j \in 1..Len(Append(q, k)), i # j
               PROVE  Append(q, k)[i] # Append(q, k)[j]
    BY DEF DistinctSeq
  <1>2. CASE i <= Len(q) /\ j <= Len(q)
    BY <1>1, <1>2, DistinctSeq(q) DEF DistinctSeq
  <1>3. CASE i <= Len(q) /\ j = Len(q) + 1
    <2>1. q[i] \in Elems(q) BY <1>1, <1>3 DEF Elems
    <2> QED BY <1>1, <1>3, <2>1, k \notin Elems(q)
  <1>4. CASE j <= Len(q) /\ i = Len(q) + 1
    <2>1. q[j] \in Elems(q) BY <1>1, <1>4 DEF Elems
    <2> QED BY <1>1, <1>4, <2>1, k \notin Elems(q)
  <1> QED BY <1>1, <1>2, <1>3, <1>4

\* Splitting a distinct `Keys` sequence at position `m` yields a prefix of exact
\* cardinality `m`, a distinct suffix, and a disjoint partition of `Elems(q)`.
LEMMA DistinctSplit ==
  ASSUME NEW q \in Seq(Keys), DistinctSeq(q), NEW m \in 1..Len(q)
  PROVE  LET batch == SubSeq(q, 1, m)
             rest == SubSeq(q, m + 1, Len(q))
         IN  /\ batch \in Seq(Keys) /\ rest \in Seq(Keys)
             /\ DistinctSeq(batch) /\ DistinctSeq(rest)
             /\ Elems(batch) \subseteq Elems(q) /\ Elems(rest) \subseteq Elems(q)
             /\ Elems(batch) \cap Elems(rest) = {}
             /\ Elems(batch) \cup Elems(rest) = Elems(q)
             /\ Cardinality(Elems(batch)) = m
  <1>1. Len(q) \in Nat /\ m \in Nat /\ m >= 1 /\ m <= Len(q) BY LenProperties
  <1> DEFINE batch == SubSeq(q, 1, m)
             rest == SubSeq(q, m + 1, Len(q))
  <1>2. batch \in Seq(Keys) /\ Len(batch) = m /\ \A i \in 1..m : batch[i] = q[i]
    <2>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(q) /\ 1 <= m
          /\ m - 1 + 1 = m /\ \A i \in 1..m : 1 + i - 1 = i
      BY <1>1
    <2> QED BY <2>1, SubSeqProp
  <1>3. rest \in Seq(Keys) /\ Len(rest) = Len(q) - m /\ \A i \in 1..(Len(q) - m) : rest[i] = q[m + i]
    <2>1. m + 1 \in Int /\ Len(q) \in Int /\ m + 1 >= 1 /\ Len(q) <= Len(q) BY <1>1
    <2>2. CASE m = Len(q) BY <2>1, <2>2, SubSeqProp, EmptySeq
    <2>3. CASE m < Len(q)
      <3>1. m + 1 <= Len(q) /\ Len(q) - (m + 1) + 1 = Len(q) - m
            /\ \A i \in 1..(Len(q) - m) : (m + 1) + i - 1 = m + i BY <1>1, <2>3
      <3> QED BY <2>1, <3>1, SubSeqProp
    <2> QED BY <1>1, <2>2, <2>3
  <1>4. DistinctSeq(batch) /\ DistinctSeq(rest)
    BY <1>1, <1>2, <1>3, DistinctSeq(q) DEF DistinctSeq
  <1>5. Elems(batch) \subseteq Elems(q) /\ Elems(rest) \subseteq Elems(q)
        /\ Elems(batch) \cap Elems(rest) = {} /\ Elems(batch) \cup Elems(rest) = Elems(q)
    <2>1. Elems(batch) \subseteq Elems(q) /\ Elems(rest) \subseteq Elems(q)
      BY <1>1, <1>2, <1>3 DEF Elems
    <2>2. Elems(batch) \cap Elems(rest) = {}
      <3> SUFFICES ASSUME NEW x \in Elems(batch), x \in Elems(rest) PROVE FALSE OBVIOUS
      <3>1. PICK i \in 1..m : batch[i] = x BY x \in Elems(batch), <1>2 DEF Elems
      <3>2. PICK j \in 1..(Len(q) - m) : rest[j] = x BY x \in Elems(rest), <1>3 DEF Elems
      <3>3. i \in 1..Len(q) /\ m + j \in 1..Len(q) /\ i # m + j /\ q[i] = q[m + j]
        BY <1>1, <1>2, <1>3, <3>1, <3>2
      <3> QED BY <3>3, DistinctSeq(q) DEF DistinctSeq
    <2>3. Elems(q) \subseteq Elems(batch) \cup Elems(rest)
      <3> SUFFICES ASSUME NEW x \in Elems(q) PROVE x \in Elems(batch) \cup Elems(rest) OBVIOUS
      <3>1. PICK i \in 1..Len(q) : q[i] = x BY x \in Elems(q) DEF Elems
      <3>2. CASE i <= m
        BY <1>2, <3>1, <3>2 DEF Elems
      <3>3. CASE i > m
        <4>1. i - m \in 1..(Len(q) - m) /\ rest[i - m] = q[i] BY <1>1, <1>3, <3>1, <3>3
        <4> QED BY <1>3, <3>1, <4>1 DEF Elems
      <3> QED BY <1>1, <3>1, <3>2, <3>3
    <2> QED BY <2>1, <2>2, <2>3
  <1>6. Cardinality(Elems(batch)) = m
    <2> DEFINE T(x) == TRUE
    <2>1. FilterSeq(batch, T) = batch
      <3> DEFINE P(s) == FilterSeq(s, T) = s
      <3>1. P(<<>>)
        <4>1. Len(<<>>) = 0 BY EmptySeq
        <4> QED BY ONLY <4>1, FoldZero, Isa DEF FilterSeq, P
      <3>2. \A s \in Seq(Keys), e \in Keys : P(s) => P(Append(s, e))
        <4> SUFFICES ASSUME NEW s \in Seq(Keys), NEW e \in Keys, P(s)
                     PROVE  FilterSeq(Append(s, e), T) = Append(s, e)
          BY DEF P
        <4>1. Len(s) \in Nat /\ Len(Append(s, e)) = Len(s) + 1
              /\ (\A i \in 1..Len(s) : Append(s, e)[i] = s[i])
              /\ Append(s, e)[Len(s) + 1] = e
          BY LenProperties, AppendProperties
        <4> DEFINE G1(acc, i) == IF T(Append(s, e)[i]) THEN Append(acc, Append(s, e)[i]) ELSE acc
                   G2(acc, i) == IF T(s[i]) THEN Append(acc, s[i]) ELSE acc
        <4>2. Fold(Len(s) + 1, <<>>, G1) = G1(Fold(Len(s), <<>>, G1), Len(s) + 1)
          <5>0. Len(s) \in Nat BY <4>1
          <5>1. HIDE DEF G1
          <5> QED BY ONLY <5>0, FoldStep, Isa
        <4>3. Fold(Len(s), <<>>, G1) = Fold(Len(s), <<>>, G2)
          <5>0. Len(s) \in Nat BY <4>1
          <5>1. \A i \in 1..Len(s) : \A acc : G1(acc, i) = G2(acc, i) BY <4>1 DEF G1, G2
          <5>2. HIDE DEF G1, G2
          <5> QED BY ONLY <5>0, <5>1, FoldExt, Isa
        <4>4. FilterSeq(Append(s, e), T) = Fold(Len(s) + 1, <<>>, G1)
              /\ FilterSeq(s, T) = Fold(Len(s), <<>>, G2)
          <5>0. Len(s) \in Nat /\ Len(Append(s, e)) = Len(s) + 1 BY <4>1
          <5>1. \A i \in 1..(Len(s) + 1) : \A acc :
                   (IF T(Append(s, e)[i]) THEN Append(acc, Append(s, e)[i]) ELSE acc) = G1(acc, i)
            BY DEF G1
          <5>2. \A i \in 1..Len(s) : \A acc :
                   (IF T(s[i]) THEN Append(acc, s[i]) ELSE acc) = G2(acc, i)
            BY DEF G2
          <5>3. HIDE DEF G1, G2
          <5> QED BY ONLY <5>0, <5>1, <5>2, FoldExt, Isa DEF FilterSeq
        <4> QED BY ONLY <4>1, <4>2, <4>3, <4>4, P(s), Isa DEF G1, T, P
      <3>3. HIDE DEF P
      <3>4. \A s \in Seq(Keys) : P(s) BY ONLY <3>1, <3>2, SequencesInductionAppend, Isa
      <3> QED BY <1>2, <3>4 DEF P
    <2>2. Len(FilterSeq(batch, T)) = Cardinality({x \in Elems(batch) : T(x)})
      <3>0. batch \in Seq(Keys) BY <1>2
      <3>1. HIDE DEF batch, T
      <3> QED BY ONLY <3>0, <1>4, FilterSeqProp, Isa
    <2>3. {x \in Elems(batch) : T(x)} = Elems(batch) BY DEF T
    <2> QED BY <1>2, <2>1, <2>2, <2>3
  <1> QED BY <1>2, <1>3, <1>4, <1>5, <1>6

-----------------------------------------------------------------------------
(* Initiation: `Init => PacingIndInv`.                                     *)

THEOREM PacingInitInv == Init => PacingIndInv
  <1> SUFFICES ASSUME Init PROVE PacingIndInv OBVIOUS
  <1> USE PacingAssumptions DEF Init, Design, Sizes
  <1>1. Cardinality({}) = 0 /\ Elems(<<>>) = {} /\ DistinctSeq(<<>>)
    BY FS_EmptySet, ElemsEmpty, EmptySeq DEF DistinctSeq
  <1>2. TypeOK BY EmptySeq DEF TypeOK, AllReqs
  <1>3. BudgetBounded /\ InFlightExact /\ NoEvictWhileStoring /\ CarrierAndWaveBounded
    BY <1>1, EmptySeq DEF BudgetBounded, BudgetCap, Max, InFlightExact,
                          NoEvictWhileStoring, CarrierAndWaveBounded
  <1>4. FlightPartitionInv BY <1>1, EmptySeq DEF FlightPartitionInv
  <1> QED BY <1>2, <1>3, <1>4 DEF PacingIndInv, Safety

-----------------------------------------------------------------------------
(* Preservation of `PacingIndInv` by every action of `Next`.               *)

LEMMA OfferStep ==
  ASSUME PacingIndInv, \E k \in Keys : Offer(k)
  PROVE  PacingIndInv'
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1>1. PICK k \in Keys : Offer(k) OBVIOUS
  <1>2. /\ k \in dev /\ k \notin offered /\ k \notin reclaimed
        /\ offered' = offered \cup {k}
        /\ storing' = storing \cup {k}
        /\ pendingQ' = Append(pendingQ, k)
        /\ UNCHANGED <<dev, host, failed, retried, reclaimed, inFlightKeys, inFlightBytes,
                       behindStores, sq, uncarried, carried, pendingCarrier, batchesInFlight>>
    BY <1>1 DEF Offer
  <1>3. k \notin storing /\ k \notin inFlightKeys /\ k \notin Elems(pendingQ)
        /\ Elems(pendingQ') = Elems(pendingQ) \cup {k}
        /\ DistinctSeq(pendingQ')
    <2>1. k \notin storing BY <1>2 DEF FlightPartitionInv
    <2>2. k \notin inFlightKeys /\ k \notin Elems(pendingQ) BY <2>1 DEF InFlightExact
    <2>3. Elems(pendingQ') = Elems(pendingQ) \cup {k} /\ DistinctSeq(pendingQ')
      BY <1>2, <2>2, ElemsAppend, DistinctAppend DEF TypeOK, FlightPartitionInv
    <2> QED BY <2>1, <2>2, <2>3
  <1>4. TypeOK' /\ BudgetBounded' /\ InFlightExact' /\ CarrierAndWaveBounded'
    BY <1>2, <1>3, AppendProperties DEF TypeOK, BudgetBounded, InFlightExact, CarrierAndWaveBounded
  <1>5. NoEvictWhileStoring'
    BY <1>2 DEF NoEvictWhileStoring, FlightPartitionInv
  <1>6. FlightPartitionInv'
    BY <1>2, <1>3 DEF FlightPartitionInv
  <1> QED BY <1>4, <1>5, <1>6

LEMMA ReofferStep ==
  ASSUME PacingIndInv, \E k \in Keys : Reoffer(k)
  PROVE  PacingIndInv'
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1>1. PICK k \in Keys : Reoffer(k) OBVIOUS
  <1>2. /\ ~retried /\ k \in failed /\ k \in dev /\ k \notin storing /\ k \notin reclaimed
        /\ retried' = TRUE /\ failed' = failed \ {k}
        /\ storing' = storing \cup {k} /\ pendingQ' = Append(pendingQ, k)
        /\ UNCHANGED <<dev, host, offered, reclaimed, inFlightKeys, inFlightBytes,
                       behindStores, sq, uncarried, carried, pendingCarrier, batchesInFlight>>
    BY <1>1 DEF Reoffer
  <1>3. k \in offered /\ k \notin inFlightKeys /\ k \notin Elems(pendingQ)
        /\ Elems(pendingQ') = Elems(pendingQ) \cup {k}
        /\ DistinctSeq(pendingQ')
    <2>1. k \in offered BY <1>2 DEF FlightPartitionInv
    <2>2. k \notin inFlightKeys /\ k \notin Elems(pendingQ) BY <1>2 DEF InFlightExact
    <2>3. Elems(pendingQ') = Elems(pendingQ) \cup {k} /\ DistinctSeq(pendingQ')
      BY <1>2, <2>2, ElemsAppend, DistinctAppend DEF TypeOK, FlightPartitionInv
    <2> QED BY <2>1, <2>2, <2>3
  <1>4. TypeOK' /\ BudgetBounded' /\ InFlightExact' /\ CarrierAndWaveBounded'
    BY <1>2, <1>3, AppendProperties DEF TypeOK, BudgetBounded, InFlightExact, CarrierAndWaveBounded
  <1>5. NoEvictWhileStoring'
    BY <1>2 DEF NoEvictWhileStoring, FlightPartitionInv
  <1>6. FlightPartitionInv'
    BY <1>2, <1>3 DEF FlightPartitionInv
  <1> QED BY <1>4, <1>5, <1>6

LEMMA ReclaimStep ==
  ASSUME PacingIndInv, \E k \in Keys : Reclaim(k)
  PROVE  PacingIndInv'
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1>0. ~On("EvictBeforeStore") BY DEF On
  <1>1. PICK k \in Keys : Reclaim(k) OBVIOUS
  <1>2. /\ k \in dev /\ k \notin reclaimed
        /\ reclaimed' = reclaimed \cup {k}
        /\ failed' = failed \ {k}
        /\ UNCHANGED <<dev, host, offered, retried, pendingQ, storing, inFlightKeys, inFlightBytes,
                       uncarried, carried, pendingCarrier, batchesInFlight>>
    BY <1>1 DEF Reclaim
  <1>3. CASE k \in storing
    <2>1. behindStores' = behindStores \cup {k} /\ sq' = sq
      BY <1>0, <1>1, <1>3 DEF Reclaim
    <2> QED BY <1>2, <2>1 DEF TypeOK, BudgetBounded, InFlightExact, NoEvictWhileStoring,
                              CarrierAndWaveBounded, FlightPartitionInv
  <1>4. CASE k \notin storing
    <2> DEFINE eq == EvictReq({k})
    <2>1. sq' = Append(sq, eq) /\ behindStores' = behindStores
      BY <1>1, <1>4 DEF Reclaim
    <2>2. eq \in AllReqs /\ eq.t = "evict" /\ eq.keys = {k}
          /\ sq' \in Seq(AllReqs) /\ Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
          /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i]) /\ sq'[Len(sq) + 1] = eq
      BY <2>1, AppendProperties, LenProperties DEF TypeOK, eq, EvictReq, AllReqs
    <2> QED BY <1>2, <1>4, <2>1, <2>2 DEF TypeOK, BudgetBounded, InFlightExact, NoEvictWhileStoring,
                                          CarrierAndWaveBounded, FlightPartitionInv
  <1> QED BY <1>3, <1>4

LEMMA FlushStoresStep ==
  ASSUME PacingIndInv, FlushStores
  PROVE  PacingIndInv'
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1>0. ~On("UnpacedStore") /\ ~On("OversizeWave") BY DEF On
  <1> DEFINE remaining == SatSub(CopyBudget, inFlightBytes)
             byBudget == IF inFlightBytes = 0 THEN Max(1, remaining \div BlockBytes) ELSE remaining \div BlockBytes
             limit == Min(byBudget, Min(MaxWave, Len(pendingQ)))
             batch == SubSeq(pendingQ, 1, limit)
             ks == Elems(batch)
             rest == SubSeq(pendingQ, limit + 1, Len(pendingQ))
             sqNew == StoreReq(ks)
  <1>1. /\ pendingQ # <<>> /\ limit > 0
        /\ pendingQ' = rest
        /\ inFlightKeys' = inFlightKeys \cup ks
        /\ inFlightBytes' = inFlightBytes + Cardinality(ks) * BlockBytes
        /\ sq' = Append(sq, sqNew)
        /\ UNCHANGED <<dev, host, offered, failed, retried, reclaimed, storing, behindStores,
                       uncarried, carried, pendingCarrier, batchesInFlight>>
    BY <1>0, FlushStores DEF FlushStores
  <1>2. /\ Len(pendingQ) \in Nat /\ Len(pendingQ) >= 1
        /\ remaining \in Nat /\ (remaining \div BlockBytes) \in Nat
        /\ (remaining \div BlockBytes) * BlockBytes <= remaining
        /\ byBudget \in Nat
        /\ limit \in 1..Len(pendingQ) /\ limit <= MaxWave /\ limit <= byBudget
    <2>1. Len(pendingQ) \in Nat /\ Len(pendingQ) >= 1 BY <1>1, LenProperties, EmptySeq DEF TypeOK
    <2>2. remaining \in Nat BY DEF TypeOK, remaining, SatSub
    <2>3. (remaining \div BlockBytes) \in Nat /\ (remaining \div BlockBytes) * BlockBytes <= remaining
      BY <2>2, DivMulLe
    <2>4. byBudget \in Nat BY <2>3 DEF byBudget, Max
    <2> QED BY <1>1, <2>1, <2>2, <2>3, <2>4 DEF limit, Min
  <1>3. /\ batch \in Seq(Keys) /\ rest \in Seq(Keys)
        /\ DistinctSeq(rest)
        /\ ks \subseteq Elems(pendingQ) /\ Elems(rest) \subseteq Elems(pendingQ)
        /\ ks \cap Elems(rest) = {} /\ ks \cup Elems(rest) = Elems(pendingQ)
        /\ Cardinality(ks) = limit
    BY <1>2, DistinctSplit DEF TypeOK, FlightPartitionInv, batch, ks, rest
  <1>4. /\ ks \subseteq Keys /\ inFlightKeys \cap ks = {}
        /\ Cardinality(inFlightKeys') = Cardinality(inFlightKeys) + limit
        /\ inFlightBytes' = Cardinality(inFlightKeys') * BlockBytes
    <2>1. Elems(pendingQ) \subseteq Keys BY ElemsSubset DEF TypeOK
    <2>2. ks \subseteq Keys /\ inFlightKeys \cap ks = {}
      BY <1>3, <2>1 DEF InFlightExact
    <2>3. Cardinality(inFlightKeys') = Cardinality(inFlightKeys) + Cardinality(ks)
      BY <1>1, <2>2, CardKeyDisjointUnion DEF TypeOK
    <2>4. Cardinality(inFlightKeys) \in Nat BY CardKeySub DEF TypeOK
    <2> QED BY <1>1, <1>2, <1>3, <2>2, <2>3, <2>4 DEF InFlightExact
  <1>5. BudgetBounded'
    <2>1. CASE inFlightBytes = 0
      <3>1. remaining = CopyBudget BY <2>1 DEF remaining, SatSub
      <3>2. CASE (CopyBudget \div BlockBytes) >= 1
        <4>1. byBudget = CopyBudget \div BlockBytes /\ (CopyBudget \div BlockBytes) \in Nat
              /\ limit \in Nat /\ limit <= CopyBudget \div BlockBytes /\ BlockBytes \in Nat
          BY <1>2, <2>1, <3>1, <3>2 DEF byBudget, Max
        <4>2. limit * BlockBytes <= (CopyBudget \div BlockBytes) * BlockBytes
          BY ONLY <4>1, MulMonotone
        <4>3. (CopyBudget \div BlockBytes) * BlockBytes <= CopyBudget
          BY <1>2, <3>1
        <4> QED BY <1>1, <1>2, <1>3, <2>1, <4>2, <4>3 DEF BudgetBounded, BudgetCap, Max
      <3>3. CASE ~(CopyBudget \div BlockBytes >= 1)
        <4>1. byBudget = 1 BY <1>2, <2>1, <3>1, <3>3 DEF byBudget, Max
        <4>2. limit = 1 BY <1>2, <4>1
        <4> QED BY <1>1, <1>3, <2>1, <4>2 DEF BudgetBounded, BudgetCap, Max
      <3> QED BY <3>2, <3>3
    <2>2. CASE inFlightBytes > 0
      <3>1. byBudget = remaining \div BlockBytes BY <2>2 DEF byBudget
      <3>2. remaining >= BlockBytes
        <4>1. remaining \div BlockBytes >= 1 BY <1>2, <3>1
        <4> QED BY <1>2, <4>1
      <3>3. inFlightBytes < CopyBudget /\ remaining = CopyBudget - inFlightBytes
        BY <3>2 DEF TypeOK, remaining, SatSub
      <3>4. limit * BlockBytes <= (remaining \div BlockBytes) * BlockBytes
        BY <1>2, <3>1, MulMonotone
      <3> QED BY <1>1, <1>2, <1>3, <3>3, <3>4 DEF TypeOK, BudgetBounded, BudgetCap, Max
    <2> QED BY <2>1, <2>2 DEF TypeOK
  <1>6. /\ sqNew \in AllReqs /\ sqNew.t = "store" /\ sqNew.keys = ks
        /\ sq' \in Seq(AllReqs) /\ Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
        /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i]) /\ sq'[Len(sq) + 1] = sqNew
    BY <1>1, <1>4, AppendProperties, LenProperties DEF TypeOK, sqNew, StoreReq, AllReqs
  <1>7. TypeOK' /\ InFlightExact' /\ NoEvictWhileStoring' /\ CarrierAndWaveBounded'
    BY <1>1, <1>2, <1>3, <1>4, <1>6 DEF TypeOK, InFlightExact, NoEvictWhileStoring, CarrierAndWaveBounded
  <1>8. FlightPartitionInv'
    <2>1. \A i \in 1..Len(sq) : sq[i].t \in {"store", "finish"} => sq[i].keys \cap ks = {}
      BY <1>4 DEF FlightPartitionInv
    <2>2. \A c \in uncarried \cup carried : ks \cap c = {}
      BY <1>4 DEF FlightPartitionInv
    <2>3. \A i, j \in 1..Len(sq') :
             i # j /\ sq'[i].t \in {"store", "finish"} /\ sq'[j].t \in {"store", "finish"} =>
                sq'[i].keys \cap sq'[j].keys = {}
      <3> SUFFICES ASSUME NEW i \in 1..Len(sq'), NEW j \in 1..Len(sq'), i # j,
                          sq'[i].t \in {"store", "finish"}, sq'[j].t \in {"store", "finish"}
                   PROVE  sq'[i].keys \cap sq'[j].keys = {} OBVIOUS
      <3>1. CASE i <= Len(sq) /\ j <= Len(sq) BY <1>6, <3>1 DEF FlightPartitionInv
      <3>2. CASE i <= Len(sq) /\ j = Len(sq) + 1 BY <1>6, <2>1, <3>2
      <3>3. CASE j <= Len(sq) /\ i = Len(sq) + 1 BY <1>6, <2>1, <3>3
      <3> QED BY <1>6, <3>1, <3>2, <3>3
    <2>4. \A i \in 1..Len(sq'), c \in uncarried' \cup carried' :
             sq'[i].t \in {"store", "finish"} => sq'[i].keys \cap c = {}
      BY <1>1, <1>6, <2>2 DEF FlightPartitionInv
    <2> QED BY <1>1, <1>3, <1>4, <1>6, <2>3, <2>4 DEF FlightPartitionInv
  <1> QED BY <1>5, <1>7, <1>8

\* Shared `ApplyEnded` preservation for `PoolStoreDirect`, `PoolStoreFailed`,
\* `PoolStoreCopy`, and `PoolFinish`.
LEMMA ApplyEndedCore ==
  ASSUME PacingIndInv,
         NEW ended, ended \subseteq inFlightKeys,
         NEW newHost, newHost \subseteq Keys,
         NEW isFailed \in BOOLEAN,
         NEW restSq \in Seq(AllReqs),
         ApplyEnded(ended, newHost, isFailed, FALSE, restSq)
  PROVE  /\ inFlightKeys' = inFlightKeys \ ended
         /\ inFlightKeys' \subseteq Keys
         /\ inFlightBytes' \in Nat
         /\ inFlightBytes' <= BudgetCap
         /\ inFlightBytes' = Cardinality(inFlightKeys') * BlockBytes
         /\ inFlightKeys' \cap Elems(pendingQ) = {}
         /\ storing' = inFlightKeys' \cup Elems(pendingQ)
         /\ storing' \subseteq dev
         /\ storing' \subseteq offered
         /\ failed' \subseteq offered
         /\ behindStores' \subseteq reclaimed
         /\ sq' \in Seq(AllReqs)
         /\ (behindStores \cap ended = {} => sq' = restSq)
         /\ (behindStores \cap ended # {} =>
               sq' = Append(restSq, EvictReq(behindStores \cap ended))
               /\ (behindStores \cap ended) \subseteq reclaimed
               /\ (behindStores \cap ended) \cap storing' = {})
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1> DEFINE evictNow == behindStores \cap ended
  <1>1. /\ inFlightKeys' = inFlightKeys \ ended
        /\ inFlightBytes' = SatSub(inFlightBytes, Cardinality(ended) * BlockBytes)
        /\ storing' = storing \ ended
        /\ host' = host \cup newHost
        /\ failed' = IF isFailed THEN failed \cup (ended \ reclaimed) ELSE failed
        /\ behindStores' = behindStores \ evictNow
        /\ sq' = IF evictNow # {} THEN Append(restSq, EvictReq(evictNow)) ELSE restSq
    BY ApplyEnded(ended, newHost, isFailed, FALSE, restSq) DEF ApplyEnded
  <1>2. /\ ended \subseteq Keys /\ inFlightKeys' \subseteq Keys
        /\ Cardinality(inFlightKeys') \in Nat /\ Cardinality(ended) \in Nat
        /\ Cardinality(inFlightKeys') + Cardinality(ended) = Cardinality(inFlightKeys)
    BY <1>1, ended \subseteq inFlightKeys, CardKeyDiffSubset, CardKeySub DEF TypeOK
  <1>3. /\ inFlightBytes' = Cardinality(inFlightKeys') * BlockBytes
        /\ inFlightBytes' \in Nat
        /\ inFlightBytes' <= inFlightBytes
        /\ inFlightBytes' <= BudgetCap
    <2>1. inFlightBytes = Cardinality(inFlightKeys') * BlockBytes + Cardinality(ended) * BlockBytes
      BY <1>2, MulDistAdd DEF InFlightExact
    <2>2. Cardinality(inFlightKeys') * BlockBytes \in Nat /\ Cardinality(ended) * BlockBytes \in Nat
      BY <1>2, MulNat
    <2> QED BY <1>1, <1>2, <2>1, <2>2 DEF TypeOK, InFlightExact, BudgetBounded, BudgetCap, Max, SatSub
  <1>4. /\ inFlightKeys' \cap Elems(pendingQ) = {}
        /\ storing' = inFlightKeys' \cup Elems(pendingQ)
        /\ storing' \subseteq dev
        /\ storing' \subseteq offered
        /\ failed' \subseteq offered
        /\ behindStores' \subseteq reclaimed
    BY <1>1, ended \subseteq inFlightKeys DEF InFlightExact, NoEvictWhileStoring, FlightPartitionInv
  <1>5. /\ evictNow \subseteq Keys /\ evictNow \subseteq reclaimed /\ evictNow \cap storing' = {}
        /\ EvictReq(evictNow) \in AllReqs
        /\ sq' \in Seq(AllReqs)
    BY <1>1, <1>2, AppendProperties DEF evictNow, EvictReq, AllReqs, FlightPartitionInv
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA PoolStoreOrFinishSteps ==
  ASSUME PacingIndInv,
         (\E allHeld \in BOOLEAN : PoolStoreDirect(allHeld))
         \/ PoolStoreFailed
         \/ (\E copied \in SUBSET Keys : PoolStoreCopy(copied))
         \/ PoolFinish
  PROVE  PacingIndInv'
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1>0. On("LeakOnSkip") = FALSE /\ On("CarrierStorm") = FALSE BY DEF On
  <1> DEFINE q == Head(sq)
             rest == Tail(sq)
  <1>1. /\ sq # <<>> /\ q \in AllReqs /\ rest \in Seq(AllReqs)
        /\ Len(sq) \in Nat /\ Len(sq) >= 1 /\ Len(rest) = Len(sq) - 1
        /\ q = sq[1] /\ (\A i \in 1..Len(rest) : rest[i] = sq[i + 1])
        /\ q.t \in {"store", "finish"}
        /\ q.keys \subseteq inFlightKeys
        /\ (\A i \in 1..Len(rest) : rest[i].t \in {"store", "finish"} => rest[i].keys \cap q.keys = {})
        /\ (\A c \in uncarried \cup carried : q.keys \cap c = {})
    <2>1. sq # <<>> /\ q.t \in {"store", "finish"}
      BY (\E allHeld \in BOOLEAN : PoolStoreDirect(allHeld)) \/ PoolStoreFailed
         \/ (\E copied \in SUBSET Keys : PoolStoreCopy(copied)) \/ PoolFinish
      DEF PoolStoreDirect, PoolStoreFailed, PoolStoreCopy, PoolFinish
    <2>2. q \in AllReqs /\ rest \in Seq(AllReqs) /\ Len(sq) \in Nat /\ Len(sq) >= 1
          /\ Len(rest) = Len(sq) - 1 /\ q = sq[1] /\ (\A i \in 1..Len(rest) : rest[i] = sq[i + 1])
      BY <2>1, HeadTailProperties, LenProperties DEF TypeOK
    <2>3. q.keys \subseteq inFlightKeys
          /\ (\A i \in 1..Len(rest) : rest[i].t \in {"store", "finish"} => rest[i].keys \cap q.keys = {})
          /\ (\A c \in uncarried \cup carried : q.keys \cap c = {})
      <3>1. 1 \in 1..Len(sq) /\ \A i \in 1..Len(rest) : i + 1 \in 1..Len(sq) /\ i + 1 # 1
        BY <2>2
      <3> QED BY <2>1, <2>2, <3>1 DEF FlightPartitionInv
    <2> QED BY <2>1, <2>2, <2>3
  <1>2. CASE (\E allHeld \in BOOLEAN : PoolStoreDirect(allHeld)) \/ PoolStoreFailed \/ PoolFinish
    <2>1. \E newHost \in SUBSET Keys, isFailed \in BOOLEAN :
             ApplyEnded(q.keys, newHost, isFailed, FALSE, rest)
      <3>1. CASE \E allHeld \in BOOLEAN : PoolStoreDirect(allHeld)
        <4>1. PICK allHeld \in BOOLEAN : PoolStoreDirect(allHeld) BY <3>1
        <4>2. (IF allHeld THEN q.keys \cap dev ELSE {}) \subseteq Keys BY DEF TypeOK
        <4> QED BY <4>1, <4>2 DEF PoolStoreDirect
      <3>2. CASE PoolStoreFailed
        BY <3>2 DEF PoolStoreFailed
      <3>3. CASE PoolFinish
        <4>1. (IF q.ok THEN q.keys \cap dev ELSE {}) \subseteq Keys /\ (~q.ok) \in BOOLEAN
          BY <1>1, <3>3, AllReqsTag DEF TypeOK, PoolFinish
        <4> QED BY <3>3, <4>1 DEF PoolFinish
      <3> QED BY <1>2, <3>1, <3>2, <3>3
    <2>2. UNCHANGED <<dev, offered, retried, reclaimed, pendingQ, uncarried, carried,
                      pendingCarrier, batchesInFlight>>
      BY <1>2 DEF PoolStoreDirect, PoolStoreFailed, PoolFinish
    <2>3. PICK newHost \in SUBSET Keys, isFailed \in BOOLEAN :
             ApplyEnded(q.keys, newHost, isFailed, FALSE, rest)
      BY <2>1
    <2> DEFINE evictNow == behindStores \cap q.keys
    <2>4. /\ inFlightKeys' = inFlightKeys \ q.keys
          /\ inFlightBytes' \in Nat /\ inFlightBytes' <= BudgetCap
          /\ inFlightBytes' = Cardinality(inFlightKeys') * BlockBytes
          /\ inFlightKeys' \cap Elems(pendingQ) = {}
          /\ storing' = inFlightKeys' \cup Elems(pendingQ)
          /\ storing' \subseteq dev /\ storing' \subseteq offered /\ failed' \subseteq offered
          /\ behindStores' \subseteq reclaimed /\ sq' \in Seq(AllReqs)
          /\ (evictNow = {} => sq' = rest)
          /\ (evictNow # {} =>
                sq' = Append(rest, EvictReq(evictNow))
                /\ evictNow \subseteq reclaimed /\ evictNow \cap storing' = {})
      BY <1>1, <2>3, ApplyEndedCore
    <2>5. \A i \in 1..Len(sq') :
             /\ (sq'[i].t = "evict" => sq'[i].keys \cap storing' = {} /\ sq'[i].keys \subseteq reclaimed)
             /\ (sq'[i].t = "store" => Cardinality(sq'[i].keys) >= 1 /\ Cardinality(sq'[i].keys) <= MaxWave)
             /\ (sq'[i].t \in {"store", "finish"} => i \in 1..Len(rest) /\ sq'[i] = rest[i])
      <3>1. CASE evictNow = {}
        <4>1. sq' = rest BY <2>4, <3>1
        <4>2. storing' \subseteq storing BY <2>3 DEF ApplyEnded
        <4> QED BY <1>1, <4>1, <4>2 DEF NoEvictWhileStoring, CarrierAndWaveBounded, FlightPartitionInv
      <3>2. CASE evictNow # {}
        <4>1. sq' = Append(rest, EvictReq(evictNow)) /\ Len(sq') = Len(rest) + 1
              /\ (\A i \in 1..Len(rest) : sq'[i] = rest[i])
              /\ sq'[Len(rest) + 1] = EvictReq(evictNow)
              /\ EvictReq(evictNow).t = "evict" /\ EvictReq(evictNow).keys = evictNow
          BY <1>1, <2>4, <3>2, AppendProperties, LenProperties DEF EvictReq, AllReqs, TypeOK
        <4>2. storing' \subseteq storing BY <2>3 DEF ApplyEnded
        <4> QED BY <1>1, <2>4, <3>2, <4>1, <4>2 DEF NoEvictWhileStoring, CarrierAndWaveBounded, FlightPartitionInv
      <3> QED BY <3>1, <3>2
    <2>6. TypeOK' /\ BudgetBounded' /\ InFlightExact' /\ NoEvictWhileStoring' /\ CarrierAndWaveBounded'
      BY <2>2, <2>3, <2>4, <2>5 DEF TypeOK, BudgetBounded, InFlightExact,
                                   NoEvictWhileStoring, CarrierAndWaveBounded, ApplyEnded
    <2>7. FlightPartitionInv'
      BY <1>1, <2>2, <2>4, <2>5 DEF FlightPartitionInv
    <2> QED BY <2>6, <2>7
  <1>3. CASE \E copied \in SUBSET Keys : PoolStoreCopy(copied)
    <2>1. PICK copied \in SUBSET Keys : PoolStoreCopy(copied) BY <1>3
    <2> DEFINE skipped == q.keys \ copied
               evictNow == behindStores \cap skipped
    <2>2. /\ copied # {} /\ copied \subseteq q.keys \cap dev
          /\ skipped \subseteq inFlightKeys /\ copied \cap skipped = {}
          /\ ApplyEnded(skipped, {}, FALSE, FALSE, rest)
          /\ uncarried' = uncarried \cup {copied}
          /\ pendingCarrier' = TRUE
          /\ UNCHANGED <<dev, offered, retried, reclaimed, pendingQ, carried, batchesInFlight>>
      BY <1>0, <1>1, <2>1 DEF PoolStoreCopy, On, skipped
    <2>3. /\ inFlightKeys' = inFlightKeys \ skipped
          /\ inFlightBytes' \in Nat /\ inFlightBytes' <= BudgetCap
          /\ inFlightBytes' = Cardinality(inFlightKeys') * BlockBytes
          /\ inFlightKeys' \cap Elems(pendingQ) = {}
          /\ storing' = inFlightKeys' \cup Elems(pendingQ)
          /\ storing' \subseteq dev /\ storing' \subseteq offered /\ failed' \subseteq offered
          /\ behindStores' \subseteq reclaimed /\ sq' \in Seq(AllReqs)
          /\ (evictNow = {} => sq' = rest)
          /\ (evictNow # {} =>
                sq' = Append(rest, EvictReq(evictNow))
                /\ evictNow \subseteq reclaimed /\ evictNow \cap storing' = {})
      <3>1. {} \subseteq Keys /\ FALSE \in BOOLEAN OBVIOUS
      <3> QED BY <1>1, <2>2, <3>1, ApplyEndedCore
    <2>4. \A i \in 1..Len(sq') :
             /\ (sq'[i].t = "evict" => sq'[i].keys \cap storing' = {} /\ sq'[i].keys \subseteq reclaimed)
             /\ (sq'[i].t = "store" => Cardinality(sq'[i].keys) >= 1 /\ Cardinality(sq'[i].keys) <= MaxWave)
             /\ (sq'[i].t \in {"store", "finish"} => i \in 1..Len(rest) /\ sq'[i] = rest[i])
      <3>1. CASE evictNow = {}
        <4>1. sq' = rest /\ storing' \subseteq storing BY <2>2, <2>3, <3>1 DEF ApplyEnded
        <4> QED BY <1>1, <4>1 DEF NoEvictWhileStoring, CarrierAndWaveBounded, FlightPartitionInv
      <3>2. CASE evictNow # {}
        <4>1. sq' = Append(rest, EvictReq(evictNow)) /\ Len(sq') = Len(rest) + 1
              /\ (\A i \in 1..Len(rest) : sq'[i] = rest[i])
              /\ sq'[Len(rest) + 1] = EvictReq(evictNow)
              /\ EvictReq(evictNow).t = "evict" /\ EvictReq(evictNow).keys = evictNow
          BY <1>1, <2>3, <3>2, AppendProperties, LenProperties DEF EvictReq, AllReqs, TypeOK
        <4>2. storing' \subseteq storing BY <2>2 DEF ApplyEnded
        <4> QED BY <1>1, <2>3, <3>2, <4>1, <4>2 DEF NoEvictWhileStoring, CarrierAndWaveBounded, FlightPartitionInv
      <3> QED BY <3>1, <3>2
    <2>5. TypeOK' /\ BudgetBounded' /\ InFlightExact' /\ NoEvictWhileStoring' /\ CarrierAndWaveBounded'
      BY <2>2, <2>3, <2>4 DEF TypeOK, BudgetBounded, InFlightExact,
                              NoEvictWhileStoring, CarrierAndWaveBounded, ApplyEnded
    <2>6. FlightPartitionInv'
      BY <1>1, <2>2, <2>3, <2>4 DEF FlightPartitionInv
    <2> QED BY <2>5, <2>6
  <1> QED BY <1>2, <1>3

LEMMA PoolEvictStep ==
  ASSUME PacingIndInv, PoolEvict
  PROVE  PacingIndInv'
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1>1. /\ sq # <<>> /\ Head(sq).t = "evict"
        /\ dev' = dev \ Head(sq).keys /\ sq' = Tail(sq)
        /\ UNCHANGED <<host, offered, failed, retried, reclaimed, pendingQ, storing,
                       inFlightKeys, inFlightBytes, behindStores, uncarried, carried,
                       pendingCarrier, batchesInFlight>>
    BY PoolEvict DEF PoolEvict
  <1>2. Len(sq) \in Nat /\ Len(sq) >= 1 /\ Head(sq) = sq[1] /\ sq' \in Seq(AllReqs)
        /\ Len(sq') = Len(sq) - 1 /\ (\A i \in 1..Len(sq') : sq'[i] = sq[i + 1])
    BY <1>1, HeadTailProperties, LenProperties DEF TypeOK
  <1>3. Head(sq).keys \cap storing = {} /\ storing \subseteq dev'
    <2>1. 1 \in 1..Len(sq) BY <1>2
    <2>2. Head(sq).keys \cap storing = {} BY <1>1, <1>2, <2>1 DEF NoEvictWhileStoring
    <2> QED BY <1>1, <2>2 DEF NoEvictWhileStoring
  <1>4. \A i \in 1..Len(sq') : i + 1 \in 2..Len(sq) /\ sq'[i] = sq[i + 1]
    BY <1>2
  <1>5. TypeOK' /\ BudgetBounded' /\ InFlightExact' /\ NoEvictWhileStoring' /\ CarrierAndWaveBounded'
    BY <1>1, <1>2, <1>3, <1>4 DEF TypeOK, BudgetBounded, InFlightExact, NoEvictWhileStoring,
                                  CarrierAndWaveBounded
  <1>6. FlightPartitionInv'
    BY <1>1, <1>2, <1>4 DEF FlightPartitionInv
  <1> QED BY <1>5, <1>6

LEMMA BatchAndCopySteps ==
  ASSUME PacingIndInv,
         LaunchBatch \/ (\E ks \in carried, ok \in BOOLEAN : FinishCopy(ks, ok)) \/ EndBatch
  PROVE  PacingIndInv'
  <1> USE PacingAssumptions DEF PacingIndInv, Design, Sizes, Safety
  <1>1. CASE LaunchBatch
    <2>1. /\ batchesInFlight < QueueDepth /\ batchesInFlight' = batchesInFlight + 1
          /\ carried' = carried \cup uncarried /\ uncarried' = {} /\ pendingCarrier' = FALSE
          /\ UNCHANGED <<dev, host, offered, failed, retried, reclaimed, pendingQ, storing,
                         inFlightKeys, inFlightBytes, behindStores, sq>>
      BY <1>1 DEF LaunchBatch
    <2>2. uncarried' \cup carried' = uncarried \cup carried
      BY <2>1
    <2>3. \A c1, c2 \in carried' : c1 # c2 => c1 \cap c2 = {}
      <3> SUFFICES ASSUME NEW c1 \in carried', NEW c2 \in carried', c1 # c2
                   PROVE  c1 \cap c2 = {} OBVIOUS
      <3>1. CASE c1 \in carried /\ c2 \in carried BY <3>1 DEF FlightPartitionInv
      <3>2. CASE c1 \in uncarried /\ c2 \in uncarried BY <3>2 DEF FlightPartitionInv
      <3>3. CASE c1 \in uncarried /\ c2 \in carried BY <3>3 DEF FlightPartitionInv
      <3>4. CASE c1 \in carried /\ c2 \in uncarried BY <3>4 DEF FlightPartitionInv
      <3> QED BY <2>1, <3>1, <3>2, <3>3, <3>4
    <2>4. TypeOK' /\ BudgetBounded' /\ InFlightExact' /\ NoEvictWhileStoring' /\ CarrierAndWaveBounded'
      BY <2>1 DEF TypeOK, BudgetBounded, InFlightExact, NoEvictWhileStoring, CarrierAndWaveBounded
    <2>5. FlightPartitionInv'
      BY <2>1, <2>2, <2>3 DEF FlightPartitionInv
    <2> QED BY <2>4, <2>5
  <1>2. CASE \E ks \in carried, ok \in BOOLEAN : FinishCopy(ks, ok)
    <2>1. PICK ks \in carried, ok \in BOOLEAN : FinishCopy(ks, ok) BY <1>2
    <2> DEFINE fq == FinishReq(ks, ok)
    <2>2. /\ ks \subseteq Keys /\ ks \subseteq inFlightKeys
          /\ carried' = carried \ {ks} /\ sq' = Append(sq, fq)
          /\ UNCHANGED <<dev, host, offered, failed, retried, reclaimed, pendingQ, storing,
                         inFlightKeys, inFlightBytes, behindStores, uncarried,
                         pendingCarrier, batchesInFlight>>
      BY <2>1 DEF FinishCopy, TypeOK, FlightPartitionInv
    <2>3. /\ fq \in AllReqs /\ fq.t = "finish" /\ fq.keys = ks
          /\ sq' \in Seq(AllReqs) /\ Len(sq) \in Nat /\ Len(sq') = Len(sq) + 1
          /\ (\A i \in 1..Len(sq) : sq'[i] = sq[i]) /\ sq'[Len(sq) + 1] = fq
      BY <2>2, AppendProperties, LenProperties DEF TypeOK, fq, FinishReq, AllReqs
    <2>4. TypeOK' /\ BudgetBounded' /\ InFlightExact' /\ NoEvictWhileStoring' /\ CarrierAndWaveBounded'
      BY <2>2, <2>3 DEF TypeOK, BudgetBounded, InFlightExact, NoEvictWhileStoring, CarrierAndWaveBounded
    <2>5. FlightPartitionInv'
      <3>1. \A i \in 1..Len(sq) : sq[i].t \in {"store", "finish"} => sq[i].keys \cap ks = {}
        BY <2>1 DEF FlightPartitionInv
      <3>2. \A c \in uncarried' \cup carried' : ks \cap c = {}
        BY <2>1, <2>2 DEF FlightPartitionInv
      <3>3. \A i, j \in 1..Len(sq') :
               i # j /\ sq'[i].t \in {"store", "finish"} /\ sq'[j].t \in {"store", "finish"} =>
                  sq'[i].keys \cap sq'[j].keys = {}
        <4> SUFFICES ASSUME NEW i \in 1..Len(sq'), NEW j \in 1..Len(sq'), i # j,
                            sq'[i].t \in {"store", "finish"}, sq'[j].t \in {"store", "finish"}
                     PROVE  sq'[i].keys \cap sq'[j].keys = {} OBVIOUS
        <4>1. CASE i <= Len(sq) /\ j <= Len(sq) BY <2>3, <4>1 DEF FlightPartitionInv
        <4>2. CASE i <= Len(sq) /\ j = Len(sq) + 1 BY <2>3, <3>1, <4>2
        <4>3. CASE j <= Len(sq) /\ i = Len(sq) + 1 BY <2>3, <3>1, <4>3
        <4> QED BY <2>3, <4>1, <4>2, <4>3
      <3>4. \A i \in 1..Len(sq'), c \in uncarried' \cup carried' :
               sq'[i].t \in {"store", "finish"} => sq'[i].keys \cap c = {}
        BY <2>2, <2>3, <3>2 DEF FlightPartitionInv
      <3> QED BY <2>1, <2>2, <2>3, <3>3, <3>4 DEF FlightPartitionInv
    <2> QED BY <2>4, <2>5
  <1>3. CASE EndBatch
    BY <1>3 DEF EndBatch, TypeOK, BudgetBounded, InFlightExact, NoEvictWhileStoring,
                CarrierAndWaveBounded, FlightPartitionInv
  <1> QED BY <1>1, <1>2, <1>3

-----------------------------------------------------------------------------
(* Top-level unbounded safety theorem: `Spec => []Safety`.                 *)

THEOREM PacingNextInv == PacingIndInv /\ Next => PacingIndInv'
  BY OfferStep, ReofferStep, ReclaimStep, FlushStoresStep,
     PoolStoreOrFinishSteps, PoolEvictStep, BatchAndCopySteps
  DEF Next, PoolTake

THEOREM PacingSafe == Spec => []Safety
  <1>1. Init => PacingIndInv BY PacingInitInv
  <1>2. PacingIndInv /\ [Next]_vars => PacingIndInv'
    <2> SUFFICES ASSUME PacingIndInv, [Next]_vars PROVE PacingIndInv' OBVIOUS
    <2>1. CASE Next BY <2>1, PacingNextInv
    <2>2. CASE UNCHANGED vars BY <2>2 DEF vars, PacingIndInv, TypeOK, Safety,
                                         BudgetBounded, InFlightExact, NoEvictWhileStoring,
                                         CarrierAndWaveBounded, FlightPartitionInv
    <2> QED BY <2>1, <2>2
  <1>3. Spec => []PacingIndInv BY <1>1, <1>2, PTL DEF Spec
  <1>4. PacingIndInv => Safety BY DEF PacingIndInv
  <1> QED BY <1>3, <1>4, PTL

=============================================================================
