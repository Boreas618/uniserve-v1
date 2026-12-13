--------------------------- MODULE DualPoolProof ---------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `DualPool.tla` under `Design /\ Sizes`  *)
(* (for ANY capacity `Cap \in Nat \ {0}` and ANY `MaxSessions >= 2`).      *)
(*                                                                         *)
(* Establishes:                                                            *)
(*   Spec => [](TypeOK /\ DualPoolConservation /\ GuardPageIsolation       *)
(*              /\ SlideGuardAfterObserved /\ OwnerExactDetach             *)
(*              /\ NoBorrowedPeerDetach /\ NoUnboundedDetach               *)
(*              /\ ExpandSingleSession /\ NoExpandDuringDrain              *)
(*              /\ NoConcurrentExpandOrBound /\ NoPinnedDonorSpin)         *)
(* across every action, the page relocation's included (`Relocate`,       *)
(* `Repoint`, `ObserveAliasDrain`, `Unalias` and the pages and launches of *)
(* steps); the relocation's own properties are checked by TLC             *)
(* (`MC_DualPoolRelocate`).                                                *)
(***************************************************************************)
EXTENDS DualPool, SequenceTheorems, FiniteSetTheorems, NaturalsInduction, TLAPS

Design == Hazards = {}
Sizes  == Cap \in Nat /\ Cap >= 1 /\ MaxSessions \in Nat /\ MaxSessions >= 2

ASSUME Assumptions == Design /\ Sizes

Safety ==
    /\ TypeOK
    /\ DualPoolConservation
    /\ GuardPageIsolation
    /\ SlideGuardAfterObserved
    /\ OwnerExactDetach
    /\ NoBorrowedPeerDetach
    /\ NoUnboundedDetach
    /\ ExpandSingleSession
    /\ NoExpandDuringDrain
    /\ NoConcurrentExpandOrBound
    /\ NoPinnedDonorSpin

PendingValid ==
    pending.active =>
        /\ pending.count \in 1..Cap
        /\ IF RetireSource(pending.kind) = "ro"
           THEN pending.count <= Len(roSlots)
           ELSE pending.count <= Len(rwSlots)

IndInv ==
    /\ Safety
    /\ PendingValid

(***************************************************************************)
(* Sequence helper lemmas.                                                 *)
(***************************************************************************)

LEMMA RevSuffixProps ==
    ASSUME NEW seq \in Seq(Sides), NEW c \in Nat, c <= Len(seq)
    PROVE  /\ RevSuffix(seq, c) \in Seq(Sides)
           /\ Len(RevSuffix(seq, c)) = c
    <1>1. Len(seq) \in Nat
        BY LenProperties
    <1>2. \A i \in 1..c : Len(seq) - i + 1 \in 1..Len(seq)
        BY <1>1
    <1>3. \A i \in 1..c : seq[Len(seq) - i + 1] \in Sides
        BY <1>2, ElementOfSeq
    <1>4. RevSuffix(seq, c) \in [1..c -> Sides]
        BY <1>3 DEF RevSuffix
    <1> QED
        BY <1>4, SeqDef, LenProperties

LEMMA SubSeqLen ==
    ASSUME NEW seq \in Seq(Sides), NEW m \in Nat, NEW n \in Nat,
           1 <= m, m <= n + 1, n <= Len(seq)
    PROVE  /\ SubSeq(seq, m, n) \in Seq(Sides)
           /\ Len(SubSeq(seq, m, n)) = n - m + 1
    <1>1. Len(seq) \in Nat
        BY LenProperties
    <1> QED
        BY <1>1, SubSeqProperties

LEMMA SingletonProps ==
    ASSUME NEW x \in Sides
    PROVE  /\ <<x>> \in Seq(Sides)
           /\ Len(<<x>>) = 1
    OBVIOUS

LEMMA RepeatSideProps ==
    ASSUME NEW side \in Sides, NEW n \in Nat
    PROVE  /\ RepeatSide(side, n) \in Seq(Sides)
           /\ Len(RepeatSide(side, n)) = n
    <1>1. RepeatSide(side, n) \in [1..n -> Sides]
        BY DEF RepeatSide
    <1> QED
        BY <1>1, SeqDef, LenProperties

LEMMA NatSubsetRankProps ==
    \A n \in Nat : \A S \in SUBSET (1..n) :
        /\ IsFiniteSet(S)
        /\ Cardinality(S) \in Nat
        /\ Cardinality(S) <= n
        /\ \A p \in 1..Cardinality(S) :
               \E x \in S : Cardinality({y \in S : y <= x}) = p
        /\ \A k \in 0..Cardinality(S) :
               Cardinality({x \in S : Cardinality({y \in S : y <= x}) <= k}) = k
        /\ \A k \in 0..Cardinality(S) :
               Cardinality({x \in S : Cardinality({y \in S : y >= x}) <= k}) = k
    <1> DEFINE P(n) ==
        \A S \in SUBSET (1..n) :
            /\ IsFiniteSet(S)
            /\ Cardinality(S) \in Nat
            /\ Cardinality(S) <= n
            /\ \A p \in 1..Cardinality(S) :
                   \E x \in S : Cardinality({y \in S : y <= x}) = p
            /\ \A k \in 0..Cardinality(S) :
                   Cardinality({x \in S : Cardinality({y \in S : y <= x}) <= k}) = k
            /\ \A k \in 0..Cardinality(S) :
                   Cardinality({x \in S : Cardinality({y \in S : y >= x}) <= k}) = k
    <1>1. P(0)
        <2> SUFFICES ASSUME NEW S \in SUBSET (1..0)
                     PROVE  /\ IsFiniteSet(S)
                            /\ Cardinality(S) \in Nat
                            /\ Cardinality(S) <= 0
                            /\ \A p \in 1..Cardinality(S) :
                                   \E x \in S : Cardinality({y \in S : y <= x}) = p
                            /\ \A k \in 0..Cardinality(S) :
                                   Cardinality({x \in S : Cardinality({y \in S : y <= x}) <= k}) = k
                            /\ \A k \in 0..Cardinality(S) :
                                   Cardinality({x \in S : Cardinality({y \in S : y >= x}) <= k}) = k
            OBVIOUS
        <2>1. S = {}
            OBVIOUS
        <2>2. IsFiniteSet(S) /\ Cardinality(S) = 0
            BY <2>1, FS_EmptySet
        <2>3. \A k \in 0..0 :
                  /\ {x \in S : Cardinality({y \in S : y <= x}) <= k} = {}
                  /\ {x \in S : Cardinality({y \in S : y >= x}) <= k} = {}
            BY <2>1
        <2> QED
            BY <2>2, <2>3, FS_EmptySet
    <1>2. ASSUME NEW n \in Nat, P(n)
          PROVE  P(n + 1)
        <2> SUFFICES ASSUME NEW S \in SUBSET (1..(n + 1))
                     PROVE  /\ IsFiniteSet(S)
                            /\ Cardinality(S) \in Nat
                            /\ Cardinality(S) <= n + 1
                            /\ \A p \in 1..Cardinality(S) :
                                   \E x \in S : Cardinality({y \in S : y <= x}) = p
                            /\ \A k \in 0..Cardinality(S) :
                                   Cardinality({x \in S : Cardinality({y \in S : y <= x}) <= k}) = k
                            /\ \A k \in 0..Cardinality(S) :
                                   Cardinality({x \in S : Cardinality({y \in S : y >= x}) <= k}) = k
            OBVIOUS
        <2>1. CASE (n + 1) \notin S
            <3>1. S \in SUBSET (1..n)
                BY <2>1
            <3> QED
                BY <1>2, <3>1
        <2>2. CASE (n + 1) \in S
            <3> DEFINE T == S \ {n + 1}
            <3>1. T \in SUBSET (1..n) /\ (n + 1) \notin T /\ S = T \cup {n + 1}
                BY <2>2
            <3>2. /\ IsFiniteSet(T)
                  /\ Cardinality(T) \in Nat
                  /\ Cardinality(T) <= n
                  /\ \A p \in 1..Cardinality(T) :
                         \E x \in T : Cardinality({y \in T : y <= x}) = p
                  /\ \A k \in 0..Cardinality(T) :
                         Cardinality({x \in T : Cardinality({y \in T : y <= x}) <= k}) = k
                  /\ \A k \in 0..Cardinality(T) :
                         Cardinality({x \in T : Cardinality({y \in T : y >= x}) <= k}) = k
                BY <1>2, <3>1
            <3>3. IsFiniteSet(S) /\ Cardinality(S) = Cardinality(T) + 1
                  /\ Cardinality(S) \in Nat /\ Cardinality(S) <= n + 1
                BY <3>1, <3>2, FS_AddElement
            <3>4. \A x \in T : {y \in S : y <= x} = {y \in T : y <= x}
                BY <3>1
            <3>5. {y \in S : y <= n + 1} = S
                OBVIOUS
            <3>6. \A p \in 1..Cardinality(S) :
                      \E x \in S : Cardinality({y \in S : y <= x}) = p
                <4> TAKE p \in 1..Cardinality(S)
                <4>1. CASE p <= Cardinality(T)
                    <5>1. p \in 1..Cardinality(T)
                        BY <3>2, <4>1
                    <5>2. PICK x \in T : Cardinality({y \in T : y <= x}) = p
                        BY <3>2, <5>1
                    <5> QED
                        BY <3>1, <3>4, <5>2
                <4>2. CASE p = Cardinality(T) + 1
                    BY <2>2, <3>3, <3>5, <4>2
                <4> QED
                    BY <3>2, <3>3, <4>1, <4>2
            <3>7. \A k \in 0..Cardinality(S) :
                      Cardinality({x \in S : Cardinality({y \in S : y <= x}) <= k}) = k
                <4> TAKE k \in 0..Cardinality(S)
                <4>1. CASE k <= Cardinality(T)
                    <5>1. k \in 0..Cardinality(T)
                        BY <3>2, <4>1
                    <5>2. {x \in S : Cardinality({y \in S : y <= x}) <= k} =
                          {x \in T : Cardinality({y \in T : y <= x}) <= k}
                        <6>1. \A x \in S : (Cardinality({y \in S : y <= x}) <= k) <=>
                                           (x \in T /\ Cardinality({y \in T : y <= x}) <= k)
                            <7> TAKE x \in S
                            <7>1. CASE x = n + 1
                                BY <3>1, <3>2, <3>3, <3>5, <4>1, <7>1
                            <7>2. CASE x \in T
                                BY <3>4, <7>2
                            <7> QED
                                BY <3>1, <7>1, <7>2
                        <6> QED
                            BY <3>1, <6>1
                    <5> QED
                        BY <3>2, <5>1, <5>2
                <4>2. CASE k = Cardinality(T) + 1
                    <5>1. \A x \in S : Cardinality({y \in S : y <= x}) <= Cardinality(S)
                        <6> TAKE x \in S
                        <6>1. {y \in S : y <= x} \in SUBSET S
                            OBVIOUS
                        <6> QED
                            BY <3>3, <6>1, FS_Subset
                    <5>2. {x \in S : Cardinality({y \in S : y <= x}) <= k} = S
                        BY <3>3, <4>2, <5>1
                    <5> QED
                        BY <3>3, <4>2, <5>2
                <4> QED
                    BY <3>2, <3>3, <4>1, <4>2
            <3>8. {y \in S : y >= n + 1} = {n + 1}
                  /\ Cardinality({y \in S : y >= n + 1}) = 1
                BY <2>2, FS_Singleton
            <3>9. \A x \in T :
                      Cardinality({y \in S : y >= x}) = Cardinality({y \in T : y >= x}) + 1
                <4> TAKE x \in T
                <4>1. {y \in T : y >= x} \in SUBSET T
                    OBVIOUS
                <4>2. IsFiniteSet({y \in T : y >= x})
                    BY <3>2, <4>1, FS_Subset
                <4>3. (n + 1) \notin {y \in T : y >= x}
                    BY <3>1
                <4>4. {y \in S : y >= x} = {y \in T : y >= x} \cup {n + 1}
                    BY <3>1
                <4> QED
                    BY <4>2, <4>3, <4>4, FS_AddElement
            <3>10. \A k \in 0..Cardinality(S) :
                       Cardinality({x \in S : Cardinality({y \in S : y >= x}) <= k}) = k
                <4> TAKE k \in 0..Cardinality(S)
                <4>1. CASE k = 0
                    <5>1. \A x \in S : Cardinality({y \in S : y >= x}) # 0
                        <6> TAKE x \in S
                        <6>1. {y \in S : y >= x} \in SUBSET S /\ x \in {y \in S : y >= x}
                            OBVIOUS
                        <6>2. IsFiniteSet({y \in S : y >= x}) /\ {y \in S : y >= x} # {}
                            BY <3>3, <6>1, FS_Subset
                        <6> QED
                            BY <6>2, FS_EmptySet
                    <5>2. \A x \in S : Cardinality({y \in S : y >= x}) \in Nat
                        <6> TAKE x \in S
                        <6>1. IsFiniteSet({y \in S : y >= x})
                            BY <3>3, FS_Subset
                        <6> QED
                            BY <6>1, FS_CardinalityType
                    <5>3. {x \in S : Cardinality({y \in S : y >= x}) <= 0} = {}
                        BY <5>1, <5>2
                    <5> QED
                        BY <4>1, <5>3, FS_EmptySet
                <4>2. CASE k >= 1
                    <5> DEFINE A == {x \in T : Cardinality({y \in T : y >= x}) <= k - 1}
                    <5>1. k - 1 \in 0..Cardinality(T)
                        BY <3>2, <3>3, <4>2
                    <5>2. Cardinality(A) = k - 1
                        BY <3>2, <5>1
                    <5>3. A \in SUBSET T /\ IsFiniteSet(A) /\ (n + 1) \notin A
                        BY <3>1, <3>2, FS_Subset
                    <5>4. \A x \in T : Cardinality({y \in T : y >= x}) \in Nat
                        <6> TAKE x \in T
                        <6>1. IsFiniteSet({y \in T : y >= x})
                            BY <3>2, FS_Subset
                        <6> QED
                            BY <6>1, FS_CardinalityType
                    <5>5. {x \in S : Cardinality({y \in S : y >= x}) <= k} = A \cup {n + 1}
                        <6>1. \A x \in S : (Cardinality({y \in S : y >= x}) <= k) <=>
                                           (x \in A \/ x = n + 1)
                            <7> TAKE x \in S
                            <7>1. CASE x = n + 1
                                BY <3>8, <4>2, <7>1
                            <7>2. CASE x \in T
                                <8>1. x # n + 1
                                    BY <3>1, <7>2
                                <8>2. Cardinality({y \in T : y >= x}) \in Nat /\ k \in Nat
                                    BY <3>3, <5>4, <7>2
                                <8>3. Cardinality({y \in S : y >= x}) = Cardinality({y \in T : y >= x}) + 1
                                    BY <3>9, <7>2
                                <8>4. (x \in A) <=> (Cardinality({y \in T : y >= x}) <= k - 1)
                                    BY <7>2 DEF A
                                <8> QED
                                    BY <4>2, <8>1, <8>2, <8>3, <8>4
                            <7> QED
                                BY <3>1, <7>1, <7>2
                        <6> QED
                            BY <2>2, <3>1, <6>1
                    <5> QED
                        BY <3>2, <4>2, <5>2, <5>3, <5>5, FS_AddElement
                <4> QED
                    BY <4>1, <4>2
            <3> QED
                BY <3>3, <3>6, <3>7, <3>10
        <2> QED
            BY <2>1, <2>2
    <1> QED
        BY <1>1, <1>2, NatInduction

LEMMA SubseqBySetProps ==
    ASSUME NEW seq \in Seq(Sides), NEW S \in SUBSET (1..Len(seq))
    PROVE  /\ SubseqBySet(seq, S) \in Seq(Sides)
           /\ Len(SubseqBySet(seq, S)) = Cardinality(S)
    <1>1. Len(seq) \in Nat
        BY LenProperties
    <1>2. /\ IsFiniteSet(S)
          /\ Cardinality(S) \in Nat
          /\ \A p \in 1..Cardinality(S) :
                 \E x \in S : Cardinality({y \in S : y <= x}) = p
        BY <1>1, NatSubsetRankProps
    <1>3. \A p \in 1..Cardinality(S) : NthIn(S, p) \in S
        <2> TAKE p \in 1..Cardinality(S)
        <2>1. \E x \in S : Cardinality({y \in S : y <= x}) = p
            BY <1>2
        <2> QED
            BY <2>1 DEF NthIn
    <1>4. \A p \in 1..Cardinality(S) : seq[NthIn(S, p)] \in Sides
        <2> TAKE p \in 1..Cardinality(S)
        <2>1. NthIn(S, p) \in 1..Len(seq)
            BY <1>3
        <2> QED
            BY <2>1, ElementOfSeq
    <1>5. SubseqBySet(seq, S) \in [1..Cardinality(S) -> Sides]
        BY <1>4 DEF SubseqBySet
    <1> QED
        BY <1>2, <1>5, SeqDef, LenProperties

LEMMA MapFreeProps ==
    ASSUME NEW seq \in Seq(Sides), NEW t \in Sides, NEW c \in Nat, 1 <= c, c <= Len(seq)
    PROVE  /\ MapFreePicked(seq, t, c) \in Seq(Sides)
           /\ Len(MapFreePicked(seq, t, c)) = c
           /\ MapFreeRest(seq, t, c) \in Seq(Sides)
           /\ Len(MapFreeRest(seq, t, c)) = Len(seq) - c
    <1> DEFINE n == Len(seq)
               M == MatchIdx(seq, t)
    <1>1. n \in Nat /\ OtherSide(t) \in Sides /\ M \in SUBSET (1..n)
        BY LenProperties DEF Sides, OtherSide, MatchIdx
    <1>2. /\ IsFiniteSet(1..n)
          /\ Cardinality(1..n) = n
        BY <1>1, FS_Interval
    <1>3. /\ IsFiniteSet(M)
          /\ CountSide(seq, t) \in Nat
          /\ CountSide(seq, t) <= n
          /\ \A k \in 0..CountSide(seq, t) :
                 Cardinality({x \in M : Cardinality({y \in M : y <= x}) <= k}) = k
          /\ \A k \in 0..CountSide(seq, t) :
                 Cardinality({x \in M : Cardinality({y \in M : y >= x}) <= k}) = k
        BY <1>1, NatSubsetRankProps DEF CountSide
    <1>4. CASE c <= CountSide(seq, t)
        <2>1. RepeatSide(t, c) \in Seq(Sides) /\ Len(RepeatSide(t, c)) = c
            BY RepeatSideProps
        <2>2. c \in 0..CountSide(seq, t)
            BY <1>3, <1>4
        <2>3. CASE t = "ro"
            <3> DEFINE D == DroppedFrontSet(seq, t, c)
                       R == (1..n) \ D
            <3>1. \A i \in M : {j \in 1..i : seq[j] = t} = {y \in M : y <= i}
                BY DEF MatchIdx
            <3>2. D = {x \in M : Cardinality({y \in M : y <= x}) <= c}
                BY <3>1 DEF DroppedFrontSet, PrefixMatches, MatchIdx
            <3>3. D \in SUBSET (1..n) /\ (1..n) \cap D = D /\ Cardinality(D) = c
                BY <1>3, <2>2, <3>2 DEF DroppedFrontSet
            <3>4. R \in SUBSET (1..n) /\ Cardinality(R) = n - c
                BY <1>2, <3>3, FS_Difference
            <3>5. SubseqBySet(seq, R) \in Seq(Sides) /\ Len(SubseqBySet(seq, R)) = n - c
                BY <3>4, SubseqBySetProps
            <3> QED
                BY <1>4, <2>1, <2>3, <3>5 DEF MapFreePicked, MapFreeRest
        <2>4. CASE t # "ro"
            <3> DEFINE D == DroppedBackSet(seq, t, c)
                       R == (1..n) \ D
            <3>1. \A i \in M : {j \in i..n : seq[j] = t} = {y \in M : y >= i}
                BY DEF MatchIdx
            <3>2. D = {x \in M : Cardinality({y \in M : y >= x}) <= c}
                BY <3>1 DEF DroppedBackSet, SuffixMatches, MatchIdx
            <3>3. D \in SUBSET (1..n) /\ (1..n) \cap D = D /\ Cardinality(D) = c
                BY <1>3, <2>2, <3>2 DEF DroppedBackSet
            <3>4. R \in SUBSET (1..n) /\ Cardinality(R) = n - c
                BY <1>2, <3>3, FS_Difference
            <3>5. SubseqBySet(seq, R) \in Seq(Sides) /\ Len(SubseqBySet(seq, R)) = n - c
                BY <3>4, SubseqBySetProps
            <3> QED
                BY <1>4, <2>1, <2>4, <3>5 DEF MapFreePicked, MapFreeRest
        <2> QED
            BY <2>3, <2>4
    <1>5. CASE ~(c <= CountSide(seq, t))
        <2> DEFINE own == CountSide(seq, t)
        <2>1. own \in Nat /\ c - own \in Nat /\ n - c \in Nat
            BY <1>1, <1>3, <1>5
        <2>2. RepeatSide(t, own) \in Seq(Sides) /\ Len(RepeatSide(t, own)) = own
            BY <2>1, RepeatSideProps
        <2>3. RepeatSide(OtherSide(t), c - own) \in Seq(Sides)
              /\ Len(RepeatSide(OtherSide(t), c - own)) = c - own
            BY <1>1, <2>1, RepeatSideProps
        <2>4. RepeatSide(OtherSide(t), n - c) \in Seq(Sides)
              /\ Len(RepeatSide(OtherSide(t), n - c)) = n - c
            BY <1>1, <2>1, RepeatSideProps
        <2>5. RepeatSide(t, own) \o RepeatSide(OtherSide(t), c - own) \in Seq(Sides)
              /\ Len(RepeatSide(t, own) \o RepeatSide(OtherSide(t), c - own)) = c
            BY <2>1, <2>2, <2>3, ConcatProperties
        <2> QED
            BY <1>5, <2>4, <2>5 DEF MapFreePicked, MapFreeRest
    <1> QED
        BY <1>4, <1>5

(***************************************************************************)
(* Initiation and Safety Implication.                                      *)
(***************************************************************************)

LEMMA InitImpliesInd == Init => IndInv
    <1> SUFFICES ASSUME Init PROVE IndInv
        OBVIOUS
    <1>1. <<"ro">> \in Seq(Sides) /\ Len(<<"ro">>) = 1
          /\ <<"rw">> \in Seq(Sides) /\ Len(<<"rw">>) = 1
          /\ <<>> \in Seq(Sides) /\ Len(<<>>) = 0
        BY DEF Sides
    <1>2. TypeOK
        BY <1>1, Assumptions DEF Init, TypeOK, Sides, Sizes, NoPending, PendingRec, RetireKinds, NoFlight, FlightRec
    <1>3. DualPoolConservation /\ GuardPageIsolation
        BY <1>1, Assumptions DEF Init, DualPoolConservation, GuardPageIsolation, TotalHeld, Sizes
    <1>4. SlideGuardAfterObserved /\ OwnerExactDetach
          /\ NoBorrowedPeerDetach /\ NoUnboundedDetach /\ ExpandSingleSession
          /\ NoExpandDuringDrain /\ NoConcurrentExpandOrBound
          /\ NoPinnedDonorSpin /\ PendingValid
        BY Assumptions DEF Init, SlideGuardAfterObserved, OwnerExactDetach,
                           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
                           NoExpandDuringDrain, NoConcurrentExpandOrBound,
                           NoPinnedDonorSpin, PendingValid,
                           NoPending, NoFlight, Sizes
    <1> QED
        BY <1>2, <1>3, <1>4 DEF IndInv, Safety

LEMMA IndImpliesSafety == IndInv => Safety
    BY DEF IndInv

(***************************************************************************)
(* Action Lemmas.                                                          *)
(***************************************************************************)

LEMMA StepMapFree ==
    ASSUME IndInv, NEW t \in Sides, NEW c \in 1..Cap, MapFree(t, c)
    PROVE  IndInv'
    <1>0. ~pending.active
        BY Assumptions DEF Design, H, MapFree
    <1>1. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ c \in 1..Len(freeSlots) /\ TotalHeld <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, DualPoolConservation, MapFree
    <1>2. /\ MapFreePicked(freeSlots, t, c) \in Seq(Sides)
          /\ Len(MapFreePicked(freeSlots, t, c)) = c
          /\ MapFreeRest(freeSlots, t, c) \in Seq(Sides)
          /\ Len(MapFreeRest(freeSlots, t, c)) = Len(freeSlots) - c
        BY <1>1, MapFreeProps DEF IndInv, Safety, TypeOK
    <1>3. CASE t = "ro"
        <2>1. /\ roSlots' \in Seq(Sides) /\ Len(roSlots') = Len(roSlots) + c
              /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = Len(freeSlots) - c
              /\ rwSlots' = rwSlots
            BY <1>2, <1>3, ConcatProperties DEF IndInv, Safety, TypeOK, MapFree
        <2> QED
            BY <1>0, <1>1, <2>1, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoPinnedDonorSpin,
                              PendingValid, TotalHeld, MapFree, policyVars, witnessVars, Sizes
    <1>4. CASE t = "rw"
        <2>1. /\ rwSlots' \in Seq(Sides) /\ Len(rwSlots') = Len(rwSlots) + c
              /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = Len(freeSlots) - c
              /\ roSlots' = roSlots
            BY <1>2, <1>4, ConcatProperties DEF IndInv, Safety, TypeOK, MapFree
        <2> QED
            BY <1>0, <1>1, <2>1, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoPinnedDonorSpin,
                              PendingValid, TotalHeld, MapFree, policyVars, witnessVars, Sizes
    <1> QED
        BY <1>3, <1>4 DEF Sides

LEMMA StepBeginRetire ==
    ASSUME IndInv, NEW k \in RetireKinds, NEW c \in 1..Cap, BeginRetire(k, c)
    PROVE  IndInv'
    <1>1. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(roSlots) <= Cap /\ Len(rwSlots) <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, GuardPageIsolation
    <1>2. pending' \in PendingRec /\ PendingValid'
        BY <1>1, Assumptions DEF BeginRetire, PendingRec, PendingValid, RetireSource, Sizes
    <1> QED
        BY <1>2 DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
                    SlideGuardAfterObserved, OwnerExactDetach,
                    NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
                    NoExpandDuringDrain, NoConcurrentExpandOrBound,
                    NoPinnedDonorSpin,
                    TotalHeld, BeginRetire, policyVars, witnessVars

LEMMA StepObserveDrain ==
    ASSUME IndInv, ObserveLeaseDrain \/ ObservePublishDrain
    PROVE  IndInv'
    BY DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoPinnedDonorSpin, PendingValid,
           PendingRec, TotalHeld, ObserveLeaseDrain, ObservePublishDrain,
           policyVars, witnessVars

LEMMA StepCompleteRetire ==
    ASSUME IndInv, CompleteRetire
    PROVE  IndInv'
    <1>1. ~H("SlideGuardBeforeObserved")
        BY Assumptions DEF Design, H
    <1>2. /\ Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ TotalHeld <= Cap
          /\ pending \in PendingRec
          /\ pending.count \in 1..Cap
          /\ IF RetireSource(pending.kind) = "ro"
             THEN pending.count <= Len(roSlots)
             ELSE pending.count <= Len(rwSlots)
        BY LenProperties DEF IndInv, Safety, TypeOK, DualPoolConservation, PendingValid, CompleteRetire
    <1>3. slidBeforeObserved' = FALSE
        <2>1. pending.leaseDrained \in BOOLEAN /\ pending.publishDrained \in BOOLEAN
            BY <1>2 DEF PendingRec
        <2>2. NeedsPublishDrain(pending.kind) \in BOOLEAN
            BY DEF NeedsPublishDrain
        <2> QED
            BY <1>1, <2>1, <2>2 DEF IndInv, Safety, TypeOK, SlideGuardAfterObserved, CompleteRetire
    <1> DEFINE k == pending.kind
               c == pending.count
    <1>4. CASE k = "migrate_ro_to_rw"
        <2>1. c <= Len(roSlots)
            BY <1>2, <1>4 DEF RetireSource
        <2>2. /\ SubSeq(roSlots, 1, Len(roSlots) - c) \in Seq(Sides)
              /\ Len(SubSeq(roSlots, 1, Len(roSlots) - c)) = Len(roSlots) - c
            BY <1>2, <2>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>3. /\ RevSuffix(roSlots, c) \in Seq(Sides)
              /\ Len(RevSuffix(roSlots, c)) = c
            BY <1>2, <2>1, RevSuffixProps DEF IndInv, Safety, TypeOK
        <2>4. /\ roSlots' \in Seq(Sides) /\ Len(roSlots') = Len(roSlots) - c
              /\ rwSlots' \in Seq(Sides) /\ Len(rwSlots') = Len(rwSlots) + c
              /\ freeSlots' = freeSlots
            BY <1>4, <2>2, <2>3, ConcatProperties DEF IndInv, Safety, TypeOK, CompleteRetire
        <2> QED
            BY <1>2, <1>3, <1>4, <2>1, <2>4, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                   NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain,
                   NoConcurrentExpandOrBound, NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
                   NoPending, PendingRec, RetireKinds, policyVars, Sizes, k, c
    <1>5. CASE k = "migrate_rw_to_ro"
        <2>1. c <= Len(rwSlots)
            BY <1>2, <1>5 DEF RetireSource
        <2>2. /\ SubSeq(rwSlots, 1, Len(rwSlots) - c) \in Seq(Sides)
              /\ Len(SubSeq(rwSlots, 1, Len(rwSlots) - c)) = Len(rwSlots) - c
            BY <1>2, <2>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>3. /\ RevSuffix(rwSlots, c) \in Seq(Sides)
              /\ Len(RevSuffix(rwSlots, c)) = c
            BY <1>2, <2>1, RevSuffixProps DEF IndInv, Safety, TypeOK
        <2>4. /\ rwSlots' \in Seq(Sides) /\ Len(rwSlots') = Len(rwSlots) - c
              /\ roSlots' \in Seq(Sides) /\ Len(roSlots') = Len(roSlots) + c
              /\ freeSlots' = freeSlots
            BY <1>5, <2>2, <2>3, ConcatProperties DEF IndInv, Safety, TypeOK, CompleteRetire
        <2> QED
            BY <1>2, <1>3, <1>5, <2>1, <2>4, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                   NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain,
                   NoConcurrentExpandOrBound, NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
                   NoPending, PendingRec, RetireKinds, policyVars, Sizes, k, c
    <1>6. CASE k = "park_ro"
        <2>1. c <= Len(roSlots)
            BY <1>2, <1>6 DEF RetireSource
        <2>2. /\ SubSeq(roSlots, 1, Len(roSlots) - c) \in Seq(Sides)
              /\ Len(SubSeq(roSlots, 1, Len(roSlots) - c)) = Len(roSlots) - c
            BY <1>2, <2>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>3. /\ SubSeq(roSlots, Len(roSlots) - c + 1, Len(roSlots)) \in Seq(Sides)
              /\ Len(SubSeq(roSlots, Len(roSlots) - c + 1, Len(roSlots))) = c
            BY <1>2, <2>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>4. /\ roSlots' \in Seq(Sides) /\ Len(roSlots') = Len(roSlots) - c
              /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = c + Len(freeSlots)
              /\ rwSlots' = rwSlots
            BY <1>6, <2>2, <2>3, ConcatProperties DEF IndInv, Safety, TypeOK, CompleteRetire
        <2> QED
            BY <1>2, <1>3, <1>6, <2>1, <2>4, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                   NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain,
                   NoConcurrentExpandOrBound, NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
                   NoPending, PendingRec, RetireKinds, policyVars, Sizes, k, c
    <1>7. CASE k = "park_rw"
        <2>1. c <= Len(rwSlots)
            BY <1>2, <1>7 DEF RetireSource
        <2>2. /\ SubSeq(rwSlots, 1, Len(rwSlots) - c) \in Seq(Sides)
              /\ Len(SubSeq(rwSlots, 1, Len(rwSlots) - c)) = Len(rwSlots) - c
            BY <1>2, <2>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>3. /\ RevSuffix(rwSlots, c) \in Seq(Sides)
              /\ Len(RevSuffix(rwSlots, c)) = c
            BY <1>2, <2>1, RevSuffixProps DEF IndInv, Safety, TypeOK
        <2>4. /\ rwSlots' \in Seq(Sides) /\ Len(rwSlots') = Len(rwSlots) - c
              /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = Len(freeSlots) + c
              /\ roSlots' = roSlots
            BY <1>7, <2>2, <2>3, ConcatProperties DEF IndInv, Safety, TypeOK, CompleteRetire
        <2> QED
            BY <1>2, <1>3, <1>7, <2>1, <2>4, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                   NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain,
                   NoConcurrentExpandOrBound, NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
                   NoPending, PendingRec, RetireKinds, policyVars, Sizes, k, c
    <1> QED
        BY <1>2, <1>4, <1>5, <1>6, <1>7 DEF PendingRec, RetireKinds, CompleteRetire

LEMMA StepCancelRetire ==
    ASSUME IndInv, CancelRetire
    PROVE  IndInv'
    BY Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoPinnedDonorSpin, PendingValid,
           NoPending, PendingRec, RetireKinds, Sizes,
           TotalHeld, CancelRetire, policyVars, witnessVars

LEMMA StepDetachOwnedTail ==
    ASSUME IndInv, NEW s \in Sides, DetachOwnedTail(s)
    PROVE  IndInv'
    <1>1. ~H("DropForeignHandleOnDetach")
          /\ ~H("DetachWhilePeerBorrows")
          /\ ~H("DetachUnboundedMapped")
        BY Assumptions DEF Design, H
    <1>2. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ TotalHeld <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, DualPoolConservation
    <1>3. detachedWhileBorrowed' = FALSE
        <2>1. s = "rw" \/ ~PeerBorrowed("ro")
            BY <1>1 DEF DetachOwnedTail
        <2>2. (s = "ro" /\ PeerBorrowed("ro")) = FALSE
            BY <2>1 DEF PeerBorrowed, Sides
        <2> QED
            BY <2>2 DEF IndInv, Safety, TypeOK, NoBorrowedPeerDetach, DetachOwnedTail
    <1>4. PICK bound \in 0..Cap :
            IF s = "ro" THEN
                /\ Len(roSlots) >= 1
                /\ roSlots[Len(roSlots)] = "ro" \/ H("DropForeignHandleOnDetach")
                /\ (Len(roSlots) - 1 >= bound) \/ H("DetachUnboundedMapped")
                /\ droppedForeign' = (droppedForeign \/ (roSlots[Len(roSlots)] # "ro"))
                /\ detachedBelowBound' = (detachedBelowBound \/ (Len(roSlots) - 1 < bound))
                /\ roSlots' = SubSeq(roSlots, 1, Len(roSlots) - 1)
                /\ UNCHANGED <<rwSlots, freeSlots>>
            ELSE
                /\ Len(rwSlots) >= 1
                /\ rwSlots[Len(rwSlots)] = "rw" \/ H("DropForeignHandleOnDetach")
                /\ (Len(rwSlots) - 1 >= bound) \/ H("DetachUnboundedMapped")
                /\ droppedForeign' = (droppedForeign \/ (rwSlots[Len(rwSlots)] # "rw"))
                /\ detachedBelowBound' = (detachedBelowBound \/ (Len(rwSlots) - 1 < bound))
                /\ rwSlots' = SubSeq(rwSlots, 1, Len(rwSlots) - 1)
                /\ UNCHANGED <<roSlots, freeSlots>>
        BY DEF DetachOwnedTail
    <1>5. CASE s = "ro"
        <2>1. /\ SubSeq(roSlots, 1, Len(roSlots) - 1) \in Seq(Sides)
              /\ Len(SubSeq(roSlots, 1, Len(roSlots) - 1)) = Len(roSlots) - 1
            BY <1>2, <1>4, <1>5, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>2. detachedBelowBound' = FALSE /\ droppedForeign' = FALSE
            BY <1>1, <1>2, <1>4, <1>5, Assumptions DEF IndInv, Safety, TypeOK, OwnerExactDetach, NoUnboundedDetach, Sizes
        <2> QED
            BY <1>1, <1>2, <1>3, <1>4, <1>5, <2>1, <2>2, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved,
                   OwnerExactDetach, NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                   NoPinnedDonorSpin,
                   PendingValid, TotalHeld, DetachOwnedTail,
                   policyVars, witnessVars, Sizes
    <1>6. CASE s = "rw"
        <2>1. /\ SubSeq(rwSlots, 1, Len(rwSlots) - 1) \in Seq(Sides)
              /\ Len(SubSeq(rwSlots, 1, Len(rwSlots) - 1)) = Len(rwSlots) - 1
            BY <1>2, <1>4, <1>6, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>2. detachedBelowBound' = FALSE /\ droppedForeign' = FALSE
            BY <1>1, <1>2, <1>4, <1>6, Assumptions DEF IndInv, Safety, TypeOK, OwnerExactDetach, NoUnboundedDetach, Sizes
        <2> QED
            BY <1>1, <1>2, <1>3, <1>4, <1>6, <2>1, <2>2, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved,
                   OwnerExactDetach, NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                   NoPinnedDonorSpin,
                   PendingValid, TotalHeld, DetachOwnedTail,
                   policyVars, witnessVars, Sizes
    <1> QED
        BY <1>5, <1>6 DEF Sides

LEMMA StepDetachWithPeerTail ==
    ASSUME IndInv, NEW s \in Sides, DetachWithPeerTail(s)
    PROVE  IndInv'
    <1>1. ~H("DetachWhilePeerBorrows") /\ ~H("DetachUnboundedMapped")
        BY Assumptions DEF Design, H
    <1>2. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ TotalHeld <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, DualPoolConservation
    <1>3. detachedWhileBorrowed' = FALSE
        <2>1. s = "rw" \/ ~PeerBorrowed("ro")
            BY <1>1 DEF DetachWithPeerTail
        <2>2. (s = "ro" /\ PeerBorrowed("ro")) = FALSE
            BY <2>1 DEF PeerBorrowed, Sides
        <2> QED
            BY <2>2 DEF IndInv, Safety, TypeOK, NoBorrowedPeerDetach, DetachWithPeerTail
    <1>4. PICK bound \in 0..Cap :
            IF s = "ro" THEN
                /\ Len(roSlots) >= 2
                /\ roSlots[Len(roSlots)] = "rw"
                /\ roSlots[Len(roSlots) - 1] = "ro"
                /\ (Len(roSlots) - 2 >= bound) \/ H("DetachUnboundedMapped")
                /\ detachedBelowBound' = (detachedBelowBound \/ (Len(roSlots) - 2 < bound))
                /\ roSlots' = SubSeq(roSlots, 1, Len(roSlots) - 2)
                /\ freeSlots' = <<roSlots[Len(roSlots)]>> \o freeSlots
                /\ UNCHANGED rwSlots
            ELSE
                /\ Len(rwSlots) >= 2
                /\ rwSlots[Len(rwSlots)] = "ro"
                /\ rwSlots[Len(rwSlots) - 1] = "rw"
                /\ (Len(rwSlots) - 2 >= bound) \/ H("DetachUnboundedMapped")
                /\ detachedBelowBound' = (detachedBelowBound \/ (Len(rwSlots) - 2 < bound))
                /\ rwSlots' = SubSeq(rwSlots, 1, Len(rwSlots) - 2)
                /\ freeSlots' = freeSlots \o <<rwSlots[Len(rwSlots)]>>
                /\ UNCHANGED roSlots
        BY DEF DetachWithPeerTail
    <1>5. CASE s = "ro"
        <2>1. /\ SubSeq(roSlots, 1, Len(roSlots) - 2) \in Seq(Sides)
              /\ Len(SubSeq(roSlots, 1, Len(roSlots) - 2)) = Len(roSlots) - 2
            BY <1>2, <1>4, <1>5, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>2. <<roSlots[Len(roSlots)]>> \in Seq(Sides) /\ Len(<<roSlots[Len(roSlots)]>>) = 1
            BY <1>2, <1>4, <1>5, SingletonProps DEF Sides
        <2>3. /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = 1 + Len(freeSlots)
              /\ roSlots' \in Seq(Sides) /\ Len(roSlots') = Len(roSlots) - 2
              /\ rwSlots' = rwSlots
              /\ detachedBelowBound' = FALSE
            BY <1>1, <1>2, <1>4, <1>5, <2>1, <2>2, ConcatProperties, Assumptions
               DEF IndInv, Safety, TypeOK, NoUnboundedDetach, Sizes
        <2> QED
            BY <1>2, <1>3, <2>3, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoPinnedDonorSpin,
                              PendingValid, TotalHeld, DetachWithPeerTail, policyVars, Sizes
    <1>6. CASE s = "rw"
        <2>1. /\ SubSeq(rwSlots, 1, Len(rwSlots) - 2) \in Seq(Sides)
              /\ Len(SubSeq(rwSlots, 1, Len(rwSlots) - 2)) = Len(rwSlots) - 2
            BY <1>2, <1>4, <1>6, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>2. <<rwSlots[Len(rwSlots)]>> \in Seq(Sides) /\ Len(<<rwSlots[Len(rwSlots)]>>) = 1
            BY <1>2, <1>4, <1>6, SingletonProps DEF Sides
        <2>3. /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = Len(freeSlots) + 1
              /\ rwSlots' \in Seq(Sides) /\ Len(rwSlots') = Len(rwSlots) - 2
              /\ roSlots' = roSlots
              /\ detachedBelowBound' = FALSE
            BY <1>1, <1>2, <1>4, <1>6, <2>1, <2>2, ConcatProperties, Assumptions
               DEF IndInv, Safety, TypeOK, NoUnboundedDetach, Sizes
        <2> QED
            BY <1>2, <1>3, <2>3, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoPinnedDonorSpin,
                              PendingValid, TotalHeld, DetachWithPeerTail, policyVars, Sizes
    <1> QED
        BY <1>5, <1>6 DEF Sides

LEMMA StepDetachParkedOwned ==
    ASSUME IndInv, NEW s \in Sides, DetachParkedOwned(s)
    PROVE  IndInv'
    <1>1. ~H("DetachWhilePeerBorrows")
        BY Assumptions DEF Design, H
    <1>2. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ TotalHeld <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, DualPoolConservation
    <1>3. detachedWhileBorrowed' = FALSE
        <2>1. s = "rw" \/ ~PeerBorrowed("ro")
            BY <1>1 DEF DetachParkedOwned
        <2>2. (s = "ro" /\ PeerBorrowed("ro")) = FALSE
            BY <2>1 DEF PeerBorrowed, Sides
        <2> QED
            BY <2>2 DEF IndInv, Safety, TypeOK, NoBorrowedPeerDetach, DetachParkedOwned
    <1>4. /\ SubSeq(freeSlots, 1, Len(freeSlots) - 1) \in Seq(Sides)
          /\ Len(SubSeq(freeSlots, 1, Len(freeSlots) - 1)) = Len(freeSlots) - 1
        BY <1>2, SubSeqLen DEF IndInv, Safety, TypeOK, DetachParkedOwned
    <1> QED
        BY <1>2, <1>3, <1>4, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                          GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                          NoBorrowedPeerDetach, NoUnboundedDetach,
                          ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                          NoPinnedDonorSpin,
                          PendingValid, TotalHeld, DetachParkedOwned, policyVars, witnessVars, Sizes

LEMMA StepRestoreOne ==
    ASSUME IndInv, NEW s \in Sides, RestoreOne(s)
    PROVE  IndInv'
    <1>1. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ TotalHeld < Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, RestoreOne
    <1>2. /\ Append(roSlots, "ro") \in Seq(Sides) /\ Len(Append(roSlots, "ro")) = Len(roSlots) + 1
          /\ Append(rwSlots, "rw") \in Seq(Sides) /\ Len(Append(rwSlots, "rw")) = Len(rwSlots) + 1
          /\ Append(freeSlots, "ro") \in Seq(Sides) /\ Len(Append(freeSlots, "ro")) = Len(freeSlots) + 1
          /\ Append(freeSlots, "rw") \in Seq(Sides) /\ Len(Append(freeSlots, "rw")) = Len(freeSlots) + 1
        BY AppendProperties, LenProperties DEF IndInv, Safety, TypeOK, Sides
    <1> QED
        BY <1>1, <1>2, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                          GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                          NoBorrowedPeerDetach, NoUnboundedDetach,
                          ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                          NoPinnedDonorSpin,
                          PendingValid, TotalHeld, RestoreOne, policyVars, witnessVars, Sizes

LEMMA StepRehome ==
    ASSUME IndInv, NEW t \in Sides, Rehome(t)
    PROVE  IndInv'
    <1>1. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ TotalHeld <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, DualPoolConservation
    <1>2. CASE t = "ro"
        <2>1. /\ RepeatSide("ro", Len(roSlots)) \in Seq(Sides)
              /\ Len(RepeatSide("ro", Len(roSlots))) = Len(roSlots)
            BY <1>1, RepeatSideProps DEF Sides
        <2> QED
            BY <1>1, <1>2, <2>1, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoPinnedDonorSpin,
                              PendingValid, TotalHeld, Rehome, policyVars, witnessVars, Sizes
    <1>3. CASE t = "rw"
        <2>1. /\ RepeatSide("rw", Len(rwSlots)) \in Seq(Sides)
              /\ Len(RepeatSide("rw", Len(rwSlots))) = Len(rwSlots)
            BY <1>1, RepeatSideProps DEF Sides
        <2> QED
            BY <1>1, <1>3, <2>1, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoPinnedDonorSpin,
                              PendingValid, TotalHeld, Rehome, policyVars, witnessVars, Sizes
    <1> QED
        BY <1>2, <1>3 DEF Sides

LEMMA StepPolicyEnv ==
    ASSUME IndInv,
           \/ \E n \in 1..MaxSessions : SetSessions(n)
           \/ \E b \in BOOLEAN : SetDraining(b) \/ SetResizing(b) \/ SetBounded(b)
           \/ \E s \in Sides : DonorFreed(s)
           \/ \E g \in BOOLEAN : ExpandResized(g)
    PROVE  IndInv'
    BY Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoPinnedDonorSpin, PendingValid,
           NoFlight, FlightRec, Sides, Sizes, TotalHeld, poolVars, witnessVars,
           SetSessions, SetDraining, SetResizing, SetBounded,
           DonorFreed, ExpandResized

LEMMA StepRequestExpand ==
    ASSUME IndInv, NEW t \in Sides, RequestExpand(t)
    PROVE  IndInv'
    <1>1. ~H("ExpandDuringDrain")
          /\ ~H("ExpandDuringResizeOrBound")
          /\ ~H("ExpandWhileShared")
          /\ ~H("SpinOnPinnedDonor")
        BY Assumptions DEF Design, H
    <1>2. /\ OtherSide(t) \in Sides
          /\ donorPinned[OtherSide(t)] \in BOOLEAN
          /\ 1 \in 1..Cap
          /\ Len(freeSlots) \in Nat
          /\ (Len(freeSlots) > 0) \in BOOLEAN
        BY Assumptions, LenProperties DEF IndInv, Safety, TypeOK, OtherSide, Sides, Sizes
    <1>3. /\ expandFlight' \in FlightRec
          /\ expandFlight'.fromFree = (Len(freeSlots) > 0)
        BY <1>2 DEF RequestExpand, FlightRec
    <1>4. /\ expandedDuringDrain' = FALSE
          /\ expandedWhileConcurrent' = FALSE
          /\ expandedWhileShared' = FALSE
          /\ spunOnPinnedDonor' = FALSE
          /\ everExpandedFromDonor' \in BOOLEAN
          /\ (~expandFlight'.fromFree => sessions' <= 1)
        <2>1. ~draining /\ ~resizing /\ ~bounded
            BY <1>1 DEF RequestExpand
        <2>2. CASE Len(freeSlots) > 0
            BY <1>1, <1>2, <1>3, <2>1, <2>2, Assumptions
               DEF IndInv, Safety, TypeOK, ExpandSingleSession,
                   NoExpandDuringDrain, NoConcurrentExpandOrBound,
                   NoPinnedDonorSpin,
                   RequestExpand, Sides, Sizes
        <2>3. CASE ~(Len(freeSlots) > 0)
            <3>1. sessions <= 1 /\ ~donorPinned[OtherSide(t)]
                BY <1>1, <2>3 DEF RequestExpand
            <3>2. /\ (sessions > 1) = FALSE
                  /\ donorPinned[OtherSide(t)] = FALSE
                  /\ draining = FALSE
                  /\ resizing = FALSE
                  /\ bounded = FALSE
                  /\ expandedDuringDrain = FALSE
                  /\ expandedWhileConcurrent = FALSE
                  /\ expandedWhileShared = FALSE
                  /\ spunOnPinnedDonor = FALSE
                BY <1>2, <2>1, <3>1, Assumptions DEF IndInv, Safety, TypeOK, ExpandSingleSession,
                                                     NoExpandDuringDrain, NoConcurrentExpandOrBound,
                                                     NoPinnedDonorSpin, Sizes
            <3>3. expandedDuringDrain' = FALSE
                BY <3>2 DEF RequestExpand
            <3>4. expandedWhileConcurrent' = FALSE
                BY <3>2 DEF RequestExpand
            <3>5. expandedWhileShared' = FALSE
                BY <2>3, <3>2 DEF RequestExpand
            <3>7. spunOnPinnedDonor' = FALSE
                BY <2>3, <3>2 DEF RequestExpand
            <3>8. everExpandedFromDonor' = TRUE /\ everExpandedFromDonor' \in BOOLEAN
                <4>1. (~(Len(freeSlots) > 0)) = TRUE
                    BY <1>2, <2>3
                <4>2. everExpandedFromDonor \in BOOLEAN
                    BY DEF IndInv, Safety, TypeOK
                <4> QED
                    BY <4>1, <4>2 DEF RequestExpand
            <3>9. ~expandFlight'.fromFree => sessions' <= 1
                BY <3>1 DEF RequestExpand
            <3> QED
                BY <3>3, <3>4, <3>5, <3>7, <3>8, <3>9
        <2> QED
            BY <2>2, <2>3
    <1> QED
        BY <1>2, <1>3, <1>4, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                          GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                          NoBorrowedPeerDetach, NoUnboundedDetach,
                          ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                          NoPinnedDonorSpin, PendingValid,
                          FlightRec, TotalHeld, poolVars, RequestExpand, Sides, Sizes

(***************************************************************************)
(* Page relocation.                                                        *)
(***************************************************************************)

(* The pages and launches of steps, and the repoint of a moved handle's pages, change no
   variable the slot-level safety states. *)
LEMMA StepTraffic ==
    ASSUME IndInv,
           \/ \E s \in Sides, p \in 1..Cap : PlacePage(s, p) \/ Launch(s, p) \/ ReleasePage(s, p)
           \/ \E l \in launches : LaunchEnd(l)
           \/ \E a \in aliases : Repoint(a)
    PROVE  IndInv'
    BY DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoPinnedDonorSpin, PendingValid,
           TotalHeld, PlacePage, Launch, ReleasePage, LaunchEnd, Repoint,
           policyVars, witnessVars

LEMMA StepObserveAliasDrain ==
    ASSUME IndInv, ObserveAliasDrain
    PROVE  IndInv'
    BY DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoPinnedDonorSpin, PendingValid,
           PendingRec, TotalHeld, ObserveAliasDrain, policyVars, witnessVars

LEMMA StepUnalias ==
    ASSUME IndInv, Unalias
    PROVE  IndInv'
    BY Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoPinnedDonorSpin, PendingValid,
           NoPending, PendingRec, RetireKinds, Sizes,
           TotalHeld, Unalias, policyVars

(* `Relocate(s)` leaves `s` with `L` handles, its slot count less the `nb` peer-owned handles it
   maps, and parks those `nb`: the total stays, and a pending relocation counts its holes, at
   most `L`. *)
LEMMA StepRelocate ==
    ASSUME IndInv, NEW s \in Sides, Relocate(s)
    PROVE  IndInv'
    <1> DEFINE S     == SlotsOf(s)
               peer  == OtherSide(s)
               B     == {i \in 1..Len(S) : S[i] = peer}
               nb    == Cardinality(B)
               L     == Len(S) - nb
               holes == {i \in 1..L : S[i] = peer}
    <1>0. /\ UNCHANGED <<slidBeforeObserved, droppedForeign, detachedWhileBorrowed,
                         detachedBelowBound>>
          /\ UNCHANGED policyVars
          /\ UNCHANGED <<everMigrated, everDetachedWithPeer, everExpandedFromDonor>>
          /\ roSlots' = IF s = "ro" THEN RepeatSide(s, L) ELSE roSlots
          /\ rwSlots' = IF s = "rw" THEN RepeatSide(s, L) ELSE rwSlots
          /\ freeSlots' = IF s = "rw" THEN freeSlots \o RepeatSide(peer, nb)
                          ELSE RepeatSide(peer, nb) \o freeSlots
          /\ pending' = IF holes = {}
                        THEN NoPending
                        ELSE [active |-> TRUE, kind |-> RelocateKind(s), count |-> Cardinality(holes),
                              leaseDrained |-> FALSE, publishDrained |-> TRUE]
        BY DEF Relocate
    <1>1. /\ S \in Seq(Sides) /\ Len(S) \in Nat /\ Len(S) <= Cap
          /\ Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ freeSlots \in Seq(Sides)
          /\ TotalHeld <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, GuardPageIsolation, DualPoolConservation,
                             SlotsOf, Sides
    <1>2. /\ IsFiniteSet(B) /\ nb \in Nat /\ nb <= Len(S)
        <2>1. B \in SUBSET (1..Len(S))
            OBVIOUS
        <2> QED
            BY <1>1, <2>1, NatSubsetRankProps
    <1>3. L \in Nat /\ L <= Len(S) /\ L <= Cap
        <2>1. Len(S) \in Nat /\ nb \in Nat /\ nb <= Len(S) /\ Len(S) <= Cap
            BY <1>1, <1>2
        <2> QED
            BY <2>1, Assumptions DEF L, Sizes
    <1>4. /\ Cardinality(holes) \in Nat /\ Cardinality(holes) <= L
          /\ (holes # {} => Cardinality(holes) >= 1)
        <2>1. holes \in SUBSET (1..L)
            OBVIOUS
        <2>2. IsFiniteSet(holes) /\ Cardinality(holes) \in Nat /\ Cardinality(holes) <= L
            BY <1>3, <2>1, NatSubsetRankProps
        <2>3. holes # {} => Cardinality(holes) # 0
            BY <2>2, FS_EmptySet
        <2> QED
            BY <2>2, <2>3
    <1>5. /\ RepeatSide(s, L) \in Seq(Sides) /\ Len(RepeatSide(s, L)) = L
          /\ peer \in Sides
          /\ RepeatSide(peer, nb) \in Seq(Sides) /\ Len(RepeatSide(peer, nb)) = nb
        BY <1>2, <1>3, RepeatSideProps DEF OtherSide, Sides
    <1>6. /\ freeSlots' \in Seq(Sides)
          /\ Len(freeSlots') = Len(freeSlots) + nb
        BY <1>0, <1>1, <1>2, <1>5, ConcatProperties
    <1>7. /\ pending' \in PendingRec
          /\ pending'.active => /\ pending'.count \in 1..Cap
                                /\ pending'.count <= L
                                /\ RetireSource(pending'.kind) = s
        <2>1. CASE holes = {}
            BY <1>0, <2>1, Assumptions DEF NoPending, PendingRec, RetireKinds, Sizes
        <2>2. CASE holes # {}
            <3>1. pending' = [active |-> TRUE, kind |-> RelocateKind(s), count |-> Cardinality(holes),
                              leaseDrained |-> FALSE, publishDrained |-> TRUE]
                BY <1>0, <2>2
            <3>2. Cardinality(holes) \in 1..Cap /\ Cardinality(holes) <= L
                BY <1>3, <1>4, <2>2, Assumptions DEF Sizes
            <3>3. RelocateKind(s) \in RelocateKinds /\ RetireSource(RelocateKind(s)) = s
                BY DEF RelocateKind, RelocateKinds, RetireSource, Sides
            <3> QED
                BY <3>1, <3>2, <3>3 DEF PendingRec
        <2> QED
            BY <2>1, <2>2
    <1>8. CASE s = "rw"
        <2>1. /\ rwSlots' \in Seq(Sides) /\ Len(rwSlots') = L
              /\ roSlots' = roSlots
              /\ Len(S) = Len(rwSlots)
            BY <1>0, <1>5, <1>8 DEF SlotsOf
        <2> QED
            BY <1>0, <1>1, <1>2, <1>3, <1>6, <1>7, <1>8, <2>1, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                   NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                   NoPinnedDonorSpin,
                   PendingValid, TotalHeld, policyVars, Sizes
    <1>9. CASE s = "ro"
        <2>1. /\ roSlots' \in Seq(Sides) /\ Len(roSlots') = L
              /\ rwSlots' = rwSlots
              /\ Len(S) = Len(roSlots)
            BY <1>0, <1>5, <1>9 DEF SlotsOf
        <2> QED
            BY <1>0, <1>1, <1>2, <1>3, <1>6, <1>7, <1>9, <2>1, Assumptions
               DEF IndInv, Safety, TypeOK, DualPoolConservation,
                   GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                   NoBorrowedPeerDetach, NoUnboundedDetach,
                   ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                   NoPinnedDonorSpin,
                   PendingValid, TotalHeld, policyVars, Sizes
    <1> QED
        BY <1>8, <1>9 DEF Sides

LEMMA NextPreservesInd == IndInv /\ [Next]_vars => IndInv'
    <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
        OBVIOUS
    <1>1. CASE Next
        <2>1. CASE \E t \in Sides, c \in 1..Cap : MapFree(t, c)
            BY <2>1, StepMapFree
        <2>2. CASE \E k \in RetireKinds, c \in 1..Cap : BeginRetire(k, c)
            BY <2>2, StepBeginRetire
        <2>3. CASE ObserveLeaseDrain \/ ObservePublishDrain
            BY <2>3, StepObserveDrain
        <2>4. CASE CompleteRetire
            BY <2>4, StepCompleteRetire
        <2>5. CASE CancelRetire
            BY <2>5, StepCancelRetire
        <2>6. CASE \E s \in Sides : DetachOwnedTail(s) \/ DetachWithPeerTail(s)
                                    \/ DetachParkedOwned(s) \/ RestoreOne(s) \/ Rehome(s)
            BY <2>6, StepDetachOwnedTail, StepDetachWithPeerTail,
               StepDetachParkedOwned, StepRestoreOne, StepRehome
        <2>7. CASE \/ \E n \in 1..MaxSessions : SetSessions(n)
                   \/ \E b \in BOOLEAN : SetDraining(b) \/ SetResizing(b) \/ SetBounded(b)
                   \/ \E s \in Sides : DonorFreed(s)
                   \/ \E g \in BOOLEAN : ExpandResized(g)
            BY <2>7, StepPolicyEnv
        <2>8. CASE \E s \in Sides : RequestExpand(s)
            BY <2>8, StepRequestExpand
        <2>9. CASE \E s \in Sides : Relocate(s)
            BY <2>9, StepRelocate
        <2>10. CASE \/ \E s \in Sides, p \in 1..Cap : PlacePage(s, p) \/ Launch(s, p) \/ ReleasePage(s, p)
                    \/ \E l \in launches : LaunchEnd(l)
                    \/ \E a \in aliases : Repoint(a)
            BY <2>10, StepTraffic
        <2>11. CASE ObserveAliasDrain
            BY <2>11, StepObserveAliasDrain
        <2>12. CASE Unalias
            BY <2>12, StepUnalias
        <2> QED
            BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11, <2>12
            DEF Next, PoolNext, PolicyNext
    <1>2. CASE UNCHANGED vars
        BY <1>2 DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
                    SlideGuardAfterObserved, OwnerExactDetach,
                    NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
                    NoExpandDuringDrain, NoConcurrentExpandOrBound,
                    NoPinnedDonorSpin,
                    PendingValid, TotalHeld, vars
    <1> QED
        BY <1>1, <1>2

THEOREM Safe == Spec => []Safety
    <1>1. Spec => []IndInv
        BY InitImpliesInd, NextPreservesInd, PTL DEF Spec
    <1> QED
        BY <1>1, IndImpliesSafety, PTL

=============================================================================
