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
(*              /\ NoConcurrentExpandOrBound                               *)
(*              /\ NoRwToRoStealWhileRoReclaimable /\ NoPinnedDonorSpin)   *)
(***************************************************************************)
EXTENDS DualPool, SequenceTheorems, TLAPS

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
    /\ NoRwToRoStealWhileRoReclaimable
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
          /\ NoRwToRoStealWhileRoReclaimable /\ NoPinnedDonorSpin /\ PendingValid
        BY Assumptions DEF Init, SlideGuardAfterObserved, OwnerExactDetach,
                           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
                           NoExpandDuringDrain, NoConcurrentExpandOrBound,
                           NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin, PendingValid,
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
    <1>1. Len(roSlots) \in Nat /\ Len(rwSlots) \in Nat /\ Len(freeSlots) \in Nat
          /\ c \in 1..Len(freeSlots) /\ TotalHeld <= Cap
        BY LenProperties DEF IndInv, Safety, TypeOK, DualPoolConservation, MapFree
    <1>2. CASE t = "ro"
        <2>1. /\ SubSeq(freeSlots, 1, c) \in Seq(Sides)
              /\ Len(SubSeq(freeSlots, 1, c)) = c
            BY <1>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>2. /\ SubSeq(freeSlots, c + 1, Len(freeSlots)) \in Seq(Sides)
              /\ Len(SubSeq(freeSlots, c + 1, Len(freeSlots))) = Len(freeSlots) - c
            BY <1>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>3. /\ roSlots' \in Seq(Sides) /\ Len(roSlots') = Len(roSlots) + c
              /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = Len(freeSlots) - c
              /\ rwSlots' = rwSlots
            BY <1>2, <2>1, <2>2, ConcatProperties DEF IndInv, Safety, TypeOK, MapFree
        <2> QED
            BY <1>1, <2>3, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
                              PendingValid, TotalHeld, MapFree, policyVars, witnessVars, Sizes
    <1>3. CASE t = "rw"
        <2>1. /\ RevSuffix(freeSlots, c) \in Seq(Sides)
              /\ Len(RevSuffix(freeSlots, c)) = c
            BY <1>1, RevSuffixProps DEF IndInv, Safety, TypeOK
        <2>2. /\ SubSeq(freeSlots, 1, Len(freeSlots) - c) \in Seq(Sides)
              /\ Len(SubSeq(freeSlots, 1, Len(freeSlots) - c)) = Len(freeSlots) - c
            BY <1>1, SubSeqLen DEF IndInv, Safety, TypeOK
        <2>3. /\ rwSlots' \in Seq(Sides) /\ Len(rwSlots') = Len(rwSlots) + c
              /\ freeSlots' \in Seq(Sides) /\ Len(freeSlots') = Len(freeSlots) - c
              /\ roSlots' = roSlots
            BY <1>3, <2>1, <2>2, ConcatProperties DEF IndInv, Safety, TypeOK, MapFree
        <2> QED
            BY <1>1, <2>3, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                              GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                              NoBorrowedPeerDetach, NoUnboundedDetach,
                              ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                              NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
                              PendingValid, TotalHeld, MapFree, policyVars, witnessVars, Sizes
    <1> QED
        BY <1>2, <1>3 DEF Sides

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
                    NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
                    TotalHeld, BeginRetire, policyVars, witnessVars

LEMMA StepObserveDrain ==
    ASSUME IndInv, ObserveLeaseDrain \/ ObservePublishDrain
    PROVE  IndInv'
    BY DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin, PendingValid,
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
                   NoConcurrentExpandOrBound, NoRwToRoStealWhileRoReclaimable,
                   NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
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
                   NoConcurrentExpandOrBound, NoRwToRoStealWhileRoReclaimable,
                   NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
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
                   NoConcurrentExpandOrBound, NoRwToRoStealWhileRoReclaimable,
                   NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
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
                   NoConcurrentExpandOrBound, NoRwToRoStealWhileRoReclaimable,
                   NoPinnedDonorSpin, PendingValid, TotalHeld, CompleteRetire,
                   NoPending, PendingRec, RetireKinds, policyVars, Sizes, k, c
    <1> QED
        BY <1>2, <1>4, <1>5, <1>6, <1>7 DEF PendingRec, RetireKinds

LEMMA StepCancelRetire ==
    ASSUME IndInv, CancelRetire
    PROVE  IndInv'
    BY Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin, PendingValid,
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
        <2>1. ~PeerBorrowed(s)
            BY <1>1 DEF DetachOwnedTail
        <2>2. PeerBorrowed(s) \in BOOLEAN
            BY DEF PeerBorrowed
        <2> QED
            BY <2>1, <2>2 DEF IndInv, Safety, TypeOK, NoBorrowedPeerDetach, DetachOwnedTail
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
                   NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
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
                   NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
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
        <2>1. ~PeerBorrowed(s)
            BY <1>1 DEF DetachWithPeerTail
        <2>2. PeerBorrowed(s) \in BOOLEAN
            BY DEF PeerBorrowed
        <2> QED
            BY <2>1, <2>2 DEF IndInv, Safety, TypeOK, NoBorrowedPeerDetach, DetachWithPeerTail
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
                              NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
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
                              NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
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
        <2>1. ~PeerBorrowed(s)
            BY <1>1 DEF DetachParkedOwned
        <2>2. PeerBorrowed(s) \in BOOLEAN
            BY DEF PeerBorrowed
        <2> QED
            BY <2>1, <2>2 DEF IndInv, Safety, TypeOK, NoBorrowedPeerDetach, DetachParkedOwned
    <1>4. /\ SubSeq(freeSlots, 1, Len(freeSlots) - 1) \in Seq(Sides)
          /\ Len(SubSeq(freeSlots, 1, Len(freeSlots) - 1)) = Len(freeSlots) - 1
        BY <1>2, SubSeqLen DEF IndInv, Safety, TypeOK, DetachParkedOwned
    <1> QED
        BY <1>2, <1>3, <1>4, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                          GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                          NoBorrowedPeerDetach, NoUnboundedDetach,
                          ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                          NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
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
                          NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
                          PendingValid, TotalHeld, RestoreOne, policyVars, witnessVars, Sizes

LEMMA StepPolicyEnv ==
    ASSUME IndInv,
           \/ \E n \in 1..MaxSessions : SetSessions(n)
           \/ \E b \in BOOLEAN : SetDraining(b) \/ SetResizing(b) \/ SetBounded(b) \/ SetRoReclaimable(b)
           \/ \E s \in Sides : DonorFreed(s)
           \/ \E g \in BOOLEAN : ExpandResized(g)
    PROVE  IndInv'
    BY Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
           SlideGuardAfterObserved, OwnerExactDetach,
           NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
           NoExpandDuringDrain, NoConcurrentExpandOrBound,
           NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin, PendingValid,
           NoFlight, FlightRec, Sides, Sizes, TotalHeld, poolVars, witnessVars,
           SetSessions, SetDraining, SetResizing, SetBounded, SetRoReclaimable,
           DonorFreed, ExpandResized

LEMMA StepRequestExpand ==
    ASSUME IndInv, NEW t \in Sides, RequestExpand(t)
    PROVE  IndInv'
    <1>1. ~H("ExpandDuringDrain")
          /\ ~H("ExpandDuringResizeOrBound")
          /\ ~H("ExpandWhileShared")
          /\ ~H("SpinOnPinnedDonor")
          /\ ~H("RwToRoStealWhileRoReclaimable")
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
          /\ stoleRwWhileRoReclaimable' = FALSE
          /\ spunOnPinnedDonor' = FALSE
          /\ everExpandedFromDonor' \in BOOLEAN
          /\ (~expandFlight'.fromFree => sessions' <= 1)
        <2>1. ~draining /\ ~resizing /\ ~bounded
            BY <1>1 DEF RequestExpand
        <2>2. CASE Len(freeSlots) > 0
            BY <1>1, <1>2, <1>3, <2>1, <2>2, Assumptions
               DEF IndInv, Safety, TypeOK, ExpandSingleSession,
                   NoExpandDuringDrain, NoConcurrentExpandOrBound,
                   NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
                   RequestExpand, Sides, Sizes
        <2>3. CASE ~(Len(freeSlots) > 0)
            <3>1. sessions <= 1 /\ ~donorPinned[OtherSide(t)] /\ (t = "ro" => ~roReclaimable)
                BY <1>1, <2>3 DEF RequestExpand
            <3>2. /\ (sessions > 1) = FALSE
                  /\ donorPinned[OtherSide(t)] = FALSE
                  /\ (t = "ro" /\ roReclaimable) = FALSE
                  /\ draining = FALSE
                  /\ resizing = FALSE
                  /\ bounded = FALSE
                  /\ expandedDuringDrain = FALSE
                  /\ expandedWhileConcurrent = FALSE
                  /\ expandedWhileShared = FALSE
                  /\ stoleRwWhileRoReclaimable = FALSE
                  /\ spunOnPinnedDonor = FALSE
                BY <1>2, <2>1, <3>1, Assumptions DEF IndInv, Safety, TypeOK, ExpandSingleSession,
                                                     NoExpandDuringDrain, NoConcurrentExpandOrBound,
                                                     NoRwToRoStealWhileRoReclaimable,
                                                     NoPinnedDonorSpin, Sizes
            <3>3. expandedDuringDrain' = FALSE
                BY <3>2 DEF RequestExpand
            <3>4. expandedWhileConcurrent' = FALSE
                BY <3>2 DEF RequestExpand
            <3>5. expandedWhileShared' = FALSE
                BY <2>3, <3>2 DEF RequestExpand
            <3>6. stoleRwWhileRoReclaimable' = FALSE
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
                BY <3>3, <3>4, <3>5, <3>6, <3>7, <3>8, <3>9
        <2> QED
            BY <2>2, <2>3
    <1> QED
        BY <1>2, <1>3, <1>4, Assumptions DEF IndInv, Safety, TypeOK, DualPoolConservation,
                          GuardPageIsolation, SlideGuardAfterObserved, OwnerExactDetach,
                          NoBorrowedPeerDetach, NoUnboundedDetach,
                          ExpandSingleSession, NoExpandDuringDrain, NoConcurrentExpandOrBound,
                          NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin, PendingValid,
                          FlightRec, TotalHeld, poolVars, RequestExpand, Sides, Sizes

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
                                    \/ DetachParkedOwned(s) \/ RestoreOne(s)
            BY <2>6, StepDetachOwnedTail, StepDetachWithPeerTail,
               StepDetachParkedOwned, StepRestoreOne
        <2>7. CASE \/ \E n \in 1..MaxSessions : SetSessions(n)
                   \/ \E b \in BOOLEAN : SetDraining(b) \/ SetResizing(b) \/ SetBounded(b) \/ SetRoReclaimable(b)
                   \/ \E s \in Sides : DonorFreed(s)
                   \/ \E g \in BOOLEAN : ExpandResized(g)
            BY <2>7, StepPolicyEnv
        <2>8. CASE \E s \in Sides : RequestExpand(s)
            BY <2>8, StepRequestExpand
        <2> QED
            BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8 DEF Next
    <1>2. CASE UNCHANGED vars
        BY <1>2 DEF IndInv, Safety, TypeOK, DualPoolConservation, GuardPageIsolation,
                    SlideGuardAfterObserved, OwnerExactDetach,
                    NoBorrowedPeerDetach, NoUnboundedDetach, ExpandSingleSession,
                    NoExpandDuringDrain, NoConcurrentExpandOrBound,
                    NoRwToRoStealWhileRoReclaimable, NoPinnedDonorSpin,
                    PendingValid, TotalHeld, vars
    <1> QED
        BY <1>1, <1>2

THEOREM Safe == Spec => []Safety
    <1>1. Spec => []IndInv
        BY InitImpliesInd, NextPreservesInd, PTL DEF Spec
    <1> QED
        BY <1>1, IndImpliesSafety, PTL

=============================================================================
