----------------------- MODULE ResourceOwnershipProof -----------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `ResourceOwnership.tla` under           *)
(* `Design /\ Sizes` (for ANY finite non-empty set `Chunks`, ANY subset    *)
(* `GuardChunks` leaving at least one non-guard chunk, and ANY finite      *)
(* `Leases`).                                                              *)
(*                                                                         *)
(* Establishes:                                                            *)
(*   Spec => [](TypeOK /\ DriverHostStateSync /\ NoHandleLeak              *)
(*              /\ NoDoubleUnmap /\ NoGuardChunkMapped /\ NoBackingUAF     *)
(*              /\ NoPermanentLeak /\ InFlightLeased)                      *)
(***************************************************************************)
EXTENDS ResourceOwnership, FiniteSetTheorems, TLAPS

Design == Hazards = {}
Sizes  ==
    /\ IsFiniteSet(Chunks)
    /\ GuardChunks \subseteq Chunks
    /\ Chunks \ GuardChunks # {}
    /\ IsFiniteSet(Leases)

ASSUME Assumptions == Design /\ Sizes

Safety ==
    /\ TypeOK
    /\ DriverHostStateSync
    /\ NoHandleLeak
    /\ NoDoubleUnmap
    /\ NoGuardChunkMapped
    /\ NoBackingUAF
    /\ NoPermanentLeak
    /\ InFlightLeased

VmmInd ==
    /\ ~doubleUnmap
    /\ drvMapped \cap GuardChunks = {}
    /\ hostMapped \cap GuardChunks = {}
    /\ tx = "idle" =>
        /\ hostMapped = drvMapped
        /\ drvAlloc = Cardinality(drvMapped) + parked
        /\ hostQuota = Cardinality(drvMapped) + parked
        /\ Cardinality(drvMapped) + parked <= Cardinality(Chunks)
    /\ tx = "alloc_done" =>
        /\ txChunk \in Chunks \ GuardChunks
        /\ txChunk \notin hostMapped
        /\ hostMapped = drvMapped
        /\ drvAlloc = Cardinality(drvMapped) + parked + 1
        /\ hostQuota = Cardinality(drvMapped) + parked + 1
        /\ Cardinality(drvMapped) + parked + 1 <= Cardinality(Chunks)
    /\ tx = "map_done" =>
        /\ txChunk \in Chunks \ GuardChunks
        /\ txChunk \notin hostMapped
        /\ drvMapped = hostMapped \cup {txChunk}
        /\ drvAlloc = Cardinality(drvMapped) + parked
        /\ hostQuota = Cardinality(drvMapped) + parked
        /\ Cardinality(drvMapped) + parked <= Cardinality(Chunks)
    /\ tx = "unmap_done" =>
        /\ txChunk \in hostMapped
        /\ drvMapped = hostMapped \ {txChunk}
        /\ drvAlloc = Cardinality(drvMapped) + parked + 1
        /\ hostQuota = Cardinality(drvMapped) + parked + 1
        /\ Cardinality(drvMapped) + parked + 1 <= Cardinality(Chunks)

LenderInd ==
    /\ ~backingLeaked
    /\ ~droppedEarly
    /\ inFlight \subseteq leases
    /\ backingAlive <=> (ownerAlive \/ leases # {})

IndInv == TypeOK /\ VmmInd /\ LenderInd

(***************************************************************************)
(* Finite-set cardinality helper lemmas.                                   *)
(***************************************************************************)

LEMMA CardSubsetBound ==
    ASSUME NEW S, S \subseteq Chunks
    PROVE  /\ IsFiniteSet(S)
           /\ Cardinality(Chunks) \in Nat
           /\ Cardinality(S) \in 0..Cardinality(Chunks)
    <1>1. IsFiniteSet(S)
        BY Assumptions, FS_Subset DEF Sizes
    <1>2. Cardinality(S) \in Nat /\ Cardinality(Chunks) \in Nat
        BY <1>1, Assumptions, FS_CardinalityType DEF Sizes
    <1>3. Cardinality(S) <= Cardinality(Chunks)
        BY Assumptions, FS_Subset DEF Sizes
    <1> QED
        BY <1>1, <1>2, <1>3

LEMMA CardAddElem ==
    ASSUME NEW S, S \subseteq Chunks, NEW c \in Chunks, c \notin S
    PROVE  /\ IsFiniteSet(S \cup {c})
           /\ Cardinality(S \cup {c}) = Cardinality(S) + 1
           /\ Cardinality(S \cup {c}) <= Cardinality(Chunks)
    <1>1. IsFiniteSet(S)
        BY Assumptions, FS_Subset DEF Sizes
    <1>2. IsFiniteSet(S \cup {c}) /\ Cardinality(S \cup {c}) = Cardinality(S) + 1
        BY <1>1, FS_AddElement
    <1>3. S \cup {c} \subseteq Chunks
        OBVIOUS
    <1>4. Cardinality(S \cup {c}) <= Cardinality(Chunks)
        BY <1>3, CardSubsetBound
    <1> QED
        BY <1>2, <1>4

LEMMA CardRemoveElem ==
    ASSUME NEW S, S \subseteq Chunks, NEW c \in S
    PROVE  /\ IsFiniteSet(S \ {c})
           /\ Cardinality(S \ {c}) = Cardinality(S) - 1
           /\ Cardinality(S) >= 1
    <1>1. IsFiniteSet(S)
        BY Assumptions, FS_Subset DEF Sizes
    <1>2. IsFiniteSet(S \ {c}) /\ Cardinality(S \ {c}) = Cardinality(S) - 1
        BY <1>1, FS_RemoveElement
    <1>3. Cardinality(S \ {c}) \in Nat /\ Cardinality(S) \in Nat
        BY <1>1, <1>2, FS_CardinalityType
    <1> QED
        BY <1>2, <1>3

LEMMA CardDisjointUnion ==
    ASSUME NEW A, A \subseteq Chunks, NEW B, B \subseteq Chunks, A \cap B = {}
    PROVE  /\ IsFiniteSet(A \cup B)
           /\ Cardinality(A \cup B) = Cardinality(A) + Cardinality(B)
    <1>1. IsFiniteSet(A) /\ IsFiniteSet(B)
        BY Assumptions, FS_Subset DEF Sizes
    <1>2. Cardinality(A \cap B) = 0
        BY FS_EmptySet
    <1>3. IsFiniteSet(A \cup B) /\ Cardinality(A \cup B) = Cardinality(A) + Cardinality(B) - Cardinality(A \cap B)
        BY <1>1, FS_Union
    <1>4. Cardinality(A) \in Nat /\ Cardinality(B) \in Nat
        BY <1>1, FS_CardinalityType
    <1> QED
        BY <1>2, <1>3, <1>4

LEMMA CardSubsetDiff ==
    ASSUME NEW A, A \subseteq Chunks, NEW S, S \subseteq A
    PROVE  /\ IsFiniteSet(A \ S)
           /\ Cardinality(A \ S) \in Nat
           /\ Cardinality(S) \in Nat
           /\ Cardinality(A) \in Nat
           /\ Cardinality(A \ S) + Cardinality(S) = Cardinality(A)
    <1>1. A \ S \subseteq Chunks /\ S \subseteq Chunks
        OBVIOUS
    <1>2. (A \ S) \cap S = {} /\ (A \ S) \cup S = A
        OBVIOUS
    <1>3. IsFiniteSet(A \ S)
        BY <1>1, Assumptions, FS_Subset DEF Sizes
    <1>4. Cardinality((A \ S) \cup S) = Cardinality(A \ S) + Cardinality(S)
        BY <1>1, <1>2, CardDisjointUnion
    <1>5. Cardinality(A \ S) \in Nat /\ Cardinality(S) \in Nat /\ Cardinality(A) \in Nat
        BY <1>1, CardSubsetBound
    <1> QED
        BY <1>2, <1>3, <1>4, <1>5

(***************************************************************************)
(* Initiation and Safety Implication.                                      *)
(***************************************************************************)

LEMMA InitImpliesInd == Init => IndInv
    <1> SUFFICES ASSUME Init PROVE IndInv
        OBVIOUS
    <1>1. Cardinality({}) = 0
        BY FS_EmptySet
    <1>2. Cardinality(Chunks) \in Nat
        BY Assumptions, FS_CardinalityType DEF Sizes
    <1>3. txChunk \in Chunks \ GuardChunks
        BY Assumptions DEF Init, Sizes
    <1>4. TypeOK
        BY <1>1, <1>2, <1>3 DEF Init, TypeOK
    <1>5. VmmInd
        BY <1>1, <1>2 DEF Init, VmmInd
    <1>6. LenderInd
        BY DEF Init, LenderInd
    <1> QED
        BY <1>4, <1>5, <1>6 DEF IndInv

LEMMA IndImpliesSafety == IndInv => Safety
    BY DEF IndInv, Safety, VmmInd, LenderInd,
           DriverHostStateSync, NoHandleLeak, NoDoubleUnmap, NoGuardChunkMapped,
           NoBackingUAF, NoPermanentLeak, InFlightLeased

(***************************************************************************)
(* Inductive Step: IndInv /\ [Next]_vars => IndInv'.                       *)
(***************************************************************************)

LEMMA StepVmmBeginAlloc ==
    ASSUME IndInv, NEW c \in Chunks, VmmBeginAlloc(c)
    PROVE  IndInv'
    <1>1. ~H("MoveIntoGuard")
        BY Assumptions DEF Design, H
    <1>2. c \in Chunks \ GuardChunks /\ c \notin drvMapped /\ drvMapped \subseteq Chunks
          /\ hostMapped = drvMapped
        BY <1>1 DEF IndInv, TypeOK, VmmInd, VmmBeginAlloc
    <1>3. Cardinality(drvMapped) \in 0..Cardinality(Chunks) /\ Cardinality(Chunks) \in Nat
          /\ parked \in 0..Cardinality(Chunks)
        BY <1>2, CardSubsetBound DEF IndInv, TypeOK
    <1>4. drvAlloc = Cardinality(drvMapped) + parked /\ hostQuota = Cardinality(drvMapped) + parked
          /\ drvAlloc < Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmBeginAlloc
    <1>5. TypeOK'
        BY <1>3, <1>4 DEF IndInv, TypeOK, VmmBeginAlloc
    <1>6. VmmInd'
        BY <1>2, <1>3, <1>4 DEF IndInv, VmmInd, VmmBeginAlloc
    <1>7. LenderInd'
        BY DEF IndInv, LenderInd, VmmBeginAlloc
    <1> QED
        BY <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepVmmAllocFailRollback ==
    ASSUME IndInv, VmmAllocFailRollback
    PROVE  IndInv'
    <1>1. drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK
    <1>2. Cardinality(drvMapped) \in 0..Cardinality(Chunks) /\ Cardinality(Chunks) \in Nat
          /\ parked \in 0..Cardinality(Chunks)
        BY <1>1, CardSubsetBound DEF IndInv, TypeOK
    <1>3. ~H("BareHandleLeak")
        BY Assumptions DEF Design, H
    <1>4. hostMapped = drvMapped
          /\ drvAlloc = Cardinality(drvMapped) + parked + 1
          /\ hostQuota = Cardinality(drvMapped) + parked + 1
          /\ Cardinality(drvMapped) + parked + 1 <= Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmAllocFailRollback
    <1>5. TypeOK'
        BY <1>2, <1>3, <1>4 DEF IndInv, TypeOK, VmmAllocFailRollback
    <1>6. VmmInd'
        BY <1>2, <1>3, <1>4 DEF IndInv, VmmInd, VmmAllocFailRollback
    <1>7. LenderInd'
        BY DEF IndInv, LenderInd, VmmAllocFailRollback
    <1> QED
        BY <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepVmmMapOk ==
    ASSUME IndInv, VmmMapOk
    PROVE  IndInv'
    <1>1. txChunk \in Chunks \ GuardChunks /\ txChunk \notin hostMapped
          /\ hostMapped = drvMapped /\ drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK, VmmInd, VmmMapOk
    <1>2. Cardinality(drvMapped \cup {txChunk}) = Cardinality(drvMapped) + 1
        BY <1>1, CardAddElem
    <1>3. drvAlloc = Cardinality(drvMapped) + parked + 1
          /\ hostQuota = Cardinality(drvMapped) + parked + 1
          /\ Cardinality(drvMapped) + parked + 1 <= Cardinality(Chunks)
          /\ parked \in 0..Cardinality(Chunks)
          /\ Cardinality(drvMapped) \in 0..Cardinality(Chunks)
        BY <1>1, CardSubsetBound DEF IndInv, TypeOK, VmmInd, VmmMapOk
    <1>4. TypeOK'
        BY <1>1 DEF IndInv, TypeOK, VmmMapOk
    <1>5. VmmInd'
        BY <1>1, <1>2, <1>3 DEF IndInv, VmmInd, VmmMapOk
    <1>6. LenderInd'
        BY DEF IndInv, LenderInd, VmmMapOk
    <1> QED
        BY <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepVmmMapCommit ==
    ASSUME IndInv, VmmMapCommit
    PROVE  IndInv'
    <1>1. txChunk \in Chunks \ GuardChunks /\ drvMapped = hostMapped \cup {txChunk}
        BY DEF IndInv, VmmInd, VmmMapCommit
    <1>2. TypeOK'
        BY <1>1 DEF IndInv, TypeOK, VmmMapCommit
    <1>3. VmmInd'
        BY <1>1 DEF IndInv, VmmInd, VmmMapCommit
    <1>4. LenderInd'
        BY DEF IndInv, LenderInd, VmmMapCommit
    <1> QED
        BY <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepVmmMapFailRollback ==
    ASSUME IndInv, VmmMapFailRollback
    PROVE  IndInv'
    <1>1. ~H("PartialMapNoRollback")
        BY Assumptions DEF Design, H
    <1>2. txChunk \in Chunks \ GuardChunks /\ txChunk \notin hostMapped
          /\ drvMapped = hostMapped \cup {txChunk} /\ drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK, VmmInd, VmmMapFailRollback
    <1>3. txChunk \in drvMapped /\ drvMapped \ {txChunk} = hostMapped
        BY <1>2
    <1>4. Cardinality(drvMapped \ {txChunk}) = Cardinality(drvMapped) - 1 /\ Cardinality(drvMapped) >= 1
        BY <1>2, <1>3, CardRemoveElem
    <1>5. Cardinality(hostMapped) \in 0..Cardinality(Chunks)
          /\ Cardinality(drvMapped) \in 0..Cardinality(Chunks)
          /\ Cardinality(Chunks) \in Nat
          /\ parked \in 0..Cardinality(Chunks)
        BY <1>2, CardSubsetBound DEF IndInv, TypeOK
    <1>6. drvAlloc = Cardinality(drvMapped) + parked
          /\ hostQuota = Cardinality(drvMapped) + parked
          /\ Cardinality(drvMapped) + parked <= Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmMapFailRollback
    <1>7. TypeOK'
        BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF IndInv, TypeOK, VmmMapFailRollback
    <1>8. VmmInd'
        BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF IndInv, VmmInd, VmmMapFailRollback
    <1>9. LenderInd'
        BY DEF IndInv, LenderInd, VmmMapFailRollback
    <1> QED
        BY <1>7, <1>8, <1>9 DEF IndInv

LEMMA StepVmmUnmapFail ==
    ASSUME IndInv, NEW c \in Chunks, VmmUnmapFail(c)
    PROVE  IndInv'
    <1>1. ~H("MutateBeforeDriver")
        BY Assumptions DEF Design, H
    <1> QED
        BY <1>1 DEF IndInv, TypeOK, VmmInd, LenderInd, VmmUnmapFail

LEMMA StepVmmUnmapOk ==
    ASSUME IndInv, NEW c \in Chunks, VmmUnmapOk(c)
    PROVE  IndInv'
    <1>1. hostMapped = drvMapped /\ drvMapped \subseteq Chunks /\ c \in drvMapped
        BY DEF IndInv, TypeOK, VmmInd, VmmUnmapOk
    <1>2. Cardinality(drvMapped \ {c}) = Cardinality(drvMapped) - 1 /\ Cardinality(drvMapped) >= 1
        BY <1>1, CardRemoveElem
    <1>3. Cardinality(drvMapped) \in 0..Cardinality(Chunks)
          /\ Cardinality(drvMapped \ {c}) \in 0..Cardinality(Chunks)
          /\ parked \in 0..Cardinality(Chunks)
        BY <1>1, CardSubsetBound DEF IndInv, TypeOK
    <1>4. drvAlloc = Cardinality(drvMapped) + parked
          /\ hostQuota = Cardinality(drvMapped) + parked
          /\ Cardinality(drvMapped) + parked <= Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmUnmapOk
    <1>5. TypeOK'
        BY <1>1 DEF IndInv, TypeOK, VmmUnmapOk
    <1>6. VmmInd'
        BY <1>1, <1>2, <1>3, <1>4 DEF IndInv, VmmInd, VmmUnmapOk
    <1>7. LenderInd'
        BY DEF IndInv, LenderInd, VmmUnmapOk
    <1> QED
        BY <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepVmmReleaseOk ==
    ASSUME IndInv, VmmReleaseOk
    PROVE  IndInv'
    <1>1. txChunk \in hostMapped /\ drvMapped = hostMapped \ {txChunk} /\ drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK, VmmInd, VmmReleaseOk
    <1>2. Cardinality(drvMapped) \in 0..Cardinality(Chunks) /\ Cardinality(Chunks) \in Nat
          /\ parked \in 0..Cardinality(Chunks)
        BY <1>1, CardSubsetBound DEF IndInv, TypeOK
    <1>3. drvAlloc = Cardinality(drvMapped) + parked + 1
          /\ hostQuota = Cardinality(drvMapped) + parked + 1
          /\ Cardinality(drvMapped) + parked + 1 <= Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmReleaseOk
    <1>4. drvAlloc > 0 /\ hostQuota > 0
        BY <1>2, <1>3
    <1>5. TypeOK'
        BY <1>1, <1>2, <1>3, <1>4 DEF IndInv, TypeOK, VmmReleaseOk
    <1>6. VmmInd'
        BY <1>1, <1>2, <1>3, <1>4 DEF IndInv, VmmInd, VmmReleaseOk
    <1>7. LenderInd'
        BY DEF IndInv, LenderInd, VmmReleaseOk
    <1> QED
        BY <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepVmmReleaseFailAfterUnmap ==
    ASSUME IndInv, VmmReleaseFailAfterUnmap
    PROVE  IndInv'
    <1>1. ~H("DropAfterUnmapError")
        BY Assumptions DEF Design, H
    <1>2. txChunk \in hostMapped /\ drvMapped = hostMapped \ {txChunk} /\ drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK, VmmInd, VmmReleaseFailAfterUnmap
    <1>3. Cardinality(drvMapped) \in 0..Cardinality(Chunks) /\ Cardinality(Chunks) \in Nat
          /\ parked \in 0..Cardinality(Chunks)
        BY <1>2, CardSubsetBound DEF IndInv, TypeOK
    <1>4. drvAlloc = Cardinality(drvMapped) + parked + 1
          /\ hostQuota = Cardinality(drvMapped) + parked + 1
          /\ Cardinality(drvMapped) + parked + 1 <= Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmReleaseFailAfterUnmap
    <1>5. drvAlloc > 0 /\ hostQuota > 0
        BY <1>3, <1>4
    <1>6. TypeOK'
        BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv, TypeOK, VmmReleaseFailAfterUnmap
    <1>7. VmmInd'
        BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv, VmmInd, VmmReleaseFailAfterUnmap
    <1>8. LenderInd'
        BY DEF IndInv, LenderInd, VmmReleaseFailAfterUnmap
    <1> QED
        BY <1>6, <1>7, <1>8 DEF IndInv

LEMMA StepVmmParkRange ==
    ASSUME IndInv, NEW S \in SUBSET Chunks, VmmParkRange(S)
    PROVE  IndInv'
    <1>1. ~H("ParkLoseHandle")
        BY Assumptions DEF Design, H
    <1>2. hostMapped = drvMapped /\ drvMapped \subseteq Chunks /\ S \subseteq drvMapped
        BY DEF IndInv, TypeOK, VmmInd, VmmParkRange
    <1>3. Cardinality(drvMapped \ S) \in Nat /\ Cardinality(S) \in Nat
          /\ Cardinality(drvMapped) \in Nat
          /\ Cardinality(drvMapped \ S) + Cardinality(S) = Cardinality(drvMapped)
        BY <1>2, CardSubsetDiff
    <1>4. Cardinality(Chunks) \in Nat /\ parked \in 0..Cardinality(Chunks)
          /\ drvAlloc = Cardinality(drvMapped) + parked
          /\ hostQuota = Cardinality(drvMapped) + parked
          /\ Cardinality(drvMapped) + parked <= Cardinality(Chunks)
        BY <1>2, CardSubsetBound DEF IndInv, TypeOK, VmmInd, VmmParkRange
    <1>5. parked + Cardinality(S) \in 0..Cardinality(Chunks)
        BY <1>3, <1>4
    <1>6. TypeOK'
        BY <1>1, <1>2, <1>5 DEF IndInv, TypeOK, VmmParkRange
    <1>7. VmmInd'
        BY <1>1, <1>2, <1>3, <1>4 DEF IndInv, VmmInd, VmmParkRange
    <1>8. LenderInd'
        BY DEF IndInv, LenderInd, VmmParkRange
    <1> QED
        BY <1>6, <1>7, <1>8 DEF IndInv

LEMMA StepVmmMapParkedRange ==
    ASSUME IndInv, NEW S \in SUBSET Chunks, VmmMapParkedRange(S)
    PROVE  IndInv'
    <1>1. ~H("MoveIntoGuard")
        BY Assumptions DEF Design, H
    <1>2. hostMapped = drvMapped /\ drvMapped \subseteq Chunks
          /\ S \subseteq Chunks \ drvMapped /\ S \cap GuardChunks = {}
          /\ drvMapped \cap S = {}
        BY <1>1 DEF IndInv, TypeOK, VmmInd, VmmMapParkedRange
    <1>3. Cardinality(drvMapped \cup S) = Cardinality(drvMapped) + Cardinality(S)
        BY <1>2, CardDisjointUnion
    <1>4. Cardinality(Chunks) \in Nat /\ Cardinality(drvMapped) \in 0..Cardinality(Chunks)
          /\ Cardinality(S) \in 0..Cardinality(Chunks) /\ parked \in 0..Cardinality(Chunks)
          /\ Cardinality(S) <= parked
        BY <1>2, CardSubsetBound DEF IndInv, TypeOK, VmmMapParkedRange
    <1>5. drvAlloc = Cardinality(drvMapped) + parked
          /\ hostQuota = Cardinality(drvMapped) + parked
          /\ Cardinality(drvMapped) + parked <= Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmMapParkedRange
    <1>6. TypeOK'
        BY <1>2, <1>4 DEF IndInv, TypeOK, VmmMapParkedRange
    <1>7. VmmInd'
        BY <1>2, <1>3, <1>4, <1>5 DEF IndInv, VmmInd, VmmMapParkedRange
    <1>8. LenderInd'
        BY DEF IndInv, LenderInd, VmmMapParkedRange
    <1> QED
        BY <1>6, <1>7, <1>8 DEF IndInv

LEMMA StepVmmMoveRange ==
    ASSUME IndInv, NEW Src \in SUBSET Chunks, NEW Dst \in SUBSET Chunks, VmmMoveRange(Src, Dst)
    PROVE  IndInv'
    <1>1. ~H("MoveIntoGuard")
        BY Assumptions DEF Design, H
    <1>2. hostMapped = drvMapped /\ drvMapped \subseteq Chunks
          /\ Src \subseteq drvMapped /\ Dst \subseteq Chunks \ drvMapped
          /\ Dst \cap GuardChunks = {} /\ (drvMapped \ Src) \cap Dst = {}
          /\ (drvMapped \ Src) \subseteq Chunks
        BY <1>1 DEF IndInv, TypeOK, VmmInd, VmmMoveRange
    <1>3. Cardinality(drvMapped \ Src) \in Nat /\ Cardinality(Src) \in Nat
          /\ Cardinality(drvMapped) \in Nat
          /\ Cardinality(drvMapped \ Src) + Cardinality(Src) = Cardinality(drvMapped)
        BY <1>2, CardSubsetDiff
    <1>4. Cardinality((drvMapped \ Src) \cup Dst) = Cardinality(drvMapped \ Src) + Cardinality(Dst)
        BY <1>2, CardDisjointUnion
    <1>5. Cardinality((drvMapped \ Src) \cup Dst) = Cardinality(drvMapped)
        BY <1>3, <1>4 DEF VmmMoveRange
    <1>6. TypeOK'
        BY <1>2 DEF IndInv, TypeOK, VmmMoveRange
    <1>7. VmmInd'
        BY <1>2, <1>5 DEF IndInv, VmmInd, VmmMoveRange
    <1>8. LenderInd'
        BY DEF IndInv, LenderInd, VmmMoveRange
    <1> QED
        BY <1>6, <1>7, <1>8 DEF IndInv

LEMMA StepVmmReleaseParked ==
    ASSUME IndInv, NEW k \in 1..Cardinality(Chunks), VmmReleaseParked(k)
    PROVE  IndInv'
    <1>1. drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK
    <1>2. Cardinality(drvMapped) \in 0..Cardinality(Chunks) /\ Cardinality(Chunks) \in Nat
          /\ parked \in 0..Cardinality(Chunks) /\ k \in 1..parked
        BY <1>1, CardSubsetBound DEF IndInv, TypeOK, VmmReleaseParked
    <1>3. drvAlloc = Cardinality(drvMapped) + parked
          /\ hostQuota = Cardinality(drvMapped) + parked
          /\ Cardinality(drvMapped) + parked <= Cardinality(Chunks)
        BY DEF IndInv, VmmInd, VmmReleaseParked
    <1>4. TypeOK'
        BY <1>2, <1>3 DEF IndInv, TypeOK, VmmReleaseParked
    <1>5. VmmInd'
        BY <1>2, <1>3 DEF IndInv, VmmInd, VmmReleaseParked
    <1>6. LenderInd'
        BY DEF IndInv, LenderInd, VmmReleaseParked
    <1> QED
        BY <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepGrantAndLaunch ==
    ASSUME IndInv, NEW l \in Leases, GrantAndLaunch(l)
    PROVE  IndInv'
    BY DEF IndInv, TypeOK, VmmInd, LenderInd, GrantAndLaunch

LEMMA StepGpuPass ==
    ASSUME IndInv, NEW l \in Leases, GpuPass(l)
    PROVE  IndInv'
    BY DEF IndInv, TypeOK, VmmInd, LenderInd, GpuPass

LEMMA StepDropPendingEarly ==
    ASSUME IndInv, NEW l \in Leases, DropPendingEarly(l)
    PROVE  IndInv'
    <1>1. ~H("EarlyLeaseDrop")
        BY Assumptions DEF Design, H
    <1> QED
        BY <1>1 DEF IndInv, TypeOK, VmmInd, LenderInd, DropPendingEarly

LEMMA StepReturnLease ==
    ASSUME IndInv, NEW l \in Leases, ReturnLease(l)
    PROVE  IndInv'
    BY DEF IndInv, TypeOK, VmmInd, LenderInd, ReturnLease

LEMMA StepTryDestroy ==
    ASSUME IndInv, TryDestroy
    PROVE  IndInv'
    <1>1. ~H("DestructiveDestroy")
        BY Assumptions DEF Design, H
    <1> QED
        BY <1>1 DEF IndInv, TypeOK, VmmInd, LenderInd, TryDestroy

LEMMA StepOwnerDrop ==
    ASSUME IndInv, OwnerDrop
    PROVE  IndInv'
    <1>1. ~H("DetachedLender") /\ ~H("ManuallyDropLeak")
        BY Assumptions DEF Design, H
    <1> QED
        BY <1>1 DEF IndInv, TypeOK, VmmInd, LenderInd, OwnerDrop

LEMMA NextPreservesInd == IndInv /\ [Next]_vars => IndInv'
    <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
        OBVIOUS
    <1>1. CASE Next
        <2>1. CASE \E c \in Chunks : VmmBeginAlloc(c) \/ VmmUnmapFail(c) \/ VmmUnmapOk(c)
            BY <2>1, StepVmmBeginAlloc, StepVmmUnmapFail, StepVmmUnmapOk
        <2>2. CASE VmmAllocFailRollback
            BY <2>2, StepVmmAllocFailRollback
        <2>3. CASE VmmMapOk
            BY <2>3, StepVmmMapOk
        <2>4. CASE VmmMapCommit
            BY <2>4, StepVmmMapCommit
        <2>5. CASE VmmMapFailRollback
            BY <2>5, StepVmmMapFailRollback
        <2>6. CASE VmmReleaseOk
            BY <2>6, StepVmmReleaseOk
        <2>7. CASE VmmReleaseFailAfterUnmap
            BY <2>7, StepVmmReleaseFailAfterUnmap
        <2>8. CASE \E S \in SUBSET Chunks : VmmParkRange(S) \/ VmmMapParkedRange(S)
            BY <2>8, StepVmmParkRange, StepVmmMapParkedRange
        <2>9. CASE \E Src \in SUBSET Chunks, Dst \in SUBSET Chunks : VmmMoveRange(Src, Dst)
            BY <2>9, StepVmmMoveRange
        <2>10. CASE \E k \in 1..Cardinality(Chunks) : VmmReleaseParked(k)
            BY <2>10, StepVmmReleaseParked
        <2>11. CASE \E l \in Leases : GrantAndLaunch(l) \/ GpuPass(l) \/ DropPendingEarly(l) \/ ReturnLease(l)
            BY <2>11, StepGrantAndLaunch, StepGpuPass, StepDropPendingEarly, StepReturnLease
        <2>12. CASE TryDestroy
            BY <2>12, StepTryDestroy
        <2>13. CASE OwnerDrop
            BY <2>13, StepOwnerDrop
        <2> QED
            BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11, <2>12, <2>13 DEF Next
    <1>2. CASE UNCHANGED vars
        BY <1>2 DEF IndInv, TypeOK, VmmInd, LenderInd, vars
    <1> QED
        BY <1>1, <1>2

THEOREM Safe == Spec => []Safety
    <1>1. Spec => []IndInv
        BY InitImpliesInd, NextPreservesInd, PTL DEF Spec
    <1> QED
        BY <1>1, IndImpliesSafety, PTL

=============================================================================
