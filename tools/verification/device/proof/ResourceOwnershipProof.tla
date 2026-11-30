----------------------- MODULE ResourceOwnershipProof -----------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `ResourceOwnership.tla` under           *)
(* `Design /\ Sizes` (for ANY finite non-empty set `Chunks` and ANY finite *)
(* set `Leases`).                                                          *)
(*                                                                         *)
(* Establishes:                                                            *)
(*   Spec => [](TypeOK /\ DriverHostStateSync /\ NoHandleLeak              *)
(*              /\ NoDoubleUnmap /\ NoBackingUAF /\ NoPermanentLeak        *)
(*              /\ InFlightLeased)                                         *)
(***************************************************************************)
EXTENDS ResourceOwnership, FiniteSetTheorems, TLAPS

Design == Hazards = {}
Sizes  == IsFiniteSet(Chunks) /\ Chunks # {} /\ IsFiniteSet(Leases)

ASSUME Assumptions == Design /\ Sizes

Safety ==
    /\ TypeOK
    /\ DriverHostStateSync
    /\ NoHandleLeak
    /\ NoDoubleUnmap
    /\ NoBackingUAF
    /\ NoPermanentLeak
    /\ InFlightLeased

VmmInd ==
    /\ ~doubleUnmap
    /\ tx = "idle" =>
        /\ hostMapped = drvMapped
        /\ drvAlloc = Cardinality(drvMapped)
        /\ hostQuota = Cardinality(drvMapped)
    /\ tx = "alloc_done" =>
        /\ txChunk \in Chunks
        /\ txChunk \notin hostMapped
        /\ hostMapped = drvMapped
        /\ drvAlloc = Cardinality(drvMapped) + 1
        /\ hostQuota = Cardinality(drvMapped) + 1
    /\ tx = "map_done" =>
        /\ txChunk \in Chunks
        /\ txChunk \notin hostMapped
        /\ drvMapped = hostMapped \cup {txChunk}
        /\ drvAlloc = Cardinality(drvMapped)
        /\ hostQuota = Cardinality(drvMapped)
    /\ tx = "unmap_done" =>
        /\ txChunk \in hostMapped
        /\ drvMapped = hostMapped \ {txChunk}
        /\ drvAlloc = Cardinality(drvMapped) + 1
        /\ hostQuota = Cardinality(drvMapped) + 1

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

LEMMA CardStrictBound ==
    ASSUME NEW S, S \subseteq Chunks, NEW c \in Chunks, c \notin S
    PROVE  Cardinality(S) + 1 <= Cardinality(Chunks)
    BY CardAddElem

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
    <1>3. txChunk \in Chunks
        BY Assumptions DEF Init, Sizes
    <1>4. TypeOK
        BY <1>1, <1>2, <1>3 DEF Init, TypeOK
    <1>5. VmmInd
        BY <1>1 DEF Init, VmmInd
    <1>6. LenderInd
        BY DEF Init, LenderInd
    <1> QED
        BY <1>4, <1>5, <1>6 DEF IndInv

LEMMA IndImpliesSafety == IndInv => Safety
    BY DEF IndInv, Safety, VmmInd, LenderInd,
           DriverHostStateSync, NoHandleLeak, NoDoubleUnmap,
           NoBackingUAF, NoPermanentLeak, InFlightLeased

(***************************************************************************)
(* Inductive Step: IndInv /\ [Next]_vars => IndInv'.                       *)
(***************************************************************************)

LEMMA StepVmmBeginAlloc ==
    ASSUME IndInv, NEW c \in Chunks, VmmBeginAlloc(c)
    PROVE  IndInv'
    <1>1. c \notin drvMapped /\ drvMapped \subseteq Chunks /\ hostMapped = drvMapped
        BY DEF IndInv, TypeOK, VmmInd, VmmBeginAlloc
    <1>2. Cardinality(drvMapped) \in 0..Cardinality(Chunks) /\ Cardinality(Chunks) \in Nat
        BY <1>1, CardSubsetBound
    <1>3. Cardinality(drvMapped) + 1 <= Cardinality(Chunks)
        BY <1>1, CardStrictBound
    <1>4. drvAlloc = Cardinality(drvMapped) /\ hostQuota = Cardinality(drvMapped)
        BY DEF IndInv, VmmInd, VmmBeginAlloc
    <1>5. TypeOK'
        BY <1>2, <1>3, <1>4 DEF IndInv, TypeOK, VmmBeginAlloc
    <1>6. VmmInd'
        BY <1>1, <1>4 DEF IndInv, VmmInd, VmmBeginAlloc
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
        BY <1>1, CardSubsetBound
    <1>3. ~H("BareHandleLeak")
        BY Assumptions DEF Design, H
    <1>4. hostMapped = drvMapped /\ drvAlloc = Cardinality(drvMapped) + 1 /\ hostQuota = Cardinality(drvMapped) + 1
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
    <1>1. txChunk \in Chunks /\ txChunk \notin hostMapped /\ hostMapped = drvMapped /\ drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK, VmmInd, VmmMapOk
    <1>2. Cardinality(drvMapped \cup {txChunk}) = Cardinality(drvMapped) + 1
        BY <1>1, CardAddElem
    <1>3. drvAlloc = Cardinality(drvMapped) + 1 /\ hostQuota = Cardinality(drvMapped) + 1
        BY DEF IndInv, VmmInd, VmmMapOk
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
    <1>1. txChunk \in Chunks /\ drvMapped = hostMapped \cup {txChunk}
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
    <1>2. txChunk \in Chunks /\ txChunk \notin hostMapped /\ drvMapped = hostMapped \cup {txChunk} /\ drvMapped \subseteq Chunks
        BY DEF IndInv, TypeOK, VmmInd, VmmMapFailRollback
    <1>3. txChunk \in drvMapped /\ drvMapped \ {txChunk} = hostMapped
        BY <1>2
    <1>4. Cardinality(drvMapped \ {txChunk}) = Cardinality(drvMapped) - 1 /\ Cardinality(drvMapped) >= 1
        BY <1>2, <1>3, CardRemoveElem
    <1>5. Cardinality(hostMapped) \in 0..Cardinality(Chunks) /\ Cardinality(Chunks) \in Nat
        BY <1>2, CardSubsetBound
    <1>6. drvAlloc = Cardinality(drvMapped) /\ hostQuota = Cardinality(drvMapped)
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
    <1>3. Cardinality(drvMapped) \in 0..Cardinality(Chunks) /\ Cardinality(drvMapped \ {c}) \in 0..Cardinality(Chunks)
        BY <1>1, CardSubsetBound
    <1>4. drvAlloc = Cardinality(drvMapped) /\ hostQuota = Cardinality(drvMapped)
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
        BY <1>1, CardSubsetBound
    <1>3. drvAlloc = Cardinality(drvMapped) + 1 /\ hostQuota = Cardinality(drvMapped) + 1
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
        BY <1>2, CardSubsetBound
    <1>4. drvAlloc = Cardinality(drvMapped) + 1 /\ hostQuota = Cardinality(drvMapped) + 1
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
        <2>8. CASE \E l \in Leases : GrantAndLaunch(l) \/ GpuPass(l) \/ DropPendingEarly(l) \/ ReturnLease(l)
            BY <2>8, StepGrantAndLaunch, StepGpuPass, StepDropPendingEarly, StepReturnLease
        <2>9. CASE TryDestroy
            BY <2>9, StepTryDestroy
        <2>10. CASE OwnerDrop
            BY <2>10, StepOwnerDrop
        <2> QED
            BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10 DEF Next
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
