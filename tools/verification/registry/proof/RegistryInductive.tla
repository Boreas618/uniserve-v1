-------------------------- MODULE RegistryInductive -------------------------
(***************************************************************************)
(* Inductive invariant `IndInv` of Registry (Design: Hazards = {}).        *)
(* Implies R1 to R4 directly; R5 is proved as an action property on every  *)
(* step of Next.                                                           *)
(***************************************************************************)
EXTENDS RegistrySafety

Design == Hazards = {}

Sizes ==
    /\ IsFiniteSet(Paths)
    /\ SharedObjs \subseteq Objects
    /\ ObjIface \in [Objects -> Interfaces]
    /\ Extents \subseteq Nat \X Nat
    /\ ObjExtent \in [Objects -> Extents]
    /\ Depth \in [Paths -> Nat]
    /\ Covers \in [Paths -> SUBSET Paths]
    /\ \A p \in Paths : p \in Covers[p]
    /\ \A p, q, k \in Paths : q \in Covers[p] /\ k \in Covers[q] => k \in Covers[p]
    /\ \A p, q \in Paths : q \in Covers[p] /\ p # q => Depth[p] < Depth[q]
    /\ \A p, q, k \in Paths : k \in Covers[p] /\ k \in Covers[q] => (q \in Covers[p] \/ p \in Covers[q])
    /\ InitReg \in RegIds
    /\ InitTable \in [Paths -> Seq(Impls)]
    /\ BaseTable \in [Paths -> Seq(Impls)]
    /\ MaxStack \in Nat
    /\ NONE \notin RegIds
    /\ NONE \notin Paths
    /\ NONE \notin Objects
    /\ NONE \notin Interfaces
    /\ NONE \notin Handles
    /\ NONE \notin Instances

RegInv ==
    /\ servingReg \in usedRegs
    /\ servingReg \notin retiredRegs
    /\ retiredRegs \subseteq usedRegs
    /\ updatePhase = "idle" => prevReg = NONE /\ trialReg = NONE
    /\ updatePhase = "preparing" =>
           prevReg = NONE /\ trialReg \in usedRegs /\ trialReg # servingReg /\ trialReg \notin retiredRegs
    /\ updatePhase = "trial" =>
           trialReg = NONE /\ prevReg \in usedRegs /\ prevReg # servingReg /\ prevReg \notin retiredRegs
    /\ \A c \in removedEntries :
           /\ c \in RegIds \X Paths \X Nat
           /\ c[1] \in usedRegs
           /\ (c[1] = servingReg \/ c[1] = prevReg) => c[3] > Len(regTable[c[1]][c[2]])
           /\ updatePhase = "preparing" => c[1] # trialReg

StepInv ==
    /\ DOMAIN callTarget = Instances
    /\ stepActive => stepReg = servingReg /\ \A r \in stepCallRegs : r = stepReg
    /\ ~stepActive =>
           stepReg = NONE /\ stepCallRegs = {} /\ stepDispatches = {}
           /\ \A i \in Instances : ~inCall[i]
    /\ \A i \in Instances : inCall[i] => stepActive /\ callTarget[i] \in stepDispatches
    /\ \A c \in stepDispatches : c \in RegIds \X Paths \X Nat /\ c[1] = stepReg /\ ~IsRemoved(c)

HandleInv ==
    /\ \A i \in Instances, h \in Handles :
           htable[i][h].present =>
               /\ htable[i][h].term = htable[i][h].origin
               /\ (htable[i][h].term = "Call" => inCall[i])
               /\ (htable[i][h].obj \in SharedObjs => htable[i][h].access = "Read")
    /\ R1_ExtentWithin
    /\ R2_ExclusiveWriter
    /\ R1_ReachValid
    /\ R2_WriteAccess
    /\ R2_NoAlias

IndInv ==
    /\ TypeOK
    /\ RegInv
    /\ StepInv
    /\ HandleInv
=============================================================================
