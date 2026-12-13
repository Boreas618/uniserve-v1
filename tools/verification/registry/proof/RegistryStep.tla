----------------------------- MODULE RegistryStep ---------------------------
(***************************************************************************)
(* Inductive step of Registry for every action of Next, plus assembly of:  *)
(*   THEOREM Invariant    == Spec => []IndInv                              *)
(*   THEOREM Safe         == Spec => []Safety              (R1 to R4)      *)
(*   THEOREM R5_Guarantee == Spec => R5_UnregisterFallback (R5)            *)
(***************************************************************************)
EXTENDS RegistryProof

USE Assumptions DEF Design

LEMMA EmptyTableType == EmptyTable \in [Paths -> Seq(Impls)]
  BY DEF EmptyTable

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, RegInv, StepInv, HandleInv,
         R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias, IsRemoved, vars

(***************************************************************************)
(* Step and call actions.                                                  *)
(***************************************************************************)

LEMMA StepBeginStep ==
  ASSUME IndInv, BeginStep
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, BeginStep, regVars, handleVars
  <1>2. RegInv'
    BY DEF IndInv, RegInv, BeginStep, regVars
  <1>3. StepInv'
    BY DEF IndInv, TypeOK, RegInv, StepInv, BeginStep, regVars
  <1>4. HandleInv'
    BY DEF IndInv, HandleInv, BeginStep, handleVars,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepEndStep ==
  ASSUME IndInv, EndStep
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, EndStep, regVars
  <1>2. RegInv'
    BY DEF IndInv, RegInv, EndStep, regVars
  <1>3. StepInv'
    BY DEF IndInv, StepInv, EndStep
  <1>4. HandleInv'
    BY DEF IndInv, HandleInv, EndStep, NoReach,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepInvoke ==
  ASSUME IndInv, NEW i \in Instances, NEW k \in Paths, Invoke(i, k)
  PROVE  IndInv'
  <1> DEFINE T == regTable[servingReg]
             p == BestPath(T, k)
             idx == Len(T[p])
             target == RegEntry(servingReg, p, idx)
  <1>1. T \in [Paths -> Seq(Impls)] /\ Resolves(T, k)
    BY DEF IndInv, TypeOK, Invoke
  <1>2. IsMostSpecific(T, k, p)
    BY <1>1, BestPathProp
  <1>3. p \in Paths /\ idx \in Nat /\ idx > 0
    BY <1>1, <1>2 DEF IsMostSpecific
  <1>4. target \in RegIds \X Paths \X Nat /\ target[1] = stepReg
    BY <1>3 DEF IndInv, TypeOK, StepInv, Invoke, RegEntry
  <1>5. ~IsRemoved(target)
    <2>1. servingReg \notin retiredRegs
      BY DEF IndInv, RegInv
    <2>2. target \notin removedEntries
      BY <1>3 DEF IndInv, RegInv, RegEntry
    <2> QED
      BY <2>1, <2>2 DEF IsRemoved, RegEntry
  <1>6. TypeOK'
    BY DEF IndInv, TypeOK, Invoke, regVars, handleVars
  <1>7. RegInv'
    BY DEF IndInv, RegInv, Invoke, regVars
  <1>8. StepInv'
    <2>1. inCall' = [inCall EXCEPT ![i] = TRUE] /\ callTarget' = [callTarget EXCEPT ![i] = target]
          /\ stepCallRegs' = stepCallRegs \cup {servingReg}
          /\ stepDispatches' = stepDispatches \cup {target}
      BY DEF Invoke
    <2>2. stepActive' = stepActive /\ stepReg' = stepReg /\ stepActive
          /\ servingReg' = servingReg /\ retiredRegs' = retiredRegs /\ removedEntries' = removedEntries
      BY DEF Invoke, regVars
    <2> QED
      BY <1>4, <1>5, <2>1, <2>2 DEF IndInv, TypeOK, StepInv, IsRemoved
  <1>9. HandleInv'
    BY DEF IndInv, TypeOK, HandleInv, Invoke, handleVars,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9 DEF IndInv

LEMMA StepInvokeStale ==
  ASSUME IndInv, NEW i \in Instances, InvokeStale(i)
  PROVE  IndInv'
  BY DEF InvokeStale

LEMMA StepEndCall ==
  ASSUME IndInv, NEW i \in Instances, EndCall(i)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, EndCall, regVars, SlotValues
  <1>2. RegInv'
    BY DEF IndInv, RegInv, EndCall, regVars
  <1>3. StepInv'
    BY DEF IndInv, TypeOK, StepInv, EndCall, regVars, IsRemoved
  <1>4. HandleInv'
    <2>1. \A j \in Instances, h \in Handles :
            htable'[j][h].present =>
              /\ htable'[j][h].term = htable'[j][h].origin
              /\ (htable'[j][h].term = "Call" => inCall'[j])
              /\ (htable'[j][h].obj \in SharedObjs => htable'[j][h].access = "Read")
      BY DEF IndInv, TypeOK, HandleInv, EndCall, NoEntry
    <2>2. R2_ExclusiveWriter' /\ R1_ExtentWithin'
      BY DEF IndInv, TypeOK, HandleInv, EndCall, NoEntry, R2_ExclusiveWriter, R1_ExtentWithin
    <2>3. R1_ReachValid' /\ R2_WriteAccess' /\ R2_NoAlias'
      BY DEF EndCall, NoReach, R1_ReachValid, R2_WriteAccess, R2_NoAlias
    <2> QED
      BY <2>1, <2>2, <2>3 DEF HandleInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

(***************************************************************************)
(* Handle table actions.                                                   *)
(***************************************************************************)

LEMMA WithinTrans ==
  ASSUME NEW a \in Nat \X Nat, NEW b \in Nat \X Nat, NEW c \in Nat \X Nat,
         Within(a, b), Within(b, c)
  PROVE  Within(a, c)
  BY DEF Within

LEMMA StepLend ==
  ASSUME IndInv, NEW i \in Instances, NEW h \in Handles, NEW o \in Objects, NEW ext \in Extents,
         NEW acc \in AccessSet, NEW t \in Terms,
         Lend(i, h, o, ext, acc, t)
  PROVE  IndInv'
  <1>1. MakeEntry(o, ObjIface[o], ext, acc, t, t) \in SlotValues
    BY Assumptions DEF Sizes, MakeEntry, SlotValues, LiveEntries, AccessSet, Terms
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, Lend, regVars, stepVars
  <1>3. RegInv' /\ StepInv'
    BY DEF IndInv, RegInv, StepInv, Lend, regVars, stepVars, IsRemoved
  <1>4. HandleInv'
    <2>1. \A j \in Instances, hh \in Handles :
            htable'[j][hh].present =>
              /\ htable'[j][hh].term = htable'[j][hh].origin
              /\ (htable'[j][hh].term = "Call" => inCall'[j])
              /\ (htable'[j][hh].obj \in SharedObjs => htable'[j][hh].access = "Read")
      BY <1>1 DEF IndInv, TypeOK, HandleInv, Lend, MakeEntry, AccessSet, stepVars
    <2>2. R2_ExclusiveWriter'
      BY <1>1 DEF IndInv, TypeOK, HandleInv, Lend, MakeEntry, OtherHoldsWrite, R2_ExclusiveWriter
    <2>3. R1_ExtentWithin'
      BY <1>1 DEF IndInv, TypeOK, HandleInv, Lend, MakeEntry, R1_ExtentWithin
    <2>4. R1_ReachValid' /\ R2_WriteAccess' /\ R2_NoAlias'
      BY DEF IndInv, HandleInv, Lend, R1_ReachValid, R2_WriteAccess, R2_NoAlias
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF HandleInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepDerive ==
  ASSUME IndInv, NEW i \in Instances, NEW src \in Handles, NEW hNew \in Handles,
         NEW ext \in Extents, NEW acc \in AccessSet,
         Derive(i, src, hNew, ext, acc)
  PROVE  IndInv'
  <1> DEFINE e == htable[i][src]
             new == MakeEntry(e.obj, e.iface, ext, acc, e.term, e.origin)
  <1>1. e \in LiveEntries
    BY DEF IndInv, TypeOK, Derive, SlotValues, NoEntry
  <1>2. new \in SlotValues
    BY <1>1 DEF MakeEntry, SlotValues, LiveEntries
  <1>3. htable' = [htable EXCEPT ![i][hNew] = new]
        /\ AccessAllows(e.access, acc) /\ Within(ext, e.ext)
    BY DEF Derive
  <1>4. TypeOK'
    BY <1>2, <1>3 DEF IndInv, TypeOK, Derive, regVars, stepVars
  <1>5. RegInv' /\ StepInv'
    BY DEF IndInv, RegInv, StepInv, Derive, regVars, stepVars, IsRemoved
  <1>6. Within(ext, ObjExtent[e.obj])
    <2>1. Within(e.ext, ObjExtent[e.obj])
      BY DEF IndInv, HandleInv, R1_ExtentWithin, Derive
    <2>2. ext \in Nat \X Nat /\ e.ext \in Nat \X Nat /\ ObjExtent[e.obj] \in Nat \X Nat
      BY <1>1, Assumptions DEF Sizes, LiveEntries
    <2> QED
      BY <1>3, <2>1, <2>2, WithinTrans
  <1>7. HandleInv'
    <2>1. \A j \in Instances, hh \in Handles :
            htable'[j][hh].present =>
              /\ htable'[j][hh].term = htable'[j][hh].origin
              /\ (htable'[j][hh].term = "Call" => inCall'[j])
              /\ (htable'[j][hh].obj \in SharedObjs => htable'[j][hh].access = "Read")
      BY <1>1, <1>3 DEF IndInv, TypeOK, HandleInv, Derive, MakeEntry, AccessAllows, AccessSet, stepVars
    <2>2. R2_ExclusiveWriter'
      BY <1>1, <1>3 DEF IndInv, TypeOK, HandleInv, Derive, MakeEntry, AccessAllows, AccessSet,
                        R2_ExclusiveWriter
    <2>3. R1_ExtentWithin'
      BY <1>1, <1>3, <1>6 DEF IndInv, TypeOK, HandleInv, MakeEntry, R1_ExtentWithin
    <2>4. R1_ReachValid' /\ R2_WriteAccess' /\ R2_NoAlias'
      BY DEF IndInv, HandleInv, Derive, R1_ReachValid, R2_WriteAccess, R2_NoAlias
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF HandleInv
  <1> QED
    BY <1>4, <1>5, <1>7 DEF IndInv

LEMMA StepDowngrade ==
  ASSUME IndInv, NEW i \in Instances, NEW h \in Handles, Downgrade(i, h)
  PROVE  IndInv'
  <1> DEFINE e == htable[i][h]
  <1>1. e \in LiveEntries
    BY DEF IndInv, TypeOK, Downgrade, SlotValues, NoEntry
  <1>2. MakeEntry(e.obj, e.iface, e.ext, "Read", e.term, e.origin) \in SlotValues
    BY <1>1 DEF MakeEntry, SlotValues, LiveEntries, AccessSet
  <1>3. TypeOK'
    BY <1>2 DEF IndInv, TypeOK, Downgrade, regVars, stepVars
  <1>4. RegInv' /\ StepInv'
    BY DEF IndInv, RegInv, StepInv, Downgrade, regVars, stepVars, IsRemoved
  <1>5. HandleInv'
    <2>1. \A j \in Instances, hh \in Handles :
            htable'[j][hh].present =>
              /\ htable'[j][hh].term = htable'[j][hh].origin
              /\ (htable'[j][hh].term = "Call" => inCall'[j])
              /\ (htable'[j][hh].obj \in SharedObjs => htable'[j][hh].access = "Read")
      BY <1>1, <1>2 DEF IndInv, TypeOK, HandleInv, Downgrade, MakeEntry, stepVars
    <2>2. R2_ExclusiveWriter' /\ R1_ExtentWithin'
      BY <1>1, <1>2 DEF IndInv, TypeOK, HandleInv, Downgrade, MakeEntry, R2_ExclusiveWriter,
                        R1_ExtentWithin
    <2>3. R1_ReachValid' /\ R2_WriteAccess' /\ R2_NoAlias'
      BY DEF IndInv, HandleInv, Downgrade, R1_ReachValid, R2_WriteAccess, R2_NoAlias
    <2> QED
      BY <2>1, <2>2, <2>3 DEF HandleInv
  <1> QED
    BY <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepRelease ==
  ASSUME IndInv, NEW i \in Instances, NEW h \in Handles, Release(i, h)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, Release, regVars, stepVars, SlotValues
  <1>2. RegInv' /\ StepInv'
    BY DEF IndInv, RegInv, StepInv, Release, regVars, stepVars, IsRemoved
  <1>3. HandleInv'
    BY DEF IndInv, TypeOK, HandleInv, Release, NoEntry, stepVars,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv

LEMMA StepBaseCall1 ==
  ASSUME IndInv, NEW i \in Instances, NEW iface \in Interfaces,
         NEW h1 \in Handles, NEW a1 \in AccessSet,
         BaseCall1(i, iface, h1, a1)
  PROVE  IndInv'
  <1>1. TypeOK' /\ RegInv' /\ StepInv'
    BY DEF IndInv, TypeOK, RegInv, StepInv, BaseCall1, regVars, stepVars, IsRemoved
  <1>2. R1_ReachValid'
    BY DEF IndInv, TypeOK, HandleInv, BaseCall1, HandleCheckOk, R1_ReachValid
  <1>3. R2_WriteAccess'
    BY DEF IndInv, TypeOK, HandleInv, BaseCall1, HandleCheckOk, AccessAllows, R2_WriteAccess
  <1>4. R2_NoAlias'
    BY DEF BaseCall1, R2_NoAlias
  <1>5. HandleInv'
    BY <1>2, <1>3, <1>4 DEF IndInv, HandleInv, BaseCall1, stepVars, R2_ExclusiveWriter,
           R1_ExtentWithin
  <1> QED
    BY <1>1, <1>5 DEF IndInv

LEMMA StepBaseCall2 ==
  ASSUME IndInv, NEW i \in Instances, NEW iface \in Interfaces,
         NEW h1 \in Handles, NEW a1 \in AccessSet,
         NEW h2 \in Handles, NEW a2 \in AccessSet,
         BaseCall2(i, iface, h1, a1, h2, a2)
  PROVE  IndInv'
  <1>1. TypeOK' /\ RegInv' /\ StepInv'
    BY DEF IndInv, TypeOK, RegInv, StepInv, BaseCall2, regVars, stepVars, IsRemoved
  <1>2. R1_ReachValid'
    BY DEF IndInv, TypeOK, HandleInv, BaseCall2, HandleCheckOk, R1_ReachValid
  <1>3. R2_WriteAccess'
    BY DEF IndInv, TypeOK, HandleInv, BaseCall2, HandleCheckOk, AccessAllows, R2_WriteAccess
  <1>4. R2_NoAlias'
    BY Assumptions DEF BaseCall2, R2_NoAlias, Design
  <1>5. HandleInv'
    BY <1>2, <1>3, <1>4 DEF IndInv, HandleInv, BaseCall2, stepVars, R2_ExclusiveWriter,
           R1_ExtentWithin
  <1> QED
    BY <1>1, <1>5 DEF IndInv

(***************************************************************************)
(* Registry lifecycle and unregister actions.                              *)
(***************************************************************************)

LEMMA StepPrepare ==
  ASSUME IndInv, NEW r \in RegIds, Prepare(r)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY Assumptions DEF IndInv, TypeOK, Sizes, Prepare, stepVars, handleVars, UpdatePhases
  <1>2. RegInv'
    BY DEF IndInv, TypeOK, RegInv, Prepare
  <1>3. StepInv' /\ HandleInv'
    BY DEF IndInv, StepInv, HandleInv, Prepare, stepVars, handleVars, IsRemoved,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv

LEMMA StepRegister ==
  ASSUME IndInv, NEW p \in Paths, NEW m \in Impls, Register(p, m)
  PROVE  IndInv'
  <1>1. Append(regTable[trialReg][p], m) \in Seq(Impls)
    BY AppendProperties DEF IndInv, TypeOK, Register
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, Register, stepVars, handleVars
  <1>3. RegInv'
    BY DEF IndInv, TypeOK, RegInv, Register
  <1>4. StepInv' /\ HandleInv'
    BY DEF IndInv, StepInv, HandleInv, Register, stepVars, handleVars, IsRemoved,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepAbortPrepare ==
  ASSUME IndInv, AbortPrepare
  PROVE  IndInv'
  <1>1. TypeOK'
    BY EmptyTableType DEF IndInv, TypeOK, RegInv, AbortPrepare, stepVars, handleVars, UpdatePhases
  <1>2. RegInv'
    BY DEF IndInv, TypeOK, RegInv, AbortPrepare
  <1>3. StepInv'
    BY DEF IndInv, RegInv, StepInv, AbortPrepare, stepVars, IsRemoved
  <1>4. HandleInv'
    BY DEF IndInv, HandleInv, AbortPrepare, stepVars, handleVars,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepSwitch ==
  ASSUME IndInv, Switch
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, RegInv, Switch, stepVars, handleVars, UpdatePhases
  <1>2. RegInv'
    BY DEF IndInv, TypeOK, RegInv, Switch
  <1>3. StepInv'
    BY DEF IndInv, StepInv, Switch, stepVars, IsRemoved
  <1>4. HandleInv'
    BY DEF IndInv, HandleInv, Switch, stepVars, handleVars,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepCommit ==
  ASSUME IndInv, Commit
  PROVE  IndInv'
  <1>1. TypeOK'
    BY EmptyTableType DEF IndInv, TypeOK, RegInv, Commit, stepVars, handleVars, UpdatePhases
  <1>2. RegInv'
    <2>1. regTable'[servingReg] = regTable[servingReg]
      BY DEF IndInv, TypeOK, RegInv, Commit
    <2> QED
      BY <2>1, Assumptions DEF Sizes, IndInv, TypeOK, RegInv, Commit
  <1>3. StepInv'
    BY DEF IndInv, StepInv, Commit, stepVars, IsRemoved
  <1>4. HandleInv'
    BY DEF IndInv, HandleInv, Commit, stepVars, handleVars,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepRollback ==
  ASSUME IndInv, Rollback
  PROVE  IndInv'
  <1>1. TypeOK'
    BY EmptyTableType DEF IndInv, TypeOK, RegInv, Rollback, stepVars, handleVars, UpdatePhases
  <1>2. RegInv'
    <2>1. regTable'[prevReg] = regTable[prevReg]
      BY DEF IndInv, TypeOK, RegInv, Rollback
    <2> QED
      BY <2>1, Assumptions DEF Sizes, IndInv, TypeOK, RegInv, Rollback
  <1>3. StepInv'
    BY DEF IndInv, StepInv, Rollback, stepVars, IsRemoved
  <1>4. HandleInv'
    BY DEF IndInv, HandleInv, Rollback, stepVars, handleVars,
           R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepUnregister ==
  ASSUME IndInv, NEW k \in Paths, Unregister(k)
  PROVE  IndInv'
  <1> DEFINE T == regTable[servingReg]
             p == BestPath(T, k)
             idx == Len(T[p])
  <1>1. T \in [Paths -> Seq(Impls)] /\ Resolves(T, k)
    BY DEF IndInv, TypeOK, Unregister
  <1>2. IsMostSpecific(T, k, p)
    BY <1>1, BestPathProp
  <1>3. p \in Paths /\ T[p] \in Seq(Impls) /\ idx \in Nat /\ idx > 0
    BY <1>1, <1>2 DEF IsMostSpecific
  <1>4. PopTop(T[p]) \in Seq(Impls) /\ Len(PopTop(T[p])) = idx - 1
    BY <1>3, PopTopProps
  <1>5. TypeOK'
    BY <1>3, <1>4 DEF IndInv, TypeOK, Unregister, stepVars, handleVars
  <1>6. RegInv'
    <2>1. RegEntry(servingReg, p, idx) \in RegIds \X Paths \X Nat
      BY <1>3 DEF IndInv, TypeOK, RegEntry
    <2>2. regTable'[servingReg][p] = PopTop(T[p])
      BY <1>3 DEF IndInv, TypeOK, Unregister
    <2>3. \A q \in Paths : q # p => regTable'[servingReg][q] = T[q]
      BY <1>3 DEF IndInv, TypeOK, Unregister
    <2>4. Len(regTable'[servingReg][p]) = idx - 1
      BY <1>4, <2>2
    <2>5. \A c \in removedEntries' :
            /\ c \in RegIds \X Paths \X Nat
            /\ c[1] \in usedRegs'
            /\ (c[1] = servingReg' \/ c[1] = prevReg') => c[3] > Len(regTable'[c[1]][c[2]])
            /\ updatePhase' = "preparing" => c[1] # trialReg'
      <3> SUFFICES ASSUME NEW c \in removedEntries'
                   PROVE  /\ c \in RegIds \X Paths \X Nat
                          /\ c[1] \in usedRegs'
                          /\ (c[1] = servingReg' \/ c[1] = prevReg') => c[3] > Len(regTable'[c[1]][c[2]])
                          /\ updatePhase' = "preparing" => c[1] # trialReg'
        OBVIOUS
      <3>1. CASE c = RegEntry(servingReg, p, idx)
        BY <1>3, <2>1, <2>4, <3>1 DEF IndInv, RegInv, Unregister, RegEntry
      <3>2. CASE c \in removedEntries
        <4>1. c \in RegIds \X Paths \X Nat /\ c[1] \in usedRegs
          BY <3>2 DEF IndInv, RegInv
        <4>2. CASE c[1] = servingReg /\ c[2] = p
          <5>1. c[3] > idx
            BY <3>2, <4>2 DEF IndInv, RegInv
          <5>2. c[3] \in Nat /\ idx \in Nat /\ idx > 0
            BY <1>3, <4>1
          <5> QED
            BY <2>4, <4>1, <4>2, <5>1, <5>2 DEF IndInv, RegInv, Unregister
        <4>3. CASE ~(c[1] = servingReg /\ c[2] = p)
          BY <2>3, <3>2, <4>1, <4>3 DEF IndInv, TypeOK, RegInv, Unregister
        <4> QED
          BY <4>2, <4>3
      <3> QED
        BY <3>1, <3>2 DEF Unregister
    <2> QED
      BY <2>5 DEF IndInv, RegInv, Unregister
  <1>7. StepInv'
    BY DEF IndInv, StepInv, Unregister, stepVars, IsRemoved
  <1>8. HandleInv'
    <2>1. UNCHANGED <<htable, lastReach, inCall>>
      BY DEF Unregister, stepVars, handleVars
    <2> QED
      BY <2>1 DEF IndInv, HandleInv,
                   R1_ExtentWithin, R2_ExclusiveWriter, R1_ReachValid, R2_WriteAccess, R2_NoAlias
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8 DEF IndInv

(***************************************************************************)
(* Inductive step and main safety theorems (R1-R4).                        *)
(***************************************************************************)

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE StepActions
    BY <1>1, StepBeginStep, StepEndStep, StepInvoke, StepInvokeStale, StepEndCall DEF StepActions
  <1>2. CASE HandleActions
    BY <1>2, StepLend, StepDerive, StepDowngrade, StepRelease,
       StepBaseCall1, StepBaseCall2 DEF HandleActions
  <1>3. CASE RegistryActions
    BY <1>3, StepPrepare, StepRegister, StepAbortPrepare, StepSwitch,
       StepCommit, StepRollback, StepUnregister DEF RegistryActions
  <1>4. CASE UNCHANGED vars
    BY <1>4, Stutter
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Next

THEOREM Invariant == Spec => []IndInv
  BY InitInv, Step, PTL DEF Spec

THEOREM Safe == Spec => []Safety
  BY Invariant, InvSafe, PTL

(***************************************************************************)
(* R5: Unregister fallback preservation.                                   *)
(***************************************************************************)

LEMMA UnregisterKeepsFallback ==
  ASSUME IndInv, NEW k \in Paths, Unregister(k)
  PROVE  UnregisterAction
  <1> DEFINE T == regTable[servingReg]
             p == BestPath(T, k)
             T2 == regTable'[servingReg']
  <1>1. T \in [Paths -> Seq(Impls)] /\ Resolves(T, k) /\ servingReg' = servingReg
    BY DEF IndInv, TypeOK, Unregister
  <1>2. IsMostSpecific(T, k, p)
    BY <1>1, BestPathProp
  <1>3. p \in Paths /\ T[p] \in Seq(Impls) /\ Len(T[p]) > 0
    BY <1>1, <1>2 DEF IsMostSpecific
  <1>4. T2[p] = PopTop(T[p]) /\ Len(T2[p]) = Len(T[p]) - 1
    BY <1>1, <1>3, PopTopProps DEF IndInv, TypeOK, Unregister
  <1>5. \A q \in Paths : q # p => T2[q] = T[q]
    BY <1>1, <1>3 DEF IndInv, TypeOK, Unregister
  <1>6. ASSUME NEW x \in Paths, Resolves(T, x)
        PROVE  Resolves(T2, x) \/ (BestPath(T, x) = p /\ ~HasCovered(T, p))
    <2> DEFINE px == BestPath(T, x)
    <2>1. IsMostSpecific(T, x, px)
      BY <1>1, <1>6, BestPathProp
    <2>2. px \in Paths /\ x \in Covers[px] /\ Len(T[px]) > 0
      BY <2>1 DEF IsMostSpecific
    <2>3. CASE px # p
      <3>1. Len(T2[px]) = Len(T[px]) /\ Len(T2[px]) > 0
        BY <1>5, <2>2, <2>3
      <3> QED
        BY <2>2, <3>1 DEF Resolves
    <2>4. CASE px = p
      <3>1. CASE ~HasCovered(T, p)
        BY <2>4, <3>1
      <3>2. CASE HasCovered(T, p)
        <4>1. CASE Len(T[p]) > 1
          <5>1. Len(T2[p]) > 0
            BY <1>3, <1>4, <4>1
          <5>2. x \in Covers[p]
            BY <2>2, <2>4
          <5> QED
            BY <1>3, <5>1, <5>2 DEF Resolves
        <4>2. CASE \E q \in Paths : p \in Covers[q] /\ q # p /\ Len(T[q]) > 0
          <5>1. PICK q \in Paths : p \in Covers[q] /\ q # p /\ Len(T[q]) > 0
            BY <4>2
          <5>2. x \in Covers[q]
            BY <1>3, <2>2, <2>4, <5>1, Assumptions DEF Sizes
          <5>3. Len(T2[q]) > 0
            BY <1>5, <5>1
          <5> QED
            BY <5>1, <5>2, <5>3 DEF Resolves
        <4> QED
          BY <3>2, <4>1, <4>2 DEF HasCovered
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>3, <2>4
  <1> QED
    BY <1>3, <1>6 DEF UnregisterAction

LEMMA OtherActionsKeepRemoved ==
  ASSUME IndInv, [Next]_vars
  PROVE  UnregisterAction
  <1>1. CASE \E k \in Paths : Unregister(k)
    BY <1>1, UnregisterKeepsFallback
  <1>2. CASE StepActions
    BY <1>2 DEF StepActions, BeginStep, EndStep, Invoke, InvokeStale, EndCall,
                regVars, UnregisterAction
  <1>3. CASE HandleActions
    <2>1. removedEntries' = removedEntries
      BY <1>3 DEF HandleActions, Lend, Derive, Downgrade, Release,
                  BaseCall1, BaseCall2, regVars
    <2> QED
      BY <2>1 DEF UnregisterAction
  <1>4. CASE (\E r \in RegIds : Prepare(r))
             \/ (\E p \in Paths, m \in Impls : Register(p, m))
             \/ AbortPrepare \/ Switch \/ Commit \/ Rollback
    BY <1>4 DEF Prepare, Register, AbortPrepare, Switch, Commit, Rollback, UnregisterAction
  <1>5. CASE UNCHANGED vars
    BY <1>5 DEF vars, UnregisterAction
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF Next, RegistryActions

THEOREM R5_Guarantee == Spec => R5_UnregisterFallback
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. []IndInv /\ [][Next]_vars => [][UnregisterAction]_vars
    BY OtherActionsKeepRemoved, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF R5_UnregisterFallback
=============================================================================
