--------------------------- MODULE ConvergenceProof ---------------------------
(***************************************************************************)
(* Top-level safety proof of `Convergence` under `Design` (no hazard) and  *)
(* `Sizes` (well-formed configuration constants):                          *)
(*   - C2 (`OneGeneration`, `HeldGraphs`, `NoNewAfterRollback`,            *)
(*         `ReleasedAfterCommit`) and C3 (`Faithful`, `Holding`):          *)
(*         Spec => []Safety                                                *)
(*   - E1 (`RoleOnly`), E2 (`SwitchMovesNoBlock`), E3 (`KeptEpoch`),       *)
(*     and E4 (`OneAtATime`):                                              *)
(*         Spec => RoleOnly /\ SwitchMovesNoBlock /\ KeptEpoch /\          *)
(*                 OneAtATime                                              *)
(***************************************************************************)
EXTENDS ConvergenceEngine1, ConvergenceEngine2, ConvergenceReceive2, ConvergenceActions, ConvergenceDaemon

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  <1>0. /\ d' = d /\ next' = next /\ cmds' = cmds /\ hellos' = hellos /\ reports' = reports
        /\ exits' = exits /\ eng' = eng /\ faults' = faults
        /\ stream' = stream /\ pos' = pos /\ graph' = graph /\ installed' = installed
        /\ released' = released /\ switching' = switching /\ ran' = ran /\ misrun' = misrun
        /\ rolledAt' = rolledAt /\ rolledGens' = rolledGens
        /\ pages' = pages /\ req' = req /\ route' = route /\ served' = served
        /\ role' = role /\ misread' = misread /\ late' = late /\ rolled' = rolled
    BY DEF vars, daemonVars, engineVars, batchVars, blockVars
  <1>1. TypeInv'
    BY <1>0 DEF IndInv, TypeInv, TypeOK
  <1>2. StreamInv' /\ CommitInv' /\ PageInv' /\ ReqInv' /\ DaemonInv'
    BY StreamKept, CommitKept, PageKept, ReqKept, DaemonKept
       DEF IndInv, vars, daemonVars, engineVars, batchVars, blockVars
  <1> QED
    BY ONLY <1>1, <1>2 DEF IndInv

THEOREM IndStep == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE Apply
    BY <1>1, StepApply
  <1>2. CASE \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    BY <1>2, StepDecide
  <1>3. CASE Wake
    BY <1>3, StepWake
  <1>4. CASE RelaunchPrevious
    BY <1>4, StepRelaunchPrevious
  <1>5. CASE \E l \in Launches :
                Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
                \/ GiveBack(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2>1. PICK l \in Launches :
            Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
            \/ GiveBack(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
      BY <1>5
    <2> QED
      BY <2>1, StepReceive, StepPrepareEnds, StepFault, StepLose, StepGreet, StepPark,
         StepGiveBack, StepDrained, StepRun, StepInstall
  <1>6. CASE \E w \in Worlds :
                SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    <2>1. PICK w \in Worlds :
            SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
            \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
      BY <1>6
    <2> QED
      BY <2>1, StepSwitchWhole, StepSwitchEnds, StepGoesBack, StepSwitchBucket, StepBatch
  <1>7. CASE \E q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q) \/ \E r \in Replicas : Arrive(q, r)
    <2>1. PICK q \in Requests : Decode(q) \/ Finish(q) \/ Migrate(q) \/ \E r \in Replicas : Arrive(q, r)
      BY <1>7
    <2> QED
      BY <2>1, StepDecode, StepFinish, StepMigrate, StepArrive
  <1>8. CASE \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    <2>1. PICK r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
      BY <1>8
    <2> QED
      BY <2>1, StepFollow, StepRoleSwitch
  <1>9. CASE UNCHANGED vars
    BY <1>9, Stutter
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF Next

THEOREM Invariant == Spec => []IndInv
  <1>1. Init => IndInv
    BY InitInv
  <1>2. IndInv /\ [Next]_vars => IndInv'
    BY IndStep
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

THEOREM Safe ==
  Spec => []Safety /\ RoleOnly /\ SwitchMovesNoBlock /\ KeptEpoch /\ OneAtATime
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => []Safety
    <2>1. IndInv => Safety
      BY InvSafe
    <2> QED
      BY <1>1, <2>1, PTL
  <1>3. Spec => RoleOnly
    <2>1. [Next]_vars => [RoleOnlyAct]_vars
      BY NextRoleOnly
    <2> QED
      BY <2>1, PTL DEF Spec, RoleOnly, RoleOnlyAct
  <1>4. Spec => SwitchMovesNoBlock
    <2>1. [Next]_vars => [SwitchMovesNoBlockAct]_vars
      BY NextSwitchMovesNoBlock
    <2> QED
      BY <2>1, PTL DEF Spec, SwitchMovesNoBlock, SwitchMovesNoBlockAct
  <1>5. Spec => KeptEpoch
    <2>1. IndInv /\ [Next]_vars => [KeptEpochAct]_vars
      BY NextKeptEpoch
    <2> QED
      BY <1>1, <2>1, PTL DEF Spec, KeptEpoch, KeptEpochAct
  <1>6. Spec => OneAtATime
    <2>1. IndInv /\ [Next]_vars => [OneAtATimeAct]_vars
      BY NextOneAtATime DEF IndInv
    <2> QED
      BY <1>1, <2>1, PTL DEF Spec, OneAtATime, OneAtATimeAct
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6
=============================================================================
