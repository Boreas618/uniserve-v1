-------------------------- MODULE ConvergenceDaemon --------------------------
(***************************************************************************)
(* Top-level daemon step theorems (`StepApply`, `StepDecide`, `StepWake`,  *)
(* `StepRelaunchPrevious`) combining the empty-plan, generation-mode, and  *)
(* epoch-mode cases, plus the step-level proof of E3 (`NextKeptEpoch`).    *)
(***************************************************************************)
EXTENDS ConvergenceDaemonGen, ConvergenceDaemonEpoch

USE Assumptions DEF Design

LEMMA PlanCases ==
  \/ Len(Plan) = 0
  \/ (Len(Plan) = 1 /\ Plan[1].form = "generation")
  \/ (Len(Plan) = 1 /\ Plan[1].form = "epoch")
  <1>1. Len(Plan) \in {0, 1} /\ (Len(Plan) = 1 => PlanOk(Plan[1]))
    BY Assumptions DEF Sizes
  <1>2. Len(Plan) = 1 => Plan[1].form \in {"generation", "epoch"}
    BY ONLY <1>1 DEF PlanOk
  <1> QED
    BY ONLY <1>1, <1>2

LEMMA InactiveWhenEmpty ==
  ASSUME IndInv, Len(Plan) = 0
  PROVE  next = 1 /\ ~d.active
  <1>1. next \in 1..Len(Plan) + 1
    BY DEF IndInv, TypeInv, TypeOK
  <1>2. next = 1
    BY <1>1
  <1>3. PreApplyInv
    BY DEF IndInv, DaemonInv
  <1> QED
    BY ONLY <1>2, <1>3 DEF PreApplyInv

-----------------------------------------------------------------------------
(* Combined daemon action steps.                                           *)

THEOREM StepApply ==
  ASSUME IndInv, Apply
  PROVE  IndInv' /\ KeptEpochAct
  <1>1. CASE Len(Plan) = 0
    <2>1. next = 1
      BY <1>1, InactiveWhenEmpty
    <2>2. next <= Len(Plan)
      BY DEF Apply
    <2> QED
      BY ONLY <1>1, <2>1, <2>2
  <1>2. CASE Len(Plan) = 1 /\ Plan[1].form = "generation"
    BY <1>2, StepApplyGen
  <1>3. CASE Len(Plan) = 1 /\ Plan[1].form = "epoch"
    BY <1>3, StepApplyEpoch
  <1> QED
    BY ONLY <1>1, <1>2, <1>3, PlanCases

THEOREM StepDecide ==
  ASSUME IndInv, NEW kind \in {"commit", "rollback", "threshold", "begin_trial"}, Decide(kind)
  PROVE  IndInv' /\ KeptEpochAct
  <1>1. CASE Len(Plan) = 0
    <2>1. ~d.active
      BY <1>1, InactiveWhenEmpty
    <2>2. d.active
      BY DEF Decide
    <2> QED
      BY ONLY <2>1, <2>2
  <1>2. CASE Len(Plan) = 1 /\ Plan[1].form = "generation"
    BY <1>2, StepDecideGen
  <1>3. CASE Len(Plan) = 1 /\ Plan[1].form = "epoch"
    BY <1>3, StepDecideEpoch
  <1> QED
    BY ONLY <1>1, <1>2, <1>3, PlanCases

THEOREM StepWake ==
  ASSUME IndInv, Wake
  PROVE  IndInv' /\ KeptEpochAct
  <1>1. CASE ~d.active
    BY <1>1, StepWakeInactive
  <1>2. CASE d.active
    <2>1. Len(Plan) # 0
      BY <1>2, InactiveWhenEmpty
    <2>2. CASE Len(Plan) = 1 /\ Plan[1].form = "generation"
      BY <2>2, StepWakeGen
    <2>3. CASE Len(Plan) = 1 /\ Plan[1].form = "epoch"
      BY <2>3, StepWakeEpoch
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, PlanCases
  <1> QED
    BY <1>1, <1>2

THEOREM StepRelaunchPrevious ==
  ASSUME IndInv, RelaunchPrevious
  PROVE  IndInv' /\ KeptEpochAct
  <1>1. CASE Len(Plan) = 0
    <2>1. ~d.active
      BY <1>1, InactiveWhenEmpty
    <2>2. d.active
      BY DEF RelaunchPrevious
    <2> QED
      BY ONLY <2>1, <2>2
  <1>2. CASE Len(Plan) = 1 /\ Plan[1].form = "generation"
    BY <1>2, StepRelaunchGen
  <1>3. CASE Len(Plan) = 1 /\ Plan[1].form = "epoch"
    BY <1>3, StepRelaunchEpoch
  <1> QED
    BY ONLY <1>1, <1>2, <1>3, PlanCases

-----------------------------------------------------------------------------
(* Action property E3 (`KeptEpoch`).                                       *)

THEOREM NextKeptEpoch == IndInv /\ [Next]_vars => [KeptEpochAct]_vars
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE [KeptEpochAct]_vars
    OBVIOUS
  <1>0. DOMAIN req = Requests /\ \A p \in Requests : ReqShape(req[p])
    BY DEF IndInv, TypeInv
  <1>1. CASE Apply
    BY <1>1, StepApply
  <1>2. CASE \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    BY <1>2, StepDecide
  <1>3. CASE Wake
    BY <1>3, StepWake
  <1>4. CASE RelaunchPrevious
    BY <1>4, StepRelaunchPrevious
  <1>5a. CASE \E l \in Launches : Receive(l)
    <2>1. PICK l \in Launches : Receive(l)
      BY ONLY <1>5a
    <2>2. req' = req
      BY ONLY <2>1 DEF Receive
    <2> QED
      BY ONLY <2>2 DEF KeptEpochAct
  <1>5b. CASE \E l \in Launches : Lose(l)
    <2>1. PICK l \in Launches : Lose(l)
      BY ONLY <1>5b
    <2> DEFINE env0 == [eng |-> [eng EXCEPT ![l].life = "exited"], req |-> req, pages |-> pages]
    <2>2. req' = EndRequests(env0, l).req
      BY ONLY <2>1 DEF Lose, env0
    <2> QED
      BY ONLY <1>0, <2>2 DEF EndRequests, ReqShape, KeptEpochAct, env0
  <1>5c. CASE \E l \in Launches : Park(l)
    BY ONLY <1>5c DEF Park, KeptEpochAct
  <1>5d. CASE \E l \in Launches : GiveBack(l)
    BY ONLY <1>5d DEF GiveBack, KeptEpochAct
  <1>5e. CASE \E l \in Launches :
                 PrepareEnds(l) \/ Fault(l) \/ Greet(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2>1. PICK l \in Launches :
            PrepareEnds(l) \/ Fault(l) \/ Greet(l) \/ Drained(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
      BY ONLY <1>5e
    <2>2. UNCHANGED blockVars
      <3>1. CASE PrepareEnds(l)
        BY ONLY <3>1 DEF PrepareEnds
      <3>2. CASE Fault(l)
        BY ONLY <3>2 DEF Fault
      <3>3. CASE Greet(l)
        BY ONLY <3>3 DEF Greet
      <3>4. CASE Drained(l)
        BY ONLY <3>4 DEF Drained
      <3>5. CASE Run(l)
        BY ONLY <3>5 DEF Run
      <3>6. CASE \E b \in Buckets : Install(l, b)
        BY ONLY <3>6 DEF Install
      <3> QED
        BY ONLY <2>1, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6
    <2> QED
      BY ONLY <2>2 DEF blockVars, KeptEpochAct
  <1>6. CASE \E w \in Worlds :
                SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    <2>1. PICK w \in Worlds :
            SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
            \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
      BY ONLY <1>6
    <2>2. UNCHANGED blockVars
      <3>1. CASE SwitchWhole(w)
        BY ONLY <3>1 DEF SwitchWhole
      <3>2. CASE SwitchEnds(w)
        BY ONLY <3>2 DEF SwitchEnds
      <3>3. CASE GoesBack(w)
        BY ONLY <3>3 DEF GoesBack
      <3>4. CASE \E b \in Buckets : SwitchBucket(w, b)
        BY ONLY <3>4 DEF SwitchBucket
      <3>5. CASE \E b \in Buckets : Batch(w, b)
        BY ONLY <3>5 DEF Batch
      <3> QED
        BY ONLY <2>1, <3>1, <3>2, <3>3, <3>4, <3>5
    <2> QED
      BY ONLY <2>2 DEF blockVars, KeptEpochAct
  <1>7a. CASE \E q \in Requests : Decode(q)
    BY ONLY <1>7a DEF Decode, KeptEpochAct
  <1>7b. CASE \E q \in Requests : Finish(q)
    <2>1. PICK q \in Requests : Finish(q)
      BY ONLY <1>7b
    <2>2. req' = [req EXCEPT ![q].st = "done"]
      BY ONLY <2>1 DEF Finish
    <2> QED
      BY ONLY <1>0, <2>2 DEF ReqShape, KeptEpochAct
  <1>7c. CASE \E q \in Requests : Migrate(q)
    <2>1. PICK q \in Requests : Migrate(q)
      BY ONLY <1>7c
    <2>2. req' = [req EXCEPT ![q].st = "migrating"]
      BY ONLY <2>1 DEF Migrate
    <2> QED
      BY ONLY <1>0, <2>2 DEF ReqShape, KeptEpochAct
  <1>7d. CASE \E q \in Requests : \E r \in Replicas : Arrive(q, r)
    <2>1. PICK q \in Requests, r \in Replicas : Arrive(q, r)
      BY ONLY <1>7d
    <2>2. req[q].st \in {"idle", "migrating"}
          /\ \A p \in Requests : p # q => req'[p] = req[p]
      BY ONLY <1>0, <2>1 DEF Arrive
    <2> QED
      BY ONLY <2>2 DEF KeptEpochAct
  <1>8. CASE \E r \in Replicas : Follow(r)
    BY ONLY <1>8, Assumptions DEF Design, Follow, KeptEpochAct
  <1>9. CASE \E r \in Replicas : \E x \in Roles : RoleSwitch(r, x)
    BY ONLY <1>9 DEF RoleSwitch, KeptEpochAct
  <1>10. CASE UNCHANGED vars
    <2>1. UNCHANGED blockVars
      BY ONLY <1>10 DEF vars
    <2> QED
      BY ONLY <2>1 DEF blockVars, KeptEpochAct
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5a, <1>5b, <1>5c, <1>5d, <1>5e, <1>6,
       <1>7a, <1>7b, <1>7c, <1>7d, <1>8, <1>9, <1>10 DEF Next
=============================================================================
