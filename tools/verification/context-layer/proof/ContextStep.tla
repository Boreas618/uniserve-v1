----------------------------- MODULE ContextStep ------------------------------
(***************************************************************************)
(* The assembly of the context layer's safety proof:                       *)
(*     Spec => []IndInv                                                    *)
(*     Spec => []Safety        (Coherent, Retained, Keyed, Snapshotted,    *)
(*                              Isolated, Bounded)                         *)
(*     Spec => HandoffKeeps                                                *)
(*     Spec => FaultKeeps                                                  *)
(***************************************************************************)
EXTENDS ContextStep1, ContextStep2, ContextStep3

USE Assumptions DEF Design, Sizes

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  <1>1. UNCHANGED <<phase, rec, n, grp, tab, live, step, bstate, bkey, bval, bgrp, ver,
                    faults, moves, preempts, ever>>
    BY DEF vars
  <1>2. TypeInv'
    BY <1>1 DEF IndInv, TypeInv
  <1>3. BlockInv'
    BY <1>1 DEF IndInv, BlockInv, ValidKey
  <1>4. ReqInv'
    BY <1>1 DEF IndInv, ReqInv
  <1>5. StepInv'
    BY <1>1 DEF IndInv, StepInv
  <1>6. ContentInv'
    BY <1>1 DEF IndInv, ContentInv, Running
  <1>7. RetainedInv'
    BY <1>1 DEF IndInv, RetainedInv, Running, Reads
  <1>8. PrivUnique'
    BY <1>1 DEF IndInv, PrivUnique, Holds
  <1>9. Bounded'
    <2>1. \A g \in Groups : {b \in Blocks : bstate'[b] # "free" /\ bgrp'[b] = g}
            = {b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g}
      BY <1>1
    <2> QED
      BY <2>1 DEF IndInv, Bounded, Used
  <1>10. FcnInv'
    BY <1>1 DEF IndInv, FcnInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE \E r \in Requests : Admit(r)
    BY <1>1, StepAdmit
  <1>2. CASE \E r \in Requests : Pick(r)
    BY <1>2, StepPick
  <1>3. CASE \E r \in Requests : Forward(r)
    BY <1>3, StepForward
  <1>4. CASE \E r \in Requests : Commit(r)
    BY <1>4, StepCommit
  <1>5. CASE \E r \in Requests : Preempt(r)
    BY <1>5, StepPreempt
  <1>6. CASE \E r \in Requests, g \in Groups : Move(r, g)
    BY <1>6, StepMove
  <1>7. CASE \E b \in Blocks : Reclaim(b)
    BY <1>7, StepReclaim
  <1>8. CASE Fault
    BY <1>8, StepFault
  <1>9. CASE Replace
    BY <1>9, StepReplace
  <1>10. CASE UNCHANGED vars
    BY <1>10, Stutter
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF Next

THEOREM Invariant == Spec => []IndInv
  <1>1. Init => IndInv
    BY InitInv
  <1>2. IndInv /\ [Next]_vars => IndInv'
    BY Step
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

THEOREM Safe == Spec => []Safety
  <1>1. IndInv => Safety
    BY InvSafe
  <1> QED
    BY <1>1, Invariant, PTL

-----------------------------------------------------------------------------
(* Action properties: HandoffKeeps and FaultKeeps.                         *)

HandoffStep ==
  \A r \in Requests :
    (grp'[r] # grp[r] /\ phase[r] = "running") => (phase'[r] = "running" /\ n'[r] = n[r])

LEMMA NextHandoff == IndInv /\ [Next]_vars => [HandoffStep]_vars
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE [HandoffStep]_vars
    OBVIOUS
  <1>1a. CASE \E r \in Requests : Admit(r)
    BY <1>1a DEF Admit, HandoffStep
  <1>1b. CASE \E r \in Requests : Pick(r)
    BY <1>1b DEF Pick, HandoffStep
  <1>1c. CASE \E r \in Requests : Forward(r)
    BY <1>1c DEF Forward, HandoffStep
  <1>1d. CASE \E r \in Requests : Commit(r)
    <2>1. PICK r \in Requests : Commit(r)
      BY ONLY <1>1d
    <2>2. UNCHANGED <<grp, ver, faults, moves, preempts>>
      BY ONLY <2>1, Zenon DEF Commit
    <2> QED
      BY ONLY <2>2 DEF HandoffStep
  <1>1e. CASE \E r \in Requests : Preempt(r)
    BY <1>1e DEF Preempt, HandoffStep
  <1>2. CASE \E b \in Blocks : Reclaim(b)
    BY <1>2 DEF Reclaim, HandoffStep
  <1>3. CASE Fault \/ Replace
    BY <1>3 DEF Fault, Replace, HandoffStep
  <1>4. CASE \E r \in Requests, g2 \in Groups : Move(r, g2)
    <2>1. PICK r \in Requests, g2 \in Groups : Move(r, g2)
      BY <1>4
    <2>2. grp' = [grp EXCEPT ![r] = g2]
      BY <2>1 DEF Move
    <2>3. \A x \in Requests : grp'[x] # grp[x] => x = r
      BY <2>2 DEF IndInv, TypeInv
    <2>4. phase[r] = "running" => UNCHANGED <<phase, n>>
      <3>1. "MoveAppended" \notin Hazards
        BY ONLY Assumptions DEF Design
      <3> QED
        BY <2>1, <3>1 DEF Move
    <2> QED
      BY <2>3, <2>4 DEF HandoffStep
  <1>5. CASE UNCHANGED vars
    BY <1>5
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>2, <1>3, <1>4, <1>5 DEF Next

THEOREM HandoffSafe == Spec => HandoffKeeps
  <1>1. [][Next]_vars /\ []IndInv => [][HandoffStep]_vars
    BY NextHandoff, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, HandoffKeeps, HandoffStep

FaultStep ==
  faults' > faults =>
    \A r \in Requests :
      (phase[r] = "running" /\ (~step[r].on \/ ~step[r].fwd \/ Overwritten = {}))
        => (phase'[r] = "running" /\ n'[r] = n[r])

LEMMA NextFault == IndInv /\ [Next]_vars => [FaultStep]_vars
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE [FaultStep]_vars
    OBVIOUS
  <1>1a. CASE \E r \in Requests : Admit(r)
    BY <1>1a DEF Admit, FaultStep
  <1>1b. CASE \E r \in Requests : Pick(r)
    BY <1>1b DEF Pick, FaultStep
  <1>1c. CASE \E r \in Requests : Forward(r)
    BY <1>1c DEF Forward, FaultStep
  <1>1d. CASE \E r \in Requests : Commit(r)
    <2>1. PICK r \in Requests : Commit(r)
      BY ONLY <1>1d
    <2>2. UNCHANGED <<grp, ver, faults, moves, preempts>>
      BY ONLY <2>1, Zenon DEF Commit
    <2> QED
      BY ONLY <2>2 DEF FaultStep
  <1>1e. CASE \E r \in Requests : Preempt(r)
    BY <1>1e DEF Preempt, FaultStep
  <1>2. CASE \E r \in Requests, g2 \in Groups : Move(r, g2)
    BY <1>2 DEF Move, FaultStep
  <1>3. CASE \E b \in Blocks : Reclaim(b)
    BY <1>3 DEF Reclaim, FaultStep
  <1>4. CASE Replace
    BY <1>4 DEF Replace, FaultStep
  <1>5. CASE Fault
    <2> SUFFICES ASSUME faults' > faults, NEW r \in Requests, phase[r] = "running",
                        ~step[r].on \/ ~step[r].fwd \/ Overwritten = {}
                 PROVE  phase'[r] = "running" /\ n'[r] = n[r]
      BY DEF FaultStep
    <2> DEFINE lost == {x \in Requests : step[x].on /\ phase[x] = "running"}
               invalid == {x \in lost : step[x].fwd /\ Overwritten # {}}
    <2>0. "FaultReleases" \notin Hazards /\ "FaultKeep" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>1. r \notin invalid
      OBVIOUS
    <2> QED
      BY <1>5, <2>0, <2>1 DEF Fault
  <1>6. CASE UNCHANGED vars
    BY <1>6
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Next

THEOREM FaultSafe == Spec => FaultKeeps
  <1>1. [][Next]_vars /\ []IndInv => [][FaultStep]_vars
    BY NextFault, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, FaultKeeps, FaultStep

=============================================================================
