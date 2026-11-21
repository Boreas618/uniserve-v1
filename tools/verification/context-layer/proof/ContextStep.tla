----------------------------- MODULE ContextStep ------------------------------
(***************************************************************************)
(* The assembly of the context layer's safety proof (multi-step in-flight  *)
(* queue model, properties C1-C12):                                        *)
(*     Spec => []IndInv                                                    *)
(*     Spec => []Safety        (C1 Coherent, C2 Retained, C3 Keyed,        *)
(*                              C4 Snapshotted, C5 Isolated, C6 Bounded,   *)
(*                              C9 Reserved, C10 Published, C12 Released)  *)
(*     Spec => HandoffKeeps    (C7)                                        *)
(*     Spec => FaultKeeps      (C8)                                        *)
(*     Spec => Recorded        (C11)                                       *)
(***************************************************************************)
EXTENDS ContextStep1, ContextStep2, ContextStep3

USE Assumptions DEF Design, Sizes

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  <1>1. UNCHANGED <<phase, rec, n, grp, tab, live, steps, bstate, bkey, bval, bgrp, ver,
                    faults, moves, preempts, ever>>
    BY DEF vars
  <1>2. TypeInv'
    BY <1>1 DEF IndInv, TypeInv
  <1>3. BlockInv'
    BY <1>1 DEF IndInv, BlockInv, ValidKey, ValidKeyAt
  <1>4. ReqInv'
    <2>1. \A r \in Requests : Upper(r)' = Upper(r)
      BY <1>1 DEF Upper
    <2> QED
      BY <1>1, <2>1 DEF IndInv, ReqInv
  <1>5. StepInv'
    <2>1. \A r \in Requests : Upper(r)' = Upper(r)
      BY <1>1 DEF Upper
    <2> QED
      BY <1>1, <2>1 DEF IndInv, StepInv, Running
  <1>6. ContentInv'
    <2>1. \A r \in Requests : DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
      BY <1>1 DEF DevN, DevRec, LastRan, Ran
    <2> QED
      BY <1>1, <2>1 DEF IndInv, ContentInv, Running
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
  <1>5. CASE \E r \in Requests : Discard(r)
    BY <1>5, StepDiscard
  <1>6. CASE \E r \in Requests : Preempt(r)
    BY <1>6, StepPreempt
  <1>7. CASE \E r \in Requests, g \in Groups : Move(r, g)
    BY <1>7, StepMove
  <1>8. CASE \E b \in Blocks : Reclaim(b)
    BY <1>8, StepReclaim
  <1>9. CASE Fault
    BY <1>9, StepFault
  <1>10. CASE Replace
    BY <1>10, StepReplace
  <1>11. CASE UNCHANGED vars
    BY <1>11, Stutter
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF Next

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
(* Action properties: C7 HandoffKeeps, C8 FaultKeeps, and C11 Recorded.    *)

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
  <1>1e. CASE \E r \in Requests : Discard(r)
    BY <1>1e DEF Discard, HandoffStep
  <1>1f. CASE \E r \in Requests : Preempt(r)
    BY <1>1f DEF Preempt, HandoffStep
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
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>2, <1>3, <1>4, <1>5 DEF Next

THEOREM HandoffSafe == Spec => HandoffKeeps
  <1>1. [][Next]_vars /\ []IndInv => [][HandoffStep]_vars
    BY NextHandoff, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, HandoffKeeps, HandoffStep

FaultStep ==
  faults' > faults =>
    \A r \in Requests :
      (phase[r] = "running" /\ (Ran(r) = {} \/ Overwritten = {}))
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
  <1>1e. CASE \E r \in Requests : Discard(r)
    BY <1>1e DEF Discard, FaultStep
  <1>1f. CASE \E r \in Requests : Preempt(r)
    BY <1>1f DEF Preempt, FaultStep
  <1>2. CASE \E r \in Requests, g2 \in Groups : Move(r, g2)
    BY <1>2 DEF Move, FaultStep
  <1>3. CASE \E b \in Blocks : Reclaim(b)
    BY <1>3 DEF Reclaim, FaultStep
  <1>4. CASE Replace
    BY <1>4 DEF Replace, FaultStep
  <1>5. CASE Fault
    <2> SUFFICES ASSUME faults' > faults, NEW r \in Requests, phase[r] = "running",
                        Ran(r) = {} \/ Overwritten = {}
                 PROVE  phase'[r] = "running" /\ n'[r] = n[r]
      BY DEF FaultStep
    <2> DEFINE lost == {x \in Requests : steps[x] # <<>> /\ phase[x] = "running"}
               invalid == {x \in lost : Ran(x) # {} /\ Overwritten # {}}
    <2>0. "FaultReleases" \notin Hazards /\ "FaultKeep" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>1. r \notin invalid
      OBVIOUS
    <2> QED
      BY <1>5, <2>0, <2>1 DEF Fault
  <1>6. CASE UNCHANGED vars
    BY <1>6
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Next

THEOREM FaultSafe == Spec => FaultKeeps
  <1>1. [][Next]_vars /\ []IndInv => [][FaultStep]_vars
    BY NextFault, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, FaultKeeps, FaultStep

RecordedStep ==
  \A r \in Requests :
    /\ Len(rec'[r]) >= Len(rec[r])
    /\ Prefix(rec'[r], Len(rec[r])) = rec[r]
    /\ \A i \in (Len(rec[r]) + 1) .. Len(rec'[r]) :
           rec'[r][i] = NextToken(Prefix(rec'[r], i - 1))

LEMMA RecUnchangedRecorded ==
  ASSUME TypeInv, UNCHANGED rec
  PROVE  RecordedStep
  <1> SUFFICES ASSUME NEW r \in Requests
               PROVE  /\ Len(rec[r]) >= Len(rec[r])
                      /\ Prefix(rec[r], Len(rec[r])) = rec[r]
                      /\ \A i \in (Len(rec[r]) + 1) .. Len(rec[r]) :
                             rec[r][i] = NextToken(Prefix(rec[r], i - 1))
    BY DEF RecordedStep
  <1>1. rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat
    BY LenProperties DEF TypeInv
  <1>2. Prefix(rec[r], Len(rec[r])) = rec[r]
    BY <1>1, PrefixFull
  <1> QED
    BY <1>1, <1>2

LEMMA NextRecorded == IndInv /\ [Next]_vars => [RecordedStep]_vars
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE [RecordedStep]_vars
    OBVIOUS
  <1>0. TypeInv /\ StepInv
    BY DEF IndInv
  <1>1a. CASE \E r \in Requests : Admit(r)
    <2>1. UNCHANGED rec
      BY <1>1a DEF Admit
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1b. CASE \E r \in Requests : Pick(r)
    <2>1. UNCHANGED rec
      BY <1>1b DEF Pick
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1c. CASE \E r \in Requests : Forward(r)
    <2>1. UNCHANGED rec
      BY <1>1c DEF Forward
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1d. CASE \E r \in Requests : Commit(r)
    <2>1. PICK r \in Requests : Commit(r)
      BY ONLY <1>1d
    <2>2. /\ phase[r] = "running" /\ steps[r] # <<>> /\ Head(steps[r]).fwd
          /\ rec' = [rec EXCEPT ![r] = Head(steps[r]).out]
      BY ONLY <2>1, Zenon DEF Commit
    <2>3. r \in Running /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ Len(steps[r]) >= 1
          /\ 1 \in 1 .. Len(steps[r]) /\ Head(steps[r]) = steps[r][1]
      BY <1>0, <2>2, LenProperties, HeadTailProperties, EmptySeq DEF Running, TypeInv
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ Len(rec'[x]) >= Len(rec[x])
                        /\ Prefix(rec'[x], Len(rec[x])) = rec[x]
                        /\ \A i \in (Len(rec[x]) + 1) .. Len(rec'[x]) :
                               rec'[x][i] = NextToken(Prefix(rec'[x], i - 1))
      BY DEF RecordedStep
    <2>4. CASE x = r
      <3>1. rec'[r] = steps[r][1].out /\ steps[r][1].fwd
        BY <1>0, <2>2, <2>3 DEF TypeInv
      <3> QED
        BY <1>0, <2>3, <2>4, <3>1 DEF StepInv
    <2>5. CASE x # r
      <3>1. rec'[x] = rec[x] /\ rec[x] \in Seq(Vocab) /\ Len(rec[x]) \in Nat
        BY <1>0, <2>2, <2>5, LenProperties DEF TypeInv
      <3>2. Prefix(rec[x], Len(rec[x])) = rec[x]
        BY <3>1, PrefixFull
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>4, <2>5
  <1>1e. CASE \E r \in Requests : Discard(r)
    <2>1. UNCHANGED rec
      BY <1>1e DEF Discard
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1f. CASE \E r \in Requests : Preempt(r)
    <2>1. UNCHANGED rec
      BY <1>1f DEF Preempt
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>2. CASE \E r \in Requests, g2 \in Groups : Move(r, g2)
    <2>1. UNCHANGED rec
      BY <1>2 DEF Move
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>3. CASE \E b \in Blocks : Reclaim(b)
    <2>1. UNCHANGED rec
      BY <1>3 DEF Reclaim
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>4. CASE Fault
    <2>1. UNCHANGED rec
      BY <1>4 DEF Fault
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>5. CASE Replace
    <2>1. UNCHANGED rec
      BY <1>5 DEF Replace
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>6. CASE UNCHANGED vars
    BY <1>6
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Next

THEOREM RecordedSafe == Spec => Recorded
  <1>1. [][Next]_vars /\ []IndInv => [][RecordedStep]_vars
    BY NextRecorded, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, Recorded, RecordedStep

=============================================================================
