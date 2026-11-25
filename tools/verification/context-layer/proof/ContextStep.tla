----------------------------- MODULE ContextStep ------------------------------
(***************************************************************************)
(* The assembly of the context layer's safety proof:                       *)
(*     Spec => []IndInv                                                    *)
(*     Spec => []Safety        (C1 Coherent, C2 Retained, C3 Keyed,        *)
(*                              C4 Snapshotted, C5 Isolated, C6 Placement, *)
(*                              C9 Reserved, C10 Published, C12 Released,  *)
(*                              C13 Filled, C14 Windowed,                  *)
(*                              C15 SaltIsolated)                          *)
(*     Spec => HandoffKeeps    (C7)                                        *)
(*     Spec => FaultKeeps      (C8)                                        *)
(*     Spec => Recorded        (C11)                                       *)
(*     Spec => []TierKeyed     (C16, with IndInv as Inv)                   *)
(*     Spec => WriteAround     (C17)                                       *)
(***************************************************************************)
EXTENDS ContextStep1, ContextStep2, ContextStep3

USE Assumptions DEF Design, Sizes

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  <1>1. UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, shared, ver,
                    faults, moves, preempts, forgets, ever, pubs>>
    BY DEF vars
  <1>2. TypeInv'
    BY <1>1 DEF IndInv, TypeInv
  <1>3. CatalogInv'
    BY <1>1 DEF IndInv, CatalogInv, Keyed, Published
  <1>4. \A x \in Requests : RInv(x)'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RInv(x)'
      OBVIOUS
    <2>1. RInv(x)
      BY IndInvRInv
    <2>2. \A c \in Contexts, k \in Indices :
            IsRef(tab[x][c][k]) => Known(shared', grp[x], KeyOf(tab[x][c][k]))
      BY <1>1, <2>1 DEF RInv, IsoI, Found, Lookup, Known
    <2> QED
      BY <1>1, <2>1, <2>2, RInvFrame
  <1> QED
    BY <1>2, <1>3, <1>4, RInvIndInvPrime

(* The invariant with the host tier's: TierKeyed (C16).                   *)
Inv == IndInv /\ TierKeyed

(* Every action of the layer but the tier's keeps the tier and only grows  *)
(* the committed prefixes, so TierKeyed holds after it.                    *)
LEMMA CommitTier ==
  ASSUME NEW r \in Requests, Commit(r)
  PROVE  tier' = tier
  BY ONLY Commit(r), Zenon DEF Commit

LEMMA LayerTier ==
  ASSUME IndInv, TierKeyed, [Next]_vars,
         ~\E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2]),
         ~\E g \in Groups, t \in tier : Load(g, t[1])
  PROVE  TierKeyed'
  <1>0. UNCHANGED <<tier, ever>> => TierKeyed'
    BY TierKept
  <1>1a. CASE \E r \in Requests : Admit(r)
    BY <1>0, <1>1a DEF Admit
  <1>1b. CASE \E r \in Requests : Pick(r)
    BY <1>0, <1>1b DEF Pick
  <1>1c. CASE \E r \in Requests : Placed(r)
    BY <1>0, <1>1c DEF Placed
  <1>1d. CASE \E r \in Requests : Forward(r)
    BY <1>0, <1>1d DEF Forward
  <1>1e. CASE \E r \in Requests : Discard(r)
    BY <1>0, <1>1e DEF Discard
  <1>1f. CASE \E r \in Requests : Withdraw(r)
    BY <1>0, <1>1f DEF Withdraw
  <1>1g. CASE \E r \in Requests : Short(r)
    BY <1>0, <1>1g DEF Short
  <1>1h. CASE \E r \in Requests : Preempt(r)
    BY <1>0, <1>1h DEF Preempt
  <1>1i. CASE \E r \in Requests : Forget(r)
    BY <1>0, <1>1i DEF Forget
  <1>1j. CASE \E r \in Requests : AddRequest(r)
    BY <1>0, <1>1j DEF AddRequest
  <1>2. CASE \E r \in Requests : Commit(r)
    <2>1. PICK r \in Requests : Commit(r)
      BY <1>2
    <2>2. tier' = tier /\ ever \subseteq ever'
      BY <2>1, CommitTier, CommitAction
    <2> QED
      BY <2>2, TierKept
  <1>3. CASE \E r \in Requests, g2 \in Groups : Move(r, g2)
    BY <1>0, <1>3 DEF Move
  <1>4. CASE \E s \in shared : Reclaim(s[1], s[2])
    BY <1>0, <1>4 DEF Reclaim
  <1>5. CASE \E g \in Groups, key \in pubs : Learned(g, key)
    BY <1>0, <1>5 DEF Learned
  <1>6. CASE Replace
    BY <1>0, <1>6 DEF Replace
  <1>7. CASE \E g \in Groups : Fault(g)
    BY <1>0, <1>7 DEF Fault
  <1>8. CASE \E r \in Requests : AdmitHit(r)
    BY <1>8, NoAdmitHit
  <1>9. CASE UNCHANGED vars
    BY <1>0, <1>9 DEF vars
  <1>10. CASE \E r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
    <2>1. PICK r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
      BY <1>10
    <2>2. Import(r, d)
      BY <2>1, NoImportStated
    <2> QED
      BY <1>0, <2>2 DEF Import
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>1g, <1>1h, <1>1i, <1>1j,
       <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF Next

(* The steps of the layer's own actions keep IndInv.                       *)
LEMMA LayerStep ==
  ASSUME IndInv, [Next]_vars,
         ~\E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2]),
         ~\E g \in Groups, t \in tier : Load(g, t[1]),
         ~\E r \in Requests : AdmitHit(r)
  PROVE  IndInv'
  <1>1. CASE \E r \in Requests : Admit(r)
    BY <1>1, StepAdmit
  <1>2. CASE \E r \in Requests : Pick(r)
    BY <1>2, StepPick
  <1>3. CASE \E r \in Requests : Placed(r)
    BY <1>3, StepPlaced
  <1>4. CASE \E r \in Requests : Forward(r)
    BY <1>4, StepForward
  <1>5. CASE \E r \in Requests : Commit(r)
    BY <1>5, StepCommit
  <1>6. CASE \E r \in Requests : Discard(r)
    BY <1>6, StepDiscard
  <1>7. CASE \E r \in Requests : Withdraw(r)
    BY <1>7, StepWithdraw
  <1>8. CASE \E r \in Requests : Short(r)
    BY <1>8, StepShort
  <1>9. CASE \E r \in Requests : Preempt(r)
    BY <1>9, StepPreempt
  <1>10. CASE \E r \in Requests : Forget(r)
    BY <1>10, StepForget
  <1>11. CASE \E r \in Requests : AddRequest(r)
    BY <1>11, StepAddRequest
  <1>12. CASE \E r \in Requests, g \in Groups : Move(r, g)
    BY <1>12, StepMove
  <1>13. CASE \E s \in shared : Reclaim(s[1], s[2])
    BY <1>13, StepReclaim
  <1>14. CASE \E g \in Groups, key \in pubs : Learned(g, key)
    BY <1>14, StepLearned
  <1>15. CASE \E g \in Groups : Fault(g)
    BY <1>15, StepFault
  <1>16. CASE Replace
    BY <1>16, StepReplace
  <1>17. CASE UNCHANGED vars
    BY <1>17, Stutter
  <1>18. CASE \E r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
    <2>1. PICK r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
      BY <1>18
    <2>2. Import(r, d)
      BY <2>1, NoImportStated
    <2> QED
      BY <2>2, StepImport
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12,
       <1>13, <1>14, <1>15, <1>16, <1>17, <1>18 DEF Next

THEOREM Step == Inv /\ [Next]_vars => Inv'
  <1> SUFFICES ASSUME IndInv, TierKeyed, [Next]_vars PROVE IndInv' /\ TierKeyed'
    BY DEF Inv
  <1>T1. CASE \E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2])
    BY <1>T1, StepStore, StepDemote
  <1>T2. CASE \E g \in Groups, t \in tier : Load(g, t[1])
    BY <1>T2, StepLoad
  <1>T3. CASE /\ ~(\E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2]))
              /\ ~(\E g \in Groups, t \in tier : Load(g, t[1]))
    <2>0. TierKeyed'
      BY <1>T3, LayerTier
    <2>1. IndInv'
      <3>1. CASE \E r \in Requests : AdmitHit(r)
        BY <3>1, NoAdmitHit
      <3>2. CASE ~\E r \in Requests : AdmitHit(r)
        BY <1>T3, <3>2, LayerStep
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>0, <2>1
  <1> QED
    BY <1>T1, <1>T2, <1>T3

THEOREM Tiered == Spec => []Inv
  <1>1. Init => Inv
    BY InitInv DEF Init, Inv, TierKeyed
  <1>2. Inv /\ [Next]_vars => Inv'
    BY Step
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

THEOREM Invariant == Spec => []IndInv
  BY Tiered, PTL DEF Inv

THEOREM TierSafe == Spec => []TierKeyed
  BY Tiered, PTL DEF Inv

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
  <1>0. UNCHANGED grp => HandoffStep
    BY DEF HandoffStep
  <1>1a. CASE \E r \in Requests : Admit(r)
    BY <1>0, <1>1a DEF Admit
  <1>1b. CASE \E r \in Requests : Pick(r)
    BY <1>0, <1>1b DEF Pick
  <1>1c. CASE \E r \in Requests : Placed(r)
    BY <1>0, <1>1c DEF Placed
  <1>1d. CASE \E r \in Requests : Forward(r)
    BY <1>0, <1>1d DEF Forward
  <1>1e. CASE \E r \in Requests : Discard(r)
    BY <1>0, <1>1e DEF Discard
  <1>1f. CASE \E r \in Requests : Withdraw(r)
    BY <1>0, <1>1f DEF Withdraw
  <1>1g. CASE \E r \in Requests : Short(r)
    BY <1>0, <1>1g DEF Short
  <1>1h. CASE \E r \in Requests : Preempt(r)
    BY <1>0, <1>1h DEF Preempt
  <1>1i. CASE \E r \in Requests : Forget(r)
    BY <1>0, <1>1i DEF Forget
  <1>2. CASE \E r \in Requests : Commit(r)
    BY <1>0, <1>2, CommitAction
  <1>3. CASE \E r \in Requests : AddRequest(r)
    <2>1. PICK r \in Requests : AddRequest(r)
      BY <1>3
    <2>2. phase[r] = "free" /\ grp' = [grp EXCEPT ![r] = Home[r]]
      BY <2>1 DEF AddRequest
    <2>3. \A x \in Requests : grp'[x] # grp[x] => x = r
      BY <2>2 DEF IndInv, TypeInv
    <2> QED
      BY <2>2, <2>3 DEF HandoffStep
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
  <1>5. CASE \E s \in shared : Reclaim(s[1], s[2])
    BY <1>0, <1>5 DEF Reclaim
  <1>6. CASE \E g \in Groups, key \in pubs : Learned(g, key)
    BY <1>0, <1>6 DEF Learned
  <1>7. CASE (\E g \in Groups : Fault(g)) \/ Replace
    BY <1>0, <1>7 DEF Fault, Replace
  <1>8. CASE UNCHANGED vars
    BY <1>8
  <1>9. CASE \E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2])
    BY <1>0, <1>9 DEF Store, Demote
  <1>10. CASE \E g \in Groups, t \in tier : Load(g, t[1])
    BY <1>0, <1>10 DEF Load
  <1>11. CASE \E r \in Requests : AdmitHit(r)
    BY <1>11, NoAdmitHit
  <1>12. CASE \E r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
    <2>1. PICK r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
      BY <1>12
    <2>2. Import(r, d)
      BY <2>1, NoImportStated
    <2> QED
      BY <1>0, <2>2 DEF Import
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>1g, <1>1h, <1>1i,
       <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF Next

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
  <1>0. UNCHANGED faults => FaultStep
    <2>1. faults \in Nat
      BY DEF IndInv, TypeInv
    <2> QED
      BY <2>1 DEF FaultStep
  <1>1a. CASE \E r \in Requests : Admit(r)
    BY <1>0, <1>1a DEF Admit
  <1>1b. CASE \E r \in Requests : Pick(r)
    BY <1>0, <1>1b DEF Pick
  <1>1c. CASE \E r \in Requests : Placed(r)
    BY <1>0, <1>1c DEF Placed
  <1>1d. CASE \E r \in Requests : Forward(r)
    BY <1>0, <1>1d DEF Forward
  <1>1e. CASE \E r \in Requests : Discard(r)
    BY <1>0, <1>1e DEF Discard
  <1>1f. CASE \E r \in Requests : Withdraw(r)
    BY <1>0, <1>1f DEF Withdraw
  <1>1g. CASE \E r \in Requests : Short(r)
    BY <1>0, <1>1g DEF Short
  <1>1h. CASE \E r \in Requests : Preempt(r)
    BY <1>0, <1>1h DEF Preempt
  <1>1i. CASE \E r \in Requests : Forget(r)
    BY <1>0, <1>1i DEF Forget
  <1>1j. CASE \E r \in Requests : AddRequest(r)
    BY <1>0, <1>1j DEF AddRequest
  <1>2. CASE \E r \in Requests : Commit(r)
    BY <1>0, <1>2, CommitAction
  <1>3. CASE \E r \in Requests, g2 \in Groups : Move(r, g2)
    BY <1>0, <1>3 DEF Move
  <1>4. CASE \E s \in shared : Reclaim(s[1], s[2])
    BY <1>0, <1>4 DEF Reclaim
  <1>5. CASE \E g \in Groups, key \in pubs : Learned(g, key)
    BY <1>0, <1>5 DEF Learned
  <1>6. CASE Replace
    BY <1>0, <1>6 DEF Replace
  <1>7. CASE \E g \in Groups : Fault(g)
    <2> SUFFICES ASSUME faults' > faults, NEW r \in Requests, phase[r] = "running",
                        Ran(r) = {} \/ Overwritten = {}
                 PROVE  phase'[r] = "running" /\ n'[r] = n[r]
      BY DEF FaultStep
    <2> PICK g \in Groups : Fault(g)
      BY <1>7
    <2> DEFINE lost == {x \in Requests : steps[x] # <<>> /\ phase[x] = "running" /\ grp[x] = g}
               invalid == {x \in lost : Ran(x) # {} /\ Overwritten # {}}
    <2>0. "FaultReleases" \notin Hazards /\ "FaultKeep" \notin Hazards
      BY ONLY Assumptions DEF Design
    <2>1. r \notin invalid
      OBVIOUS
    <2> QED
      BY <2>0, <2>1 DEF Fault
  <1>8. CASE UNCHANGED vars
    BY <1>8
  <1>9. CASE \E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2])
    BY <1>0, <1>9 DEF Store, Demote
  <1>10. CASE \E g \in Groups, t \in tier : Load(g, t[1])
    BY <1>0, <1>10 DEF Load
  <1>11. CASE \E r \in Requests : AdmitHit(r)
    BY <1>11, NoAdmitHit
  <1>12. CASE \E r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
    <2>1. PICK r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
      BY <1>12
    <2>2. Import(r, d)
      BY <2>1, NoImportStated
    <2> QED
      BY <1>0, <2>2 DEF Import
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>1g, <1>1h, <1>1i, <1>1j,
       <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF Next

THEOREM FaultSafe == Spec => FaultKeeps
  <1>1. [][Next]_vars /\ []IndInv => [][FaultStep]_vars
    BY NextFault, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, FaultKeeps, FaultStep

RecordedStep ==
  \A r \in Requests :
      ~(phase[r] = "free" /\ phase'[r] = "waiting") =>
      /\ Len(rec'[r]) >= Len(rec[r])
      /\ Prefix(rec'[r], Len(rec[r])) = rec[r]
      /\ \A i \in (Len(rec[r]) + 1) .. Len(rec'[r]) :
             rec'[r][i] = NextToken(Prefix(rec'[r], i - 1))

(* A request whose record a step leaves alone grows by nothing.            *)
LEMMA RecKept ==
  ASSUME TypeInv, NEW r \in Requests, rec'[r] = rec[r]
  PROVE  /\ Len(rec'[r]) >= Len(rec[r])
         /\ Prefix(rec'[r], Len(rec[r])) = rec[r]
         /\ \A i \in (Len(rec[r]) + 1) .. Len(rec'[r]) :
                rec'[r][i] = NextToken(Prefix(rec'[r], i - 1))
  <1>1. rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat
    BY ReqTypes
  <1>2. Prefix(rec[r], Len(rec[r])) = rec[r]
    BY <1>1, PrefixFull
  <1> QED
    BY <1>1, <1>2

LEMMA RecUnchangedRecorded ==
  ASSUME TypeInv, UNCHANGED rec
  PROVE  RecordedStep
  BY RecKept DEF RecordedStep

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
  <1>1c. CASE \E r \in Requests : Placed(r)
    <2>1. UNCHANGED rec
      BY <1>1c DEF Placed
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1d. CASE \E r \in Requests : Forward(r)
    <2>1. UNCHANGED rec
      BY <1>1d DEF Forward
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1e. CASE \E r \in Requests : Discard(r)
    <2>1. UNCHANGED rec
      BY <1>1e DEF Discard
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1f. CASE \E r \in Requests : Withdraw(r)
    <2>1. UNCHANGED rec
      BY <1>1f DEF Withdraw
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1g. CASE \E r \in Requests : Short(r)
    <2>1. UNCHANGED rec
      BY <1>1g DEF Short
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1h. CASE \E r \in Requests : Preempt(r)
    <2>1. UNCHANGED rec
      BY <1>1h DEF Preempt
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>1i. CASE \E r \in Requests : Forget(r)
    <2>1. UNCHANGED rec
      BY <1>1i DEF Forget
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>2. CASE \E r \in Requests : Commit(r)
    <2>1. PICK r \in Requests : Commit(r)
      BY <1>2
    <2>2. /\ phase[r] = "running" /\ steps[r] # <<>> /\ CmS(r).fwd
          /\ rec' = [rec EXCEPT ![r] = CmR2(r)]
      BY <2>1, CommitAction
    <2>3. /\ r \in Running /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
          /\ 1 \in 1 .. Len(steps[r]) /\ CmS(r) = steps[r][1] /\ CmR2(r) = steps[r][1].out
      <3>1. steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat
        BY <1>0, ReqTypes
      <3>2. Len(steps[r]) >= 1
        BY <2>2, <3>1, EmptySeq
      <3>3. Head(steps[r]) = steps[r][1]
        BY <2>2, <3>1, HeadTailProperties
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3 DEF Running, CmS, CmR2
    <2> SUFFICES ASSUME NEW x \in Requests,
                        ~(phase[x] = "free" /\ phase'[x] = "waiting")
                 PROVE  /\ Len(rec'[x]) >= Len(rec[x])
                        /\ Prefix(rec'[x], Len(rec[x])) = rec[x]
                        /\ \A i \in (Len(rec[x]) + 1) .. Len(rec'[x]) :
                               rec'[x][i] = NextToken(Prefix(rec'[x], i - 1))
      BY DEF RecordedStep
    <2>4. CASE x = r
      <3>1. rec'[r] = steps[r][1].out /\ steps[r][1].fwd
        BY <1>0, <2>2, <2>3 DEF TypeInv
      <3>2. /\ Len(steps[r][1].out) >= Len(rec[r])
            /\ Prefix(steps[r][1].out, Len(rec[r])) = rec[r]
            /\ \A p \in (Len(rec[r]) + 1) .. Len(steps[r][1].out) :
                   steps[r][1].out[p] = NextToken(Prefix(steps[r][1].out, p - 1))
        BY <1>0, <2>3, <3>1 DEF StepInv
      <3> QED
        BY <2>4, <3>1, <3>2
    <2>5. CASE x # r
      <3>1. rec'[x] = rec[x]
        BY <1>0, <2>2, <2>5 DEF TypeInv
      <3> QED
        BY <1>0, <3>1, RecKept
    <2> QED
      BY <2>4, <2>5
  <1>3. CASE \E r \in Requests : AddRequest(r)
    <2>1. PICK r \in Requests : AddRequest(r)
      BY <1>3
    <2>2. /\ phase[r] = "free"
          /\ phase' = [phase EXCEPT ![r] = "waiting"]
          /\ rec' = [rec EXCEPT ![r] = Prompt[r]]
      BY <2>1 DEF AddRequest
    <2> SUFFICES ASSUME NEW x \in Requests,
                        ~(phase[x] = "free" /\ phase'[x] = "waiting")
                 PROVE  /\ Len(rec'[x]) >= Len(rec[x])
                        /\ Prefix(rec'[x], Len(rec[x])) = rec[x]
                        /\ \A i \in (Len(rec[x]) + 1) .. Len(rec'[x]) :
                               rec'[x][i] = NextToken(Prefix(rec'[x], i - 1))
      BY DEF RecordedStep
    <2>3. x # r
      BY <1>0, <2>2 DEF TypeInv
    <2>4. rec'[x] = rec[x]
      BY <1>0, <2>2, <2>3 DEF TypeInv
    <2> QED
      BY <1>0, <2>4, RecKept
  <1>4. CASE \E r \in Requests, g2 \in Groups : Move(r, g2)
    <2>1. UNCHANGED rec
      BY <1>4 DEF Move
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>5. CASE \E s \in shared : Reclaim(s[1], s[2])
    <2>1. UNCHANGED rec
      BY <1>5 DEF Reclaim
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>6. CASE \E g \in Groups, key \in pubs : Learned(g, key)
    <2>1. UNCHANGED rec
      BY <1>6 DEF Learned
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>7. CASE \E g \in Groups : Fault(g)
    <2>1. UNCHANGED rec
      BY <1>7 DEF Fault
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>8. CASE Replace
    <2>1. UNCHANGED rec
      BY <1>8 DEF Replace
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>9. CASE UNCHANGED vars
    BY <1>9
  <1>10. CASE \E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2])
    <2>1. UNCHANGED rec
      BY <1>10 DEF Store, Demote
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>11. CASE \E g \in Groups, t \in tier : Load(g, t[1])
    <2>1. UNCHANGED rec
      BY <1>11 DEF Load
    <2> QED
      BY <1>0, <2>1, RecUnchangedRecorded
  <1>12. CASE \E r \in Requests : AdmitHit(r)
    BY <1>12, NoAdmitHit
  <1>13. CASE \E r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
    <2>1. PICK r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)
      BY <1>13
    <2>2. Import(r, d)
      BY <2>1, NoImportStated
    <2>3. UNCHANGED rec
      BY <2>2 DEF Import
    <2> QED
      BY <1>0, <2>3, RecUnchangedRecorded
  <1> QED
    BY <1>1a, <1>1b, <1>1c, <1>1d, <1>1e, <1>1f, <1>1g, <1>1h, <1>1i,
       <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF Next

THEOREM RecordedSafe == Spec => Recorded
  <1>1. [][Next]_vars /\ []IndInv => [][RecordedStep]_vars
    BY NextRecorded, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, Recorded, RecordedStep

-----------------------------------------------------------------------------
(* C17 WriteAround: a commit of a request of NoWrite publishes nothing.    *)
(* Under the design its filled blocks are not full (they stay its own) and *)
(* it takes no snapshot, so the commit adds no shared block and no key.    *)

WriteAroundStep ==
  \A r \in Requests : r \in NoWrite /\ Commit(r) => UNCHANGED <<shared, pubs>>

LEMMA CommitWritesAround ==
  ASSUME NEW r \in Requests, r \in NoWrite, Commit(r)
  PROVE  shared' = shared /\ pubs' = pubs
  <1>0. "PublishNoWrite" \notin Hazards
    BY ONLY Assumptions DEF Design
  <1>1. \A c, k : ~CmFull(r, c, k)
    BY <1>0 DEF CmFull
  <1>2. CmPubs(r) = {} /\ CmPubKeys(r) = {}
    <2>1. CmFresh(r) = {}
      BY <1>1 DEF CmFresh
    <2> QED
      BY <2>1 DEF CmPubs, CmPubKeys
  <1>3. PICK snaps \in SUBSET Overwritten :
           /\ r \notin NoWrite \/ "PublishNoWrite" \in Hazards \/ snaps = {}
           /\ shared' = shared \cup CmPubs(r) \cup CmSnaps(r, snaps)
           /\ pubs' = pubs \cup CmPubKeys(r) \cup CmSnapKeys(r, snaps)
    BY CommitAction
  <1>4. snaps = {}
    BY <1>0, <1>3
  <1>5. CmSnaps(r, snaps) = {} /\ CmSnapKeys(r, snaps) = {}
    <2>1. CmNewSnaps(r, snaps) = {}
      BY <1>4 DEF CmNewSnaps
    <2> QED
      BY <2>1 DEF CmSnaps, CmSnapKeys
  <1> QED
    BY <1>2, <1>3, <1>5

LEMMA NextWriteAround == IndInv /\ [Next]_vars => [WriteAroundStep]_vars
  BY CommitWritesAround DEF WriteAroundStep

THEOREM WriteAroundSafe == Spec => WriteAround
  <1>1. [][Next]_vars /\ []IndInv => [][WriteAroundStep]_vars
    BY NextWriteAround, PTL
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, WriteAround, WriteAroundStep

=============================================================================
