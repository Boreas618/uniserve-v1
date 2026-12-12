----------------------------- MODULE ContextStep2 -----------------------------
(***************************************************************************)
(* Inductive step of IndInv for Commit(r): the oldest step in flight lands *)
(* and the request commits the positions that stood.                      *)
(***************************************************************************)
EXTENDS ContextProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* The operators of Commit(r) as module-level operators of r and of the    *)
(* snapshots `snaps` the base asks for. They are written as the action     *)
(* writes its LET definitions, hazard tests included, so that CommitAction *)
(* is a matter of unfolding; CmDesign removes the hazard tests.            *)

CmS(r) == Head(steps[r])
CmRest(r) == Tail(steps[r])
CmG(r) == grp[r]
CmM(r) == CmS(r).m
CmR2(r) == CmS(r).out
CmKept(r) == IF "CommitAll" \in Hazards THEN CmS(r).top ELSE CmM(r)
CmResv(r, c) ==
    CmKept(r) + SumBounds(CmRest(r))
    + (IF CmRest(r) # <<>> \/ "AheadKept" \in Hazards THEN Ahead[c] ELSE 0)
CmWritten(r, c) ==
    Max({CmKept(r)} \cup {CmRest(r)[j].top + Ahead[c] :
                             j \in {j \in 1 .. Len(CmRest(r)) : CmRest(r)[j].fwd}})
CmPassed(r, c, k) ==
    Window[c] > 0
    /\ "WindowLate" \notin Hazards
    /\ k * B <= CmKept(r) - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
CmDropped(r, c, k) ==
    /\ c \in Appended
    /\ tab[r][c][k] = Own
    /\ ((k - 1) * B >= CmResv(r, c) \/ CmPassed(r, c, k))
CmUnheld(r, c, k) == c \in Appended /\ IsRef(tab[r][c][k]) /\ CmPassed(r, c, k)
(* The positions past which the commit takes the blocks it hands the pool *)
(* (`from` of Commit): n[r], or the watermark a paused commit left.       *)
CmFrom(r, c) ==
    IF Window[c] = 0 /\ published[r] \in Nat /\ published[r] < n[r] THEN published[r] ELSE n[r]
CmFull(r, c, k) ==
    /\ c \in Appended
    /\ tab[r][c][k] = Own
    /\ k * B > CmFrom(r, c)
    /\ k * B <= CmKept(r)
    /\ ~CmPassed(r, c, k)
    /\ "KeepFilled" \notin Hazards
    /\ (r \notin NoWrite /\ publishing) \/ "PublishNoWrite" \in Hazards
CmSkippedFull(r, c, k) ==
    /\ c \in Appended
    /\ tab[r][c][k] = Own
    /\ k * B > n[r]
    /\ k * B <= CmKept(r)
    /\ ~CmPassed(r, c, k)
    /\ "KeepFilled" \notin Hazards
    /\ r \notin NoWrite
    /\ ~publishing
    /\ "PublishNoWrite" \notin Hazards
CmSkippedFilled(r) == {x \in Appended \X Indices : CmSkippedFull(r, x[1], x[2])}
CmPubKey(r, c, k) == BlockKey(ver, c, Salt[r], CmR2(r), k)
CmDup(r, c, k) == CmFull(r, c, k) /\ Found(CmG(r), CmPubKey(r, c, k))
CmDups(r) == {x \in Appended \X Indices : CmDup(r, x[1], x[2])}
CmFresh(r) == {x \in Appended \X Indices : CmFull(r, x[1], x[2]) /\ ~CmDup(r, x[1], x[2])}
CmFilled(r) == {x \in Appended \X Indices : CmFull(r, x[1], x[2])}
CmClear(r, c, k, j) ==
    /\ (k - 1) * B + j > CmWritten(r, c)
    /\ (k - 1) * B + j <= CmS(r).top + Ahead[c]
CmReach(r) == IF "SnapshotDraft" \in Hazards THEN CmS(r).top ELSE CmM(r)
CmBoundary(r) ==
    IF (CmReach(r) \div B) * B > CmS(r).base THEN (CmReach(r) \div B) * B ELSE 0
CmNewTab(r, adopted, c, k) ==
    IF CmDropped(r, c, k) \/ CmUnheld(r, c, k) THEN None
    ELSE IF CmFull(r, c, k) /\ (~CmDup(r, c, k) \/ <<c, k>> \in adopted) THEN Ref(CmPubKey(r, c, k))
    ELSE tab[r][c][k]
CmDone(r) == Len(CmR2(r)) >= MaxLen
CmSnapKey(r, c) == SnapKey(ver, c, Salt[r], CmS(r).inputs, CmBoundary(r))
CmNewSnaps(r, snaps) == {c \in snaps : ~Found(CmG(r), CmSnapKey(r, c))}
CmT(r, snaps, adopted) ==
    [c \in Contexts |-> [k \in Indices |->
        IF c \in snaps /\ k * B = CmBoundary(r) THEN Ref(CmSnapKey(r, c))
        ELSE IF c \in snaps /\ "SnapshotsHeld" \notin Hazards THEN None
        ELSE IF c \in Appended THEN CmNewTab(r, adopted, c, k)
        ELSE tab[r][c][k]]]
CmPval(r, snaps, adopted) ==
    [c \in Contexts |-> [k \in Indices |->
        IF CmT(r, snaps, adopted)[c][k] # Own THEN Blank
        ELSE [j \in Slots |-> IF CmClear(r, c, k, j) THEN Nothing ELSE pval[r][c][k][j]]]]
CmPubs(r) == {<<CmG(r), CmPubKey(r, x[1], x[2]), pval[r][x[1]][x[2]]>> : x \in CmFresh(r)}
CmSnapVal(r, c) ==
    [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, CmS(r).inputs, CmBoundary(r)) ELSE Nothing]
CmSnaps(r, snaps) == {<<CmG(r), CmSnapKey(r, c), CmSnapVal(r, c)>> : c \in CmNewSnaps(r, snaps)}
CmPubKeys(r) == {CmPubKey(r, x[1], x[2]) : x \in CmFilled(r)}
CmSkippedKeys(r) == {CmPubKey(r, x[1], x[2]) : x \in CmSkippedFilled(r)}
CmSnapKeys(r, snaps) == {CmSnapKey(r, c) : c \in snaps}

(* The snapshots a commit takes of the contexts the base lists: those, at  *)
(* the boundary its kept positions crossed; none when they crossed none.   *)
CmTaken(r, listed) == IF CmBoundary(r) > 0 THEN listed ELSE {}

(* What Commit(r) does, over the operators above, with the contexts the   *)
(* base lists.                                                             *)
LEMMA CommitListed ==
  ASSUME NEW r \in Requests, Commit(r)
  PROVE  /\ phase[r] = "running" /\ steps[r] # <<>> /\ CmS(r).fwd
         /\ \E listed \in SUBSET Overwritten :
               /\ (r \notin NoWrite /\ publishing) \/ "PublishNoWrite" \in Hazards \/ listed = {}
               /\ shared' = shared \cup CmPubs(r) \cup CmSnaps(r, CmTaken(r, listed))
               /\ pubs' = pubs \cup CmPubKeys(r) \cup CmSnapKeys(r, CmTaken(r, listed))
               /\ skipped' = skipped \cup CmSkippedKeys(r)
               /\ live' = [live EXCEPT ![r] = IF CmDone(r) THEN NoLive ELSE live[r]]
               /\ lval' = [lval EXCEPT ![r] = IF CmDone(r) THEN NoVal ELSE lval[r]]
               /\ \E adopted \in SUBSET CmDups(r) :
                     /\ tab' = [tab EXCEPT ![r] = IF CmDone(r) THEN Empty ELSE CmT(r, CmTaken(r, listed), adopted)]
                     /\ pval' = [pval EXCEPT ![r] = IF CmDone(r) THEN BlankTab ELSE CmPval(r, CmTaken(r, listed), adopted)]
         /\ phase' = [phase EXCEPT ![r] = IF CmDone(r) THEN "done" ELSE "running"]
         /\ rec' = [rec EXCEPT ![r] = CmR2(r)]
         /\ n' = [n EXCEPT ![r] = IF CmDone(r) THEN 0 ELSE CmKept(r)]
         /\ steps' = [steps EXCEPT ![r] = IF CmDone(r) THEN <<>> ELSE CmRest(r)]
         /\ ever' = ever \cup {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)}
         /\ UNCHANGED <<grp, ver, publishing, replaces, faults, moves, preempts, forgets>>
  BY ONLY Commit(r), Zenon
     DEF Commit, CmS, CmRest, CmG, CmM, CmR2, CmKept, CmResv, CmWritten, CmPassed,
         CmDropped, CmUnheld, CmFrom, CmFull, CmSkippedFull, CmSkippedFilled, CmPubKey, CmDup, CmDups,
         CmFresh, CmFilled, CmClear, CmReach, CmBoundary, CmNewTab, CmDone, CmSnapKey,
         CmNewSnaps, CmT, CmPval, CmPubs, CmSnapVal, CmSnaps, CmPubKeys, CmSkippedKeys,
         CmSnapKeys, CmTaken

(* What Commit(r) does, over the operators above: the snapshots it takes  *)
(* are of overwritten contexts, none when no boundary was crossed, and     *)
(* none for a request of NoWrite or while publication is paused.           *)
LEMMA CommitAction ==
  ASSUME NEW r \in Requests, Commit(r)
  PROVE  /\ phase[r] = "running" /\ steps[r] # <<>> /\ CmS(r).fwd
         /\ \E snaps \in SUBSET Overwritten :
               /\ CmBoundary(r) > 0 \/ snaps = {}
               /\ (r \notin NoWrite /\ publishing) \/ "PublishNoWrite" \in Hazards \/ snaps = {}
               /\ shared' = shared \cup CmPubs(r) \cup CmSnaps(r, snaps)
               /\ pubs' = pubs \cup CmPubKeys(r) \cup CmSnapKeys(r, snaps)
               /\ skipped' = skipped \cup CmSkippedKeys(r)
               /\ live' = [live EXCEPT ![r] = IF CmDone(r) THEN NoLive ELSE live[r]]
               /\ lval' = [lval EXCEPT ![r] = IF CmDone(r) THEN NoVal ELSE lval[r]]
               /\ \E adopted \in SUBSET CmDups(r) :
                     /\ tab' = [tab EXCEPT ![r] = IF CmDone(r) THEN Empty ELSE CmT(r, snaps, adopted)]
                     /\ pval' = [pval EXCEPT ![r] = IF CmDone(r) THEN BlankTab ELSE CmPval(r, snaps, adopted)]
         /\ phase' = [phase EXCEPT ![r] = IF CmDone(r) THEN "done" ELSE "running"]
         /\ rec' = [rec EXCEPT ![r] = CmR2(r)]
         /\ n' = [n EXCEPT ![r] = IF CmDone(r) THEN 0 ELSE CmKept(r)]
         /\ steps' = [steps EXCEPT ![r] = IF CmDone(r) THEN <<>> ELSE CmRest(r)]
         /\ ever' = ever \cup {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)}
         /\ UNCHANGED <<grp, ver, publishing, replaces, faults, moves, preempts, forgets>>
  <1>1. PICK listed \in SUBSET Overwritten :
           /\ (r \notin NoWrite /\ publishing) \/ "PublishNoWrite" \in Hazards \/ listed = {}
           /\ shared' = shared \cup CmPubs(r) \cup CmSnaps(r, CmTaken(r, listed))
           /\ pubs' = pubs \cup CmPubKeys(r) \cup CmSnapKeys(r, CmTaken(r, listed))
           /\ skipped' = skipped \cup CmSkippedKeys(r)
           /\ live' = [live EXCEPT ![r] = IF CmDone(r) THEN NoLive ELSE live[r]]
           /\ lval' = [lval EXCEPT ![r] = IF CmDone(r) THEN NoVal ELSE lval[r]]
           /\ \E adopted \in SUBSET CmDups(r) :
                 /\ tab' = [tab EXCEPT ![r] = IF CmDone(r) THEN Empty ELSE CmT(r, CmTaken(r, listed), adopted)]
                 /\ pval' = [pval EXCEPT ![r] = IF CmDone(r) THEN BlankTab ELSE CmPval(r, CmTaken(r, listed), adopted)]
    BY CommitListed
  <1>2. /\ CmTaken(r, listed) \in SUBSET Overwritten
        /\ CmBoundary(r) > 0 \/ CmTaken(r, listed) = {}
        /\ (r \notin NoWrite /\ publishing) \/ "PublishNoWrite" \in Hazards \/ CmTaken(r, listed) = {}
    BY <1>1 DEF CmTaken
  <1> QED
    BY <1>1, <1>2, CommitListed

(* Under the design no hazard is on.                                       *)
LEMMA CmDesign ==
  ASSUME NEW r
  PROVE  /\ CmKept(r) = CmM(r)
         /\ CmReach(r) = CmM(r)
         /\ CmBoundary(r) = IF (CmM(r) \div B) * B > CmS(r).base THEN (CmM(r) \div B) * B ELSE 0
         /\ \A c : CmResv(r, c) =
                     CmM(r) + SumBounds(CmRest(r)) + (IF CmRest(r) # <<>> THEN Ahead[c] ELSE 0)
         /\ \A c : CmWritten(r, c) =
                     Max({CmM(r)} \cup {CmRest(r)[j].top + Ahead[c] :
                                           j \in {j \in 1 .. Len(CmRest(r)) : CmRest(r)[j].fwd}})
  <1>1. CmKept(r) = CmM(r)
    BY DEF CmKept
  <1>2. CmReach(r) = CmM(r)
    BY DEF CmReach
  <1>3. CmBoundary(r) = IF (CmM(r) \div B) * B > CmS(r).base THEN (CmM(r) \div B) * B ELSE 0
    BY <1>2 DEF CmBoundary
  <1>4. \A c : CmResv(r, c) =
                 CmM(r) + SumBounds(CmRest(r)) + (IF CmRest(r) # <<>> THEN Ahead[c] ELSE 0)
    BY <1>1 DEF CmResv
  <1>5. \A c : CmWritten(r, c) =
                 Max({CmM(r)} \cup {CmRest(r)[j].top + Ahead[c] :
                                       j \in {j \in 1 .. Len(CmRest(r)) : CmRest(r)[j].fwd}})
    BY <1>1 DEF CmWritten
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA CmPassedEq ==
  ASSUME NEW r, NEW c \in Contexts, NEW k, CmM(r) \in Nat
  PROVE  CmPassed(r, c, k) <=> (Window[c] > 0 /\ k * B <= CmM(r) - Window[c])
  <1>1. CmKept(r) = CmM(r) /\ Window[c] \in Nat
    BY CmDesign
  <1>2. "WindowLate" \notin Hazards /\ "WindowEarly" \notin Hazards
    BY Assumptions DEF Design
  <1> QED
    BY <1>1, <1>2 DEF CmPassed

-----------------------------------------------------------------------------
(* The landed step: the head of the steps in flight, which ran from the    *)
(* committed positions and left a prefix of the device's progress.         *)

CmHeadFacts(r) ==
    /\ r \in Running
    /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ Len(steps[r]) >= 1
    /\ CmS(r) = steps[r][1] /\ CmS(r) \in StepRec
    /\ CmRest(r) \in Seq(StepRec) /\ Len(CmRest(r)) = Len(steps[r]) - 1 /\ Len(CmRest(r)) \in Nat
    /\ Len(CmRest(r)) <= MaxInFlight
    /\ \A j \in 1 .. Len(CmRest(r)) : CmRest(r)[j] = steps[r][j + 1]
    /\ SumBounds(CmRest(r)) \in Nat
    /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat /\ n[r] < Len(rec[r])
    /\ CmS(r).bound \in Nat /\ CmS(r).base = n[r]
    /\ CmS(r).top = n[r] + CmS(r).bound
    /\ Upper(r) \in Nat /\ Upper(r) <= MaxLen
    /\ Upper(r) = n[r] + CmS(r).bound + SumBounds(CmRest(r))
    /\ CmS(r).inputs \in Seq(Vocab) /\ Len(CmS(r).inputs) = CmS(r).top
    /\ CmM(r) \in Nat /\ n[r] < CmM(r) /\ CmM(r) <= CmS(r).top /\ CmM(r) <= MaxLen
    /\ CmR2(r) \in Seq(Vocab) /\ Len(CmR2(r)) \in Nat /\ CmM(r) < Len(CmR2(r))
    /\ Len(rec[r]) <= Len(CmR2(r)) /\ Prefix(CmR2(r), Len(rec[r])) = rec[r]
    /\ Prefix(CmR2(r), CmM(r)) = Prefix(CmS(r).inputs, CmM(r))
    /\ \A p \in (Len(rec[r]) + 1) .. Len(CmR2(r)) :
           CmR2(r)[p] = NextToken(Prefix(CmR2(r), p - 1))
    /\ LastRan(r) \in 1 .. Len(steps[r])
    /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    /\ DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab)
    /\ CmM(r) <= DevN(r) /\ DevN(r) < Len(DevRec(r))
    /\ Len(CmR2(r)) <= Len(DevRec(r)) /\ Prefix(DevRec(r), Len(CmR2(r))) = CmR2(r)
    /\ MaxLen \in Nat /\ B \in Nat /\ B >= 1 /\ ver \in Nat

LEMMA CommitHead ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd
  PROVE  CmHeadFacts(r)
  <1>0. TypeInv /\ ReqInv /\ StepInv
    BY DEF IndInv
  <1>1. r \in Running
    BY DEF Running
  <1>2. /\ steps[r] \in Seq(StepRec) /\ Len(steps[r]) \in Nat /\ Len(steps[r]) <= MaxInFlight
        /\ n[r] \in Nat /\ rec[r] \in Seq(Vocab) /\ Len(rec[r]) \in Nat
    BY <1>0, ReqTypes
  <1>3. Len(steps[r]) >= 1
    BY <1>2, EmptySeq
  <1>4. /\ CmS(r) = steps[r][1] /\ CmS(r) \in StepRec
        /\ CmRest(r) \in Seq(StepRec) /\ Len(CmRest(r)) = Len(steps[r]) - 1
        /\ \A j \in 1 .. Len(CmRest(r)) : CmRest(r)[j] = steps[r][j + 1]
    <2>1. /\ Head(steps[r]) \in StepRec /\ Tail(steps[r]) \in Seq(StepRec)
          /\ Len(Tail(steps[r])) = Len(steps[r]) - 1
          /\ \A i \in 1 .. Len(Tail(steps[r])) : Tail(steps[r])[i] = steps[r][i + 1]
      BY <1>2, HeadTailProperties
    <2>2. Head(steps[r]) = steps[r][1]
      BY DEF Head
    <2> QED
      BY <2>1, <2>2 DEF CmS, CmRest
  <1>5. Len(CmRest(r)) \in Nat /\ Len(CmRest(r)) <= MaxInFlight
    BY <1>2, <1>3, <1>4
  <1>6. SumBounds(steps[r]) = CmS(r).bound + SumBounds(CmRest(r)) /\ SumBounds(CmRest(r)) \in Nat
    <2>1. SumBounds(steps[r]) = Head(steps[r]).bound + SumBounds(Tail(steps[r]))
      BY <1>2, SumBoundsTail
    <2>2. SumBounds(Tail(steps[r])) \in Nat
      BY <1>4, SumBoundsNat DEF CmRest
    <2> QED
      BY <2>1, <2>2 DEF CmS, CmRest
  <1>7. n[r] < Len(rec[r]) /\ Upper(r) <= MaxLen
    BY <1>0, <1>1 DEF ReqInv
  <1>8. Upper(r) \in Nat /\ Upper(r) = n[r] + CmS(r).bound + SumBounds(CmRest(r))
    <2>1. Upper(r) \in Nat
      BY <1>0, UpperProps
    <2>2. CmS(r).bound \in Nat
      BY <1>4 DEF StepRec
    <2> QED
      BY <1>2, <1>6, <2>1, <2>2 DEF Upper
  <1>9. /\ CmS(r).base = n[r]
        /\ CmS(r).top = CmS(r).base + CmS(r).bound
        /\ CmS(r).base < CmM(r) /\ CmM(r) <= CmS(r).top
        /\ Len(CmS(r).inputs) = CmS(r).top
        /\ Len(CmR2(r)) >= Len(rec[r])
        /\ CmM(r) < Len(CmR2(r))
        /\ Prefix(CmR2(r), Len(rec[r])) = rec[r]
        /\ Prefix(CmR2(r), CmM(r)) = Prefix(CmS(r).inputs, CmM(r))
        /\ \A p \in (Len(rec[r]) + 1) .. Len(CmR2(r)) :
               CmR2(r)[p] = NextToken(Prefix(CmR2(r), p - 1))
    <2>1. 1 \in 1 .. Len(steps[r]) /\ steps[r][1].fwd
      BY <1>3, <1>4
    <2>2. LET t == steps[r][1] IN
          /\ t.base = n[r]
          /\ t.top = t.base + t.bound
          /\ t.base < t.m /\ t.m <= t.top
          /\ Len(t.inputs) = t.top
          /\ Len(t.out) >= Len(rec[r])
          /\ t.m < Len(t.out)
          /\ Prefix(t.out, Len(rec[r])) = rec[r]
          /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
          /\ \A p \in (Len(rec[r]) + 1) .. Len(t.out) :
                 t.out[p] = NextToken(Prefix(t.out, p - 1))
      BY <1>0, <1>1, <2>1 DEF StepInv
    <2> QED
      BY <1>4, <2>2 DEF CmM, CmR2
  <1>10. /\ CmS(r).bound \in 1 .. MaxLen /\ CmS(r).inputs \in Seq(Vocab)
         /\ CmR2(r) \in Seq(Vocab) /\ CmM(r) \in 0 .. MaxLen /\ CmS(r).top \in 0 .. MaxLen
    BY <1>4 DEF StepRec, CmM, CmR2
  <1>11. Len(CmR2(r)) \in Nat
    BY <1>10, LenProperties
  <1>12. /\ LastRan(r) \in 1 .. Len(steps[r])
         /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
    <2>1. /\ LastRan(r) \in 0 .. Len(steps[r])
          /\ \A i \in 1 .. Len(steps[r]) : steps[r][i].fwd <=> i <= LastRan(r)
      BY <1>0, <1>1, RanPrefix
    <2>2. 1 \in 1 .. Len(steps[r]) /\ steps[r][1].fwd
      BY <1>3, <1>4
    <2> QED
      BY <2>1, <2>2
  <1>13. DevN(r) \in 0 .. MaxLen /\ DevRec(r) \in Seq(Vocab) /\ DevN(r) < Len(DevRec(r))
    BY <1>0, <1>1, RanStepBounds
  <1>14. CmM(r) <= DevN(r) /\ Len(CmR2(r)) <= Len(DevRec(r))
         /\ Prefix(DevRec(r), Len(CmR2(r))) = CmR2(r)
    <2>1. 1 \in 1 .. LastRan(r)
      BY <1>12
    <2>2. /\ steps[r][1].m <= DevN(r)
          /\ Len(steps[r][1].out) <= Len(DevRec(r))
          /\ Prefix(DevRec(r), Len(steps[r][1].out)) = steps[r][1].out
      BY <1>0, <1>1, <2>1, RanDev
    <2> QED
      BY <1>4, <2>2 DEF CmM, CmR2
  <1>15. MaxLen \in Nat /\ B \in Nat /\ B >= 1 /\ ver \in Nat
    BY <1>0 DEF TypeInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12,
       <1>13, <1>14, <1>15 DEF CmHeadFacts

LEMMA PredIndex ==
  ASSUME NEW lr \in Nat, NEW L \in Nat, NEW M \in Nat, 2 <= lr, lr <= L, M = L - 1
  PROVE  lr - 1 \in 1 .. M /\ (lr - 1) + 1 = lr
  OBVIOUS

(* What the steps that stay in flight and the ones that ran have written: *)
(* through the device's progress at least.                                 *)
LEMMA CommitWritten ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd,
         NEW c \in Contexts
  PROVE  CmWritten(r, c) \in Nat /\ CmM(r) <= CmWritten(r, c) /\ DevN(r) <= CmWritten(r, c)
  <1>1. CmHeadFacts(r)
    BY CommitHead
  <1>2. Ahead[c] \in Nat
    BY MaxAheadProps
  <1> DEFINE rest == CmRest(r)
             Rset == {j \in 1 .. Len(rest) : rest[j].fwd}
             Tset == {rest[j].top + Ahead[c] : j \in Rset}
             W == {CmM(r)} \cup Tset
  <1>3. CmWritten(r, c) = Max(W)
    BY CmDesign
  <1>4. IsFiniteSet(W) /\ W \in SUBSET Nat /\ W # {}
    <2>1. Len(rest) \in Nat /\ rest \in Seq(StepRec)
      BY <1>1 DEF CmHeadFacts
    <2>2. IsFiniteSet(1 .. Len(rest))
      BY <2>1, FS_Interval
    <2>3. IsFiniteSet(Rset)
      BY <2>2, FS_Subset
    <2>4. IsFiniteSet(Tset)
      BY <2>3, FS_Image
    <2>5. \A j \in Rset : rest[j].top + Ahead[c] \in Nat
      <3> SUFFICES ASSUME NEW j \in Rset PROVE rest[j].top + Ahead[c] \in Nat
        OBVIOUS
      <3>1. j \in 1 .. Len(rest)
        OBVIOUS
      <3>2. rest[j] \in StepRec
        BY <2>1, <3>1, ElementOfSeq
      <3> QED
        BY <1>2, <3>2 DEF StepRec
    <2>6. IsFiniteSet({CmM(r)})
      BY FS_Singleton
    <2>7. IsFiniteSet(W)
      BY <2>4, <2>6, FS_Union
    <2>8. CmM(r) \in Nat
      BY <1>1 DEF CmHeadFacts
    <2> QED
      BY <2>5, <2>7, <2>8
  <1>5. Max(W) \in W /\ \A y \in W : y <= Max(W)
    BY <1>4, FiniteMaxProp
  <1>6. DevN(r) <= Max(W)
    <2>1. CASE LastRan(r) = 1
      <3>1. DevN(r) = steps[r][1].m
        BY <2>1 DEF DevN
      <3>2. DevN(r) = CmM(r)
        BY <1>1, <3>1 DEF CmHeadFacts, CmM
      <3> QED
        BY <1>5, <3>2
    <2>2. CASE LastRan(r) # 1
      <3> DEFINE j0 == LastRan(r) - 1
      <3>1. /\ LastRan(r) \in 1 .. Len(steps[r]) /\ Len(rest) = Len(steps[r]) - 1
            /\ Len(steps[r]) \in Nat /\ Len(rest) \in Nat
            /\ \A j \in 1 .. Len(rest) : rest[j] = steps[r][j + 1]
        BY <1>1 DEF CmHeadFacts
      <3>2. j0 \in 1 .. Len(rest) /\ j0 + 1 = LastRan(r)
        <4>1. LastRan(r) \in Nat /\ 2 <= LastRan(r) /\ LastRan(r) <= Len(steps[r])
          BY <2>2, <3>1
        <4>2. LastRan(r) - 1 \in 1 .. Len(rest) /\ (LastRan(r) - 1) + 1 = LastRan(r)
          BY <3>1, <4>1, PredIndex
        <4> QED
          BY <4>2
      <3>3. rest[j0] = steps[r][LastRan(r)]
        BY <3>1, <3>2
      <3>4. steps[r][LastRan(r)].fwd
        BY <1>1, <3>1 DEF CmHeadFacts
      <3>5. j0 \in Rset /\ rest[j0].top + Ahead[c] \in W
        BY <3>2, <3>3, <3>4
      <3>6. DevN(r) = steps[r][LastRan(r)].m
        BY <2>2, <3>1 DEF DevN
      <3>7. steps[r][LastRan(r)].m <= steps[r][LastRan(r)].top
        <4>1. TypeInv /\ ReqInv /\ StepInv /\ r \in Running
          BY <1>1 DEF IndInv, CmHeadFacts
        <4>2. LastRan(r) \in 1 .. LastRan(r)
          BY <3>1
        <4> QED
          BY <4>1, <4>2, RanStepBounds
      <3>8. steps[r][LastRan(r)] \in StepRec
        BY <1>1, <3>1, ElementOfSeq DEF CmHeadFacts
      <3>9. rest[j0].top + Ahead[c] <= Max(W)
        BY <1>5, <3>5
      <3> QED
        BY <1>2, <1>4, <1>5, <3>3, <3>6, <3>7, <3>8, <3>9 DEF StepRec
    <2> QED
      BY <2>1, <2>2
  <1>7. CmM(r) <= Max(W)
    BY <1>5
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7

(* The reservation of the steps that stay: within the request's before.    *)
LEMMA CommitResv ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd,
         NEW c \in Contexts
  PROVE  /\ CmResv(r, c) \in Nat /\ CmM(r) <= CmResv(r, c) /\ CmResv(r, c) <= UpperC(r, c)
         /\ UpperC(r, c) \in Nat
  <1>1. CmHeadFacts(r)
    BY CommitHead
  <1>2. Ahead[c] \in Nat
    BY MaxAheadProps
  <1>3. CmResv(r, c) = CmM(r) + SumBounds(CmRest(r)) + (IF CmRest(r) # <<>> THEN Ahead[c] ELSE 0)
    BY CmDesign
  <1>4. UpperC(r, c) = Upper(r) + Ahead[c]
    BY DEF UpperC
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF CmHeadFacts

(* The snapshot boundary: a committed block boundary, over the record.     *)
LEMMA CommitBoundary ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd
  PROVE  /\ CmBoundary(r) \in Nat /\ CmBoundary(r) <= CmM(r)
         /\ CmBoundary(r) > 0 =>
              Prefix(CmS(r).inputs, CmBoundary(r)) = Prefix(CmR2(r), CmBoundary(r))
  <1>1. CmHeadFacts(r)
    BY CommitHead
  <1>2. CmBoundary(r) = IF (CmM(r) \div B) * B > CmS(r).base THEN (CmM(r) \div B) * B ELSE 0
    BY CmDesign
  <1>3. (CmM(r) \div B) * B \in Nat /\ (CmM(r) \div B) * B <= CmM(r)
    <2>1. CmM(r) \in Nat /\ B \in Nat /\ B >= 1
      BY <1>1 DEF CmHeadFacts
    <2>2. (CmM(r) \div B) * B \in Nat /\ CmM(r) % B \in Nat
          /\ (CmM(r) \div B) * B + (CmM(r) % B) = CmM(r)
      BY <2>1, DivModDef
    <2> QED
      BY <2>1, <2>2
  <1>4. CmBoundary(r) \in Nat /\ CmBoundary(r) <= CmM(r)
    BY <1>1, <1>2, <1>3 DEF CmHeadFacts
  <1>5. ASSUME CmBoundary(r) > 0
        PROVE  Prefix(CmS(r).inputs, CmBoundary(r)) = Prefix(CmR2(r), CmBoundary(r))
    <2> DEFINE b == CmBoundary(r)
               m == CmM(r)
    <2>1. b \in Nat /\ b <= m /\ m \in Nat /\ m <= Len(CmS(r).inputs) /\ m <= Len(CmR2(r))
          /\ CmS(r).inputs \in Seq(Vocab) /\ CmR2(r) \in Seq(Vocab)
      BY <1>1, <1>4 DEF CmHeadFacts
    <2>2. Prefix(Prefix(CmS(r).inputs, m), b) = Prefix(CmS(r).inputs, b)
      BY <2>1, PrefixOfPrefix
    <2>3. Prefix(Prefix(CmR2(r), m), b) = Prefix(CmR2(r), b)
      BY <2>1, PrefixOfPrefix
    <2>4. Prefix(CmR2(r), m) = Prefix(CmS(r).inputs, m)
      BY <1>1 DEF CmHeadFacts
    <2> QED
      BY <2>2, <2>3, <2>4
  <1> QED
    BY <1>4, <1>5

(* The device's progress stays where the steps that ran left it.          *)
LEMMA CommitDev ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd,
         n'[r] = CmM(r), rec'[r] = CmR2(r), steps'[r] = CmRest(r)
  PROVE  /\ Upper(r)' = CmM(r) + SumBounds(CmRest(r))
         /\ \A c \in Contexts : UpperC(r, c)' = CmResv(r, c)
         /\ DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
  <1>1. CmHeadFacts(r)
    BY CommitHead
  <1>2. Upper(r)' = CmM(r) + SumBounds(CmRest(r))
    BY DEF Upper
  <1>3. \A c \in Contexts : UpperC(r, c)' = CmResv(r, c)
    <2>1. \A c : CmResv(r, c) =
                   CmM(r) + SumBounds(CmRest(r)) + (IF CmRest(r) # <<>> THEN Ahead[c] ELSE 0)
      BY CmDesign
    <2> QED
      BY <1>2, <2>1 DEF UpperC
  <1>4. Ran(r)' = 1 .. (LastRan(r) - 1)
    <2>1. Ran(r)' = {i \in 1 .. Len(CmRest(r)) : CmRest(r)[i].fwd}
      BY DEF Ran
    <2>2. \A i \in 1 .. Len(CmRest(r)) : CmRest(r)[i].fwd <=> i <= LastRan(r) - 1
      <3> SUFFICES ASSUME NEW i \in 1 .. Len(CmRest(r))
                   PROVE  CmRest(r)[i].fwd <=> i <= LastRan(r) - 1
        OBVIOUS
      <3>1. i + 1 \in 1 .. Len(steps[r]) /\ CmRest(r)[i] = steps[r][i + 1]
        BY <1>1 DEF CmHeadFacts
      <3> QED
        BY <1>1, <3>1 DEF CmHeadFacts
    <2>3. /\ LastRan(r) - 1 <= Len(CmRest(r)) /\ LastRan(r) \in Nat /\ LastRan(r) >= 1
          /\ Len(CmRest(r)) \in Nat
      BY <1>1 DEF CmHeadFacts
    <2>4. \A i : i \in Ran(r)' <=> i \in 1 .. (LastRan(r) - 1)
      BY <2>1, <2>2, <2>3
    <2> QED
      BY <2>4
  <1>5. DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
    <2>1. CASE LastRan(r) = 1
      <3>1. Ran(r)' = {}
        BY <1>4, <2>1
      <3>2. LastRan(r)' = 0
        BY <3>1 DEF LastRan
      <3>3. DevN(r)' = n'[r] /\ DevRec(r)' = rec'[r]
        BY <3>2 DEF DevN, DevRec
      <3>4. DevN(r) = steps[r][1].m /\ DevRec(r) = steps[r][1].out
        BY <2>1 DEF DevN, DevRec
      <3>5. CmM(r) = steps[r][1].m /\ CmR2(r) = steps[r][1].out
        BY <1>1 DEF CmHeadFacts, CmM, CmR2
      <3> QED
        BY <3>3, <3>4, <3>5
    <2>2. CASE LastRan(r) # 1
      <3>1. LastRan(r) - 1 \in Nat /\ LastRan(r) - 1 >= 1
        BY <1>1, <2>2 DEF CmHeadFacts
      <3>2. Ran(r)' # {} /\ Max(Ran(r)') = LastRan(r) - 1
        BY <1>4, <3>1, MaxInterval
      <3>3. LastRan(r)' = LastRan(r) - 1
        BY <3>2 DEF LastRan
      <3>4. LastRan(r) - 1 \in 1 .. Len(CmRest(r))
            /\ CmRest(r)[LastRan(r) - 1] = steps[r][LastRan(r)]
        <4>1. /\ LastRan(r) \in 1 .. Len(steps[r]) /\ Len(steps[r]) \in Nat
              /\ Len(CmRest(r)) = Len(steps[r]) - 1
              /\ \A j \in 1 .. Len(CmRest(r)) : CmRest(r)[j] = steps[r][j + 1]
          BY <1>1 DEF CmHeadFacts
        <4>2. LastRan(r) - 1 \in 1 .. Len(CmRest(r)) /\ (LastRan(r) - 1) + 1 = LastRan(r)
          BY <3>1, <4>1
        <4> QED
          BY <4>1, <4>2
      <3>5. DevN(r)' = CmRest(r)[LastRan(r) - 1].m /\ DevRec(r)' = CmRest(r)[LastRan(r) - 1].out
        BY <3>1, <3>3 DEF DevN, DevRec
      <3>6. DevN(r) = steps[r][LastRan(r)].m /\ DevRec(r) = steps[r][LastRan(r)].out
        <4>1. LastRan(r) # 0
          BY <1>1 DEF CmHeadFacts
        <4> QED
          BY <4>1 DEF DevN, DevRec
      <3> QED
        BY <3>4, <3>5, <3>6
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>2, <1>3, <1>5

-----------------------------------------------------------------------------
(* The cells the landed step leaves.                                       *)

LEMMA CommitCell ==
  ASSUME NEW r, NEW snaps \in SUBSET Overwritten, NEW adopted, NEW c \in Appended, NEW k \in Indices
  PROVE  CmT(r, snaps, adopted)[c][k] = CmNewTab(r, adopted, c, k)
  <1>1. c \in Contexts /\ c \notin snaps
    BY AppendedDisjointOverwritten DEF Appended
  <1> QED
    BY <1>1 DEF CmT

LEMMA CommitCellOw ==
  ASSUME NEW r, NEW snaps \in SUBSET Overwritten, NEW adopted, NEW c \in Overwritten, NEW k \in Indices
  PROVE  CmT(r, snaps, adopted)[c][k] =
           IF c \in snaps /\ k * B = CmBoundary(r) THEN Ref(CmSnapKey(r, c))
           ELSE IF c \in snaps THEN None
           ELSE tab[r][c][k]
  <1>1. c \in Contexts /\ c \notin Appended
    BY AppendedDisjointOverwritten DEF Overwritten
  <1> QED
    BY <1>1 DEF CmT

LEMMA NewTabCases ==
  ASSUME NEW r, NEW adopted, NEW c \in Appended, NEW k
  PROVE  /\ CmNewTab(r, adopted, c, k) = Own =>
               (tab[r][c][k] = Own /\ ~CmDropped(r, c, k) /\ (~CmFull(r, c, k) \/ CmDup(r, c, k)))
         /\ IsRef(CmNewTab(r, adopted, c, k)) =>
               \/ (CmFull(r, c, k) /\ (~CmDup(r, c, k) \/ <<c, k>> \in adopted)
                   /\ CmNewTab(r, adopted, c, k) = Ref(CmPubKey(r, c, k)))
               \/ (IsRef(tab[r][c][k]) /\ ~CmPassed(r, c, k) /\ CmNewTab(r, adopted, c, k) = tab[r][c][k])
         /\ CmNewTab(r, adopted, c, k) = None =>
               (tab[r][c][k] = None \/ CmDropped(r, c, k) \/ CmUnheld(r, c, k))
         /\ (~CmDropped(r, c, k) /\ ~CmUnheld(r, c, k)
             /\ (~CmFull(r, c, k) \/ (CmDup(r, c, k) /\ <<c, k>> \notin adopted))) =>
               CmNewTab(r, adopted, c, k) = tab[r][c][k]
  <1>1. /\ None # Own /\ ~IsRef(None) /\ ~IsRef(Own)
        /\ IsRef(Ref(CmPubKey(r, c, k))) /\ Ref(CmPubKey(r, c, k)) # Own
        /\ Ref(CmPubKey(r, c, k)) # None
    BY CellProps
  <1> QED
    BY <1>1 DEF CmNewTab, CmUnheld

LEMMA PubEntry ==
  ASSUME NEW r, NEW c \in Appended, NEW k \in Indices, CmFull(r, c, k), ~CmDup(r, c, k)
  PROVE  /\ <<c, k>> \in CmFresh(r)
         /\ <<CmG(r), CmPubKey(r, c, k), pval[r][c][k]>> \in CmPubs(r)
         /\ CmPubKey(r, c, k) \in CmPubKeys(r)
  <1>1. <<c, k>> \in Appended \X Indices /\ <<c, k>>[1] = c /\ <<c, k>>[2] = k
    OBVIOUS
  <1>2. <<c, k>> \in CmFresh(r) /\ <<c, k>> \in CmFilled(r)
    BY <1>1 DEF CmFresh, CmFilled
  <1> QED
    BY <1>1, <1>2 DEF CmPubs, CmPubKeys

(* KeyContent of a block key is a function on Slots.                        *)
LEMMA BlockKeyFcn ==
  ASSUME NEW v, NEW c \in Contexts, NEW z, NEW s, NEW k
  PROVE  KeyContent(BlockKey(v, c, z, s, k)) = [j \in Slots |-> KeyContent(BlockKey(v, c, z, s, k))[j]]
  <1>1. CASE ByContent[c]
    <2>1. BlockKey(v, c, z, s, k) = <<KeyVersion(v), c, "content", SubSeq(s, (k - 1) * B + 1, k * B), KeySalt(z)>>
      BY <1>1 DEF BlockKey
    <2> QED
      BY <2>1 DEF KeyContent
  <1>2. CASE ~ByContent[c]
    <2>1. BlockKey(v, c, z, s, k) = <<KeyVersion(v), c, "prefix", Prefix(s, k * B + KeyAfter(c)), KeySalt(z)>>
      BY <1>2 DEF BlockKey
    <2> QED
      BY <2>1 DEF KeyContent
  <1> QED
    BY <1>1, <1>2

(* A block the step filled holds what its key names.                        *)
LEMMA PubKeyed ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd,
         NEW c \in Appended, NEW k \in Indices, CmFull(r, c, k)
  PROVE  pval[r][c][k] = KeyContent(CmPubKey(r, c, k))
  <1>1. CmHeadFacts(r)
    BY CommitHead
  <1>2. tab[r][c][k] = Own /\ k * B <= CmM(r)
    BY CmDesign DEF CmFull
  <1>3. /\ B \in Nat /\ B >= 1 /\ k \in Nat /\ k >= 1 /\ c \in Contexts
        /\ After[c] \in Nat /\ After[c] <= 1 /\ ver \in Nat
    BY <1>1, AfterProps DEF CmHeadFacts, Indices, Appended
  <1>4. k * B + After[c] <= Len(CmR2(r))
    BY <1>1, <1>2, <1>3 DEF CmHeadFacts
  <1>5. \A j \in Slots :
          KeyContent(BlockKey(ver, c, Salt[r], CmR2(r), k))[j] = PosContent(ver, c, CmR2(r), (k - 1) * B + j)
    BY <1>1, <1>3, <1>4, BlockKeyContent DEF CmHeadFacts
  <1>6. \A j \in Slots : pval[r][c][k][j] = PosContent(ver, c, CmR2(r), (k - 1) * B + j)
    <2> SUFFICES ASSUME NEW j \in Slots
                 PROVE  pval[r][c][k][j] = PosContent(ver, c, CmR2(r), (k - 1) * B + j)
      OBVIOUS
    <2> DEFINE p == (k - 1) * B + j
    <2>1. p \in Nat /\ p >= 1 /\ BlockOf(p) = k /\ SlotOf(p) = j
      BY BlockSlotUnique
    <2>2. p <= k * B
      <3>1. j \in Nat /\ j <= B
        BY DEF Slots
      <3>2. (k - 1) * B \in Nat /\ k * B = (k - 1) * B + B
        BY <1>3, MulSub1
      <3> QED
        BY <3>1, <3>2
    <2>3. p \in 1 .. DevN(r) /\ p + After[c] <= Len(CmR2(r))
      BY <1>1, <1>2, <1>3, <2>1, <2>2 DEF CmHeadFacts
    <2>4. pval[r][c][BlockOf(p)][SlotOf(p)] = PosContent(ver, c, DevRec(r), p)
      <3>1. OwnInv /\ r \in Running
        BY <1>1 DEF IndInv, CmHeadFacts
      <3> QED
        BY <1>2, <2>1, <2>3, <3>1 DEF OwnInv
    <2>5. PosContent(ver, c, CmR2(r), p) = PosContent(ver, c, DevRec(r), p)
      BY <1>1, <1>3, <2>1, <2>3, PosContentExtend DEF CmHeadFacts
    <2> QED
      BY <2>1, <2>4, <2>5
  <1>7. pval[r][c][k] \in [Slots -> Val]
    <2>1. pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
      BY ReqTypes DEF IndInv
    <2> QED
      BY <1>3, <2>1
  <1>8. KeyContent(BlockKey(ver, c, Salt[r], CmR2(r), k))
          = [j \in Slots |-> KeyContent(BlockKey(ver, c, Salt[r], CmR2(r), k))[j]]
    BY <1>3, BlockKeyFcn
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8 DEF CmPubKey

(* The tokens a published key names are some the step committed.           *)
LEMMA PubKeyEver ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd,
         NEW c \in Appended, NEW k \in Indices, CmFull(r, c, k)
  PROVE  CmPubKey(r, c, k)[3] \in {"prefix", "snapshot", "tail"} =>
           CmPubKey(r, c, k)[4] \in {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)}
  <1>1. CmHeadFacts(r)
    BY CommitHead
  <1>2. k * B <= CmM(r)
    BY CmDesign DEF CmFull
  <1>3. /\ B \in Nat /\ B >= 1 /\ k \in Nat /\ k >= 1 /\ c \in Contexts
        /\ After[c] \in Nat /\ After[c] <= 1 /\ CmM(r) \in Nat
    BY <1>1, AfterProps DEF CmHeadFacts, Indices, Appended
  <1>4. k * B \in Nat /\ k * B >= 1
    <2>1. (k - 1) * B \in Nat /\ k * B = (k - 1) * B + B
      BY <1>3, MulSub1
    <2> QED
      BY <1>3, <2>1
  <1>5. CASE ByContent[c]
    <2>1. CmPubKey(r, c, k)[3] = "content"
      BY <1>5 DEF CmPubKey, BlockKey
    <2> QED
      BY <2>1
  <1>6. CASE ~ByContent[c]
    <2>1. CmPubKey(r, c, k)[4] = Prefix(CmR2(r), k * B + After[c])
      BY <1>6, KeyAfterDesign DEF CmPubKey, BlockKey
    <2>2. k * B + After[c] \in 1 .. (CmM(r) + 1)
      BY <1>2, <1>3, <1>4
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>5, <1>6

LEMMA SnapKeyEver ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd,
         NEW c, CmBoundary(r) > 0
  PROVE  CmSnapKey(r, c)[4] \in {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)}
  <1>1. CmHeadFacts(r)
    BY CommitHead
  <1>2. /\ CmBoundary(r) \in Nat /\ CmBoundary(r) <= CmM(r)
        /\ Prefix(CmS(r).inputs, CmBoundary(r)) = Prefix(CmR2(r), CmBoundary(r))
    BY CommitBoundary
  <1>3. CmSnapKey(r, c)[4] = Prefix(CmS(r).inputs, CmBoundary(r))
    <2>1. SnapKey(ver, c, Salt[r], CmS(r).inputs, CmBoundary(r))
            = <<ver, c, "snapshot", Prefix(CmS(r).inputs, CmBoundary(r)), Salt[r]>>
      BY SnapKeyContent
    <2> QED
      BY <2>1 DEF CmSnapKey
  <1>4. CmBoundary(r) \in 1 .. (CmM(r) + 1)
    BY <1>1, <1>2 DEF CmHeadFacts
  <1> QED
    BY <1>2, <1>3, <1>4

LEMMA CommitTType ==
  ASSUME IndInv, NEW r \in Requests, phase[r] = "running", steps[r] # <<>>, CmS(r).fwd,
         NEW snaps \in SUBSET Overwritten, NEW adopted
  PROVE  CmT(r, snaps, adopted) \in [Contexts -> [Indices -> Cell]]
  <1>1. tab[r] \in [Contexts -> [Indices -> Cell]]
    BY ReqTypes DEF IndInv
  <1>2. /\ ver \in Nat /\ CmS(r).inputs \in Seq(Vocab) /\ CmR2(r) \in Seq(Vocab)
        /\ CmBoundary(r) \in Nat
    <2>1. CmHeadFacts(r)
      BY CommitHead
    <2>2. CmBoundary(r) \in Nat
      BY CommitBoundary
    <2> QED
      BY <2>1, <2>2 DEF CmHeadFacts
  <1>3. \A c \in Contexts, k \in Indices : CmT(r, snaps, adopted)[c][k] \in Cell
    <2> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices
                 PROVE  CmT(r, snaps, adopted)[c][k] \in Cell
      OBVIOUS
    <2>1. Ref(CmSnapKey(r, c)) \in Cell
      BY <1>2, CellProps DEF CmSnapKey
    <2>2. k \in Nat
      BY DEF Indices
    <2>3. c \in Appended => CmNewTab(r, adopted, c, k) \in Cell
      <3>1. Ref(CmPubKey(r, c, k)) \in Cell
        BY <1>2, <2>2, CellProps DEF CmPubKey
      <3>2. None \in Cell /\ tab[r][c][k] \in Cell
        BY <1>1, CellProps
      <3> QED
        BY <3>1, <3>2 DEF CmNewTab
    <2>4. tab[r][c][k] \in Cell /\ None \in Cell
      BY <1>1, CellProps
    <2> QED
      BY <2>1, <2>3, <2>4 DEF CmT
  <1> QED
    BY <1>3 DEF CmT

LEMMA CommitPType ==
  ASSUME IndInv, NEW r \in Requests, NEW snaps, NEW adopted
  PROVE  CmPval(r, snaps, adopted) \in [Contexts -> [Indices -> [Slots -> Val]]]
  <1>1. pval[r] \in [Contexts -> [Indices -> [Slots -> Val]]]
    BY ReqTypes DEF IndInv
  <1>2. Blank \in [Slots -> Val] /\ Nothing \in Val
    BY ValProps
  <1>3. ASSUME NEW c \in Contexts, NEW k \in Indices
        PROVE  [j \in Slots |-> IF CmClear(r, c, k, j) THEN Nothing ELSE pval[r][c][k][j]]
                 \in [Slots -> Val]
    <2>1. \A j \in Slots : pval[r][c][k][j] \in Val
      BY <1>1
    <2> QED
      BY <1>2, <2>1
  <1>4. \A c \in Contexts, k \in Indices : CmPval(r, snaps, adopted)[c][k] \in [Slots -> Val]
    BY <1>2, <1>3 DEF CmPval
  <1> QED
    BY <1>4 DEF CmPval

-----------------------------------------------------------------------------
(* Commit keeps IndInv.                                                    *)

THEOREM StepCommit ==
  ASSUME IndInv, NEW r \in Requests, Commit(r)
  PROVE  IndInv'
  <1>0. TypeInv /\ CatalogInv /\ ReqInv /\ IsoInv /\ StepInv
    BY DEF IndInv
  <1>R. RInv(r)
    BY IndInvRInv
  <1>1. /\ phase[r] = "running" /\ steps[r] # <<>> /\ CmS(r).fwd
        /\ phase' = [phase EXCEPT ![r] = IF CmDone(r) THEN "done" ELSE "running"]
        /\ rec' = [rec EXCEPT ![r] = CmR2(r)]
        /\ n' = [n EXCEPT ![r] = IF CmDone(r) THEN 0 ELSE CmKept(r)]
        /\ steps' = [steps EXCEPT ![r] = IF CmDone(r) THEN <<>> ELSE CmRest(r)]
        /\ ever' = ever \cup {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)}
        /\ UNCHANGED <<grp, ver, publishing, replaces, faults, moves, preempts, forgets>>
    BY CommitAction
  <1>2. PICK snaps \in SUBSET Overwritten, adopted \in SUBSET CmDups(r) :
               /\ CmBoundary(r) > 0 \/ snaps = {}
               /\ shared' = shared \cup CmPubs(r) \cup CmSnaps(r, snaps)
               /\ pubs' = pubs \cup CmPubKeys(r) \cup CmSnapKeys(r, snaps)
               /\ skipped' = skipped \cup CmSkippedKeys(r)
               /\ tab' = [tab EXCEPT ![r] = IF CmDone(r) THEN Empty ELSE CmT(r, snaps, adopted)]
               /\ pval' = [pval EXCEPT ![r] = IF CmDone(r) THEN BlankTab ELSE CmPval(r, snaps, adopted)]
               /\ live' = [live EXCEPT ![r] = IF CmDone(r) THEN NoLive ELSE live[r]]
               /\ lval' = [lval EXCEPT ![r] = IF CmDone(r) THEN NoVal ELSE lval[r]]
    BY CommitAction
  <1>3. CmHeadFacts(r)
    BY <1>1, CommitHead
  <1>4. CmKept(r) = CmM(r)
    BY CmDesign
  <1>5. RunI(r)
    BY <1>R, <1>1 DEF RInv
  (* The types. *)
  <1>T. TypeInv'
    <2>1. (IF CmDone(r) THEN Empty ELSE CmT(r, snaps, adopted)) \in [Contexts -> [Indices -> Cell]]
      BY <1>1, CommitTType, EmptyProps
    <2>2. (IF CmDone(r) THEN BlankTab ELSE CmPval(r, snaps, adopted))
            \in [Contexts -> [Indices -> [Slots -> Val]]]
      BY CommitPType, ValProps
    <2>3. /\ (IF CmDone(r) THEN NoLive ELSE live[r]) \in [Contexts -> BOOLEAN]
          /\ (IF CmDone(r) THEN NoVal ELSE lval[r]) \in [Contexts -> Val]
      BY <1>0, ReqTypes, EmptyProps, ValProps
    <2>4. /\ (IF CmDone(r) THEN <<>> ELSE CmRest(r)) \in Seq(StepRec)
          /\ Len(IF CmDone(r) THEN <<>> ELSE CmRest(r)) <= MaxInFlight
      BY <1>3, EmptySeq, Assumptions DEF CmHeadFacts, Sizes
    <2>5. /\ CmR2(r) \in Seq(Vocab) /\ Len(CmR2(r)) >= 1
          /\ (~CmDone(r) => Len(CmR2(r)) <= MaxLen)
      BY <1>3 DEF CmHeadFacts, CmDone
    <2>6. (IF CmDone(r) THEN 0 ELSE CmKept(r)) \in 0 .. MaxLen
      BY <1>3, <1>4 DEF CmHeadFacts
    <2>7. /\ phase' \in [Requests -> {"waiting", "running", "done", "free"}]
          /\ rec' \in [Requests -> Seq(Vocab)]
          /\ n' \in [Requests -> 0 .. MaxLen]
          /\ grp' \in [Requests -> Groups]
      BY <1>0, <1>1, <2>5, <2>6 DEF TypeInv
    <2>8. \A x \in Requests :
            /\ Len(rec'[x]) >= 1
            /\ phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
      <3> SUFFICES ASSUME NEW x \in Requests
                   PROVE  /\ Len(rec'[x]) >= 1
                          /\ phase'[x] \in {"waiting", "running"} => Len(rec'[x]) <= MaxLen
        OBVIOUS
      <3>1. CASE x = r
        <4>1. rec'[r] = CmR2(r) /\ phase'[r] = IF CmDone(r) THEN "done" ELSE "running"
          BY <1>0, <1>1 DEF TypeInv
        <4> QED
          BY <2>5, <3>1, <4>1
      <3>2. CASE x # r
        <4>1. rec'[x] = rec[x] /\ phase'[x] = phase[x]
          BY <1>0, <1>1, <3>2 DEF TypeInv
        <4> QED
          BY <1>0, <4>1 DEF TypeInv
      <3> QED
        BY <3>1, <3>2
    <2>9. /\ tab' \in [Requests -> [Contexts -> [Indices -> Cell]]]
          /\ live' \in [Requests -> [Contexts -> BOOLEAN]]
          /\ pval' \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
          /\ lval' \in [Requests -> [Contexts -> Val]]
      BY <1>0, <1>2, <2>1, <2>2, <2>3 DEF TypeInv
    <2>10. /\ steps' \in [Requests -> Seq(StepRec)]
           /\ \A x \in Requests : Len(steps'[x]) <= MaxInFlight
      BY <1>0, <1>1, <2>4 DEF TypeInv
    <2>11. /\ ver' \in 1 .. MaxVersions /\ publishing' \in BOOLEAN /\ replaces' \in 0 .. MaxReplaces
           /\ faults' \in 0 .. MaxFaults /\ moves' \in 0 .. MaxMoves
           /\ preempts' \in 0 .. MaxPreempts /\ forgets' \in 0 .. MaxForgets
      BY <1>0, <1>1 DEF TypeInv
    <2> QED
      BY <2>7, <2>8, <2>9, <2>10, <2>11 DEF TypeInv
  (* The catalogue. *)
  <1>C. CatalogInv'
    <2>0. /\ ever \subseteq ever'
          /\ {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)} \subseteq ever'
      BY <1>1
    <2>1. \A x \in CmFilled(r) :
            /\ x[1] \in Appended /\ x[2] \in Indices /\ CmFull(r, x[1], x[2])
            /\ pval[r][x[1]][x[2]] = KeyContent(CmPubKey(r, x[1], x[2]))
            /\ CmPubKey(r, x[1], x[2])[3] \in {"prefix", "snapshot", "tail"} =>
                 CmPubKey(r, x[1], x[2])[4] \in ever'
      <3> SUFFICES ASSUME NEW x \in CmFilled(r)
                   PROVE  /\ x[1] \in Appended /\ x[2] \in Indices /\ CmFull(r, x[1], x[2])
                          /\ pval[r][x[1]][x[2]] = KeyContent(CmPubKey(r, x[1], x[2]))
                          /\ CmPubKey(r, x[1], x[2])[3] \in {"prefix", "snapshot", "tail"} =>
                               CmPubKey(r, x[1], x[2])[4] \in ever'
        OBVIOUS
      <3>1. x[1] \in Appended /\ x[2] \in Indices /\ CmFull(r, x[1], x[2])
        BY DEF CmFilled
      <3>2. pval[r][x[1]][x[2]] = KeyContent(CmPubKey(r, x[1], x[2]))
        BY <1>1, <3>1, PubKeyed
      <3>3. CmPubKey(r, x[1], x[2])[3] \in {"prefix", "snapshot", "tail"} =>
              CmPubKey(r, x[1], x[2])[4] \in {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)}
        BY <1>1, <3>1, PubKeyEver
      <3> QED
        BY <2>0, <3>1, <3>2, <3>3
    <2>2. \A c \in snaps :
            /\ KeyContent(CmSnapKey(r, c)) = CmSnapVal(r, c)
            /\ CmSnapKey(r, c)[4] \in ever'
      <3> SUFFICES ASSUME NEW c \in snaps
                   PROVE  /\ KeyContent(CmSnapKey(r, c)) = CmSnapVal(r, c)
                          /\ CmSnapKey(r, c)[4] \in ever'
        OBVIOUS
      <3>1. KeyContent(CmSnapKey(r, c)) = CmSnapVal(r, c)
        BY SnapKeyContent DEF CmSnapKey, CmSnapVal
      <3>2. CmBoundary(r) > 0
        <4>1. snaps # {}
          OBVIOUS
        <4> QED
          BY <1>2, <4>1
      <3>3. CmSnapKey(r, c)[4] \in {Prefix(CmR2(r), i) : i \in 1 .. (CmM(r) + 1)}
        BY <1>1, <3>2, SnapKeyEver
      <3> QED
        BY <2>0, <3>1, <3>3
    <2>3. Keyed'
      <3> SUFFICES ASSUME NEW e \in shared' PROVE e[3] = KeyContent(e[2])
        BY DEF Keyed
      <3>1. CASE e \in shared
        BY <1>0, <3>1 DEF CatalogInv, Keyed
      <3>2. CASE e \in CmPubs(r)
        <4>1. PICK x \in CmFresh(r) : e = <<CmG(r), CmPubKey(r, x[1], x[2]), pval[r][x[1]][x[2]]>>
          BY <3>2 DEF CmPubs
        <4>2. x \in CmFilled(r)
          BY <4>1 DEF CmFresh, CmFilled
        <4> QED
          BY <2>1, <4>1, <4>2
      <3>3. CASE e \in CmSnaps(r, snaps)
        <4>1. PICK c \in CmNewSnaps(r, snaps) : e = <<CmG(r), CmSnapKey(r, c), CmSnapVal(r, c)>>
          BY <3>3 DEF CmSnaps
        <4>2. c \in snaps
          BY <4>1 DEF CmNewSnaps
        <4> QED
          BY <2>2, <4>1, <4>2
      <3> QED
        BY <1>2, <3>1, <3>2, <3>3
    <2>4. Published'
      <3> SUFFICES ASSUME NEW e \in shared', e[2][3] \in {"prefix", "snapshot", "tail"}
                   PROVE  e[2][4] \in ever'
        BY DEF Published
      <3>1. CASE e \in shared
        BY <1>0, <2>0, <3>1 DEF CatalogInv, Published
      <3>2. CASE e \in CmPubs(r)
        <4>1. PICK x \in CmFresh(r) : e = <<CmG(r), CmPubKey(r, x[1], x[2]), pval[r][x[1]][x[2]]>>
          BY <3>2 DEF CmPubs
        <4>2. x \in CmFilled(r)
          BY <4>1 DEF CmFresh, CmFilled
        <4> QED
          BY <2>1, <4>1, <4>2
      <3>3. CASE e \in CmSnaps(r, snaps)
        <4>1. PICK c \in CmNewSnaps(r, snaps) : e = <<CmG(r), CmSnapKey(r, c), CmSnapVal(r, c)>>
          BY <3>3 DEF CmSnaps
        <4>2. c \in snaps
          BY <4>1 DEF CmNewSnaps
        <4> QED
          BY <2>2, <4>1, <4>2
      <3> QED
        BY <1>2, <3>1, <3>2, <3>3
    <2>5. \A key \in pubs' : key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever'
      <3> SUFFICES ASSUME NEW key \in pubs', key[3] \in {"prefix", "snapshot", "tail"}
                   PROVE  key[4] \in ever'
        OBVIOUS
      <3>1. CASE key \in pubs
        BY <1>0, <2>0, <3>1 DEF CatalogInv
      <3>2. CASE key \in CmPubKeys(r)
        <4>1. PICK x \in CmFilled(r) : key = CmPubKey(r, x[1], x[2])
          BY <3>2 DEF CmPubKeys
        <4> QED
          BY <2>1, <4>1
      <3>3. CASE key \in CmSnapKeys(r, snaps)
        <4>1. PICK c \in snaps : key = CmSnapKey(r, c)
          BY <3>3 DEF CmSnapKeys
        <4> QED
          BY <2>2, <4>1
      <3> QED
        BY <1>2, <3>1, <3>2, <3>3
    <2> QED
      BY <2>3, <2>4, <2>5 DEF CatalogInv
  (* The landed request when it reaches its length: it ends and holds nothing. *)
  <1>D. ASSUME CmDone(r) PROVE RInv(r)'
    <2>0. /\ phase'[r] = "done" /\ n'[r] = 0 /\ steps'[r] = <<>> /\ tab'[r] = Empty
          /\ live'[r] = NoLive /\ pval'[r] = BlankTab /\ lval'[r] = NoVal
      BY <1>0, <1>1, <1>2, <1>D DEF TypeInv
    <2>1. ReqI(r)'
      BY <2>0 DEF ReqI
    <2>2. IsoI(r)'
      <3>1. \A c \in Contexts, k \in Indices : tab'[r][c][k] = None /\ pval'[r][c][k] = Blank
        BY <2>0, EmptyProps
      <3> QED
        BY <3>1, CellProps DEF IsoI, SaltI
    <2> QED
      BY <2>0, <2>1, <2>2 DEF RInv
  (* The landed request when it continues. *)
  <1>N. ASSUME ~CmDone(r) PROVE RInv(r)'
    <2>0. /\ phase'[r] = "running" /\ n'[r] = CmM(r) /\ rec'[r] = CmR2(r) /\ steps'[r] = CmRest(r)
          /\ tab'[r] = CmT(r, snaps, adopted) /\ pval'[r] = CmPval(r, snaps, adopted)
          /\ live'[r] = live[r] /\ lval'[r] = lval[r] /\ grp'[r] = grp[r] /\ ver' = ver
      BY <1>0, <1>1, <1>2, <1>4, <1>N DEF TypeInv
    <2>1. /\ Upper(r)' = CmM(r) + SumBounds(CmRest(r))
          /\ \A c \in Contexts : UpperC(r, c)' = CmResv(r, c)
          /\ DevN(r)' = DevN(r) /\ DevRec(r)' = DevRec(r)
      BY <1>1, <2>0, CommitDev
    <2>2. ReqI(r)'
      <3>1. CmM(r) < Len(CmR2(r)) /\ CmM(r) + SumBounds(CmRest(r)) <= MaxLen
        BY <1>3 DEF CmHeadFacts
      <3>2. live[r] = [c \in Contexts |-> c \in Overwritten] /\ \A c \in Appended : lval[r][c] = Nothing
        BY <1>R, <1>1 DEF RInv, ReqI
      <3>3. \A c \in Overwritten, k \in Indices : CmT(r, snaps, adopted)[c][k] # Own
        <4> SUFFICES ASSUME NEW c \in Overwritten, NEW k \in Indices
                     PROVE  CmT(r, snaps, adopted)[c][k] # Own
          OBVIOUS
        <4>1. tab[r][c][k] # Own
          BY <1>R, <1>1 DEF RInv, ReqI
        <4>2. Ref(CmSnapKey(r, c)) # Own /\ None # Own
          BY CellProps
        <4> QED
          BY <4>1, <4>2, CommitCellOw
      <3> QED
        BY <2>0, <2>1, <3>1, <3>2, <3>3 DEF ReqI
    <2>3. IsoI(r)'
      <3>1. \A c \in Contexts, k \in Indices :
              CmT(r, snaps, adopted)[c][k] # Own => CmPval(r, snaps, adopted)[c][k] = Blank
        BY DEF CmPval
      <3>2. \A c \in Contexts, k \in Indices :
              IsRef(CmT(r, snaps, adopted)[c][k]) => Known(shared', grp[r], KeyOf(CmT(r, snaps, adopted)[c][k]))
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, IsRef(CmT(r, snaps, adopted)[c][k])
                     PROVE  Known(shared', grp[r], KeyOf(CmT(r, snaps, adopted)[c][k]))
          OBVIOUS
        <4>0. shared \subseteq shared' /\ CmPubs(r) \subseteq shared'
              /\ CmSnaps(r, snaps) \subseteq shared'
          BY <1>2
        <4>1. \A key : Known(shared, grp[r], key) => Known(shared', grp[r], key)
          BY <4>0 DEF Known
        <4>2. CASE c \in Overwritten /\ c \in snaps /\ k * B = CmBoundary(r)
          <5>1. CmT(r, snaps, adopted)[c][k] = Ref(CmSnapKey(r, c))
            BY <4>2, CommitCellOw
          <5>2. KeyOf(CmT(r, snaps, adopted)[c][k]) = CmSnapKey(r, c)
            BY <5>1, CellProps
          <5>3. CASE Found(grp[r], CmSnapKey(r, c))
            BY <4>1, <5>2, <5>3, FoundKnown
          <5>4. CASE ~Found(grp[r], CmSnapKey(r, c))
            <6>1. c \in CmNewSnaps(r, snaps)
              BY <4>2, <5>4 DEF CmNewSnaps, CmG
            <6>2. <<grp[r], CmSnapKey(r, c), CmSnapVal(r, c)>> \in shared'
              BY <4>0, <6>1 DEF CmSnaps, CmG
            <6> QED
              BY <5>2, <6>2 DEF Known
          <5> QED
            BY <5>3, <5>4
        <4>3. CASE c \in Overwritten /\ ~(c \in snaps /\ k * B = CmBoundary(r))
          (* A snapshot the commit released maps nothing: the cell is a reference *)
          (* the request held before.                                             *)
          <5>0. CmT(r, snaps, adopted)[c][k] = tab[r][c][k] \/ CmT(r, snaps, adopted)[c][k] = None
            BY <4>3, CommitCellOw
          <5>1. CmT(r, snaps, adopted)[c][k] = tab[r][c][k]
            BY <5>0, CellProps
          <5>2. Found(grp[r], KeyOf(tab[r][c][k]))
            BY <1>R, <5>1 DEF RInv, IsoI
          <5> QED
            BY <4>1, <5>1, <5>2, FoundKnown
        <4>4. CASE c \in Appended
          <5>1. CmT(r, snaps, adopted)[c][k] = CmNewTab(r, adopted, c, k)
            BY <4>4, CommitCell
          <5>2. CASE CmFull(r, c, k) /\ CmNewTab(r, adopted, c, k) = Ref(CmPubKey(r, c, k))
            <6>1. KeyOf(CmT(r, snaps, adopted)[c][k]) = CmPubKey(r, c, k)
              BY <5>1, <5>2, CellProps
            <6>2. CASE CmDup(r, c, k)
              <7>1. Found(grp[r], CmPubKey(r, c, k))
                BY <6>2 DEF CmDup, CmG
              <7> QED
                BY <4>1, <6>1, <7>1, FoundKnown
            <6>3. CASE ~CmDup(r, c, k)
              <7>1. <<CmG(r), CmPubKey(r, c, k), pval[r][c][k]>> \in CmPubs(r)
                BY <4>4, <5>2, <6>3, PubEntry
              <7> QED
                BY <4>0, <6>1, <7>1 DEF Known, CmG
            <6> QED
              BY <6>2, <6>3
          <5>3. CASE IsRef(tab[r][c][k]) /\ CmNewTab(r, adopted, c, k) = tab[r][c][k]
            <6>1. Found(grp[r], KeyOf(tab[r][c][k]))
              BY <1>R, <5>3 DEF RInv, IsoI
            <6> QED
              BY <4>1, <5>1, <5>3, <6>1, FoundKnown
          <5> QED
            BY <4>4, <5>1, <5>2, <5>3, NewTabCases
        <4> QED
          BY <4>2, <4>3, <4>4, AppendedDisjointOverwritten
      (* What a commit maps or publishes is keyed by the request's own salt. *)
      <3>3. \A c \in Contexts, k \in Indices :
              IsRef(CmT(r, snaps, adopted)[c][k]) => SaltOf(KeyOf(CmT(r, snaps, adopted)[c][k])) = Salt[r]
        <4> SUFFICES ASSUME NEW c \in Contexts, NEW k \in Indices, IsRef(CmT(r, snaps, adopted)[c][k])
                     PROVE  SaltOf(KeyOf(CmT(r, snaps, adopted)[c][k])) = Salt[r]
          OBVIOUS
        <4>1. \A x \in Contexts, i \in Indices :
                IsRef(tab[r][x][i]) => SaltOf(KeyOf(tab[r][x][i])) = Salt[r]
          BY <1>R DEF RInv, IsoI, SaltI
        <4>2. SaltOf(CmSnapKey(r, c)) = Salt[r] /\ SaltOf(CmPubKey(r, c, k)) = Salt[r]
          BY SaltOfKey DEF CmSnapKey, CmPubKey
        <4>3. CASE c \in Overwritten
          <5>0. CmT(r, snaps, adopted)[c][k] = Ref(CmSnapKey(r, c)) \/ CmT(r, snaps, adopted)[c][k] = tab[r][c][k]
                \/ CmT(r, snaps, adopted)[c][k] = None
            BY <4>3, CommitCellOw
          <5>1. CmT(r, snaps, adopted)[c][k] = Ref(CmSnapKey(r, c)) \/ CmT(r, snaps, adopted)[c][k] = tab[r][c][k]
            BY <5>0, CellProps
          <5> QED
            BY <4>1, <4>2, <5>1, CellProps
        <4>4. CASE c \in Appended
          <5>1. CmT(r, snaps, adopted)[c][k] = CmNewTab(r, adopted, c, k)
            BY <4>4, CommitCell
          <5>2. CmNewTab(r, adopted, c, k) = Ref(CmPubKey(r, c, k)) \/ CmNewTab(r, adopted, c, k) = tab[r][c][k]
            BY <4>4, <5>1, NewTabCases
          <5> QED
            BY <4>1, <4>2, <5>1, <5>2, CellProps
        <4> QED
          BY <4>3, <4>4, AppendedDisjointOverwritten
      <3> QED
        BY <2>0, <3>1, <3>2, <3>3 DEF IsoI, SaltI, Found, Lookup, Known
    <2>4. StepI(r)'
      <3>0. \A j \in 1 .. Len(CmRest(r)) :
              /\ j + 1 \in 1 .. Len(steps[r]) /\ CmRest(r)[j] = steps[r][j + 1]
        BY <1>3 DEF CmHeadFacts
      <3>1. \A i, j \in 1 .. Len(steps'[r]) : (j < i /\ steps'[r][i].fwd) => steps'[r][j].fwd
        <4> SUFFICES ASSUME NEW i \in 1 .. Len(CmRest(r)), NEW j \in 1 .. Len(CmRest(r)),
                            j < i, CmRest(r)[i].fwd
                     PROVE  CmRest(r)[j].fwd
          BY <2>0
        <4>1. /\ i + 1 \in 1 .. Len(steps[r]) /\ j + 1 \in 1 .. Len(steps[r])
              /\ j + 1 < i + 1 /\ steps[r][i + 1].fwd
          BY <3>0
        <4> QED
          BY <1>5, <3>0, <4>1 DEF RunI, StepI
      <3>2. \A j \in 1 .. Len(steps'[r]) : steps'[r][j].fwd => steps'[r][j].placed
        BY <2>0, <1>5, <3>0 DEF RunI, StepI
      <3>3. \A j \in 1 .. Len(steps'[r]) :
              steps'[r][j].fwd =>
                  LET t == steps'[r][j]
                      prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                      prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                  IN
                  /\ t.base = prevN
                  /\ t.top = t.base + t.bound
                  /\ t.base < t.m /\ t.m <= t.top
                  /\ Len(t.inputs) = t.top
                  /\ Len(t.out) >= Len(prevRec)
                  /\ t.m < Len(t.out)
                  /\ Prefix(t.out, Len(prevRec)) = prevRec
                  /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                  /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                         t.out[p] = NextToken(Prefix(t.out, p - 1))
        <4> SUFFICES ASSUME NEW j \in 1 .. Len(steps'[r]), steps'[r][j].fwd
                     PROVE  LET t == steps'[r][j]
                                prevN == IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m
                                prevRec == IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out
                            IN
                            /\ t.base = prevN
                            /\ t.top = t.base + t.bound
                            /\ t.base < t.m /\ t.m <= t.top
                            /\ Len(t.inputs) = t.top
                            /\ Len(t.out) >= Len(prevRec)
                            /\ t.m < Len(t.out)
                            /\ Prefix(t.out, Len(prevRec)) = prevRec
                            /\ Prefix(t.out, t.m) = Prefix(t.inputs, t.m)
                            /\ \A p \in (Len(prevRec) + 1) .. Len(t.out) :
                                   t.out[p] = NextToken(Prefix(t.out, p - 1))
          OBVIOUS
        <4>1. /\ j \in 1 .. Len(CmRest(r)) /\ steps'[r][j] = steps[r][j + 1]
              /\ j + 1 \in 1 .. Len(steps[r]) /\ steps[r][j + 1].fwd
              /\ j + 1 # 1 /\ (j + 1) - 1 = j
          BY <2>0, <3>0
        <4>2. /\ (IF j = 1 THEN n'[r] ELSE steps'[r][j - 1].m) = steps[r][j].m
              /\ (IF j = 1 THEN rec'[r] ELSE steps'[r][j - 1].out) = steps[r][j].out
          <5>1. CASE j = 1
            BY <1>3, <2>0, <5>1 DEF CmHeadFacts, CmM, CmR2
          <5>2. CASE j # 1
            <6>0. Len(CmRest(r)) \in Nat
              BY <1>3 DEF CmHeadFacts
            <6>1. j - 1 \in 1 .. Len(CmRest(r)) /\ (j - 1) + 1 = j
              BY <4>1, <5>2, <6>0
            <6> QED
              BY <2>0, <3>0, <5>2, <6>1
          <5> QED
            BY <5>1, <5>2
        <4>3. LET s == steps[r][j + 1] IN
              /\ s.base = steps[r][j].m
              /\ s.top = s.base + s.bound
              /\ s.base < s.m /\ s.m <= s.top
              /\ Len(s.inputs) = s.top
              /\ Len(s.out) >= Len(steps[r][j].out)
              /\ s.m < Len(s.out)
              /\ Prefix(s.out, Len(steps[r][j].out)) = steps[r][j].out
              /\ Prefix(s.out, s.m) = Prefix(s.inputs, s.m)
              /\ \A p \in (Len(steps[r][j].out) + 1) .. Len(s.out) :
                     s.out[p] = NextToken(Prefix(s.out, p - 1))
          BY <1>5, <4>1 DEF RunI, StepI
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <3>1, <3>2, <3>3 DEF StepI
    <2>5. ResI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in StepIndices(n'[r], UpperC(r, c)')
                   PROVE  tab'[r][c][k] = Own
        BY DEF ResI
      <3>1. c \in Contexts
        BY DEF Appended
      <3>2. /\ CmResv(r, c) \in Nat /\ CmM(r) <= CmResv(r, c) /\ CmResv(r, c) <= UpperC(r, c)
            /\ UpperC(r, c) \in Nat
        BY <1>1, <3>1, CommitResv
      <3>3. k \in StepIndices(CmM(r), CmResv(r, c))
        BY <2>0, <2>1, <3>1
      <3>4. k \in StepIndices(n[r], UpperC(r, c))
        <4>1. n[r] \in Nat /\ CmM(r) \in Nat /\ n[r] <= CmM(r)
          BY <1>3 DEF CmHeadFacts
        <4> QED
          BY <3>2, <3>3, <4>1, StepIndicesMono
      <3>5. tab[r][c][k] = Own
        BY <1>5, <3>4 DEF RunI, ResI
      <3>6. /\ k \in Indices /\ k \in Nat /\ (k - 1) * B < CmResv(r, c) /\ k * B > CmM(r)
        BY <3>3 DEF StepIndices, Indices
      <3>7. ~CmPassed(r, c, k)
        <4>1. CmM(r) \in Nat /\ Window[c] \in Nat
          BY <1>3, <3>1 DEF CmHeadFacts
        <4>2. CmPassed(r, c, k) <=> (Window[c] > 0 /\ k * B <= CmM(r) - Window[c])
          BY <3>1, <4>1, CmPassedEq
        <4>3. B \in Nat /\ k * B \in Int
          BY <3>6
        <4> QED
          BY <3>6, <4>1, <4>2, <4>3
      <3>8. ~CmDropped(r, c, k) /\ ~CmUnheld(r, c, k) /\ ~CmFull(r, c, k)
        <4>1. ~IsRef(Own)
          BY CellProps
        <4>2. (k - 1) * B \in Int /\ CmResv(r, c) \in Int /\ k * B \in Int /\ CmM(r) \in Int
          BY <3>2, <3>6, <1>3 DEF CmHeadFacts
        <4> QED
          BY <1>4, <3>5, <3>6, <3>7, <4>1, <4>2 DEF CmDropped, CmUnheld, CmFull
      <3>9. CmNewTab(r, adopted, c, k) = Own
        BY <3>5, <3>8, NewTabCases
      <3> QED
        BY <2>0, <3>6, <3>9, CommitCell
    <2>6. OwnBI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] = Own
                   PROVE  (k - 1) * B < UpperC(r, c)'
        BY DEF OwnBI
      <3>1. c \in Contexts
        BY DEF Appended
      <3>2. CmNewTab(r, adopted, c, k) = Own
        BY <2>0, CommitCell
      <3>3. ~CmDropped(r, c, k) /\ tab[r][c][k] = Own
        BY <3>2, NewTabCases
      <3>4. ~((k - 1) * B >= CmResv(r, c))
        BY <3>3 DEF CmDropped
      <3>5. CmResv(r, c) \in Nat /\ (k - 1) * B \in Int
        <4>1. k \in Nat
          BY DEF Indices
        <4> QED
          BY <1>1, <3>1, <4>1, CommitResv
      <3> QED
        BY <2>1, <3>1, <3>4, <3>5
    <2>7. RefI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, IsRef(tab'[r][c][k])
                   PROVE  /\ k * B <= n'[r]
                          /\ KeyOf(tab'[r][c][k]) = BlockKey(ver', c, Salt[r], rec'[r], k)
        BY DEF RefI
      <3>1. tab'[r][c][k] = CmNewTab(r, adopted, c, k)
        BY <2>0, CommitCell
      <3>2. CASE CmFull(r, c, k) /\ CmNewTab(r, adopted, c, k) = Ref(CmPubKey(r, c, k))
        <4>1. k * B <= CmM(r)
          BY <1>4, <3>2 DEF CmFull
        <4>2. KeyOf(Ref(CmPubKey(r, c, k))) = CmPubKey(r, c, k)
          BY CellProps
        <4> QED
          BY <2>0, <3>1, <3>2, <4>1, <4>2 DEF CmPubKey
      <3>3. CASE IsRef(tab[r][c][k]) /\ CmNewTab(r, adopted, c, k) = tab[r][c][k]
        <4>1. k * B <= n[r] /\ KeyOf(tab[r][c][k]) = BlockKey(ver, c, Salt[r], rec[r], k)
          BY <1>5, <3>3 DEF RunI, RefI
        <4>2. /\ c \in Contexts /\ k \in Nat /\ k >= 1 /\ B \in Nat
              /\ After[c] \in Nat /\ After[c] <= 1
          BY AfterProps DEF Appended, Indices
        <4>3. /\ rec[r] \in Seq(Vocab) /\ CmR2(r) \in Seq(Vocab)
              /\ k * B + After[c] <= Len(rec[r])
              /\ Len(rec[r]) <= Len(CmR2(r)) /\ Prefix(CmR2(r), Len(rec[r])) = rec[r]
              /\ n[r] < CmM(r)
          BY <1>3, <4>1, <4>2 DEF CmHeadFacts
        <4>4. BlockKey(ver, c, Salt[r], rec[r], k) = BlockKey(ver, c, Salt[r], CmR2(r), k)
          BY <4>2, <4>3, BlockKeyExtend
        <4>5. k * B \in Int /\ n[r] \in Int /\ CmM(r) \in Int
          BY <1>3, <4>2 DEF CmHeadFacts
        <4> QED
          BY <2>0, <3>1, <3>3, <4>1, <4>3, <4>4, <4>5
      <3> QED
        BY <3>1, <3>2, <3>3, NewTabCases
    <2>8. OwnI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. DevN(r)',
                          tab'[r][c][BlockOf(i)] = Own
                   PROVE  pval'[r][c][BlockOf(i)][SlotOf(i)] = PosContent(ver', c, DevRec(r)', i)
        BY DEF OwnI
      <3>1. i \in 1 .. DevN(r) /\ i \in Nat /\ i >= 1 /\ i <= MaxLen
        BY <1>3, <2>1 DEF CmHeadFacts
      <3> DEFINE k == BlockOf(i)
                 j == SlotOf(i)
      <3>2. k \in Indices /\ j \in Slots /\ (k - 1) * B + j = i
        <4>1. MaxAhead \in Nat
          BY MaxAheadProps
        <4>2. i <= MaxLen + MaxAhead
          BY <1>3, <3>1, <4>1 DEF CmHeadFacts
        <4> QED
          BY <3>1, <4>2, BlockSlotProps
      <3>3. CmNewTab(r, adopted, c, k) = Own /\ CmT(r, snaps, adopted)[c][k] = Own
        BY <2>0, <3>2, CommitCell
      <3>4. tab[r][c][k] = Own
        BY <3>3, NewTabCases
      <3>5. CmPval(r, snaps, adopted)[c][k][j]
              = IF CmClear(r, c, k, j) THEN Nothing ELSE pval[r][c][k][j]
        BY <3>2, <3>3 DEF CmPval, Appended
      <3>6. ~CmClear(r, c, k, j)
        <4>1. c \in Contexts
          BY DEF Appended
        <4>2. CmWritten(r, c) \in Nat /\ DevN(r) <= CmWritten(r, c)
          BY <1>1, <4>1, CommitWritten
        <4>3. DevN(r) \in Nat /\ i \in Nat /\ i <= DevN(r)
          BY <1>3, <3>1 DEF CmHeadFacts
        <4> QED
          BY <3>2, <4>2, <4>3 DEF CmClear
      <3>7. pval[r][c][k][j] = PosContent(ver, c, DevRec(r), i)
        BY <1>5, <3>1, <3>4 DEF RunI, OwnI
      <3> QED
        BY <2>0, <2>1, <3>5, <3>6, <3>7
    <2>9. LiveI(r)'
      BY <1>5, <2>0, <2>1 DEF RunI, LiveI
    <2>10. RetI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW i \in 1 .. n'[r], Reads(r, c, i)'
                   PROVE  tab'[r][c][BlockOf(i)] # None
        BY DEF RetI
      <3>1. /\ c \in Contexts /\ Window[c] \in Nat
            /\ i \in 1 .. CmM(r) /\ i \in Nat /\ i >= 1 /\ i <= MaxLen
            /\ (Window[c] = 0 \/ i > CmM(r) - Window[c])
        BY <1>3, <2>0 DEF Reads, Appended, CmHeadFacts
      <3> DEFINE k == BlockOf(i)
      <3>2. k \in Indices /\ k \in Nat /\ (k - 1) * B < i /\ i <= k * B
        <4>1. MaxAhead \in Nat
          BY MaxAheadProps
        <4>2. i <= MaxLen + MaxAhead
          BY <1>3, <3>1, <4>1 DEF CmHeadFacts
        <4> QED
          BY <3>1, <4>2, BlockSlotProps DEF Indices
      <3>3. /\ CmResv(r, c) \in Nat /\ CmM(r) <= CmResv(r, c) /\ CmResv(r, c) <= UpperC(r, c)
            /\ UpperC(r, c) \in Nat
        BY <1>1, <3>1, CommitResv
      <3>4. tab[r][c][k] # None
        <4>1. CASE i <= n[r]
          <5>1. Reads(r, c, i)
            <6>1. n[r] \in Nat /\ n[r] < CmM(r) /\ CmM(r) \in Nat
              BY <1>3 DEF CmHeadFacts
            <6> QED
              BY <3>1, <4>1, <6>1 DEF Reads
          <5>2. i \in 1 .. n[r]
            BY <3>1, <4>1
          <5> QED
            BY <1>5, <5>1, <5>2 DEF RunI, RetI
        <4>2. CASE ~(i <= n[r])
          <5>1. n[r] \in Nat /\ B \in Nat /\ (k - 1) * B \in Int /\ k * B \in Int
                /\ CmM(r) \in Nat /\ i <= CmM(r)
            BY <1>3, <3>1, <3>2 DEF CmHeadFacts
          <5>2. (k - 1) * B < UpperC(r, c) /\ k * B > n[r]
            <6>1. i \in Nat /\ n[r] < i /\ i <= k * B /\ (k - 1) * B < i
              BY <3>1, <3>2, <4>2, <5>1
            <6>2. i <= UpperC(r, c) /\ UpperC(r, c) \in Nat
              BY <3>3, <5>1, <6>1
            <6> QED
              BY ONLY <5>1, <6>1, <6>2
          <5>3. k \in StepIndices(n[r], UpperC(r, c))
            BY <3>2, <5>2 DEF StepIndices
          <5>4. tab[r][c][k] = Own
            BY <1>5, <5>3 DEF RunI, ResI
          <5> QED
            BY <5>4, CellProps
        <4> QED
          BY <4>1, <4>2
      <3>5. ~CmPassed(r, c, k)
        <4>1. CmM(r) \in Nat
          BY <1>3 DEF CmHeadFacts
        <4>2. CmPassed(r, c, k) <=> (Window[c] > 0 /\ k * B <= CmM(r) - Window[c])
          BY <3>1, <4>1, CmPassedEq
        <4>3. B \in Nat /\ k * B \in Int
          BY <3>2
        <4> QED
          BY <3>1, <3>2, <4>1, <4>2, <4>3
      <3>6. ~CmDropped(r, c, k) /\ ~CmUnheld(r, c, k)
        <4>1. (k - 1) * B \in Int /\ CmM(r) \in Nat /\ i <= CmM(r)
          BY <1>3, <3>1, <3>2 DEF CmHeadFacts
        <4>2. (k - 1) * B < CmResv(r, c)
          BY <3>1, <3>2, <3>3, <4>1
        <4>3. ~((k - 1) * B >= CmResv(r, c))
          BY <3>3, <4>1, <4>2
        <4> QED
          BY <3>5, <4>3 DEF CmDropped, CmUnheld
      <3>7. CmNewTab(r, adopted, c, k) # None
        BY <3>4, <3>6, NewTabCases
      <3> QED
        BY <2>0, <3>2, <3>7, CommitCell
    (* What the kept positions newly fill is published or, a duplicate,    *)
    (* handed to the pool under its key; an earlier duplicate keeps its     *)
    (* key as the record grows; what the window passed is dropped. So a     *)
    (* private block below the committed positions has a published key, and *)
    (* no held block lies outside the window.                               *)
    <2>11. FillI(r)'
      <3> SUFFICES ASSUME r \notin NoWrite,
                          NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] = Own
                   PROVE  \/ k * B > n'[r]
                          \/ BlockKey(ver', c, Salt[r], rec'[r], k) \in pubs' \cup skipped'
        BY DEF FillI
      <3>1. /\ c \in Contexts /\ k \in Nat /\ k >= 1 /\ B \in Nat /\ k * B \in Int
            /\ CmM(r) \in Nat /\ n[r] \in Nat
        BY <1>3 DEF Appended, Indices, CmHeadFacts
      <3>2. CmNewTab(r, adopted, c, k) = Own
        BY <2>0, CommitCell
      <3>3. tab[r][c][k] = Own /\ ~CmDropped(r, c, k) /\ (~CmFull(r, c, k) \/ CmDup(r, c, k))
        BY <3>2, NewTabCases
      <3>4. ~CmPassed(r, c, k)
        BY <3>3 DEF CmDropped
      <3>5. "KeepFilled" \notin Hazards /\ "PublishNoWrite" \notin Hazards
        BY Assumptions DEF Design
      <3>6. ver' = ver /\ rec'[r] = CmR2(r) /\ n'[r] = CmM(r)
        BY <2>0
      <3>7. CASE CmFull(r, c, k)
        <4>1. <<c, k>> \in CmFilled(r)
          BY <3>7 DEF CmFilled
        <4>2. CmPubKey(r, c, k) \in CmPubKeys(r)
          BY <4>1 DEF CmPubKeys
        <4>3. CmPubKey(r, c, k) \in pubs'
          BY <1>2, <4>2
        <4> QED
          BY <3>6, <4>3 DEF CmPubKey
      <3>8a. CASE ~CmFull(r, c, k) /\ k * B > n[r] /\ k * B <= CmKept(r)
        <4>0. k * B > CmFrom(r, c)
          BY <3>1, <3>8a DEF CmFrom
        <4>1. ~publishing
          BY <3>3, <3>4, <3>5, <3>8a, <4>0 DEF CmFull
        <4>2. CmSkippedFull(r, c, k)
          BY <3>3, <3>4, <3>5, <3>8a, <4>1 DEF CmSkippedFull
        <4>3. <<c, k>> \in CmSkippedFilled(r)
          BY <4>2 DEF CmSkippedFilled
        <4>4. CmPubKey(r, c, k) \in CmSkippedKeys(r)
          BY <4>3 DEF CmSkippedKeys
        <4>5. CmPubKey(r, c, k) \in skipped'
          BY <1>2, <4>4
        <4> QED
          BY <3>6, <4>5 DEF CmPubKey
      <3>8b. CASE ~CmFull(r, c, k) /\ k * B > n[r] /\ ~(k * B <= CmKept(r))
        BY <1>4, <3>1, <3>6, <3>8b
      (* A duplicate or paused fill an earlier commit kept: its key was    *)
      (* published or skipped then, over the record then, which the step's *)
      (* record extends.                                                   *)
      <3>9. CASE ~CmFull(r, c, k) /\ ~(k * B > n[r])
        <4>1. BlockKey(ver, c, Salt[r], rec[r], k) \in pubs \cup skipped
          BY <1>5, <3>3, <3>9 DEF RunI, FillI
        <4>2. /\ After[c] \in Nat /\ After[c] <= 1
              /\ rec[r] \in Seq(Vocab) /\ CmR2(r) \in Seq(Vocab)
              /\ n[r] < Len(rec[r])
              /\ Len(rec[r]) <= Len(CmR2(r)) /\ Prefix(CmR2(r), Len(rec[r])) = rec[r]
          BY <1>3, <3>1, AfterProps DEF CmHeadFacts
        <4>3. k * B + After[c] <= Len(rec[r])
          BY <3>1, <3>9, <4>2
        <4>4. BlockKey(ver, c, Salt[r], rec[r], k) = BlockKey(ver, c, Salt[r], CmR2(r), k)
          BY <3>1, <4>2, <4>3, BlockKeyExtend
        <4>5. pubs \subseteq pubs' /\ skipped \subseteq skipped'
          BY <1>2
        <4> QED
          BY <3>6, <4>1, <4>4, <4>5
      <3> QED
        BY <3>7, <3>8a, <3>8b, <3>9
    <2>12. WinI(r)'
      <3> SUFFICES ASSUME NEW c \in Appended, NEW k \in Indices, tab'[r][c][k] # None
                   PROVE  Window[c] = 0 \/ k * B > n'[r] - Window[c]
        BY DEF WinI
      <3>1. /\ c \in Contexts /\ Window[c] \in Nat /\ k \in Nat /\ B \in Nat /\ k * B \in Int
            /\ CmM(r) \in Nat
        BY <1>3 DEF Appended, Indices, CmHeadFacts
      <3>2. CmNewTab(r, adopted, c, k) # None /\ CmNewTab(r, adopted, c, k) \in Cell
        <4>1. tab'[r][c][k] = CmNewTab(r, adopted, c, k)
          BY <2>0, CommitCell
        <4>2. tab'[r][c][k] \in Cell
          BY <1>T, <3>1 DEF TypeInv
        <4> QED
          BY <4>1, <4>2
      <3>3. ~CmPassed(r, c, k)
        <4>1. CASE CmNewTab(r, adopted, c, k) = Own
          <5>1. tab[r][c][k] = Own /\ ~CmDropped(r, c, k)
            BY <4>1, NewTabCases
          <5> QED
            BY <5>1 DEF CmDropped
        <4>2. CASE IsRef(CmNewTab(r, adopted, c, k))
          <5>1. CmFull(r, c, k) \/ ~CmPassed(r, c, k)
            BY <4>2, NewTabCases
          <5> QED
            BY <5>1 DEF CmFull
        <4> QED
          BY <3>2, <4>1, <4>2, CellProps
      <3>4. CmPassed(r, c, k) <=> (Window[c] > 0 /\ k * B <= CmM(r) - Window[c])
        BY <3>1, CmPassedEq
      <3> QED
        BY <2>0, <3>1, <3>3, <3>4
    <2> QED
      BY <2>0, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11, <2>12
         DEF RInv, RunI
  (* Every other request keeps its part. *)
  <1>O. \A x \in Requests \ {r} : RInv(x)'
    <2>1. \A x \in Requests \ {r} :
            /\ phase'[x] = phase[x] /\ rec'[x] = rec[x] /\ n'[x] = n[x] /\ grp'[x] = grp[x]
            /\ tab'[x] = tab[x] /\ live'[x] = live[x] /\ pval'[x] = pval[x]
            /\ lval'[x] = lval[x] /\ steps'[x] = steps[x]
      BY <1>0, <1>1, <1>2 DEF TypeInv
    <2>2. ver' = ver /\ shared \subseteq shared' /\ pubs \subseteq pubs' /\ skipped \subseteq skipped'
      BY <1>1, <1>2
    <2> QED
      BY <2>1, <2>2, OthersFrame
  <1> QED
    <2>1. RInv(r)'
      BY <1>D, <1>N
    <2>2. \A x \in Requests : RInv(x)'
      BY <2>1, <1>O
    <2> QED
      BY <1>T, <1>C, <2>2, RInvIndInvPrime

=============================================================================
