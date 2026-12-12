------------------------------ MODULE KvCrossP4 -------------------------------
(***************************************************************************)
(* The first conjunct of P4's CrossingFinality of the design model: a      *)
(* crossing that waits comes due. Proved from the inductive invariant      *)
(* (KvStep's Spec => []IndInv), CopyFinality and the second conjunct of    *)
(* CrossingFinality (KvCopyP4, KvProofP4), and the fairness of LiveSpec    *)
(* (KvFinality): strong fairness of ReplicateDue per crossing's name.      *)
(*                                                                         *)
(* A crossing is one record of deferred per name (CrossAux keeps its       *)
(* group the owner's and its stamps launched ones), so ReplicateDue of it  *)
(* leaves none of that name. Strong fairness takes it once it is enabled   *)
(* again and again, which the crossing passes in two stages:              *)
(*   - its stamps are reached: the batches it waits for end, by the        *)
(*     measure over the batches in flight and those still to be launched   *)
(*     (weak fairness of EndBatch);                                        *)
(*   - nothing else fills its memory with its block. At most one copy (a   *)
(*     load) or one crossing's task fills a memory with a block            *)
(*     (CopiesOk, CrossingsOk); it ends (CopyFinality, the crossings'      *)
(*     tasks ending). A new crossing's task of the block into that memory  *)
(*     starts only when nothing fills it, and then this crossing is        *)
(*     enabled; a new load takes a copy the pool may still create. So the  *)
(*     copies still to be created fall, by the lattice rule on the         *)
(*     natural numbers, until nothing fills the memory: ReplicateDue is    *)
(*     enabled.                                                            *)
(* The pool does every due work at the end of each input it handles        *)
(* (BufferPool::settle, core/src/buffer_pool/mod.rs:16945), a crossing     *)
(* that waits for a fill first among its group's, so a crossing enabled    *)
(* again and again comes due: the strong fairness KvFinality states.      *)
(***************************************************************************)
EXTENDS KvCopyP4

(* What the proof keeps beside IndInv and CopyAux: a crossing that waits   *)
(* is a record of its fields alone, of the group its owner is attached to, *)
(* with no key, copy or outcome, and its stamps are ones its groups        *)
(* launched.                                                               *)
CrossAux ==
    \A d \in deferred :
        d.kind = "replicate" =>
            /\ d = [kind |-> "replicate", units |-> d.units, after |-> d.after, o |-> d.o,
                    p |-> d.p, k |-> NONE, c |-> 0, ok |-> FALSE, g |-> ogroup[d.o], to |-> d.to]
            /\ \A g \in Groups : d.after[g] <= launched[g]

(* A step keeps every crossing's task it finds.                            *)
CrossTasksKept == \A x \in tasks' : x.kind = "replicate" => x \in tasks

CrossKeeps == CrossAux' /\ CrossTasksKept

CrossInv == Inv /\ CrossAux

(* The crossing named n waits; its coming due, the action fair per name.   *)
Deferring(n) == \E d \in deferred : DeferredAs(d, n)
CrossDue(n) == (\E d \in deferred : DeferredAs(d, n) /\ ReplicateDue(d)) /\ UNCHANGED rare

(* The memory the crossing named n fills with its block, and what else     *)
(* fills that memory with the block: a copy, or a crossing's task.         *)
Into(n) == LiesIn(n[4], n[3])
FillsCopy(n, c) == c.fill /\ c.write = n[4] /\ LiesIn(c.write, c.g) = Into(n)
FillsTask(n, t) == t.kind = "replicate" /\ LiesIn(n[4], t.to) = Into(n) /\ n[4] \in t.writes
Filled(n) == (\E c \in copies : FillsCopy(n, c)) \/ (\E t \in tasks : FillsTask(n, t))

(* A step adds no crossing that waits.                                     *)
ReplicatesKept == \A d \in deferred' : d.kind = "replicate" => d \in deferred

-----------------------------------------------------------------------------
(* CrossAux is kept by every step, and a crossing's task is new only in a  *)
(* step of ReplicateDue.                                                   *)

(* A step that adds no crossing, keeps the group of each crossing's owner  *)
(* and launches no fewer batches keeps CrossAux.                           *)
LEMMA CrossFrame ==
  ASSUME CrossAux, ReplicatesKept,
         \A d \in deferred : d.kind = "replicate" => ogroup'[d.o] = ogroup[d.o],
         \A d \in deferred : d.kind = "replicate" => \A g \in Groups : d.after[g] <= launched'[g],
         CrossTasksKept
  PROVE  CrossKeeps
<1>1. CrossAux'
  <2> SUFFICES ASSUME NEW d \in deferred', d.kind = "replicate"
               PROVE  /\ d = [kind |-> "replicate", units |-> d.units, after |-> d.after, o |-> d.o,
                              p |-> d.p, k |-> NONE, c |-> 0, ok |-> FALSE, g |-> ogroup'[d.o],
                              to |-> d.to]
                      /\ \A g \in Groups : d.after[g] <= launched'[g]
    BY DEF CrossAux
  <2>1. d \in deferred
    BY DEF ReplicatesKept
  <2>2. d = [kind |-> "replicate", units |-> d.units, after |-> d.after, o |-> d.o,
             p |-> d.p, k |-> NONE, c |-> 0, ok |-> FALSE, g |-> ogroup[d.o], to |-> d.to]
    BY <2>1 DEF CrossAux
  <2>3. ogroup'[d.o] = ogroup[d.o]
    BY <2>1
  <2> QED
    BY <2>1, <2>2, <2>3
<1> QED
  BY <1>1 DEF CrossKeeps

(* A release adds at most a release that waits, never a crossing.          *)
LEMMA ReleaseReplicates ==
  ASSUME NEW units, NEW after, NEW tbl, NEW slt, NEW tsk, NEW cps,
         ReleaseUnits(units, after, tbl, slt, tsk, cps)
  PROVE  ReplicatesKept
BY DEF ReleaseUnits, ReplicatesKept

LEMMA CrossServing ==
  ASSUME IndInv, CrossAux, Serving
  PROVE  CrossAux' /\ (CrossTasksKept \/ \E d \in deferred : ReplicateDue(d))
<1>0. /\ On("R1") /\ On("R3") /\ On("R5") /\ On("R9")
      /\ "H1" \notin Hazards /\ "H5" \notin Hazards /\ "H14" \notin Hazards
  BY Design DEF On, AllRules
<1>1. \A d \in deferred : d.kind = "replicate" => ostate[d.o] # "new"
  BY DEF IndInv, CrossingsOk
<1>2. \A r \in requests : \A g \in Groups : r.after[g] <= launched[g]
  BY DEF IndInv, RequestsOk
<1>3. launched \in [Groups -> 0 .. MaxBatch]
  BY DEF IndInv, TypeInv, TypeOK
<1>4. \A t \in tasks :
        t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
             expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
             units |-> t.units, writes |-> t.writes, places |-> t.places]
  BY TaskShapes
\* Attach gives a new owner its group; a crossing's owner is not new.
<1>5. ASSUME NEW o \in Owners, NEW g \in Groups, Attach(o, g) PROVE CrossKeeps
  <2>1. /\ ostate[o] = "new" /\ ogroup' = [ogroup EXCEPT ![o] = g]
        /\ deferred' = deferred /\ tasks' = tasks /\ launched' = launched
    BY <1>0, <1>5 DEF Attach
  <2>2. ogroup \in [Owners -> Groups \cup {NONE}]
    BY DEF IndInv, TypeInv, TypeOK
  <2>3. \A d \in deferred : d.kind = "replicate" => d.o \in Owners /\ ostate[d.o] # "new"
    BY DEF IndInv, CrossingsOk
  <2>4. \A d \in deferred : d.kind = "replicate" => ogroup'[d.o] = ogroup[d.o]
    BY <2>1, <2>2, <2>3
  <2>5. \A d \in deferred : d.kind = "replicate" => \A x \in Groups : d.after[x] <= launched'[x]
    BY <2>1 DEF CrossAux
  <2>6. ReplicatesKept /\ CrossTasksKept
    BY <2>1 DEF ReplicatesKept, CrossTasksKept
  <2> QED
    BY <2>4, <2>5, <2>6, CrossFrame
<1>6. \A o \in Owners, p \in Positions : Allocate(o, p) => CrossKeeps
  BY DEF Allocate, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>7. \A o \in Owners, p \in Positions, k \in Keys : Pin(o, p, k) => CrossKeeps
  BY DEF Pin, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>8. \A o \in Owners, p \in Positions, k \in Keys : Clone(o, p, k) => CrossKeeps
  BY DEF Clone, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>9. \A o \in Owners, p \in Positions, k \in Keys : Load(o, p, k) => CrossKeeps
  BY DEF Load, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>10. \A o \in Owners, k \in Keys : Save(o, k) => CrossKeeps
  BY DEF Save, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>11. \A o \in Owners, k \in Keys : Restore(o, k) => CrossKeeps
  BY DEF Restore, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>12. \A g \in Groups, k \in Keys : Store(g, k) => CrossKeeps
  BY DEF Store, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>13. \A k \in Keys : Evict(k) => CrossKeeps
  BY DEF Evict, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>14. \A k \in Keys : EvictHost(k) => CrossKeeps
  BY DEF EvictHost, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>15. Issue => CrossKeeps
  BY DEF Issue, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>16. \A g \in Groups, r \in requests : ExecStamp(g, r) => CrossKeeps
  BY DEF ExecStamp, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>17. \A h \in handoff : ExecMap(h) => CrossKeeps
  BY DEF ExecMap, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>18. \A h \in handoff : DropCompletion(h) => CrossKeeps
  BY DEF DropCompletion, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
\* Launch counts one more batch of its group: a stamp reached stays reached.
<1>19. ASSUME NEW g \in Groups, Launch(g) PROVE CrossKeeps
  <2>1. /\ deferred' = deferred /\ ogroup' = ogroup /\ tasks' = tasks
        /\ launched' = [launched EXCEPT ![g] = @ + 1]
    BY <1>19 DEF Launch
  <2>2. \A x \in Groups : launched'[x] = launched[x] \/ launched'[x] = launched[x] + 1
    BY <1>3, <2>1
  <2>3. ASSUME NEW d \in deferred, d.kind = "replicate", NEW x \in Groups
        PROVE  d.after[x] <= launched'[x]
    <3>1. d.after \in Stamps
      BY DEF IndInv, TypeInv
    <3>2. d.after[x] \in Nat
      BY <3>1, Sizes DEF Stamps
    <3>3. launched[x] \in Nat
      BY <1>3, Sizes
    <3>4. d.after[x] <= launched[x]
      BY <2>3 DEF CrossAux
    <3> QED
      BY <2>2, <3>2, <3>3, <3>4
  <2>4. \A d \in deferred : d.kind = "replicate" => ogroup'[d.o] = ogroup[d.o]
    BY <2>1
  <2>5. ReplicatesKept /\ CrossTasksKept
    BY <2>1 DEF ReplicatesKept, CrossTasksKept
  <2> QED
    BY <2>3, <2>4, <2>5, CrossFrame
<1>20. \A b \in inflight : EndBatch(b) => CrossKeeps
  BY DEF EndBatch, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>21. \A c \in copies, ok \in BOOLEAN : ExecFinish(c, ok) => CrossKeeps
  BY DEF ExecFinish, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
\* A release or a detach adds at most a release that waits (ReleaseUnits) and
\* keeps every group of an owner and every batch count; a detach keeps the
\* tasks its owner's crossings run (R9, no hazard H1 or H5).
<1>22. ASSUME NEW r \in requests, TakeRelease(r) PROVE CrossKeeps
  <2>1. ogroup' = ogroup /\ tasks' = tasks /\ launched' = launched
    BY <1>22 DEF TakeRelease, pool
  <2>2. \/ deferred' = deferred
        \/ \E units, after, tbl, slt : ReleaseUnits(units, after, tbl, slt, tasks, copies)
    BY <1>22 DEF TakeRelease, pool
  <2>3. ReplicatesKept
    BY <2>2, ReleaseReplicates DEF ReplicatesKept
  <2>4. /\ \A d \in deferred : d.kind = "replicate" => ogroup'[d.o] = ogroup[d.o]
        /\ \A d \in deferred : d.kind = "replicate" => \A x \in Groups : d.after[x] <= launched'[x]
    BY <2>1 DEF CrossAux
  <2>5. CrossTasksKept
    BY <2>1 DEF CrossTasksKept
  <2> QED
    BY <2>3, <2>4, <2>5, CrossFrame
<1>23. ASSUME NEW r \in requests, TakeDetach(r) PROVE CrossKeeps
  <2>1. ogroup' = ogroup /\ launched' = launched
    BY <1>23 DEF TakeDetach, pool
  <2>2. \/ deferred' = deferred
        \/ \E units, after, tbl, slt, tsk, cps : ReleaseUnits(units, after, tbl, slt, tsk, cps)
    BY <1>23 DEF TakeDetach, pool
  <2>3. ReplicatesKept
    BY <2>2, ReleaseReplicates DEF ReplicatesKept
  <2>4. tasks' = tasks \/ tasks' \subseteq tasks
    BY <1>0, <1>23 DEF TakeDetach, pool
  <2>5. CrossTasksKept
    BY <2>4 DEF CrossTasksKept
  <2>6. /\ \A d \in deferred : d.kind = "replicate" => ogroup'[d.o] = ogroup[d.o]
        /\ \A d \in deferred : d.kind = "replicate" => \A x \in Groups : d.after[x] <= launched'[x]
    BY <2>1 DEF CrossAux
  <2> QED
    BY <2>3, <2>5, <2>6, CrossFrame
<1>24. \A r \in requests : TakeCommit(r) => CrossKeeps
  BY DEF TakeCommit, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>25. \A r \in requests : TakeFinish(r) => CrossKeeps
  BY DEF TakeFinish, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>26. \A r \in requests : TakeLend(r) => CrossKeeps
  BY DEF TakeLend, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>27. \A r \in requests : TakeReplicate(r) => CrossKeeps
  BY <1>2 DEF TakeReplicate, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>28. \A d \in deferred : ReleaseDue(d) => CrossKeeps
  BY DEF ReleaseDue, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>29. \A d \in deferred : CommitDue(d) => CrossKeeps
  BY DEF CommitDue, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
\* The end of a copy keeps every crossing's task; a swap copy that lands
\* changes its owner's lend alone.
<1>30. ASSUME NEW d \in deferred, FinishDue(d) PROVE CrossKeeps
  <2>1. UNCHANGED <<ogroup, launched>> /\ deferred' \subseteq deferred
    BY <1>30 DEF FinishDue
  <2>2. \A x \in tasks' : x.kind = "replicate" => x \in tasks
    <3>1. PICK c \in copies : c.id = d.c /\ (tasks' = tasks \/ tasks' = LandTasks(c))
      BY <1>30, FinishTasks
    <3>2. \A x \in LandTasks(c) : \E t \in tasks : x.kind = t.kind /\ (x.kind # "lend" => x = t)
      BY LandShapes
    <3> QED
      BY <3>1, <3>2
  <2>3. ReplicatesKept
    BY <2>1 DEF ReplicatesKept
  <2>4. /\ \A x \in deferred : x.kind = "replicate" => ogroup'[x.o] = ogroup[x.o]
        /\ \A x \in deferred : x.kind = "replicate" => \A g \in Groups : x.after[g] <= launched'[g]
    BY <2>1 DEF CrossAux
  <2> QED
    BY <2>2, <2>3, <2>4, CrossFrame DEF CrossTasksKept
<1>31. \A d \in deferred : LendDue(d) => CrossKeeps
  BY DEF LendDue, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
<1>32. \A d \in deferred : ReplicateDue(d) => CrossAux'
  BY DEF ReplicateDue, CrossAux, pool, plane
<1>33. \A o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {NONE} : Import(o, ps, l) => CrossKeeps
  BY DEF Import, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
<1>34. \A o \in Owners : Borrow(o) => CrossKeeps
  BY DEF Borrow, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
<1>35. \A t \in tasks : GiveBack(t) => CrossKeeps
  BY DEF GiveBack, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>36. \A t \in tasks : ReleaseBorrow(t) => CrossKeeps
  BY DEF ReleaseBorrow, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>37. \A t \in tasks : BorrowerGone(t) => CrossKeeps
  BY <1>4 DEF BorrowerGone, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
<1>38. \A t \in tasks : Revoked(t) => CrossKeeps
  BY <1>4 DEF Revoked, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>39. \A t \in tasks : ImportLost(t) => CrossKeeps
  BY <1>4 DEF ImportLost, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
<1>40. \A t \in tasks : LostEnd(t) => CrossKeeps
  BY DEF LostEnd, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>41. \A t \in tasks, ok \in BOOLEAN : ImportEnd(t, ok) => CrossKeeps
  BY DEF ImportEnd, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>42. \A t \in tasks, ok \in BOOLEAN : ReplicateEnd(t, ok) => CrossKeeps
  BY DEF ReplicateEnd, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>43. \A g \in Groups, o \in Owners, p \in Positions : MapEarly(g, o, p) => CrossKeeps
  BY DEF MapEarly, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>44. \A e \in Epochs : CommitUpdate(e) => CrossKeeps
  BY DEF CommitUpdate, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>45. \A e \in Epochs : Rollback(e) => CrossKeeps
  BY DEF Rollback, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>46. \A u \in AllUnits : Shrink(u) => CrossKeeps
  BY DEF Shrink, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>47. \A u \in AllUnits : Grow(u) => CrossKeeps
  BY DEF Grow, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>48. \A o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {NONE} : Follow(o, ps, l) => CrossKeeps
  BY DEF Follow, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
\* A swap asks for copies and changes nothing a crossing names.
<1>49. \A o \in Owners : SwapOut(o) => CrossKeeps
  BY DEF SwapOut, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
\* A transfer keeps the deferred work, every owner's group and the batches,
\* and replaces the owner's lend by a borrow.
<1>50. ASSUME NEW o \in Owners, NEW e \in Epochs, Transfer(o, e) PROVE CrossKeeps
  <2> DEFINE t == CHOOSE x \in tasks : x.kind = "lend" /\ x.o = o
             b == [Task("borrow", NONE, NONE)
                     EXCEPT !.o = o, !.to = e, !.units = t.units, !.places = t.places]
  <2>1. "H18" \notin Hazards
    BY Design
  <2>2. /\ tasks' = (tasks \ {t}) \cup {b}
        /\ UNCHANGED <<ogroup, deferred, launched>>
    BY <1>50, <2>1 DEF Transfer, plane
  <2>3. b.kind = "borrow"
    BY DEF Task
  <2> QED
    BY <2>2, <2>3 DEF CrossKeeps, CrossAux, CrossTasksKept
\* An import from a transfer's borrow adds an import.
<1>51. \A o, l \in Owners, ps \in SUBSET Positions : TransferImport(o, ps, l) => CrossKeeps
  BY DEF TransferImport, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
\* A take with no hazard keeps the tasks, the deferred work and the groups.
<1>52. ASSUME NEW o \in Owners, NEW l \in Owners, NEW ps \in SUBSET Positions, Take(o, l, ps)
       PROVE  CrossKeeps
  <2>1. "H20" \notin Hazards
    BY Design
  <2>2. UNCHANGED <<tasks, ogroup, deferred, launched>>
    BY <1>52, <2>1 DEF Take
  <2> QED
    BY <2>2 DEF CrossKeeps, CrossAux, CrossTasksKept
\* A zero-copy return is a step of GiveBack or of ReleaseBorrow.
<1>53. \A o, l \in Owners : ImportReturn(o, l) => CrossKeeps
  BY <1>35, <1>36 DEF ImportReturn
<1> QED
  BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17,
     <1>18, <1>19, <1>20, <1>21, <1>22, <1>23, <1>24, <1>25, <1>26, <1>27, <1>28, <1>29, <1>30,
     <1>31, <1>32, <1>33, <1>34, <1>35, <1>36, <1>37, <1>38, <1>39, <1>40, <1>41, <1>42, <1>43,
     <1>44, <1>45, <1>46, <1>47, <1>48, <1>49, <1>50, <1>51, <1>52, <1>53
  DEF Serving, CrossKeeps

LEMMA CrossStep ==
  ASSUME IndInv, CrossAux, [Next]_vars
  PROVE  CrossAux' /\ (CrossTasksKept \/ \E d \in deferred : ReplicateDue(d))
<1>1. \A t \in tasks :
        t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
             expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
             units |-> t.units, writes |-> t.writes, places |-> t.places]
  BY TaskShapes
<1>2. CASE Serving /\ UNCHANGED rare
  BY <1>2, CrossServing
<1>3. ASSUME NEW k \in Keys, NEW g \in Groups, Prefetch(k, g) PROVE CrossKeeps
  BY <1>3 DEF Prefetch, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
<1>4. ASSUME NEW k \in Keys, StoreRemote(k) PROVE CrossKeeps
  BY <1>4 DEF StoreRemote, CrossKeeps, CrossAux, CrossTasksKept, Task, pool, plane
<1>5. ASSUME NEW t \in tasks, Deadline(t) PROVE CrossKeeps
  BY <1>1, <1>5 DEF Deadline, TierTasks, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>6. ASSUME NEW t \in tasks, NEW ok \in BOOLEAN, PrefetchEnd(t, ok) \/ PutEnd(t, ok) PROVE CrossKeeps
  BY <1>6 DEF PrefetchEnd, PutEnd, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>7. ASSUME NEW e \in Epochs, Lose(e) PROVE CrossKeeps
  BY <1>7 DEF Lose, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>8. ASSUME NEW k \in Keys, EvictNot(k) \/ StoreOffered(k) PROVE CrossKeeps
  BY <1>8 DEF EvictNot, StoreOffered, CrossKeeps, CrossAux, CrossTasksKept, pool, plane
<1>9. CASE UNCHANGED vars
  BY <1>9 DEF CrossAux, CrossTasksKept, vars, pool, plane
<1> QED
  BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF Next, CrossKeeps

THEOREM CrossInvariant == Spec => []CrossInv
<1>1. Init => CrossAux
  BY DEF Init, CrossAux
<1>2. IndInv /\ CrossAux /\ [Next]_vars => CrossAux'
  BY CrossStep
<1>3. Spec => [](IndInv /\ CopyAux)
  BY CopyInvariant
<1> QED
  BY <1>1, <1>2, <1>3, PTL DEF Spec, CrossInv, Inv

LEMMA CrossNext ==
  ASSUME CrossInv, [Next]_vars
  PROVE  CrossInv'
<1>1. Inv'
  BY InvNext DEF CrossInv
<1>2. CrossAux'
  BY CrossStep DEF CrossInv, Inv
<1> QED
  BY <1>1, <1>2 DEF CrossInv

-----------------------------------------------------------------------------
(* What a name states, and one crossing per name.                          *)

LEMMA NameParts ==
  ASSUME NEW n \in CrossingNames
  PROVE  /\ n[1] \in Owners /\ n[2] \in Positions /\ n[3] \in Groups /\ n[4] \in Units
         /\ n[5] \in [Groups -> 0 .. MaxBatch] /\ n[5] \in [Groups -> Nat] /\ Crosses
<1>1. Crosses
  BY DEF CrossingNames
<1>2. n \in Owners \X Positions \X ReadingGroups \X Units \X [Groups -> 0 .. MaxBatch]
  BY <1>1 DEF CrossingNames
<1>3. ReadingGroups \subseteq Groups
  BY Sizes DEF ReadingGroups
<1>4. [Groups -> 0 .. MaxBatch] \subseteq [Groups -> Nat]
  BY Sizes
<1> QED
  BY <1>1, <1>2, <1>3, <1>4

LEMMA CrossOnce ==
  ASSUME CrossInv, NEW n, NEW d \in deferred, NEW e \in deferred, DeferredAs(d, n), DeferredAs(e, n)
  PROVE  d = e
<1>1. d = [kind |-> "replicate", units |-> {n[4]}, after |-> n[5], o |-> n[1],
           p |-> n[2], k |-> NONE, c |-> 0, ok |-> FALSE, g |-> ogroup[n[1]], to |-> n[3]]
  BY DEF CrossInv, CrossAux, DeferredAs
<1>2. e = [kind |-> "replicate", units |-> {n[4]}, after |-> n[5], o |-> n[1],
           p |-> n[2], k |-> NONE, c |-> 0, ok |-> FALSE, g |-> ogroup[n[1]], to |-> n[3]]
  BY DEF CrossInv, CrossAux, DeferredAs
<1> QED
  BY <1>1, <1>2

(* Its coming due leaves no crossing of its name.                          *)
LEMMA CrossGone ==
  ASSUME CrossInv, NEW n, <<CrossDue(n)>>_vars
  PROVE  ~Deferring(n)'
<1>1. PICK d \in deferred : DeferredAs(d, n) /\ ReplicateDue(d)
  BY DEF CrossDue
<1>2. deferred' = deferred \ {d}
  BY <1>1 DEF ReplicateDue
<1>3. \A e \in deferred : DeferredAs(e, n) => e = d
  BY <1>1, CrossOnce
<1> QED
  BY <1>2, <1>3 DEF Deferring

(* The stamps of a crossing that waits are ones its groups launched.       *)
LEMMA CrossBounded ==
  ASSUME CrossInv, NEW n \in CrossingNames, Deferring(n)
  PROVE  Bounded(n[5])
<1>1. PICK d \in deferred : DeferredAs(d, n)
  BY DEF Deferring
<1> QED
  BY <1>1 DEF CrossInv, CrossAux, DeferredAs, Bounded

-----------------------------------------------------------------------------
(* What fills the crossing's memory with its block: one copy, a load, or   *)
(* one crossing's task; and not both.                                      *)

LEMMA FillOnce ==
  ASSUME Inv, NEW n \in CrossingNames
  PROVE  /\ \A c, x \in copies : FillsCopy(n, c) /\ FillsCopy(n, x) => c = x
         /\ \A t, x \in tasks : FillsTask(n, t) /\ FillsTask(n, x) => t = x
         /\ \A c \in copies, t \in tasks : ~(FillsCopy(n, c) /\ FillsTask(n, t))
<1>1. n[4] \in Units
  BY NameParts
<1>2. \A c \in copies : FillsCopy(n, c) => c.kind = "load"
  <2> SUFFICES ASSUME NEW c \in copies, FillsCopy(n, c) PROVE c.kind = "load"
    OBVIOUS
  <2>1. c.kind \in {"load", "store", "restore"}
    BY DEF Inv, CopyAux, FillsCopy
  <2>2. c.kind = "restore" => c.write \in Slots
    BY DEF Inv, IndInv, CopiesOk, FillsCopy
  <2>3. c.kind = "store" => c.write \in HostUnits
    BY DEF Inv, IndInv, CopiesOk, FillsCopy
  <2> QED
    BY <1>1, <2>1, <2>2, <2>3, Sizes DEF FillsCopy
<1>3. ASSUME NEW c \in copies, NEW x \in copies, FillsCopy(n, c), FillsCopy(n, x) PROVE c = x
  <2>1. c.kind = "load"
    BY <1>2, <1>3
  <2>2. \A y \in copies : (y.write = c.write /\ LiesIn(y.write, y.g) = LiesIn(c.write, c.g)) => y = c
    BY <2>1, <1>3 DEF Inv, IndInv, CopiesOk, FillsCopy
  <2> QED
    BY <2>2, <1>3 DEF FillsCopy
<1>4. ASSUME NEW t \in tasks, NEW x \in tasks, FillsTask(n, t), FillsTask(n, x) PROVE t = x
  <2> SUFFICES ASSUME x # t PROVE FALSE
    OBVIOUS
  <2>1. \A y \in tasks : \A u \in t.writes :
          (y.kind = "replicate" /\ y # t /\ LiesIn(u, y.to) = LiesIn(u, t.to)) => u \notin y.writes
    BY <1>4 DEF Inv, IndInv, CrossingsOk, FillsTask
  <2> QED
    BY <1>4, <2>1 DEF FillsTask
<1>5. ASSUME NEW c \in copies, NEW t \in tasks, FillsCopy(n, c), FillsTask(n, t) PROVE FALSE
  <2>1. c.kind = "load"
    BY <1>2, <1>5
  <2>2. \A y \in copies :
          (y.fill /\ y.kind = "load" /\ LiesIn(y.write, y.g) = LiesIn(y.write, t.to)) =>
              y.write \notin t.writes
    BY <1>5 DEF Inv, IndInv, CrossingsOk, FillsTask
  <2> QED
    BY <1>5, <2>1, <2>2 DEF FillsCopy, FillsTask
<1> QED
  BY <1>3, <1>4, <1>5

(* A step keeps each copy's identity, fill, block and group, or asks for   *)
(* copies: one, or one per position of a lend that a swap moves.          *)
LEMMA CopyIds ==
  ASSUME IndInv, [Next]_vars
  PROVE  \/ ncopy' \in (ncopy + 1) .. MaxCopies
         \/ /\ ncopy' = ncopy
            /\ \A x \in copies' : \E c \in copies :
                 c.id = x.id /\ c.fill = x.fill /\ c.write = x.write /\ c.g = x.g
<1>1. CopyMoves
  BY CopyNext
<1>2. \A c \in copies :
        c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
             read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
             seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
  BY CopyShape
<1> DEFINE Same == /\ ncopy' = ncopy
                   /\ \A x \in copies' : \E c \in copies :
                        c.id = x.id /\ c.fill = x.fill /\ c.write = x.write /\ c.g = x.g
<1>3. CASE CopyFrame
  BY <1>3 DEF CopyFrame
<1>4. CASE Create
  BY <1>4 DEF Create
<1>5. CASE \E r \in requests : TakeOther(r)
  BY <1>5 DEF TakeOther
<1>6. CASE Issue
  BY <1>6, IssueShape
<1>7. ASSUME NEW g \in Groups, NEW r \in requests, ExecStamp(g, r) PROVE Same
  <2>1. ncopy' = ncopy
    BY <1>7 DEF ExecStamp
  <2>2. ASSUME NEW x \in copies' PROVE \E c \in copies :
          c.id = x.id /\ c.fill = x.fill /\ c.write = x.write /\ c.g = x.g
    <3>1. CASE copies' = copies
      BY <3>1, <2>2
    <3>2. CASE copies' = {IF c.id = r.c THEN [c EXCEPT !.stopped = TRUE] ELSE c : c \in copies}
      <4>1. PICK c \in copies : x = IF c.id = r.c THEN [c EXCEPT !.stopped = TRUE] ELSE c
        BY <3>2, <2>2
      <4>2. [c EXCEPT !.stopped = TRUE].id = c.id /\ [c EXCEPT !.stopped = TRUE].fill = c.fill
            /\ [c EXCEPT !.stopped = TRUE].write = c.write /\ [c EXCEPT !.stopped = TRUE].g = c.g
        BY <1>2
      <4> QED
        BY <4>1, <4>2
    <3> QED
      BY <1>7, <3>1, <3>2 DEF ExecStamp
  <2> QED
    BY <2>1, <2>2
<1>8. ASSUME NEW g \in Groups, Launch(g) PROVE Same
  <2>1. ncopy' = ncopy
    BY <1>8 DEF Launch
  <2>2. ASSUME NEW x \in copies' PROVE \E c \in copies :
          c.id = x.id /\ c.fill = x.fill /\ c.write = x.write /\ c.g = x.g
    <3>1. PICK c \in copies :
            x = IF c \in {y \in copies : y.g = g /\ y.seq = 0 /\ ~y.stopped}
                THEN [c EXCEPT !.seq = launched[g] + 1] ELSE c
      BY <1>8, <2>2 DEF Launch
    <3>2. [c EXCEPT !.seq = launched[g] + 1].id = c.id /\ [c EXCEPT !.seq = launched[g] + 1].fill = c.fill
          /\ [c EXCEPT !.seq = launched[g] + 1].write = c.write /\ [c EXCEPT !.seq = launched[g] + 1].g = c.g
      BY <1>2
    <3> QED
      BY <3>1, <3>2
  <2> QED
    BY <2>1, <2>2
<1>9. ASSUME NEW b \in inflight, EndBatch(b) PROVE Same
  <2>1. copies' = copies /\ ncopy' = ncopy
    BY <1>9 DEF EndBatch, pool
  <2> QED
    BY <2>1
<1>10. ASSUME NEW c \in copies, NEW ok \in BOOLEAN, ExecFinish(c, ok) PROVE Same
  <2>1. ncopy' = ncopy /\ copies' = (copies \ {c}) \cup {[c EXCEPT !.done = TRUE]}
    BY <1>10 DEF ExecFinish
  <2>2. [c EXCEPT !.done = TRUE].id = c.id /\ [c EXCEPT !.done = TRUE].fill = c.fill
        /\ [c EXCEPT !.done = TRUE].write = c.write /\ [c EXCEPT !.done = TRUE].g = c.g
    BY <1>2
  <2> QED
    BY <2>1, <2>2
<1>11. ASSUME NEW r \in requests, TakeFinish(r) PROVE Same
  BY <1>11 DEF TakeFinish
<1>12. ASSUME NEW d \in deferred, FinishDue(d) PROVE Same
  BY <1>12, FinishShape
<1>13. ASSUME NEW e \in Epochs, Lose(e) PROVE Same
  BY <1>13 DEF Lose
<1> QED
  BY <1>1, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF CopyMoves

(* While the crossing's memory is filled, a step with no new copy adds     *)
(* nothing that fills it: a crossing's task of the block into that memory  *)
(* starts only while nothing fills it.                                     *)
LEMMA FillFrom ==
  ASSUME CrossInv, NEW n \in CrossingNames, Filled(n), [Next]_vars, ncopy' = ncopy
  PROVE  /\ \A x \in copies' : FillsCopy(n, x) => \E c \in copies : c.id = x.id /\ FillsCopy(n, c)
         /\ \A x \in tasks' : FillsTask(n, x) => x \in tasks
<1>1. ncopy \in Nat
  BY DEF CrossInv, Inv, IndInv, TypeInv, TypeOK
<1>2. \A x \in copies' : \E c \in copies :
        c.id = x.id /\ c.fill = x.fill /\ c.write = x.write /\ c.g = x.g
  BY <1>1, CopyIds DEF CrossInv, Inv
<1>3. \A x \in copies' : FillsCopy(n, x) => \E c \in copies : c.id = x.id /\ FillsCopy(n, c)
  BY <1>2 DEF FillsCopy
<1>4. CrossTasksKept \/ \E d \in deferred : ReplicateDue(d)
  BY CrossStep DEF CrossInv, Inv
<1>5. CASE \E d \in deferred : ReplicateDue(d)
  <2>1. PICK d \in deferred : ReplicateDue(d)
    BY <1>5
  <2> DEFINE u == CHOOSE y \in d.units : TRUE
  <2>2. /\ ~\E c \in copies : c.fill /\ c.write = u /\ LiesIn(c.write, c.g) = LiesIn(u, d.to)
        /\ ~\E t \in tasks :
             t.kind = "replicate" /\ LiesIn(u, t.to) = LiesIn(u, d.to) /\ u \in t.writes
    BY <2>1 DEF ReplicateDue
  <2>3. \A x \in tasks' \ tasks : x.to = d.to /\ x.writes = {u}
    BY <2>1 DEF ReplicateDue
  <2>4. ASSUME NEW x \in tasks', FillsTask(n, x), x \notin tasks PROVE FALSE
    <3>1. u = n[4] /\ LiesIn(n[4], d.to) = Into(n)
      BY <2>3, <2>4 DEF FillsTask
    <3>2. ~\E c \in copies : FillsCopy(n, c)
      BY <2>2, <3>1 DEF FillsCopy
    <3>3. ~\E t \in tasks : FillsTask(n, t)
      BY <2>2, <3>1 DEF FillsTask
    <3> QED
      BY <3>2, <3>3 DEF Filled
  <2> QED
    BY <1>3, <2>4
<1>6. CASE CrossTasksKept
  BY <1>3, <1>6 DEF CrossTasksKept, FillsTask
<1> QED
  BY <1>4, <1>5, <1>6

-----------------------------------------------------------------------------
(* The crossing comes due when its stamps are reached and nothing fills    *)
(* its memory with its block: a step of ReplicateDue that gives every      *)
(* variable its next value is enabled (ExpandENABLED) and is one of the    *)
(* fair action (ENABLEDaxioms).                                            *)

LEMMA CrossEnabled ==
  ASSUME CrossInv, NEW n, Deferring(n), Reached(n[5]), ~Filled(n)
  PROVE  ENABLED <<CrossDue(n)>>_vars
<1>0. On("R3") /\ On("R5")
  BY Design DEF On, AllRules
<1>1. PICK d \in deferred : DeferredAs(d, n)
  BY DEF Deferring
<1>2. d.kind = "replicate" /\ d.units = {n[4]} /\ d.after = n[5] /\ d.to = n[3]
  BY <1>1 DEF DeferredAs
<1>3. (CHOOSE y \in d.units : TRUE) = n[4]
  BY <1>2
<1>4. ~\E c \in copies : c.fill /\ c.write = n[4] /\ LiesIn(c.write, c.g) = LiesIn(n[4], d.to)
  BY <1>2 DEF Filled, FillsCopy, Into
<1>5. ~\E t \in tasks :
        t.kind = "replicate" /\ LiesIn(n[4], t.to) = LiesIn(n[4], d.to) /\ n[4] \in t.writes
  BY <1>2 DEF Filled, FillsTask, Into
<1> DEFINE u == n[4]
           held == ostate[d.o] = "live" /\ table[d.o][d.p].u = u
           there == On("R5") /\ LiesIn(u, d.to) \in valid[u]
           dfr == deferred \ {d}
           TK == [kind |-> "replicate", k |-> NONE, h |-> NONE,
                  expired |-> FALSE, p |-> d.p,
                  o |-> d.o, to |-> d.to, held |-> TRUE,
                  units |-> {u}, writes |-> {u}, places |-> {}]
           GONE == ReclaimedWith(d.units, table, oslot, cache, hcache, dfr, copies, tasks)
           hh == [g |-> d.to, o |-> d.o, p |-> d.p, u |-> u, w |-> FALSE]
           A1 == held /\ ~there
           A2 == held /\ there
           A3 == ~held
           GH == IF Eager THEN handoff ELSE handoff \cup {hh}
           GD == IF Eager
                 THEN IF \E r \in requests : Names(r, hh)
                      THEN dbt
                      ELSE [dbt EXCEPT ![hh.g][hh.o][hh.p] = [u |-> hh.u, w |-> hh.w]]
                 ELSE dbt
           W == /\ free' = IF A1 THEN free ELSE free \cup GONE
                /\ ostate' = ostate /\ ogroup' = ogroup /\ oslot' = oslot /\ table' = table
                /\ cache' = cache /\ hcache' = hcache /\ deferred' = dfr
                /\ copies' = copies /\ ncopy' = ncopy
                /\ tasks' = IF A1 THEN tasks \cup {TK} ELSE tasks
                /\ valid' = valid /\ vis' = vis /\ trial' = trial /\ member' = member
                /\ dbt' = IF A2 THEN GD ELSE dbt
                /\ launched' = launched /\ inflight' = inflight
                /\ handoff' = IF A2 THEN GH ELSE handoff
                /\ requests' = requests
                /\ alloc' = IF A1 THEN alloc ELSE Reset(alloc, GONE)
                /\ sharedKey' = IF A1 THEN sharedKey ELSE Reset(sharedKey, GONE)
                /\ remote' = remote /\ lost' = lost /\ bad' = bad
           Goal == ReplicateDue(d) /\ UNCHANGED rare
           Common == /\ d \in deferred /\ d.kind = "replicate" /\ Reached(d.after)
                     /\ (CHOOSE y \in d.units : TRUE) = u /\ On("R3") /\ On("R5")
                     /\ ~\E c \in copies : c.fill /\ c.write = u /\ LiesIn(c.write, c.g) = LiesIn(u, d.to)
                     /\ ~\E t \in tasks :
                          t.kind = "replicate" /\ LiesIn(u, t.to) = LiesIn(u, d.to) /\ u \in t.writes
<1>6. Common
  BY <1>0, <1>1, <1>2, <1>3, <1>4, <1>5
<1>7. W => Goal
  \* Each arm proves the implication itself: ENABLEDaxioms admits <1>7
  \* only if no primed formula is assumed on the way to it.
  <2>1. CASE A1
    BY <1>6, <2>1 DEF ReplicateDue, rare
  <2>2. CASE A2
    BY <1>6, <2>2 DEF ReplicateDue, Drop, DropWith, Give, rare
  <2>3. CASE A3
    BY <1>6, <2>3 DEF ReplicateDue, Drop, DropWith, rare
  <2> QED
    BY <2>1, <2>2, <2>3
<1>8. ENABLED W
  BY ExpandENABLED
<1>9. W \in BOOLEAN
  OBVIOUS
<1>10. Goal \in BOOLEAN
  BY DEF ReplicateDue
<1>11. (ENABLED W) => ENABLED Goal
  BY <1>7, <1>9, <1>10, ENABLEDaxioms
<1>12. Goal => <<CrossDue(n)>>_vars
  <2>1. ReplicateDue(d) => deferred' # deferred
    BY DEF ReplicateDue
  <2> QED
    BY <1>1, <2>1 DEF CrossDue, vars, pool
<1>13. <<CrossDue(n)>>_vars \in BOOLEAN
  OBVIOUS
<1>14. (ENABLED Goal) => ENABLED <<CrossDue(n)>>_vars
  BY <1>12, <1>10, <1>13, ENABLEDaxioms
<1> QED
  BY <1>8, <1>11, <1>14

-----------------------------------------------------------------------------
(* The fairness and invariants the stages use.                             *)

LEMMA CrossFair ==
  ASSUME NEW n \in CrossingNames
  PROVE  LiveSpec => /\ []CrossInv /\ [][Next]_vars
                     /\ SF_vars(CrossDue(n)) /\ WF_vars(EndAll)
<1>1. LiveSpec => []CrossInv
  BY CrossInvariant DEF LiveSpec
<1>2. LiveSpec => [][Next]_vars
  BY DEF LiveSpec, Spec
\* Fairness states it for every name; the instance for n is taken from the
\* quantified conjunct, its definition hidden.
<1>3. LiveSpec => SF_vars(CrossDue(n))
  <2>1. Fairness => \A m \in CrossingNames : SF_vars(CrossDue(m))
    BY DEF Fairness, CrossDue
  <2>2. (\A m \in CrossingNames : SF_vars(CrossDue(m))) => SF_vars(CrossDue(n))
    OBVIOUS
  <2> QED
    BY <2>1, <2>2 DEF LiveSpec
<1>4. LiveSpec => WF_vars(EndAll)
  BY DEF LiveSpec, Fairness, EndAll
<1> QED
  BY <1>1, <1>2, <1>3, <1>4

-----------------------------------------------------------------------------
(* Its stamps are reached: the batches it waits for end.                   *)

WaitDone(n) == ~Deferring(n) \/ (Deferring(n) /\ Reached(n[5]))
WaitBatch(n, k) == Deferring(n) /\ ~Reached(n[5]) /\ Mb = k
WaitGoal(n, k) == WaitDone(n) \/ \E m \in 0 .. (k - 1) : WaitBatch(n, m)

LEMMA WaitLower ==
  ASSUME NEW n \in CrossingNames, NEW k \in Nat, CrossInv, WaitBatch(n, k), [Next]_vars
  PROVE  /\ WaitBatch(n, k)' \/ WaitGoal(n, k)'
         /\ (\E b \in inflight : EndBatch(b)) => WaitGoal(n, k)'
<1>1. CrossInv'
  BY CrossNext
<1>2. Mb' \in Nat /\ Mb' <= Mb /\ ((\E b \in inflight : EndBatch(b)) => Mb' < Mb)
  BY <1>1, BatchStep DEF CrossInv, Inv
<1>3. Mb = k
  BY DEF WaitBatch
<1>4. CASE ~Deferring(n)' \/ Reached(n[5])'
  BY <1>4 DEF WaitGoal, WaitDone
<1>5. CASE Deferring(n)' /\ ~Reached(n[5])'
  \* WaitBatch(n, m)' for m the measure after the step: Mb' = k keeps
  \* WaitBatch(n, k), Mb' < k reaches the goal.
  <2>1. Mb' = k \/ Mb' \in 0 .. (k - 1)
    BY <1>2, <1>3
  <2>2. (\E b \in inflight : EndBatch(b)) => Mb' \in 0 .. (k - 1)
    BY <1>2, <1>3
  <2> QED
    BY <1>5, <2>1, <2>2 DEF WaitGoal, WaitBatch
<1> QED
  BY <1>4, <1>5

LEMMA WaitEnabled ==
  ASSUME NEW n \in CrossingNames, NEW k, CrossInv, WaitBatch(n, k)
  PROVE  ENABLED <<EndAll>>_vars
<1>1. Bounded(n[5])
  BY CrossBounded DEF WaitBatch
<1>2. PICK b \in inflight : ~(n[5][b.g] < b.seq)
  BY <1>1, ReachedIff DEF WaitBatch, CrossInv, Inv
<1>3. (EndBatch(b) /\ UNCHANGED rare) => <<EndAll>>_vars
  BY DEF EndBatch, EndAll, vars, plane
<1>4. (EndBatch(b) /\ UNCHANGED rare) \in BOOLEAN
  BY DEF EndBatch
<1>5. <<EndAll>>_vars \in BOOLEAN
  OBVIOUS
<1>6. ENABLED (EndBatch(b) /\ UNCHANGED rare)
  BY EnEnd
<1>7. (ENABLED (EndBatch(b) /\ UNCHANGED rare)) => ENABLED <<EndAll>>_vars
  BY <1>3, <1>4, <1>5, ENABLEDaxioms
<1> QED
  BY <1>6, <1>7

LEMMA WaitLeads ==
  ASSUME NEW n \in CrossingNames, NEW k \in Nat
  PROVE  LiveSpec => (WaitBatch(n, k) ~> WaitGoal(n, k))
<1>1. LiveSpec => []CrossInv /\ [][Next]_vars /\ WF_vars(EndAll)
  BY CrossFair
<1>2. CrossInv /\ WaitBatch(n, k) /\ [Next]_vars => WaitBatch(n, k)' \/ WaitGoal(n, k)'
  BY WaitLower
<1>3. CrossInv /\ WaitBatch(n, k) /\ <<Next /\ EndAll>>_vars => WaitGoal(n, k)'
  BY WaitLower DEF EndAll
<1>4. CrossInv /\ WaitBatch(n, k) => ENABLED <<EndAll>>_vars
  BY WaitEnabled
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

LEMMA WaitLattice ==
  ASSUME NEW n
  PROVE  (\A k \in Nat : WaitBatch(n, k) ~> (WaitDone(n) \/ \E m \in 0 .. (k - 1) : WaitBatch(n, m)))
           => \A k \in Nat : WaitBatch(n, k) ~> WaitDone(n)
<1> DEFINE H(k) == WaitBatch(n, k) ~> WaitDone(n)
           LT(k) == WaitBatch(n, k) ~> (WaitDone(n) \/ \E m \in 0 .. (k - 1) : WaitBatch(n, m))
<1>1. ASSUME NEW z \in Nat
      PROVE  (\A k \in Nat : LT(k)) => ((\A m \in 0 .. (z - 1) : H(m)) => H(z))
  <2>0. (\A k \in Nat : LT(k)) => LT(z)
    <3> HIDE DEF LT
    <3> QED
      OBVIOUS
  <2>1. (\A m \in 0 .. (z - 1) : WaitBatch(n, m) => <>WaitDone(n))
          <=> ((\E m \in 0 .. (z - 1) : WaitBatch(n, m)) => <>WaitDone(n))
    OBVIOUS
  <2>2. [](\A m \in 0 .. (z - 1) : WaitBatch(n, m) => <>WaitDone(n))
          <=> []((\E m \in 0 .. (z - 1) : WaitBatch(n, m)) => <>WaitDone(n))
    BY <2>1, PTL
  <2>3. (\A m \in 0 .. (z - 1) : [](WaitBatch(n, m) => <>WaitDone(n)))
          <=> [](\A m \in 0 .. (z - 1) : WaitBatch(n, m) => <>WaitDone(n))
    OBVIOUS
  <2> QED
    BY <2>0, <2>2, <2>3, PTL
<1> QED
  <2> HIDE DEF H
  <2>1. (\A k \in Nat : LT(k)) => \A k \in Nat : H(k)
    BY <1>1, GeneralNatInduction, IsaM("blast")
  <2> QED
    BY <2>1 DEF H

LEMMA WaitExists ==
  ASSUME NEW n
  PROVE  (\A k \in Nat : WaitBatch(n, k) ~> WaitDone(n)) => ((\E k \in Nat : WaitBatch(n, k)) ~> WaitDone(n))
<1>1. (\A k \in Nat : WaitBatch(n, k) => <>WaitDone(n))
        <=> ((\E k \in Nat : WaitBatch(n, k)) => <>WaitDone(n))
  OBVIOUS
<1>2. [](\A k \in Nat : WaitBatch(n, k) => <>WaitDone(n))
        <=> []((\E k \in Nat : WaitBatch(n, k)) => <>WaitDone(n))
  BY <1>1, PTL
<1>3. (\A k \in Nat : [](WaitBatch(n, k) => <>WaitDone(n)))
        <=> [](\A k \in Nat : WaitBatch(n, k) => <>WaitDone(n))
  OBVIOUS
<1> QED
  BY <1>2, <1>3, PTL

LEMMA WaitEnds ==
  ASSUME NEW n \in CrossingNames
  PROVE  LiveSpec => ((Deferring(n) /\ ~Reached(n[5])) ~> WaitDone(n))
<1> DEFINE LW(k) == WaitBatch(n, k) ~> WaitGoal(n, k)
<1>1. LiveSpec => \A k \in Nat : LW(k)
  <2>1. \A k \in Nat : LiveSpec => LW(k)
    BY WaitLeads
  <2> HIDE DEF LW
  <2> QED
    BY <2>1
<1>2. (\A k \in Nat : LW(k)) => \A k \in Nat : WaitBatch(n, k) ~> WaitDone(n)
  BY WaitLattice DEF WaitGoal
<1>3. (\A k \in Nat : WaitBatch(n, k) ~> WaitDone(n)) => ((\E k \in Nat : WaitBatch(n, k)) ~> WaitDone(n))
  BY WaitExists
<1>4. CrossInv /\ Deferring(n) /\ ~Reached(n[5]) => \E k \in Nat : WaitBatch(n, k)
  BY BatchFinite DEF WaitBatch, CrossInv, Inv
<1>5. LiveSpec => []CrossInv
  BY CrossFair
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, PTL

-----------------------------------------------------------------------------
(* Nothing fills its memory with its block. The copies the pool may still  *)
(* create bound how often something new fills it.                          *)

FillDone(n) == ~Deferring(n) \/ (Deferring(n) /\ Reached(n[5]) /\ ~Filled(n))
FillWait(n, j) == Deferring(n) /\ Reached(n[5]) /\ Filled(n) /\ ncopy + j = MaxCopies
FillGoal(n, j) == FillDone(n) \/ \E m \in 0 .. (j - 1) : FillWait(n, m)
FillCopy(n, j, i) == FillWait(n, j) /\ \E c \in copies : c.id = i /\ FillsCopy(n, c)
FillTask(n, j, m) == FillWait(n, j) /\ \E t \in tasks : TaskAs(t, m) /\ FillsTask(n, t)

(* A step keeps the copy or the task that fills the memory, or reaches the *)
(* goal: the crossing is gone, nothing fills the memory, or a new copy     *)
(* took one of those the pool may still create.                            *)
LEMMA FillStep ==
  ASSUME NEW n \in CrossingNames, NEW j \in Nat, CrossInv, FillWait(n, j), [Next]_vars
  PROVE  /\ \A i : FillCopy(n, j, i) => FillCopy(n, j, i)' \/ FillGoal(n, j)'
         /\ \A m : FillTask(n, j, m) => FillTask(n, j, m)' \/ FillGoal(n, j)'
<1>1. CrossInv'
  BY CrossNext
<1>2. Reached(n[5])'
  <2>1. Bounded(n[5])
    BY CrossBounded DEF FillWait
  <2>2. n[5] \in [Groups -> Nat]
    BY NameParts
  <2> QED
    BY <2>1, <2>2, ReachedKept DEF FillWait, CrossInv, Inv
<1>3. ncopy \in 0 .. MaxCopies /\ ncopy' \in 0 .. MaxCopies
  BY <1>1 DEF CrossInv, Inv, IndInv, TypeInv, TypeOK
<1>4. ncopy' \in (ncopy + 1) .. MaxCopies \/ ncopy' = ncopy
  BY CopyIds DEF CrossInv, Inv
<1>5. CASE ~Deferring(n)'
  BY <1>5 DEF FillGoal, FillDone
<1>6. CASE Deferring(n)' /\ ~Filled(n)'
  BY <1>2, <1>6 DEF FillGoal, FillDone
\* New copies took numbers the pool may still give: as many fewer remain.
<1>7. CASE Deferring(n)' /\ Filled(n)' /\ ncopy' \in (ncopy + 1) .. MaxCopies
  \* j2 is a constant of the step, as FillWait(n, j2)' primes the state alone.
  <2>1. PICK j2 \in 0 .. (j - 1) : ncopy' + j2 = MaxCopies
    <3>1. MaxCopies - ncopy' \in 0 .. (j - 1) /\ ncopy' + (MaxCopies - ncopy') = MaxCopies
      BY <1>3, <1>7, Sizes DEF FillWait
    <3> QED
      BY <3>1
  <2>2. FillWait(n, j2)'
    BY <1>2, <1>7, <2>1 DEF FillWait
  <2> QED
    BY <2>1, <2>2 DEF FillGoal
<1>8. CASE Deferring(n)' /\ Filled(n)' /\ ncopy' = ncopy
  <2>1. /\ \A x \in copies' : FillsCopy(n, x) => \E c \in copies : c.id = x.id /\ FillsCopy(n, c)
        /\ \A x \in tasks' : FillsTask(n, x) => x \in tasks
    BY <1>8, FillFrom DEF FillWait
  <2>2. /\ \A c, x \in copies : FillsCopy(n, c) /\ FillsCopy(n, x) => c = x
        /\ \A t, x \in tasks : FillsTask(n, t) /\ FillsTask(n, x) => t = x
        /\ \A c \in copies, t \in tasks : ~(FillsCopy(n, c) /\ FillsTask(n, t))
    BY FillOnce DEF CrossInv
  <2>3. FillWait(n, j)'
    BY <1>2, <1>8 DEF FillWait
  <2>4. ASSUME NEW i, FillCopy(n, j, i) PROVE FillCopy(n, j, i)'
    <3>1. PICK c \in copies : c.id = i /\ FillsCopy(n, c)
      BY <2>4 DEF FillCopy
    <3>2. CASE \E x \in copies' : FillsCopy(n, x)
      <4>1. PICK x \in copies' : FillsCopy(n, x)
        BY <3>2
      <4>2. PICK y \in copies : y.id = x.id /\ FillsCopy(n, y)
        BY <2>1, <4>1
      <4>3. y = c
        BY <2>2, <3>1, <4>2
      <4> QED
        BY <2>3, <3>1, <4>1, <4>2, <4>3 DEF FillCopy
    <3>3. CASE \E x \in tasks' : FillsTask(n, x)
      <4>1. PICK x \in tasks' : FillsTask(n, x)
        BY <3>3
      <4> QED
        BY <2>1, <2>2, <3>1, <4>1
    <3> QED
      BY <1>8, <3>2, <3>3 DEF Filled
  <2>5. ASSUME NEW m, FillTask(n, j, m) PROVE FillTask(n, j, m)'
    <3>1. PICK t \in tasks : TaskAs(t, m) /\ FillsTask(n, t)
      BY <2>5 DEF FillTask
    <3>2. CASE \E x \in tasks' : FillsTask(n, x)
      <4>1. PICK x \in tasks' : FillsTask(n, x)
        BY <3>2
      <4>2. x \in tasks
        BY <2>1, <4>1
      <4>3. x = t
        BY <2>2, <3>1, <4>1, <4>2
      <4> QED
        BY <2>3, <3>1, <4>1, <4>3 DEF FillTask
    <3>3. CASE \E x \in copies' : FillsCopy(n, x)
      <4>1. PICK x \in copies' : FillsCopy(n, x)
        BY <3>3
      <4>2. PICK y \in copies : y.id = x.id /\ FillsCopy(n, y)
        BY <2>1, <4>1
      <4> QED
        BY <2>2, <3>1, <4>2
    <3> QED
      BY <1>8, <3>2, <3>3 DEF Filled
  <2> QED
    BY <2>4, <2>5
<1> QED
  BY <1>4, <1>5, <1>6, <1>7, <1>8

LEMMA FillCopyLeads ==
  ASSUME NEW n \in CrossingNames, NEW j \in Nat, NEW i \in 1 .. MaxCopies
  PROVE  LiveSpec => (FillCopy(n, j, i) ~> FillGoal(n, j))
<1>1. LiveSpec => []CrossInv /\ [][Next]_vars
  BY CrossFair
<1>2. CrossInv /\ FillCopy(n, j, i) /\ [Next]_vars => FillCopy(n, j, i)' \/ FillGoal(n, j)'
  BY FillStep DEF FillCopy
<1>3. FillCopy(n, j, i) => Runs(i)
  BY DEF FillCopy, Runs
<1>4. LiveSpec => (Runs(i) ~> ~Runs(i))
  BY CopyEnds
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

(* The second conjunct of CrossingFinality (KvProofP4) for one task's     *)
(* name. The instance is taken with TaskLeads hidden: the provers then see *)
(* the leads-to of each name as one opaque formula of the name.            *)
TaskLeads(n) == Crossing(n) ~> ~Crossing(n)

LEMMA TaskLeadsFor ==
  ASSUME NEW m \in TaskNames
  PROVE  LiveSpec => TaskLeads(m)
<1>1. LiveSpec => \A n \in TaskNames : TaskLeads(n)
  BY CrossingTasksFinal DEF TaskLeads, Crossing
<1>2. (\A n \in TaskNames : TaskLeads(n)) => TaskLeads(m)
  OBVIOUS
<1> QED
  BY <1>1, <1>2

LEMMA FillTaskLeads ==
  ASSUME NEW n \in CrossingNames, NEW j \in Nat, NEW m \in TaskNames
  PROVE  LiveSpec => (FillTask(n, j, m) ~> FillGoal(n, j))
<1>1. LiveSpec => []CrossInv /\ [][Next]_vars
  BY CrossFair
<1>2. CrossInv /\ FillTask(n, j, m) /\ [Next]_vars => FillTask(n, j, m)' \/ FillGoal(n, j)'
  BY FillStep DEF FillTask
<1>3. FillTask(n, j, m) => Crossing(m)
  BY DEF FillTask, Crossing
<1>4. LiveSpec => (Crossing(m) ~> ~Crossing(m))
  BY TaskLeadsFor DEF TaskLeads
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

(* What fills the memory is a copy among those the pool created, or a      *)
(* crossing's task of a name.                                              *)
LEMMA FillParts ==
  ASSUME NEW n \in CrossingNames, NEW j, CrossInv, FillWait(n, j)
  PROVE  \/ \E i \in 1 .. MaxCopies : FillCopy(n, j, i)
         \/ \E m \in TaskNames : FillTask(n, j, m)
<1>1. n[4] \in Units /\ Crosses
  BY NameParts
<1>2. CASE \E c \in copies : FillsCopy(n, c)
  <2>1. PICK c \in copies : FillsCopy(n, c)
    BY <1>2
  <2>2. c.id \in 1 .. ncopy
    BY DEF CrossInv, Inv, IndInv, CopiesOk
  <2>3. ncopy \in 0 .. MaxCopies
    BY DEF CrossInv, Inv, IndInv, TypeInv, TypeOK
  <2>4. c.id \in 1 .. MaxCopies
    BY <2>2, <2>3, Sizes
  <2> QED
    BY <2>1, <2>4 DEF FillCopy
<1>3. CASE \E t \in tasks : FillsTask(n, t)
  <2>1. PICK t \in tasks : FillsTask(n, t)
    BY <1>3
  <2>2. /\ t.o \in Owners /\ t.p \in Positions /\ t.to \in ReadersOf(t.o)
        /\ \E u \in Units : t.units = {u} /\ t.writes = {u}
    BY <2>1 DEF CrossInv, Inv, IndInv, CrossingsOk, FillsTask
  <2>3. t.units = {n[4]}
    BY <2>1, <2>2 DEF FillsTask
  <2>4. t.to \in ReadingGroups
    <3>1. ogroup[t.o] \in Groups /\ t.to \in Readers[ogroup[t.o]]
      BY <2>2 DEF ReadersOf
    <3> QED
      BY <3>1 DEF ReadingGroups
  <2>5. <<t.o, t.p, t.to, n[4]>> \in TaskNames
    BY <1>1, <2>2, <2>4 DEF TaskNames
  <2>6. TaskAs(t, <<t.o, t.p, t.to, n[4]>>)
    BY <2>1, <2>3 DEF TaskAs, FillsTask
  <2> QED
    BY <2>1, <2>5, <2>6 DEF FillTask
<1> QED
  BY <1>2, <1>3 DEF FillWait, Filled

LEMMA FillCopyExists ==
  ASSUME NEW n, NEW j
  PROVE  (\A i \in 1 .. MaxCopies : FillCopy(n, j, i) ~> FillGoal(n, j))
           => ((\E i \in 1 .. MaxCopies : FillCopy(n, j, i)) ~> FillGoal(n, j))
<1>1. (\A i \in 1 .. MaxCopies : FillCopy(n, j, i) => <>FillGoal(n, j))
        <=> ((\E i \in 1 .. MaxCopies : FillCopy(n, j, i)) => <>FillGoal(n, j))
  OBVIOUS
<1>2. [](\A i \in 1 .. MaxCopies : FillCopy(n, j, i) => <>FillGoal(n, j))
        <=> []((\E i \in 1 .. MaxCopies : FillCopy(n, j, i)) => <>FillGoal(n, j))
  BY <1>1, PTL
<1>3. (\A i \in 1 .. MaxCopies : [](FillCopy(n, j, i) => <>FillGoal(n, j)))
        <=> [](\A i \in 1 .. MaxCopies : FillCopy(n, j, i) => <>FillGoal(n, j))
  OBVIOUS
<1> QED
  BY <1>2, <1>3, PTL

LEMMA FillTaskExists ==
  ASSUME NEW n, NEW j
  PROVE  (\A m \in TaskNames : FillTask(n, j, m) ~> FillGoal(n, j))
           => ((\E m \in TaskNames : FillTask(n, j, m)) ~> FillGoal(n, j))
<1>1. (\A m \in TaskNames : FillTask(n, j, m) => <>FillGoal(n, j))
        <=> ((\E m \in TaskNames : FillTask(n, j, m)) => <>FillGoal(n, j))
  OBVIOUS
<1>2. [](\A m \in TaskNames : FillTask(n, j, m) => <>FillGoal(n, j))
        <=> []((\E m \in TaskNames : FillTask(n, j, m)) => <>FillGoal(n, j))
  BY <1>1, PTL
<1>3. (\A m \in TaskNames : [](FillTask(n, j, m) => <>FillGoal(n, j)))
        <=> [](\A m \in TaskNames : FillTask(n, j, m) => <>FillGoal(n, j))
  OBVIOUS
<1> QED
  BY <1>2, <1>3, PTL

LEMMA FillLeads ==
  ASSUME NEW n \in CrossingNames, NEW j \in Nat
  PROVE  LiveSpec => (FillWait(n, j) ~> FillGoal(n, j))
<1> DEFINE LC(i) == FillCopy(n, j, i) ~> FillGoal(n, j)
           LK(m) == FillTask(n, j, m) ~> FillGoal(n, j)
<1>1. LiveSpec => \A i \in 1 .. MaxCopies : LC(i)
  <2>1. \A i \in 1 .. MaxCopies : LiveSpec => LC(i)
    BY FillCopyLeads
  <2> HIDE DEF LC
  <2> QED
    BY <2>1
<1>2. LiveSpec => \A m \in TaskNames : LK(m)
  <2>1. \A m \in TaskNames : LiveSpec => LK(m)
    BY FillTaskLeads
  <2> HIDE DEF LK
  <2> QED
    BY <2>1
<1>3. (\A i \in 1 .. MaxCopies : LC(i)) => ((\E i \in 1 .. MaxCopies : FillCopy(n, j, i)) ~> FillGoal(n, j))
  BY FillCopyExists
<1>4. (\A m \in TaskNames : LK(m)) => ((\E m \in TaskNames : FillTask(n, j, m)) ~> FillGoal(n, j))
  BY FillTaskExists
<1>5. CrossInv /\ FillWait(n, j)
        => (\E i \in 1 .. MaxCopies : FillCopy(n, j, i)) \/ (\E m \in TaskNames : FillTask(n, j, m))
  BY FillParts
<1>6. LiveSpec => []CrossInv
  BY CrossFair
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, PTL

LEMMA FillLattice ==
  ASSUME NEW n
  PROVE  (\A j \in Nat : FillWait(n, j) ~> (FillDone(n) \/ \E m \in 0 .. (j - 1) : FillWait(n, m)))
           => \A j \in Nat : FillWait(n, j) ~> FillDone(n)
<1> DEFINE H(j) == FillWait(n, j) ~> FillDone(n)
           LT(j) == FillWait(n, j) ~> (FillDone(n) \/ \E m \in 0 .. (j - 1) : FillWait(n, m))
<1>1. ASSUME NEW z \in Nat
      PROVE  (\A j \in Nat : LT(j)) => ((\A m \in 0 .. (z - 1) : H(m)) => H(z))
  <2>0. (\A j \in Nat : LT(j)) => LT(z)
    <3> HIDE DEF LT
    <3> QED
      OBVIOUS
  <2>1. (\A m \in 0 .. (z - 1) : FillWait(n, m) => <>FillDone(n))
          <=> ((\E m \in 0 .. (z - 1) : FillWait(n, m)) => <>FillDone(n))
    OBVIOUS
  <2>2. [](\A m \in 0 .. (z - 1) : FillWait(n, m) => <>FillDone(n))
          <=> []((\E m \in 0 .. (z - 1) : FillWait(n, m)) => <>FillDone(n))
    BY <2>1, PTL
  <2>3. (\A m \in 0 .. (z - 1) : [](FillWait(n, m) => <>FillDone(n)))
          <=> [](\A m \in 0 .. (z - 1) : FillWait(n, m) => <>FillDone(n))
    OBVIOUS
  <2> QED
    BY <2>0, <2>2, <2>3, PTL
<1> QED
  <2> HIDE DEF H
  <2>1. (\A j \in Nat : LT(j)) => \A j \in Nat : H(j)
    BY <1>1, GeneralNatInduction, IsaM("blast")
  <2> QED
    BY <2>1 DEF H

LEMMA FillExists ==
  ASSUME NEW n
  PROVE  (\A j \in Nat : FillWait(n, j) ~> FillDone(n)) => ((\E j \in Nat : FillWait(n, j)) ~> FillDone(n))
<1>1. (\A j \in Nat : FillWait(n, j) => <>FillDone(n))
        <=> ((\E j \in Nat : FillWait(n, j)) => <>FillDone(n))
  OBVIOUS
<1>2. [](\A j \in Nat : FillWait(n, j) => <>FillDone(n))
        <=> []((\E j \in Nat : FillWait(n, j)) => <>FillDone(n))
  BY <1>1, PTL
<1>3. (\A j \in Nat : [](FillWait(n, j) => <>FillDone(n)))
        <=> [](\A j \in Nat : FillWait(n, j) => <>FillDone(n))
  OBVIOUS
<1> QED
  BY <1>2, <1>3, PTL

LEMMA FillEnds ==
  ASSUME NEW n \in CrossingNames
  PROVE  LiveSpec => ((Deferring(n) /\ Reached(n[5]) /\ Filled(n)) ~> FillDone(n))
<1> DEFINE LF(j) == FillWait(n, j) ~> FillGoal(n, j)
<1>1. LiveSpec => \A j \in Nat : LF(j)
  <2>1. \A j \in Nat : LiveSpec => LF(j)
    BY FillLeads
  <2> HIDE DEF LF
  <2> QED
    BY <2>1
<1>2. (\A j \in Nat : LF(j)) => \A j \in Nat : FillWait(n, j) ~> FillDone(n)
  BY FillLattice DEF FillGoal
<1>3. (\A j \in Nat : FillWait(n, j) ~> FillDone(n)) => ((\E j \in Nat : FillWait(n, j)) ~> FillDone(n))
  BY FillExists
<1>4. CrossInv /\ Deferring(n) /\ Reached(n[5]) /\ Filled(n) => \E j \in Nat : FillWait(n, j)
  <2> SUFFICES ASSUME CrossInv, Deferring(n), Reached(n[5]), Filled(n)
               PROVE  \E j \in Nat : FillWait(n, j)
    OBVIOUS
  <2>1. ncopy \in 0 .. MaxCopies
    BY DEF CrossInv, Inv, IndInv, TypeInv, TypeOK
  <2>2. MaxCopies - ncopy \in Nat /\ ncopy + (MaxCopies - ncopy) = MaxCopies
    BY <2>1, Sizes
  <2> QED
    BY <2>2 DEF FillWait
<1>5. LiveSpec => []CrossInv
  BY CrossFair
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, PTL

-----------------------------------------------------------------------------
(* The crossing is enabled again and again while it waits, so strong       *)
(* fairness takes it.                                                      *)

LEMMA CrossReady ==
  ASSUME NEW n \in CrossingNames
  PROVE  LiveSpec => (Deferring(n) ~> (~Deferring(n) \/ ENABLED <<CrossDue(n)>>_vars))
<1>1. LiveSpec => ((Deferring(n) /\ ~Reached(n[5])) ~> WaitDone(n))
  BY WaitEnds
<1>2. LiveSpec => ((Deferring(n) /\ Reached(n[5]) /\ Filled(n)) ~> FillDone(n))
  BY FillEnds
<1>3. CrossInv /\ Deferring(n) /\ Reached(n[5]) /\ ~Filled(n) => ENABLED <<CrossDue(n)>>_vars
  BY CrossEnabled
<1>4. LiveSpec => []CrossInv
  BY CrossFair
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL DEF WaitDone, FillDone

LEMMA CrossEnds ==
  ASSUME NEW n \in CrossingNames
  PROVE  LiveSpec => (Deferring(n) ~> ~Deferring(n))
<1>1. LiveSpec => []CrossInv /\ SF_vars(CrossDue(n))
  BY CrossFair
<1>2. LiveSpec => (Deferring(n) ~> (~Deferring(n) \/ ENABLED <<CrossDue(n)>>_vars))
  BY CrossReady
<1>3. CrossInv /\ <<CrossDue(n)>>_vars => ~Deferring(n)'
  BY CrossGone
<1> QED
  BY <1>1, <1>2, <1>3, PTL

(* The first conjunct of CrossingFinality, and with KvProofP4's second,   *)
(* the property.                                                           *)
THEOREM CrossingsDue ==
  LiveSpec => \A n \in CrossingNames :
                (\E d \in deferred : DeferredAs(d, n)) ~> ~(\E d \in deferred : DeferredAs(d, n))
<1>1. ASSUME NEW n \in CrossingNames
      PROVE  LiveSpec => ((\E d \in deferred : DeferredAs(d, n)) ~> ~(\E d \in deferred : DeferredAs(d, n)))
  BY CrossEnds DEF Deferring
<1> QED
  BY <1>1

THEOREM CrossFinal == LiveSpec => CrossingFinality
  BY CrossingsDue, CrossingTasksFinal DEF CrossingFinality

=============================================================================
