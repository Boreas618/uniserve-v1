------------------------------ MODULE KvProofP4 ------------------------------
(***************************************************************************)
(* P4 Finality of the design model, proved from the inductive invariant    *)
(* (KvStep's Spec => []IndInv) and the fairness of LiveSpec (KvFinality).  *)
(*                                                                         *)
(* Each formula of P4 is a family of leads-to properties S ~> ~S whose     *)
(* subject S is a record of the pool: a task, a deferred crossing, a copy. *)
(* A family whose subject one fair action removes is proved by the rule    *)
(* WF1 (TLAPS's PTL decides the temporal step):                            *)
(*   - the action is enabled while the subject exists: a witness action    *)
(*     that gives every variable its next value is enabled (ExpandENABLED) *)
(*     and implies the fair action, so the fair action is enabled too      *)
(*     (ENABLEDaxioms);                                                    *)
(*   - a step of the action leaves no record of the subject, since the     *)
(*     invariant keeps one record per subject;                             *)
(*   - every other step keeps S or ends it, which S \/ ~S states.          *)
(***************************************************************************)
EXTENDS KvStep, KvFinality

(* A task t ended as failed: the blocks it holds retire and nothing else   *)
(* changes. It is a step of ImportEnd(t, FALSE) for an import and of       *)
(* ReplicateEnd(t, FALSE) for a crossing's task, and every variable has    *)
(* its next value in it, so it is enabled in every state.                  *)
TaskFails(t) ==
    LET gone == ReclaimedWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks \ {t})
    IN /\ tasks' = tasks \ {t}
       /\ free' = free \cup gone
       /\ alloc' = Reset(alloc, gone)
       /\ sharedKey' = Reset(sharedKey, gone)
       /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, valid,
                      vis, trial, member, plane, rare>>

LEMMA TaskFailsEnabled == \A t : ENABLED TaskFails(t)
  BY ExpandENABLED DEF TaskFails, plane, rare

LEMMA TaskFailsChanges == \A t : t \in tasks => (TaskFails(t) => vars' # vars)
  BY DEF TaskFails, vars, pool

-----------------------------------------------------------------------------
(* An owner's import ends: ImportEnd removes the owner's one import task.  *)

ImportStep(o) ==
    (\E t \in tasks, ok \in BOOLEAN : ImportOf(t, o) /\ ImportEnd(t, ok)) /\ UNCHANGED rare
\* The subject as ImportFinality states it; it is KvCore's Importing(o).
Imports(o) == \E t \in tasks : ImportOf(t, o)

LEMMA ImportEnabled ==
  ASSUME NEW o, Importing(o)
  PROVE  ENABLED <<ImportStep(o)>>_vars
<1>1. PICK t \in tasks : ImportOf(t, o)
  BY DEF Importing, ImportOf
\* The implication is proved without an action-level assumption, as
\* ENABLEDaxioms requires of its premise.
<1>2. TaskFails(t) => <<ImportStep(o)>>_vars
  <2>1. TaskFails(t) => ImportEnd(t, FALSE)
    BY <1>1 DEF TaskFails, ImportEnd, ImportOf, DropWith, plane
  <2> QED
    BY <1>1, <2>1, TaskFailsChanges DEF ImportStep, TaskFails
<1>3. TaskFails(t) \in BOOLEAN
  BY DEF TaskFails
<1>4. <<ImportStep(o)>>_vars \in BOOLEAN
  OBVIOUS
<1>5. (ENABLED TaskFails(t)) => ENABLED <<ImportStep(o)>>_vars
  BY <1>2, <1>3, <1>4, ENABLEDaxioms
<1> QED
  BY <1>5, TaskFailsEnabled

(* An owner has one import task (TasksOk); ending it leaves none.          *)
LEMMA ImportGone ==
  ASSUME IndInv, NEW o, <<ImportStep(o)>>_vars
  PROVE  ~Importing(o)'
<1>1. PICK t \in tasks, ok \in BOOLEAN : ImportOf(t, o) /\ ImportEnd(t, ok)
  BY DEF ImportStep
<1>2. tasks' = tasks \ {t}
  BY <1>1 DEF ImportEnd
<1>3. \A x \in tasks : (x.kind = "import" /\ x.o = t.o) => x = t
  BY <1>1 DEF IndInv, TasksOk, ImportOf
<1> QED
  BY <1>1, <1>2, <1>3 DEF Importing, ImportOf

LEMMA ImportEnds ==
  ASSUME NEW o
  PROVE  LiveSpec /\ WF_vars(ImportStep(o)) => (Importing(o) ~> ~Importing(o))
<1>1. Importing(o) /\ [Next]_vars => Importing(o)' \/ ~Importing(o)'
  OBVIOUS
<1>2. IndInv /\ Importing(o) /\ <<Next /\ ImportStep(o)>>_vars => ~Importing(o)'
  BY ImportGone
<1>3. Importing(o) => ENABLED <<ImportStep(o)>>_vars
  BY ImportEnabled
<1>4. LiveSpec => []IndInv /\ [][Next]_vars
  BY Invariant DEF LiveSpec, Spec
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

-----------------------------------------------------------------------------
(* An owner's lend ends: GiveBack removes the owner's one lend task.       *)

LendStep(o) == (\E t \in tasks : LendOf(t, o) /\ GiveBack(t)) /\ UNCHANGED rare
Lent(o) == \E t \in tasks : LendOf(t, o)

LEMMA LendEnabled ==
  ASSUME NEW o, Lent(o)
  PROVE  ENABLED <<LendStep(o)>>_vars
<1>1. PICK t \in tasks : LendOf(t, o)
  BY DEF Lent
<1>2. (GiveBack(t) /\ UNCHANGED rare) => <<LendStep(o)>>_vars
  BY <1>1 DEF LendStep, GiveBack, vars, pool
<1>3. (GiveBack(t) /\ UNCHANGED rare) \in BOOLEAN
  BY DEF GiveBack
<1>4. <<LendStep(o)>>_vars \in BOOLEAN
  OBVIOUS
<1>5. (ENABLED (GiveBack(t) /\ UNCHANGED rare)) => ENABLED <<LendStep(o)>>_vars
  BY <1>2, <1>3, <1>4, ENABLEDaxioms
<1>6. ENABLED (GiveBack(t) /\ UNCHANGED rare)
  BY <1>1, ExpandENABLED DEF GiveBack, LendOf, DropWith, plane, rare
<1> QED
  BY <1>5, <1>6

(* An owner has one lend task (TasksOk); ending it leaves none.            *)
LEMMA LendGone ==
  ASSUME IndInv, NEW o, <<LendStep(o)>>_vars
  PROVE  ~Lent(o)'
<1>1. PICK t \in tasks : LendOf(t, o) /\ GiveBack(t)
  BY DEF LendStep
<1>2. tasks' = tasks \ {t}
  BY <1>1 DEF GiveBack
<1>3. \A x \in tasks : (x.kind = "lend" /\ x.o = t.o) => x = t
  BY <1>1 DEF IndInv, TasksOk, LendOf
<1> QED
  BY <1>1, <1>2, <1>3 DEF Lent, LendOf

LEMMA LendEnds ==
  ASSUME NEW o
  PROVE  LiveSpec /\ WF_vars(LendStep(o)) => (Lent(o) ~> ~Lent(o))
<1>1. Lent(o) /\ [Next]_vars => Lent(o)' \/ ~Lent(o)'
  OBVIOUS
<1>2. IndInv /\ Lent(o) /\ <<Next /\ LendStep(o)>>_vars => ~Lent(o)'
  BY LendGone
<1>3. Lent(o) => ENABLED <<LendStep(o)>>_vars
  BY LendEnabled
<1>4. LiveSpec => []IndInv /\ [][Next]_vars
  BY Invariant DEF LiveSpec, Spec
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

THEOREM ImportFinal == LiveSpec => ImportFinality
<1>1. ASSUME NEW o \in Handing
      PROVE  LiveSpec => /\ (\E t \in tasks : ImportOf(t, o)) ~> ~(\E t \in tasks : ImportOf(t, o))
                         /\ (\E t \in tasks : LendOf(t, o)) ~> ~(\E t \in tasks : LendOf(t, o))
  <2>1. LiveSpec => WF_vars(ImportStep(o)) /\ WF_vars(LendStep(o))
    BY DEF LiveSpec, Fairness, ImportStep, LendStep
  <2>2. Imports(o) <=> Importing(o)
    BY DEF Imports, Importing, ImportOf
  <2>3. LiveSpec => (Importing(o) ~> ~Importing(o))
    BY <2>1, ImportEnds, PTL
  <2>4. LiveSpec => (Imports(o) ~> ~Imports(o))
    BY <2>2, <2>3, PTL
  <2>5. LiveSpec => (Lent(o) ~> ~Lent(o))
    BY <2>1, LendEnds, PTL
  <2> QED
    BY <2>4, <2>5 DEF Imports, Lent
<1> QED
  BY <1>1 DEF ImportFinality

-----------------------------------------------------------------------------
(* A crossing's task ends: ReplicateEnd removes the one task of its name.  *)

TaskStep(n) ==
    (\E t \in tasks, ok \in BOOLEAN : TaskAs(t, n) /\ ReplicateEnd(t, ok)) /\ UNCHANGED rare
Crossing(n) == \E t \in tasks : TaskAs(t, n)

LEMMA TaskEnabled ==
  ASSUME NEW n, Crossing(n)
  PROVE  ENABLED <<TaskStep(n)>>_vars
<1>1. PICK t \in tasks : TaskAs(t, n)
  BY DEF Crossing
<1>2. TaskFails(t) => <<TaskStep(n)>>_vars
  <2>1. TaskFails(t) => ReplicateEnd(t, FALSE)
    BY <1>1 DEF TaskFails, ReplicateEnd, TaskAs, DropWith, plane
  <2> QED
    BY <1>1, <2>1, TaskFailsChanges DEF TaskStep, TaskFails
<1>3. TaskFails(t) \in BOOLEAN
  BY DEF TaskFails
<1>4. <<TaskStep(n)>>_vars \in BOOLEAN
  OBVIOUS
<1>5. (ENABLED TaskFails(t)) => ENABLED <<TaskStep(n)>>_vars
  BY <1>2, <1>3, <1>4, ENABLEDaxioms
<1> QED
  BY <1>5, TaskFailsEnabled

(* Two crossings' tasks of one name write one block into one memory, which *)
(* CrossingsOk excludes; ending the task leaves none of its name.          *)
LEMMA TaskGone ==
  ASSUME IndInv, NEW n, <<TaskStep(n)>>_vars
  PROVE  ~Crossing(n)'
<1>1. PICK t \in tasks, ok \in BOOLEAN : TaskAs(t, n) /\ ReplicateEnd(t, ok)
  BY DEF TaskStep
<1>2. tasks' = tasks \ {t}
  BY <1>1 DEF ReplicateEnd
<1>3. \A x \in tasks : TaskAs(x, n) => x = t
  <2> SUFFICES ASSUME NEW x \in tasks, TaskAs(x, n), x # t PROVE FALSE
    OBVIOUS
  <2>1. n[4] \in t.writes /\ n[4] \in x.writes
    BY <1>1 DEF IndInv, CrossingsOk, TaskAs
  <2> QED
    BY <1>1, <2>1 DEF IndInv, CrossingsOk, TaskAs
<1> QED
  BY <1>2, <1>3 DEF Crossing

LEMMA TaskEnds ==
  ASSUME NEW n
  PROVE  LiveSpec /\ WF_vars(TaskStep(n)) => (Crossing(n) ~> ~Crossing(n))
<1>1. Crossing(n) /\ [Next]_vars => Crossing(n)' \/ ~Crossing(n)'
  OBVIOUS
<1>2. IndInv /\ Crossing(n) /\ <<Next /\ TaskStep(n)>>_vars => ~Crossing(n)'
  BY TaskGone
<1>3. Crossing(n) => ENABLED <<TaskStep(n)>>_vars
  BY TaskEnabled
<1>4. LiveSpec => []IndInv /\ [][Next]_vars
  BY Invariant DEF LiveSpec, Spec
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

(* The second conjunct of CrossingFinality.                                *)
THEOREM CrossingTasksFinal ==
  LiveSpec => \A n \in TaskNames : (\E t \in tasks : TaskAs(t, n)) ~> ~(\E t \in tasks : TaskAs(t, n))
<1>1. ASSUME NEW n \in TaskNames
      PROVE  LiveSpec => ((\E t \in tasks : TaskAs(t, n)) ~> ~(\E t \in tasks : TaskAs(t, n)))
  <2>1. LiveSpec => WF_vars(TaskStep(n))
    BY DEF LiveSpec, Fairness, TaskStep
  <2>2. LiveSpec => (Crossing(n) ~> ~Crossing(n))
    BY <2>1, TaskEnds, PTL
  <2> QED
    BY <2>2 DEF Crossing
<1> QED
  BY <1>1

-----------------------------------------------------------------------------
(* A task of the tiers is the one task of its kind for its key: a prefetch *)
(* starts only for a key with no prefetch, a put only for one with no put, *)
(* and a deadline changes a task into its expired self. This is P4's       *)
(* TaskFinality's subject staying single; it is an invariant of Spec       *)
(* beside IndInv.                                                          *)

TierKinds == {"prefetch", "put"}
TierOnce ==
    \A t, x \in tasks : (t.kind \in TierKinds /\ x.kind = t.kind /\ x.k = t.k) => x = t

(* The step keeps the tasks of the tiers, whatever else it does.           *)
TierFrom == \A x \in tasks' : x.kind \in TierKinds => x \in tasks

(* A task is a record of its fields, so a task changed with EXCEPT keeps   *)
(* the fields it does not name.                                            *)
LEMMA TaskShapes ==
  IndInv => \A t \in tasks :
              t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
                   expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
                   units |-> t.units, writes |-> t.writes, places |-> t.places]
  BY DEF IndInv, TypeInv, TypeOK

LEMMA TierFromKeeps == TierOnce /\ TierFrom => TierOnce'
  BY DEF TierOnce, TierFrom

(* The end of a copy keeps the tasks, unless it is a swap copy that lands. *)
LEMMA FinishTasks ==
  ASSUME NEW d, FinishDue(d)
  PROVE  \E c \in copies : c.id = d.c /\ (tasks' = tasks \/ tasks' = LandTasks(c))
  BY DEF FinishDue, LandTasks, LandLend, Drop, DropWith

(* A lend that holds one more host block is still a lend of its owner.     *)
LEMMA LandShapes ==
  ASSUME IndInv, NEW c
  PROVE  \A x \in LandTasks(c) : \E t \in tasks : x.kind = t.kind /\ x.o = t.o
                                                 /\ (x.kind # "lend" => x = t)
<1>1. \A t \in tasks :
        LET y == [t EXCEPT !.units = @ \cup {c.write}, !.places = @ \cup {<<c.p, c.write>>}]
        IN  y.kind = t.kind /\ y.o = t.o
  BY TaskShapes
<1> QED
  BY <1>1 DEF LandTasks, LandLend

LEMMA TierServing ==
  ASSUME IndInv, Serving
  PROVE  TierFrom
<1>1. \A o \in Owners, g \in Groups : Attach(o, g) => TierFrom
  BY TaskShapes DEF Attach, TierFrom, pool, plane
<1>2. \A o \in Owners, p \in Positions : Allocate(o, p) => TierFrom
  BY TaskShapes DEF Allocate, TierFrom, pool, plane
<1>3. \A o \in Owners, p \in Positions, k \in Keys : Pin(o, p, k) => TierFrom
  BY TaskShapes DEF Pin, TierFrom, pool, plane
<1>4. \A o \in Owners, p \in Positions, k \in Keys : Clone(o, p, k) => TierFrom
  BY TaskShapes DEF Clone, TierFrom, pool, plane
<1>5. \A o \in Owners, p \in Positions, k \in Keys : Load(o, p, k) => TierFrom
  BY TaskShapes DEF Load, TierFrom, pool, plane
<1>6. \A o \in Owners, k \in Keys : Save(o, k) => TierFrom
  BY TaskShapes DEF Save, TierFrom, pool, plane
<1>7. \A o \in Owners, k \in Keys : Restore(o, k) => TierFrom
  BY TaskShapes DEF Restore, TierFrom, pool, plane
<1>8. \A g \in Groups, k \in Keys : Store(g, k) => TierFrom
  BY TaskShapes DEF Store, TierFrom, pool, plane
<1>9. \A k \in Keys : Evict(k) => TierFrom
  BY TaskShapes DEF Evict, TierFrom, pool, plane
<1>10. \A k \in Keys : EvictHost(k) => TierFrom
  BY TaskShapes DEF EvictHost, TierFrom, pool, plane
<1>11. Issue => TierFrom
  BY TaskShapes DEF Issue, TierFrom, pool, plane
<1>12. \A g \in Groups, r \in requests : ExecStamp(g, r) => TierFrom
  BY TaskShapes DEF ExecStamp, TierFrom, pool, plane
<1>13. \A h \in handoff : ExecMap(h) => TierFrom
  BY TaskShapes DEF ExecMap, TierFrom, pool, plane
<1>14. \A h \in handoff : DropCompletion(h) => TierFrom
  BY TaskShapes DEF DropCompletion, TierFrom, pool, plane
<1>15. \A g \in Groups : Launch(g) => TierFrom
  BY TaskShapes DEF Launch, TierFrom, pool, plane
<1>16. \A b \in inflight : EndBatch(b) => TierFrom
  BY TaskShapes DEF EndBatch, TierFrom, pool, plane
<1>17. \A c \in copies, ok \in BOOLEAN : ExecFinish(c, ok) => TierFrom
  BY TaskShapes DEF ExecFinish, TierFrom, pool, plane
<1>18. \A r \in requests : TakeRelease(r) => TierFrom
  BY TaskShapes DEF TakeRelease, TierFrom, pool, plane
<1>19. \A r \in requests : TakeDetach(r) => TierFrom
  BY TaskShapes DEF TakeDetach, TierFrom, TierKinds, Task, pool, plane
<1>20. \A r \in requests : TakeCommit(r) => TierFrom
  BY TaskShapes DEF TakeCommit, TierFrom, pool, plane
<1>21. \A r \in requests : TakeFinish(r) => TierFrom
  BY TaskShapes DEF TakeFinish, TierFrom, pool, plane
<1>22. \A r \in requests : TakeLend(r) => TierFrom
  BY TaskShapes DEF TakeLend, TierFrom, pool, plane
<1>23. \A r \in requests : TakeReplicate(r) => TierFrom
  BY TaskShapes DEF TakeReplicate, TierFrom, pool, plane
<1>24. \A d \in deferred : ReleaseDue(d) => TierFrom
  BY TaskShapes DEF ReleaseDue, TierFrom, pool, plane
<1>25. \A d \in deferred : CommitDue(d) => TierFrom
  BY TaskShapes DEF CommitDue, TierFrom, pool, plane
\* The end of a copy keeps the tasks, or a swap copy's landing changes a lend.
<1>26. ASSUME NEW d \in deferred, FinishDue(d) PROVE TierFrom
  <2>1. PICK c \in copies : c.id = d.c /\ (tasks' = tasks \/ tasks' = LandTasks(c))
    BY <1>26, FinishTasks
  <2>2. \A x \in LandTasks(c) : \E t \in tasks : x.kind = t.kind /\ (x.kind # "lend" => x = t)
    BY LandShapes
  <2> QED
    BY <2>1, <2>2 DEF TierFrom, TierKinds
<1>27. \A d \in deferred : LendDue(d) => TierFrom
  BY TaskShapes DEF LendDue, TierFrom, TierKinds, Task, pool, plane
<1>28. \A d \in deferred : ReplicateDue(d) => TierFrom
  BY TaskShapes DEF ReplicateDue, TierFrom, TierKinds, Task, pool, plane
<1>29. \A o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {NONE} : Import(o, ps, l) => TierFrom
  BY TaskShapes DEF Import, TierFrom, TierKinds, Task, pool, plane
<1>30. \A o \in Owners : Borrow(o) => TierFrom
  BY TaskShapes DEF Borrow, TierFrom, TierKinds, Task, pool, plane
<1>31. \A t \in tasks : GiveBack(t) => TierFrom
  BY TaskShapes DEF GiveBack, TierFrom, pool, plane
<1>32. \A t \in tasks : ReleaseBorrow(t) => TierFrom
  BY TaskShapes DEF ReleaseBorrow, TierFrom, pool, plane
<1>33. \A t \in tasks : BorrowerGone(t) => TierFrom
  BY TaskShapes DEF BorrowerGone, TierFrom, TierKinds, Task, pool, plane
<1>34. \A t \in tasks : Revoked(t) => TierFrom
  BY TaskShapes DEF Revoked, TierFrom, pool, plane
<1>35. \A t \in tasks : ImportLost(t) => TierFrom
  BY TaskShapes DEF ImportLost, TierFrom, TierKinds, Task, pool, plane
<1>36. \A t \in tasks : LostEnd(t) => TierFrom
  BY TaskShapes DEF LostEnd, TierFrom, pool, plane
<1>37. \A t \in tasks, ok \in BOOLEAN : ImportEnd(t, ok) => TierFrom
  BY TaskShapes DEF ImportEnd, TierFrom, pool, plane
<1>38. \A t \in tasks, ok \in BOOLEAN : ReplicateEnd(t, ok) => TierFrom
  BY TaskShapes DEF ReplicateEnd, TierFrom, pool, plane
<1>39. \A g \in Groups, o \in Owners, p \in Positions : MapEarly(g, o, p) => TierFrom
  BY TaskShapes DEF MapEarly, TierFrom, pool, plane
<1>40. \A e \in Epochs : CommitUpdate(e) => TierFrom
  BY TaskShapes DEF CommitUpdate, TierFrom, pool, plane
<1>41. \A e \in Epochs : Rollback(e) => TierFrom
  BY TaskShapes DEF Rollback, TierFrom, pool, plane
<1>42. \A u \in AllUnits : Shrink(u) => TierFrom
  BY TaskShapes DEF Shrink, TierFrom, pool, plane
<1>43. \A u \in AllUnits : Grow(u) => TierFrom
  BY TaskShapes DEF Grow, TierFrom, pool, plane
<1>44. \A o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {NONE} : Follow(o, ps, l) => TierFrom
  BY TaskShapes DEF Follow, TierFrom, TierKinds, Task, pool, plane
\* A swap adds copies alone.
<1>45. \A o \in Owners : SwapOut(o) => TierFrom
  BY DEF SwapOut, TierFrom
\* A transfer replaces the owner's lend by a borrow.
<1>46. \A o \in Owners, e \in Epochs : Transfer(o, e) => TierFrom
  <2> SUFFICES ASSUME NEW o \in Owners, NEW e \in Epochs, Transfer(o, e) PROVE TierFrom
    OBVIOUS
  <2> DEFINE t == CHOOSE x \in tasks : x.kind = "lend" /\ x.o = o
             b == [Task("borrow", NONE, NONE)
                     EXCEPT !.o = o, !.to = e, !.units = t.units, !.places = t.places]
  <2>1. "H18" \notin Hazards
    BY Design
  <2>2. tasks' = (tasks \ {t}) \cup {b}
    BY <2>1 DEF Transfer
  <2>3. b.kind = "borrow"
    BY DEF Task
  <2> QED
    BY <2>2, <2>3 DEF TierFrom, TierKinds
\* An import from a transfer's borrow adds an import.
<1>47. \A o, l \in Owners, ps \in SUBSET Positions : TransferImport(o, ps, l) => TierFrom
  BY DEF TransferImport, TierFrom, TierKinds, Task
\* A take with no hazard keeps the tasks.
<1>48. \A o, l \in Owners, ps \in SUBSET Positions : Take(o, l, ps) => TierFrom
  <2> SUFFICES ASSUME NEW o \in Owners, NEW l \in Owners, NEW ps \in SUBSET Positions, Take(o, l, ps)
               PROVE  TierFrom
    OBVIOUS
  <2>1. "H20" \notin Hazards
    BY Design
  <2>2. tasks' = tasks
    BY <2>1 DEF Take
  <2> QED
    BY <2>2 DEF TierFrom
\* A zero-copy return is a step of GiveBack or of ReleaseBorrow.
<1>49. \A o, l \in Owners : ImportReturn(o, l) => TierFrom
  BY <1>31, <1>32 DEF ImportReturn
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21, <1>22, <1>23, <1>24, <1>25, <1>26, <1>27, <1>28, <1>29, <1>30, <1>31, <1>32, <1>33, <1>34, <1>35, <1>36, <1>37, <1>38, <1>39, <1>40, <1>41, <1>42, <1>43, <1>44, <1>45, <1>46, <1>47, <1>48, <1>49 DEF Serving

LEMMA TierKept ==
  ASSUME IndInv, TierOnce, [Next]_vars
  PROVE  TierOnce'
<1>1. CASE Serving /\ UNCHANGED rare
  BY <1>1, TierServing, TierFromKeeps
<1>2. \A t \in tasks, ok \in BOOLEAN : PrefetchEnd(t, ok) => TierOnce'
  BY TaskShapes, TierFromKeeps DEF PrefetchEnd, TierFrom, pool, plane
<1>3. \A t \in tasks, ok \in BOOLEAN : PutEnd(t, ok) => TierOnce'
  BY TaskShapes, TierFromKeeps DEF PutEnd, TierFrom, pool, plane
<1>4. \A e \in Epochs : Lose(e) => TierOnce'
  BY TaskShapes, TierFromKeeps DEF Lose, TierFrom, pool, plane
<1>5. \A k \in Keys : EvictNot(k) => TierOnce'
  BY TaskShapes, TierFromKeeps DEF EvictNot, TierFrom, pool, plane
<1>6. \A k \in Keys : StoreOffered(k) => TierOnce'
  BY TaskShapes, TierFromKeeps DEF StoreOffered, TierFrom, pool, plane
<1>7. \A k \in Keys, g \in Groups : Prefetch(k, g) => TierOnce'
  BY DEF Prefetch, TierOnce, TierKinds, Task
<1>8. \A k \in Keys : StoreRemote(k) => TierOnce'
  BY DEF StoreRemote, TierOnce, TierKinds, Task
<1>9. \A t \in tasks : Deadline(t) => TierOnce'
  <2> SUFFICES ASSUME NEW t \in tasks, Deadline(t) PROVE TierOnce'
    OBVIOUS
  <2>1. PICK after : /\ after = [t EXCEPT !.expired = TRUE, !.held = On("R9")]
                     /\ tasks' = (tasks \ {t}) \cup {after}
    BY DEF Deadline
  <2>2. after.kind = t.kind /\ after.k = t.k
    BY <2>1, TaskShapes
  <2> QED
    BY <2>1, <2>2 DEF TierOnce
<1>10. CASE UNCHANGED vars
  BY <1>10 DEF TierOnce, vars, pool
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF Next

THEOREM TierInvariant == Spec => [](IndInv /\ TierOnce)
<1>1. Init => TierOnce
  BY DEF Init, TierOnce
<1>2. IndInv /\ TierOnce /\ [Next]_vars => TierOnce'
  BY TierKept
<1> QED
  BY <1>1, <1>2, Invariant, PTL DEF Spec

-----------------------------------------------------------------------------
(* A task of the tiers passes its deadline: Deadline expires the one       *)
(* unexpired task of its kind and key.                                     *)

DeadlineStep(k, kind) == \E t \in tasks : t.k = k /\ t.kind = kind /\ Deadline(t)

(* The task t passed its deadline under R9: it stays, expired and holding  *)
(* its block, and nothing else changes; it is the step Deadline(t) takes   *)
(* with every rule in force.                                               *)
Expire(t) ==
    /\ tasks' = (tasks \ {t}) \cup {[t EXCEPT !.expired = TRUE, !.held = TRUE]}
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                   valid, vis, trial, member, plane, alloc, sharedKey, rare>>

LEMMA PrefetchEnabled ==
  ASSUME IndInv, NEW k, Waits("prefetch", k)
  PROVE  ENABLED <<DeadlineStep(k, "prefetch")>>_vars
<1>1. PICK t \in tasks : t.kind = "prefetch" /\ t.k = k /\ ~t.expired
  BY DEF Waits
<1>2. t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
           expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
           units |-> t.units, writes |-> t.writes, places |-> t.places]
  BY <1>1, TaskShapes
<1>3. On("R9") /\ "H6" \notin Hazards
  BY Design DEF On, AllRules
<1>4. Expire(t) => <<DeadlineStep(k, "prefetch")>>_vars
  <2>1. Expire(t) => Deadline(t)
    BY <1>1, <1>3 DEF Expire, Deadline, TierKinds, TierTasks, plane, rare
  <2>2. Expire(t) => tasks' # tasks
    <3>1. [t EXCEPT !.expired = TRUE, !.held = TRUE] # t
      BY <1>1, <1>2
    <3> QED
      BY <1>1, <3>1 DEF Expire
  <2> QED
    BY <1>1, <2>1, <2>2 DEF DeadlineStep, vars, pool
<1>5. ENABLED Expire(t)
  BY ExpandENABLED DEF Expire, plane, rare
<1>6. Expire(t) \in BOOLEAN
  BY DEF Expire
<1>7. <<DeadlineStep(k, "prefetch")>>_vars \in BOOLEAN
  OBVIOUS
<1>8. (ENABLED Expire(t)) => ENABLED <<DeadlineStep(k, "prefetch")>>_vars
  BY <1>4, <1>6, <1>7, ENABLEDaxioms
<1> QED
  BY <1>5, <1>8

LEMMA PutEnabled ==
  ASSUME IndInv, NEW k, Waits("put", k)
  PROVE  ENABLED <<DeadlineStep(k, "put")>>_vars
<1>1. PICK t \in tasks : t.kind = "put" /\ t.k = k /\ ~t.expired
  BY DEF Waits
<1>2. t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
           expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
           units |-> t.units, writes |-> t.writes, places |-> t.places]
  BY <1>1, TaskShapes
<1>3. On("R9") /\ "H6" \notin Hazards
  BY Design DEF On, AllRules
<1>4. Expire(t) => <<DeadlineStep(k, "put")>>_vars
  <2>1. Expire(t) => Deadline(t)
    BY <1>1, <1>3 DEF Expire, Deadline, TierKinds, TierTasks, plane, rare
  <2>2. Expire(t) => tasks' # tasks
    <3>1. [t EXCEPT !.expired = TRUE, !.held = TRUE] # t
      BY <1>1, <1>2
    <3> QED
      BY <1>1, <3>1 DEF Expire
  <2> QED
    BY <1>1, <2>1, <2>2 DEF DeadlineStep, vars, pool
<1>5. ENABLED Expire(t)
  BY ExpandENABLED DEF Expire, plane, rare
<1>6. Expire(t) \in BOOLEAN
  BY DEF Expire
<1>7. <<DeadlineStep(k, "put")>>_vars \in BOOLEAN
  OBVIOUS
<1>8. (ENABLED Expire(t)) => ENABLED <<DeadlineStep(k, "put")>>_vars
  BY <1>4, <1>6, <1>7, ENABLEDaxioms
<1> QED
  BY <1>5, <1>8

(* The task that passes its deadline is the one of its kind and key        *)
(* (TierOnce); it stays expired, so none of them waits any more.           *)
LEMMA DeadlineGone ==
  ASSUME IndInv, TierOnce, NEW kind \in TierKinds, NEW k, <<DeadlineStep(k, kind)>>_vars
  PROVE  ~Waits(kind, k)'
<1>1. PICK t \in tasks : t.k = k /\ t.kind = kind /\ Deadline(t)
  BY DEF DeadlineStep
<1>2. PICK after : /\ after = [t EXCEPT !.expired = TRUE, !.held = On("R9")]
                   /\ tasks' = (tasks \ {t}) \cup {after}
  BY <1>1 DEF Deadline
<1>3. after.expired = TRUE
  BY <1>1, <1>2, TaskShapes
<1>4. \A x \in tasks : (x.kind = kind /\ x.k = k) => x = t
  BY <1>1 DEF TierOnce, TierKinds
<1> QED
  BY <1>2, <1>3, <1>4 DEF Waits

(* prefetch: the WF1 rule on DeadlineStep(k, "prefetch"), TLAPS's PTL taking  *)
(* the temporal step for the literal kind.                                *)
LEMMA PrefetchDeadline ==
  ASSUME NEW k
  PROVE  LiveSpec /\ WF_vars(DeadlineStep(k, "prefetch")) => (Waits("prefetch", k) ~> ~Waits("prefetch", k))
<1>0. "prefetch" \in TierKinds
  BY DEF TierKinds
<1>1. Waits("prefetch", k) /\ [Next]_vars => Waits("prefetch", k)' \/ ~Waits("prefetch", k)'
  OBVIOUS
<1>2. (IndInv /\ TierOnce) /\ Waits("prefetch", k) /\ <<Next /\ DeadlineStep(k, "prefetch")>>_vars
        => ~Waits("prefetch", k)'
  BY <1>0, DeadlineGone
<1>3. (IndInv /\ TierOnce) /\ Waits("prefetch", k) => ENABLED <<DeadlineStep(k, "prefetch")>>_vars
  BY <1>0, PrefetchEnabled
<1>4. LiveSpec => [](IndInv /\ TierOnce) /\ [][Next]_vars
  BY TierInvariant DEF LiveSpec, Spec
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

(* put: the WF1 rule on DeadlineStep(k, "put"), TLAPS's PTL taking  *)
(* the temporal step for the literal kind.                                *)
LEMMA PutDeadline ==
  ASSUME NEW k
  PROVE  LiveSpec /\ WF_vars(DeadlineStep(k, "put")) => (Waits("put", k) ~> ~Waits("put", k))
<1>0. "put" \in TierKinds
  BY DEF TierKinds
<1>1. Waits("put", k) /\ [Next]_vars => Waits("put", k)' \/ ~Waits("put", k)'
  OBVIOUS
<1>2. (IndInv /\ TierOnce) /\ Waits("put", k) /\ <<Next /\ DeadlineStep(k, "put")>>_vars
        => ~Waits("put", k)'
  BY <1>0, DeadlineGone
<1>3. (IndInv /\ TierOnce) /\ Waits("put", k) => ENABLED <<DeadlineStep(k, "put")>>_vars
  BY <1>0, PutEnabled
<1>4. LiveSpec => [](IndInv /\ TierOnce) /\ [][Next]_vars
  BY TierInvariant DEF LiveSpec, Spec
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

THEOREM TaskFinal == LiveSpec => TaskFinality
<1>1. ASSUME NEW k \in Keys
      PROVE  LiveSpec => /\ Waits("prefetch", k) ~> ~Waits("prefetch", k)
                         /\ Waits("put", k) ~> ~Waits("put", k)
  <2>1. LiveSpec => WF_vars(DeadlineStep(k, "prefetch")) /\ WF_vars(DeadlineStep(k, "put"))
    BY DEF LiveSpec, Fairness, DeadlineStep
  <2> QED
    BY <2>1, PrefetchDeadline, PutDeadline, PTL
<1> QED
  BY <1>1 DEF TaskFinality

=============================================================================
