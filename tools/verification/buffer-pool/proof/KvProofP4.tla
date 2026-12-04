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

=============================================================================
