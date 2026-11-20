----------------------------- MODULE KvFinality -----------------------------
(***************************************************************************)
(* P4 Finality of specs/buffer-pool.md §17, as a property of the design    *)
(* model that TLC checks: a request that waits on a copy, on a task of the *)
(* tiers, on a crossing or on an import goes on, and a lend ends. It is    *)
(* checked, not proved.                                                    *)
(*                                                                         *)
(* It holds under what the design relies on: the scheduler gives a copy up *)
(* at its own bound, the requests it issues are stamped and taken, a batch *)
(* ends, deferred work that is due is done, a task of the tiers passes its *)
(* deadline, a lend's lease passes, and a task of the Transfer Server ends *)
(* (an import's or a crossing's; the Transfer Server stops one at its      *)
(* deadline). It does not rely on a copy's executor returning its `Finish`, *)
(* on a task of the tiers ever completing, or on the issue of requests.    *)
(*                                                                         *)
(* A crossing and an import are named by what they are for, and fairness  *)
(* is stated per name: a request issued again and again for one owner and *)
(* position cannot keep another crossing from coming due. A crossing's    *)
(* coming due is strongly fair, as the pool's `settle` gives it.           *)
(***************************************************************************)
EXTENDS KvCore

(* The scheduler gives copy c up: the `Finish { ok: false }` of `Issue`.   *)
GiveUp(c) ==
    /\ Cardinality(requests) < MaxRequests
    /\ "H13" \notin Hazards
    /\ \E x \in copies :
         /\ x.id = c
         /\ GroupEpoch[x.g] \notin lost
         /\ requests' = requests \cup
              {Issued(Request("finish", GroupEpoch[x.g], NONE, {}, NONE, NONE, c, FALSE))}
    /\ UNCHANGED <<pool, dbt, launched, inflight, handoff, alloc, sharedKey, rare>>

(* A crossing's name: the owner and position whose block it copies, the    *)
(* group that reads it, the block, and the stamps it waits for. Two        *)
(* deferred crossings of one name are one record of `deferred`. A crossing *)
(* is into a group that reads another's class; a configuration with no    *)
(* readers has no crossing, and no name of one.                            *)
Stamps == [Groups -> 0 .. MaxBatch]
ReadingGroups == UNION {Readers[g] : g \in Groups}
CrossingNames == IF Crosses THEN Owners \X Positions \X ReadingGroups \X Units \X Stamps ELSE {}
\* @type: ($def, <<Str, Str, Str, Str, Str -> Int>>) => Bool;
DeferredAs(d, n) ==
    /\ d.kind = "replicate"
    /\ d.o = n[1] /\ d.p = n[2] /\ d.to = n[3] /\ d.units = {n[4]} /\ d.after = n[5]

(* A crossing's task is named by the owner, position, group and block.     *)
TaskNames == IF Crosses THEN Owners \X Positions \X ReadingGroups \X Units ELSE {}
\* @type: ($task, <<Str, Str, Str, Str>>) => Bool;
TaskAs(t, n) ==
    t.kind = "replicate" /\ t.o = n[1] /\ t.p = n[2] /\ t.to = n[3] /\ t.units = {n[4]}

(* The owner's import, and the owner's lend; the owners that may have one. *)
Handing == IF Handoffs THEN Owners ELSE {}
ImportOf(t, o) == t.kind = "import" /\ t.o = o
LendOf(t, o) == t.kind = "lend" /\ t.o = o

Fairness ==
    /\ \A c \in 1 .. MaxCopies : SF_vars(GiveUp(c))
    /\ WF_vars((\E g \in Groups, r \in requests : ExecStamp(g, r)) /\ UNCHANGED rare)
    /\ WF_vars((\E r \in requests :
                  TakeRelease(r) \/ TakeDetach(r) \/ TakeCommit(r) \/ TakeFinish(r)
                    \/ TakeLend(r) \/ TakeReplicate(r)) /\ UNCHANGED rare)
    /\ WF_vars((\E d \in deferred : FinishDue(d) \/ LendDue(d)) /\ UNCHANGED rare)
    /\ WF_vars((\E b \in inflight : EndBatch(b)) /\ UNCHANGED rare)
    \* Each task of the tiers passes its own deadline: a put after a put
    \* cannot keep a prefetch from passing its own.
    /\ \A k \in Keys, kind \in {"prefetch", "put"} :
         WF_vars(\E t \in tasks : t.k = k /\ t.kind = kind /\ Deadline(t))
    \* A crossing comes due once its stamps are reached and nothing else fills
    \* its memory with the block: a guard another copy or task clears, so it
    \* is enabled again and again rather than without a break. The pool does
    \* every due work at the end of each input it handles (`settle`, after a
    \* request, a `completed` word and a task's end), a crossing that waits
    \* for a fill first among its group's (`wait`); a crossing enabled again
    \* and again therefore comes due: strong fairness. Weak fairness lets
    \* another crossing of the block into the same memory, with later
    \* stamps, come due ahead of it each time and hold the guard.
    /\ \A n \in CrossingNames :
         SF_vars((\E d \in deferred : DeferredAs(d, n) /\ ReplicateDue(d)) /\ UNCHANGED rare)
    \* The Transfer Server ends each task it runs, at the latest once stopped
    \* at its deadline (the device storage model's guarantee to this one).
    /\ \A n \in TaskNames :
         WF_vars((\E t \in tasks, ok \in BOOLEAN : TaskAs(t, n) /\ ReplicateEnd(t, ok))
                   /\ UNCHANGED rare)
    /\ \A o \in Handing :
         WF_vars((\E t \in tasks, ok \in BOOLEAN : ImportOf(t, o) /\ ImportEnd(t, ok))
                   /\ UNCHANGED rare)
    \* A lend's lease passes.
    /\ \A o \in Handing :
         WF_vars((\E t \in tasks : LendOf(t, o) /\ GiveBack(t)) /\ UNCHANGED rare)

LiveSpec == Spec /\ Fairness

(* A copy in flight ends: its blocks are let go.                           *)
CopyFinality ==
    \A i \in 1 .. MaxCopies :
        (\E c \in copies : c.id = i) ~> ~(\E c \in copies : c.id = i)

(* A request that waits on a task of the tiers is answered: the task ends  *)
(* or passes its deadline.                                                 *)
Waits(kind, k) == \E t \in tasks : t.kind = kind /\ t.k = k /\ ~t.expired
TaskFinality ==
    \A k \in Keys :
        /\ Waits("prefetch", k) ~> ~Waits("prefetch", k)
        /\ Waits("put", k) ~> ~Waits("put", k)

(* A crossing taken comes due and starts its task, or is answered at once  *)
(* or dropped; its task ends, and with it the reading group is handed the  *)
(* entry or the crossing has failed.                                       *)
CrossingFinality ==
    /\ \A n \in CrossingNames :
         (\E d \in deferred : DeferredAs(d, n)) ~> ~(\E d \in deferred : DeferredAs(d, n))
    /\ \A n \in TaskNames :
         (\E t \in tasks : TaskAs(t, n)) ~> ~(\E t \in tasks : TaskAs(t, n))

(* An owner's import ends: its blocks enter its table or retire, and the   *)
(* owner takes requests again. A lend ends, and its owner's blocks are let *)
(* go but for what an import's task or a borrow still reads.               *)
ImportFinality ==
    /\ \A o \in Handing : (\E t \in tasks : ImportOf(t, o)) ~> ~(\E t \in tasks : ImportOf(t, o))
    /\ \A o \in Handing : (\E t \in tasks : LendOf(t, o)) ~> ~(\E t \in tasks : LendOf(t, o))

=============================================================================
