------------------------------ MODULE KvCopyP4 -------------------------------
(***************************************************************************)
(* P4's CopyFinality of the design model, proved from the inductive        *)
(* invariant (KvStep's Spec => []IndInv) and the fairness of LiveSpec      *)
(* (KvFinality): copy i in flight ends.                                    *)
(*                                                                         *)
(* The copy passes four stages, each a leads-to property:                  *)
(*   - the scheduler gives it up (GiveUp, strongly fair). GiveUp needs     *)
(*     room for a request; once the requests under way are MaxRequests, a  *)
(*     measure in Nat (each request, each stamp a request still waits for, *)
(*     each copy whose Finish may still come, each copy the pool may still *)
(*     create) falls with every step that changes the requests and rises   *)
(*     with none, so by weak fairness of the stamps and the takes the      *)
(*     requests drop below the bound again and again (Drain);              *)
(*   - its finish request of its own session is stamped and then taken     *)
(*     (the per-copy weak fairness of KvFinality, the scheduler's Pair     *)
(*     and the pool's BufferPool::take);                                   *)
(*   - the batches its end waits for end: a second measure counts each     *)
(*     batch in flight once and each batch a group may still launch twice; *)
(*   - its deferred end comes due and takes effect (the per-copy weak      *)
(*     fairness of FinishDue). The pool does every due work at the end of  *)
(*     each input it handles: BufferPool::settle,                          *)
(*     core/src/buffer_pool/mod.rs:16945, called as take ends              *)
(*     (mod.rs:13198) and as a group's completed word is read              *)
(*     (mod.rs:16933).                                                     *)
(* Each enabledness is proved by a witness action that gives every         *)
(* variable its next value (ExpandENABLED) and implies the fair action     *)
(* (ENABLEDaxioms); the stages are chained by PTL and the LATTICE rule on  *)
(* the natural numbers, proved here by GeneralNatInduction.                *)
(***************************************************************************)
EXTENDS KvProofP4, NaturalsInduction

(* The groups are finitely many and the control plane may have a request   *)
(* under way: without one no copy is ever given up.                        *)
ASSUME CopyBounds == IsFiniteSet(Groups) /\ MaxRequests >= 1

FinDefs == {d \in deferred : d.kind = "finish"}

Runs(i) == \E c \in copies : c.id = i
Ends(i) == \E d \in deferred : d.kind = "finish" /\ d.c = i
(* A finish request for copy i of the copy's own session.                  *)
Own(r, i) == r.kind = "finish" /\ r.c = i /\ \E x \in copies : x.id = i /\ r.e = GroupEpoch[x.g]
Answered(i) == \E r \in requests : Own(r, i) /\ r.sg \subseteq r.by
Asked(i) == \E r \in requests : Own(r, i) /\ ~(r.sg \subseteq r.by)

(* What the proof keeps beside IndInv: the requests are finitely many; a   *)
(* finish request is stamped by its copy's group alone; a copy whose      *)
(* executor returned its Finish has its end deferred or a stamped finish   *)
(* request of its session; a fill is a load's, a store's or a restore's;   *)
(* the stamp of a deferred end is one its groups launched.                 *)
CopyAux ==
    /\ IsFiniteSet(requests)
    /\ \A r \in requests, c \in copies : (r.kind = "finish" /\ r.c = c.id) => r.sg \subseteq {c.g}
    /\ \A c \in copies :
         c.done => \/ Ends(c.id)
                   \/ \E r \in requests :
                        r.kind = "finish" /\ r.c = c.id /\ r.e = GroupEpoch[c.g] /\ r.sg \subseteq r.by
    /\ \A c \in copies : c.fill => c.kind \in {"load", "store", "restore"}
    /\ \A d \in FinDefs : \A g \in Groups : d.after[g] <= launched[g]

-----------------------------------------------------------------------------
(* How a step changes what a copy's end depends on: the requests, the     *)
(* copies, the deferred ends, the batches.                                 *)

CopyFrame ==
    /\ requests' = requests /\ copies' = copies /\ ncopy' = ncopy
    /\ inflight' = inflight /\ launched' = launched
    /\ FinDefs' = FinDefs

(* A step that asks for copies: one (a clone, a load, a store, a save, a   *)
(* restore) or one per position of a lend (a swap). It takes the next      *)
(* numbers up to its new count, and each new copy has not returned its     *)
(* Finish.                                                                 *)
Create ==
    /\ ncopy' \in (ncopy + 1) .. MaxCopies
    /\ copies \subseteq copies'
    /\ \A x \in copies' \ copies :
         /\ x.id \in (ncopy + 1) .. ncopy'
         /\ ~x.done /\ (x.fill => x.kind \in {"load", "store", "restore"})
    /\ requests' = requests /\ inflight' = inflight /\ launched' = launched
    /\ FinDefs' = FinDefs

TakeOther(r) ==
    /\ r \in requests /\ r.kind # "finish" /\ Submittable(r)
    /\ requests' = requests \ {r}
    /\ copies' = copies /\ ncopy' = ncopy /\ inflight' = inflight /\ launched' = launched
    /\ FinDefs' = FinDefs

CopyMoves ==
    \/ CopyFrame
    \/ Create
    \/ \E r \in requests : TakeOther(r)
    \/ Issue
    \/ \E g \in Groups, r \in requests : ExecStamp(g, r)
    \/ \E g \in Groups : Launch(g)
    \/ \E b \in inflight : EndBatch(b)
    \/ \E c \in copies, ok \in BOOLEAN : ExecFinish(c, ok)
    \/ \E r \in requests : TakeFinish(r)
    \/ \E d \in deferred : FinishDue(d)
    \/ \E e \in Epochs : Lose(e)

LEMMA CopyServing ==
  ASSUME IndInv, Serving
  PROVE  CopyMoves
<1>0. On("R1") /\ On("R5") /\ On("R9") /\ "H5" \notin Hazards /\ "H1" \notin Hazards
  BY Design DEF On, AllRules
\* A copy asked for one at a time takes the next number, which is a number
\* the pool may still give.
<1>00. ncopy \in 0 .. MaxCopies /\ MaxCopies \in Nat
  BY Sizes DEF IndInv, TypeInv, TypeOK
<1>1. \A o \in Owners, g \in Groups : Attach(o, g) => CopyFrame
  BY DEF Attach, CopyFrame, FinDefs, pool, plane
<1>2. \A o \in Owners, p \in Positions : Allocate(o, p) => CopyFrame
  BY DEF Allocate, CopyFrame, FinDefs, pool, plane
<1>3. \A o \in Owners, p \in Positions, k \in Keys : Pin(o, p, k) => CopyFrame
  BY DEF Pin, CopyFrame, FinDefs, pool, plane
<1>4. \A o \in Owners, p \in Positions, k \in Keys : Clone(o, p, k) => Create
  BY <1>0, <1>00 DEF Clone, Create, Copy, FinDefs, pool, plane
<1>5. \A o \in Owners, p \in Positions, k \in Keys : Load(o, p, k) => Create
  BY <1>00 DEF Load, Create, Copy, FinDefs, pool, plane
<1>6. \A o \in Owners, k \in Keys : Save(o, k) => Create
  BY <1>00 DEF Save, Create, Copy, FinDefs, pool, plane
<1>7. \A o \in Owners, k \in Keys : Restore(o, k) => Create
  BY <1>00 DEF Restore, Create, Copy, FinDefs, pool, plane
<1>8. \A g \in Groups, k \in Keys : Store(g, k) => Create
  BY <1>00 DEF Store, Create, Copy, FinDefs, pool, plane
<1>9. \A k \in Keys : Evict(k) => CopyFrame
  BY DEF Evict, CopyFrame, FinDefs, pool, plane
<1>10. \A k \in Keys : EvictHost(k) => CopyFrame
  BY DEF EvictHost, CopyFrame, FinDefs, pool, plane
<1>11. \A h \in handoff : ExecMap(h) \/ DropCompletion(h) => CopyFrame
  BY DEF ExecMap, DropCompletion, CopyFrame, FinDefs, pool, plane
<1>12. \A r \in requests : TakeRelease(r) => TakeOther(r)
  BY DEF TakeRelease, ReleaseUnits, TakeOther, FinDefs, pool, plane
<1>13. \A r \in requests : TakeDetach(r) => TakeOther(r)
  BY <1>0 DEF TakeDetach, ReleaseUnits, TakeOther, FinDefs, pool, plane
<1>14. \A r \in requests : TakeCommit(r) => TakeOther(r)
  BY DEF TakeCommit, TakeOther, FinDefs, pool, plane
<1>15. \A r \in requests : TakeLend(r) => TakeOther(r)
  BY DEF TakeLend, TakeOther, FinDefs, pool, plane
<1>16. \A r \in requests : TakeReplicate(r) => TakeOther(r)
  BY DEF TakeReplicate, TakeOther, FinDefs, pool, plane
<1>17. \A d \in deferred : ReleaseDue(d) \/ CommitDue(d) => CopyFrame
  BY DEF ReleaseDue, CommitDue, CopyFrame, FinDefs, pool, plane
<1>18. \A d \in deferred : LendDue(d) \/ ReplicateDue(d) => CopyFrame
  BY DEF LendDue, ReplicateDue, CopyFrame, FinDefs, pool, plane
<1>19. \A o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {NONE} : Import(o, ps, l) => CopyFrame
  BY DEF Import, CopyFrame, FinDefs, pool, plane
<1>20. \A o \in Owners : Borrow(o) => CopyFrame
  BY DEF Borrow, CopyFrame, FinDefs, pool, plane
<1>21. \A t \in tasks : GiveBack(t) \/ ReleaseBorrow(t) => CopyFrame
  BY DEF GiveBack, ReleaseBorrow, CopyFrame, FinDefs, pool, plane
<1>22. \A t \in tasks : BorrowerGone(t) \/ Revoked(t) => CopyFrame
  BY DEF BorrowerGone, Revoked, CopyFrame, FinDefs, pool, plane
<1>23. \A t \in tasks : ImportLost(t) \/ LostEnd(t) => CopyFrame
  BY DEF ImportLost, LostEnd, CopyFrame, FinDefs, pool, plane
<1>24. \A t \in tasks, ok \in BOOLEAN : ImportEnd(t, ok) \/ ReplicateEnd(t, ok) => CopyFrame
  BY DEF ImportEnd, ReplicateEnd, CopyFrame, FinDefs, pool, plane
<1>25. \A g \in Groups, o \in Owners, p \in Positions : MapEarly(g, o, p) => CopyFrame
  BY DEF MapEarly, CopyFrame, FinDefs, pool, plane
<1>26. \A e \in Epochs : CommitUpdate(e) \/ Rollback(e) => CopyFrame
  BY DEF CommitUpdate, Rollback, CopyFrame, FinDefs, pool, plane
<1>27. \A u \in AllUnits : Shrink(u) \/ Grow(u) => CopyFrame
  BY DEF Shrink, Grow, CopyFrame, FinDefs, pool, plane
<1>28. \A o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {NONE} : Follow(o, ps, l) => CopyFrame
  BY DEF Follow, CopyFrame, FinDefs, pool, plane
\* A swap asks for one copy per position of the lend at once: the numbers
\* ncopy + 1 to its new count, none of them done.
<1>29. ASSUME NEW o \in Owners, SwapOut(o) PROVE Create
  <2> DEFINE ps == {p \in Positions : table[o][p] # Empty}
  <2>1. PICK n \in (ncopy + 1) .. MaxCopies :
          \E w \in [ps -> HostUnits], id \in [ps -> (ncopy + 1) .. n] :
            /\ copies' = copies \cup
                 {[Copy("swap", o, p, NONE, ogroup[o], table[o][p].u, w[p]) EXCEPT !.id = id[p]] :
                    p \in ps}
            /\ ncopy' = n
    BY <1>29 DEF SwapOut
  <2>2. PICK w \in [ps -> HostUnits], id \in [ps -> (ncopy + 1) .. n] :
          /\ copies' = copies \cup
               {[Copy("swap", o, p, NONE, ogroup[o], table[o][p].u, w[p]) EXCEPT !.id = id[p]] :
                  p \in ps}
          /\ ncopy' = n
    BY <2>1
  <2>3. \A p \in ps :
          LET x == [Copy("swap", o, p, NONE, ogroup[o], table[o][p].u, w[p]) EXCEPT !.id = id[p]]
          IN  x.id = id[p] /\ ~x.done /\ ~x.fill
    BY DEF Copy
  <2>4. \A x \in copies' \ copies :
          /\ x.id \in (ncopy + 1) .. ncopy'
          /\ ~x.done /\ (x.fill => x.kind \in {"load", "store", "restore"})
    BY <2>2, <2>3
  <2>5. UNCHANGED <<requests, inflight, launched, deferred>>
    BY <1>29 DEF SwapOut, plane
  <2> QED
    BY <2>1, <2>2, <2>4, <2>5 DEF Create, FinDefs
<1>30. \A o \in Owners, e \in Epochs : Transfer(o, e) => CopyFrame
  BY DEF Transfer, CopyFrame, FinDefs, pool, plane
<1>31. \A o, l \in Owners, ps \in SUBSET Positions : TransferImport(o, ps, l) => CopyFrame
  BY DEF TransferImport, CopyFrame, FinDefs, pool, plane
<1>32. \A o, l \in Owners, ps \in SUBSET Positions : Take(o, l, ps) => CopyFrame
  BY DEF Take, CopyFrame, FinDefs, pool, plane
\* A zero-copy return is a step of GiveBack or of ReleaseBorrow.
<1>33. \A o, l \in Owners : ImportReturn(o, l) => CopyFrame
  BY <1>21 DEF ImportReturn
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14,
     <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21, <1>22, <1>23, <1>24, <1>25, <1>26, <1>27,
     <1>28, <1>29, <1>30, <1>31, <1>32, <1>33
  DEF Serving, CopyMoves

LEMMA CopyNext ==
  ASSUME IndInv, [Next]_vars
  PROVE  CopyMoves
<1>1. CASE Serving /\ UNCHANGED rare
  BY <1>1, CopyServing
<1>2. \A k \in Keys, g \in Groups : Prefetch(k, g) => CopyFrame
  BY DEF Prefetch, CopyFrame, FinDefs, pool, plane
<1>3. \A k \in Keys : StoreRemote(k) \/ EvictNot(k) \/ StoreOffered(k) => CopyFrame
  BY DEF StoreRemote, EvictNot, StoreOffered, CopyFrame, FinDefs, pool, plane
<1>4. \A t \in tasks : Deadline(t) => CopyFrame
  BY DEF Deadline, CopyFrame, FinDefs, pool, plane
<1>5. \A t \in tasks, ok \in BOOLEAN : PrefetchEnd(t, ok) \/ PutEnd(t, ok) => CopyFrame
  BY DEF PrefetchEnd, PutEnd, CopyFrame, FinDefs, pool, plane
<1>6. CASE UNCHANGED vars
  BY <1>6 DEF CopyMoves, CopyFrame, FinDefs, vars, pool, plane
<1>7. CASE \E e \in Epochs : Lose(e)
  BY <1>7 DEF CopyMoves
<1>8. CASE \/ \E k \in Keys, g \in Groups : Prefetch(k, g)
           \/ \E k \in Keys : StoreRemote(k)
           \/ \E t \in tasks : Deadline(t)
           \/ \E t \in tasks, ok \in BOOLEAN : PrefetchEnd(t, ok) \/ PutEnd(t, ok)
           \/ \E k \in Keys : EvictNot(k) \/ StoreOffered(k)
  <2>1. CopyFrame
    BY <1>2, <1>3, <1>4, <1>5, <1>8
  <2> QED
    BY <2>1 DEF CopyMoves
<1> QED
  BY <1>1, <1>6, <1>7, <1>8 DEF Next

-----------------------------------------------------------------------------
(* CopyAux is kept by every step.                                          *)

(* A copy and a stamped request are records of their fields alone.         *)
LEMMA CopyShape ==
  IndInv => /\ \A c \in copies :
                 c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
                      read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
                      seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
            /\ \A r \in requests :
                 r = [kind |-> r.kind, e |-> r.e, o |-> r.o, ps |-> r.ps, p |-> r.p, k |-> r.k,
                      c |-> r.c, ok |-> r.ok, to |-> r.to, after |-> r.after, by |-> r.by, sg |-> r.sg]
  BY DEF IndInv, TypeInv

(* An issued request adds one record; a finish request is stamped by its    *)
(* copy's group alone.                                                     *)
IssueAdds ==
    \E x : /\ requests' = requests \cup {x}
           /\ x.kind = "finish" => \A c \in copies : c.id = x.c => x.sg \subseteq {c.g}
           /\ x.by = {}

LEMMA IssueShape ==
  ASSUME IndInv, Issue
  PROVE  IssueAdds /\ Cardinality(requests) < MaxRequests
         /\ UNCHANGED <<copies, ncopy, deferred, inflight, launched>>
<1>1. \A c, x \in copies : x.id = c.id => x = c
  BY DEF IndInv, CopiesOk
<1>2. \A e, o, ps, p, k, cc, ok :
        LET x == Issued(Request("finish", e, o, ps, p, k, cc, ok))
        IN  \A c \in copies : c.id = x.c => x.sg \subseteq {c.g}
  BY <1>1 DEF Issued, Request
<1>3. \A kind, e, o, ps, p, k, cc, ok : Issued(Request(kind, e, o, ps, p, k, cc, ok)).by = {}
  BY DEF Issued, Request
<1>4. \A e, o, p, g : Issued([Request("replicate", e, o, {}, p, NONE, 0, FALSE) EXCEPT !.to = g]).by = {}
  BY DEF Issued, Request
<1>5. \A kind, e, o, ps, p, k, cc, ok : Issued(Request(kind, e, o, ps, p, k, cc, ok)).kind = kind
  BY DEF Issued, Request
<1>6. \A e, o, p, g : Issued([Request("replicate", e, o, {}, p, NONE, 0, FALSE) EXCEPT !.to = g]).kind = "replicate"
  BY DEF Issued, Request
<1> QED
  BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF Issue, IssueAdds, plane, pool

LEMMA AuxFrame ==
  ASSUME IndInv, CopyAux, CopyFrame
  PROVE  CopyAux'
<1>1. \A i : Ends(i)' <=> Ends(i)
  BY DEF CopyFrame, FinDefs, Ends
<1> QED
  BY <1>1 DEF CopyAux, CopyFrame, FinDefs

LEMMA AuxCreate ==
  ASSUME IndInv, CopyAux, Create
  PROVE  CopyAux'
<1>1. \A i : Ends(i)' <=> Ends(i)
  BY DEF Create, FinDefs, Ends
<1>2. \A r \in requests : r.kind = "finish" => r.c \in 1 .. ncopy
  BY DEF IndInv, RequestsOk
<1>3. IsFiniteSet(requests')
  BY DEF CopyAux, Create
<1>4. (\A r \in requests, c \in copies : (r.kind = "finish" /\ r.c = c.id) => r.sg \subseteq {c.g})'
  <2> SUFFICES ASSUME NEW r \in requests', NEW c \in copies', r.kind = "finish", r.c = c.id
               PROVE  r.sg \subseteq {c.g}
    OBVIOUS
  <2>0. ncopy \in Nat /\ r \in requests
    BY DEF IndInv, TypeInv, TypeOK, Create
  <2>1. c \in copies
    BY <1>2, <2>0 DEF Create
  <2> QED
    BY <2>1 DEF Create, CopyAux
<1>5. (\A c \in copies :
         c.done => \/ Ends(c.id)
                   \/ \E r \in requests :
                        r.kind = "finish" /\ r.c = c.id /\ r.e = GroupEpoch[c.g] /\ r.sg \subseteq r.by)'
  <2> SUFFICES ASSUME NEW c \in copies', c.done
               PROVE  (\/ Ends(c.id)
                       \/ \E r \in requests :
                            r.kind = "finish" /\ r.c = c.id /\ r.e = GroupEpoch[c.g] /\ r.sg \subseteq r.by)'
    OBVIOUS
  <2>1. c \in copies
    BY DEF Create
  <2> QED
    BY <1>1, <2>1 DEF Create, CopyAux
<1>6. (\A c \in copies : c.fill => c.kind \in {"load", "store", "restore"})'
  BY DEF Create, CopyAux
<1>7. (\A d \in FinDefs : \A g \in Groups : d.after[g] <= launched[g])'
  BY DEF Create, CopyAux
<1> QED
  BY <1>3, <1>4, <1>5, <1>6, <1>7 DEF CopyAux

LEMMA AuxTakeOther ==
  ASSUME IndInv, CopyAux, NEW r \in requests, TakeOther(r)
  PROVE  CopyAux'
<1>1. \A i : Ends(i)' <=> Ends(i)
  BY DEF TakeOther, FinDefs, Ends
<1>2. IsFiniteSet(requests')
  BY FS_RemoveElement DEF CopyAux, TakeOther
<1> QED
  BY <1>1, <1>2 DEF CopyAux, TakeOther, FinDefs

LEMMA AuxIssue ==
  ASSUME IndInv, CopyAux, Issue
  PROVE  CopyAux'
<1>1. IssueAdds /\ UNCHANGED <<copies, ncopy, deferred, inflight, launched>>
  BY IssueShape
<1>2. PICK x : /\ requests' = requests \cup {x}
               /\ x.kind = "finish" => \A c \in copies : c.id = x.c => x.sg \subseteq {c.g}
  BY <1>1 DEF IssueAdds
<1>3. IsFiniteSet(requests')
  BY <1>2, FS_AddElement DEF CopyAux
<1>4. \A i : Ends(i)' <=> Ends(i)
  BY <1>1 DEF Ends
<1> QED
  BY <1>1, <1>2, <1>3, <1>4 DEF CopyAux, FinDefs

LEMMA AuxStamp ==
  ASSUME IndInv, CopyAux, NEW g \in Groups, NEW r \in requests, ExecStamp(g, r)
  PROVE  CopyAux'
<1>0. /\ \A c \in copies :
           c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
                read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
                seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
      /\ r = [kind |-> r.kind, e |-> r.e, o |-> r.o, ps |-> r.ps, p |-> r.p, k |-> r.k,
              c |-> r.c, ok |-> r.ok, to |-> r.to, after |-> r.after, by |-> r.by, sg |-> r.sg]
  BY CopyShape
<1> DEFINE r2 == [r EXCEPT !.after[g] = launched[g], !.by = @ \cup {g}]
<1>1. r2.kind = r.kind /\ r2.c = r.c /\ r2.e = r.e /\ r2.sg = r.sg /\ r2.by = r.by \cup {g}
  BY <1>0
<1>2. ~(r.sg \subseteq r.by)
  BY DEF ExecStamp, StampGroups
<1>3. \/ requests' = requests \ {r}
      \/ requests' = (requests \ {r}) \cup {r2}
  BY DEF ExecStamp
<1>4. IsFiniteSet(requests')
  BY <1>3, FS_RemoveElement, FS_AddElement DEF CopyAux
<1>5. UNCHANGED <<deferred, launched, ncopy>>
  BY DEF ExecStamp
<1>6. \A x \in copies' : \E c \in copies :
        x.id = c.id /\ x.g = c.g /\ x.done = c.done /\ x.fill = c.fill /\ x.kind = c.kind
  BY <1>0 DEF ExecStamp
<1>7. \A i : Ends(i)' <=> Ends(i)
  BY <1>5 DEF Ends
<1>8. \A c, x \in copies : x.id = c.id => x = c
  BY DEF IndInv, CopiesOk
<1>9. (\A rr \in requests, c \in copies : (rr.kind = "finish" /\ rr.c = c.id) => rr.sg \subseteq {c.g})'
  BY <1>1, <1>3, <1>6 DEF CopyAux
<1>10. (\A c \in copies :
          c.done => \/ Ends(c.id)
                    \/ \E rr \in requests :
                         rr.kind = "finish" /\ rr.c = c.id /\ rr.e = GroupEpoch[c.g] /\ rr.sg \subseteq rr.by)'
  BY <1>2, <1>3, <1>6, <1>7 DEF CopyAux
<1> QED
  BY <1>4, <1>5, <1>6, <1>9, <1>10 DEF CopyAux, FinDefs

LEMMA AuxLaunch ==
  ASSUME IndInv, CopyAux, NEW g \in Groups, Launch(g)
  PROVE  CopyAux'
<1>0. \A c \in copies :
        c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
             read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
             seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
  BY CopyShape
<1>1. \A x \in copies' : \E c \in copies :
        x.id = c.id /\ x.g = c.g /\ x.done = c.done /\ x.fill = c.fill /\ x.kind = c.kind
  BY <1>0 DEF Launch
<1>2. UNCHANGED <<requests, deferred, ncopy>> /\ launched' = [launched EXCEPT ![g] = @ + 1]
  BY DEF Launch
<1>3. \A i : Ends(i)' <=> Ends(i)
  BY <1>2 DEF Ends
<1>4. launched \in [Groups -> 0 .. MaxBatch]
  BY DEF IndInv, TypeInv, TypeOK
<1>5. IsFiniteSet(requests')
  BY <1>2 DEF CopyAux
<1>6. (\A r \in requests, c \in copies : (r.kind = "finish" /\ r.c = c.id) => r.sg \subseteq {c.g})'
  BY <1>1, <1>2 DEF CopyAux
<1>7. (\A c \in copies :
         c.done => \/ Ends(c.id)
                   \/ \E r \in requests :
                        r.kind = "finish" /\ r.c = c.id /\ r.e = GroupEpoch[c.g] /\ r.sg \subseteq r.by)'
  <2> SUFFICES ASSUME NEW x \in copies', x.done
               PROVE  (\/ Ends(x.id)
                       \/ \E r \in requests :
                            r.kind = "finish" /\ r.c = x.id /\ r.e = GroupEpoch[x.g] /\ r.sg \subseteq r.by)'
    OBVIOUS
  <2>1. PICK c \in copies : x.id = c.id /\ x.g = c.g /\ x.done = c.done
    BY <1>1
  <2> QED
    BY <1>2, <1>3, <2>1 DEF CopyAux
<1>8. (\A c \in copies : c.fill => c.kind \in {"load", "store", "restore"})'
  BY <1>1 DEF CopyAux
<1>9. (\A d \in FinDefs : \A gg \in Groups : d.after[gg] <= launched[gg])'
  <2> SUFFICES ASSUME NEW d \in FinDefs', NEW gg \in Groups
               PROVE  d.after[gg] <= launched'[gg]
    OBVIOUS
  <2>1. d \in FinDefs /\ d.after[gg] <= launched[gg]
    BY <1>2 DEF CopyAux, FinDefs
  <2>2. d.after \in [Groups -> 0 .. MaxBatch]
    BY <2>1 DEF FinDefs, IndInv, TypeInv, Stamps
  <2>3. launched'[gg] \in {launched[gg], launched[gg] + 1}
    BY <1>2, <1>4
  <2> QED
    BY <1>4, <2>1, <2>2, <2>3
<1> QED
  BY <1>5, <1>6, <1>7, <1>8, <1>9 DEF CopyAux

LEMMA AuxEnd ==
  ASSUME IndInv, CopyAux, NEW b \in inflight, EndBatch(b)
  PROVE  CopyAux'
<1>1. UNCHANGED <<requests, copies, deferred, ncopy, launched>>
  BY DEF EndBatch, pool, plane
<1>2. \A i : Ends(i)' <=> Ends(i)
  BY <1>1 DEF Ends
<1> QED
  BY <1>1, <1>2 DEF CopyAux, FinDefs

LEMMA AuxExecFinish ==
  ASSUME IndInv, CopyAux, NEW c \in copies, NEW ok \in BOOLEAN, ExecFinish(c, ok)
  PROVE  CopyAux'
<1>0. /\ \A x \in copies :
           x = [id |-> x.id, kind |-> x.kind, o |-> x.o, p |-> x.p, k |-> x.k, g |-> x.g,
                read |-> x.read, write |-> x.write, fill |-> x.fill, parts |-> x.parts,
                seq |-> x.seq, done |-> x.done, stopped |-> x.stopped]
      /\ \A c1, x \in copies : x.id = c1.id => x = c1
  BY CopyShape DEF IndInv, CopiesOk
<1> DEFINE cd == [c EXCEPT !.done = TRUE]
           q == [Request("finish", GroupEpoch[c.g], NONE, {}, NONE, NONE, c.id, ok)
                   EXCEPT !.after[c.g] = launched[c.g], !.by = {c.g}, !.sg = {c.g}]
<1>1. cd.id = c.id /\ cd.g = c.g /\ cd.done /\ cd.fill = c.fill /\ cd.kind = c.kind
  BY <1>0
<1>2. q.kind = "finish" /\ q.c = c.id /\ q.e = GroupEpoch[c.g] /\ q.sg = {c.g} /\ q.by = {c.g}
  BY DEF Request
<1>3. copies' = (copies \ {c}) \cup {cd} /\ requests' = requests \cup {q}
      /\ UNCHANGED <<deferred, launched>>
  BY DEF ExecFinish
<1>4. IsFiniteSet(requests')
  BY <1>3, FS_AddElement DEF CopyAux
<1>5. \A i : Ends(i)' <=> Ends(i)
  BY <1>3 DEF Ends
<1>6. (\A rr \in requests, x \in copies : (rr.kind = "finish" /\ rr.c = x.id) => rr.sg \subseteq {x.g})'
  BY <1>0, <1>1, <1>2, <1>3 DEF CopyAux
<1>7. (\A x \in copies :
          x.done => \/ Ends(x.id)
                    \/ \E rr \in requests :
                         rr.kind = "finish" /\ rr.c = x.id /\ rr.e = GroupEpoch[x.g] /\ rr.sg \subseteq rr.by)'
  BY <1>1, <1>2, <1>3, <1>5 DEF CopyAux
<1> QED
  BY <1>1, <1>3, <1>4, <1>6, <1>7 DEF CopyAux, FinDefs

LEMMA AuxTakeFinish ==
  ASSUME IndInv, CopyAux, NEW r \in requests, TakeFinish(r)
  PROVE  CopyAux'
<1>1. requests' = requests \ {r} /\ UNCHANGED <<copies, launched>>
      /\ r.kind = "finish" /\ Submittable(r)
  BY DEF TakeFinish
<1>2. deferred \subseteq deferred'
  BY DEF TakeFinish
<1>3. \A d \in deferred' \ deferred : d.kind = "finish" /\ d.c = r.c /\ d.after = r.after
  BY DEF TakeFinish
<1>4. (\E c \in copies : c.id = r.c /\ GroupEpoch[c.g] = r.e) /\ ~Ends(r.c) => Ends(r.c)'
  <2>1. On("R1")
    BY Design DEF On, AllRules
  <2> QED
    BY <2>1 DEF TakeFinish, Ends
<1>5. IsFiniteSet(requests')
  BY <1>1, FS_RemoveElement DEF CopyAux
<1>6. \A i : Ends(i) => Ends(i)'
  BY <1>2 DEF Ends
<1>7. \A g \in Groups : r.after[g] <= launched[g]
  BY DEF IndInv, RequestsOk
<1>8. (\A c \in copies :
          c.done => \/ Ends(c.id)
                    \/ \E rr \in requests :
                         rr.kind = "finish" /\ rr.c = c.id /\ rr.e = GroupEpoch[c.g] /\ rr.sg \subseteq rr.by)'
  BY <1>1, <1>4, <1>6 DEF CopyAux, Submittable, StampGroups
<1> QED
  BY <1>1, <1>2, <1>3, <1>5, <1>7, <1>8 DEF CopyAux, FinDefs

(* The end of copy d.c removes that copy and its deferred end.             *)
LEMMA FinishShape ==
  ASSUME NEW d, FinishDue(d)
  PROVE  /\ d \in deferred /\ d.kind = "finish" /\ deferred' = deferred \ {d}
         /\ \E c \in copies : c.id = d.c /\ copies' = copies \ {c}
         /\ UNCHANGED <<requests, launched, inflight, ncopy>>
  BY DEF FinishDue

LEMMA AuxFinishDue ==
  ASSUME IndInv, CopyAux, NEW d \in deferred, FinishDue(d)
  PROVE  CopyAux'
<1>1. PICK c \in copies : c.id = d.c /\ copies' = copies \ {c}
  BY FinishShape
<1>2. d.kind = "finish" /\ deferred' = deferred \ {d} /\ UNCHANGED <<requests, launched>>
  BY FinishShape
<1>3. \A c1, x \in copies : x.id = c1.id => x = c1
  BY DEF IndInv, CopiesOk
<1>4. \A x \in copies' : Ends(x.id) => Ends(x.id)'
  BY <1>1, <1>2, <1>3 DEF Ends
<1> QED
  BY <1>1, <1>2, <1>4 DEF CopyAux, FinDefs

LEMMA AuxLose ==
  ASSUME IndInv, CopyAux, NEW e \in Epochs, Lose(e)
  PROVE  CopyAux'
<1> DEFINE cps == {c \in copies : ~(GroupEpoch[c.g] = e)}
<1>1. /\ requests' = {r \in requests : r.e # e}
      /\ copies' = cps
      /\ deferred' \subseteq deferred
      /\ \A d \in deferred : (d.kind = "finish" /\ \A c \in copies \ cps : c.id # d.c) => d \in deferred'
      /\ UNCHANGED launched
  BY DEF Lose
<1>2. IsFiniteSet(requests')
  BY <1>1, FS_Subset DEF CopyAux
<1>3. \A c1, x \in copies : x.id = c1.id => x = c1
  BY DEF IndInv, CopiesOk
<1>4. \A x \in copies' : Ends(x.id) => Ends(x.id)'
  BY <1>1, <1>3 DEF Ends
<1> QED
  BY <1>1, <1>2, <1>4 DEF CopyAux, FinDefs

LEMMA AuxKept ==
  ASSUME IndInv, CopyAux, [Next]_vars
  PROVE  CopyAux'
<1>1. CopyMoves
  BY CopyNext
<1> QED
  BY <1>1, AuxFrame, AuxCreate, AuxTakeOther, AuxIssue, AuxStamp, AuxLaunch, AuxEnd,
     AuxExecFinish, AuxTakeFinish, AuxFinishDue, AuxLose
  DEF CopyMoves

THEOREM CopyInvariant == Spec => [](IndInv /\ CopyAux)
<1>1. Init => CopyAux
  BY FS_EmptySet DEF Init, CopyAux, FinDefs
<1>2. IndInv /\ CopyAux /\ [Next]_vars => CopyAux'
  BY AuxKept
<1> QED
  BY <1>1, <1>2, Invariant, PTL DEF Spec

-----------------------------------------------------------------------------
(* What a step does to a copy's end: a deferred end stays until its copy  *)
(* goes; a stamped finish request of the copy's session stays until the   *)
(* end is deferred; an unstamped one is stamped. Stated for copy i, under  *)
(* the invariants before and after the step.                              *)

Stage3(i) == Ends(i)
Stage2(i) == Answered(i) \/ Ends(i)
Stage1(i) == Asked(i) \/ Answered(i) \/ Ends(i)

CopyStep(i) ==
    /\ \A d \in FinDefs : d \in deferred' \/ ~Runs(d.c)'
    /\ Stage2(i) => Stage2(i)' \/ ~Runs(i)'
    /\ Stage1(i) => Stage1(i)' \/ ~Runs(i)'

Inv == IndInv /\ CopyAux

(* A step that keeps each copy's identity, group and Finish.               *)
SameCopies ==
    /\ \A c \in copies : \E x \in copies' : x.id = c.id /\ x.g = c.g /\ x.done = c.done
    /\ \A x \in copies' : \E c \in copies : x.id = c.id /\ x.g = c.g /\ x.done = c.done

LEMMA StepFrame ==
  ASSUME NEW i, CopyFrame
  PROVE  CopyStep(i)
  BY DEF CopyStep, CopyFrame, FinDefs, Stage1, Stage2, Asked, Answered, Ends, Own, Runs

LEMMA StepCreate ==
  ASSUME NEW i, Create
  PROVE  CopyStep(i)
<1>1. \A r : Own(r, i) => Own(r, i)'
  BY DEF Create, Own
<1>2. Ends(i)' <=> Ends(i)
  BY DEF Create, FinDefs, Ends
<1> QED
  BY <1>1, <1>2 DEF CopyStep, Create, FinDefs, Stage1, Stage2, Asked, Answered, Runs

LEMMA StepTakeOther ==
  ASSUME NEW i, NEW r \in requests, TakeOther(r)
  PROVE  CopyStep(i)
<1>1. \A x \in requests : Own(x, i) => x # r
  BY DEF TakeOther, Own
<1>2. Ends(i)' <=> Ends(i)
  BY DEF TakeOther, FinDefs, Ends
<1> QED
  BY <1>1, <1>2 DEF CopyStep, TakeOther, FinDefs, Stage1, Stage2, Asked, Answered, Own, Runs

LEMMA StepIssue ==
  ASSUME NEW i, IndInv, Issue
  PROVE  CopyStep(i)
<1>1. IssueAdds /\ UNCHANGED <<copies, ncopy, deferred, inflight, launched>>
  BY IssueShape
<1>2. requests \subseteq requests'
  BY <1>1 DEF IssueAdds
<1> QED
  BY <1>1, <1>2 DEF CopyStep, FinDefs, Stage1, Stage2, Asked, Answered, Own, Runs, Ends

LEMMA StepLaunch ==
  ASSUME NEW i, IndInv, NEW g \in Groups, Launch(g)
  PROVE  CopyStep(i)
<1>0. \A c \in copies :
        c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
             read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
             seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
  BY CopyShape
<1>1. SameCopies
  BY <1>0 DEF Launch, SameCopies
<1>2. UNCHANGED <<requests, deferred>>
  BY DEF Launch
<1>3. \A r : Own(r, i) <=> Own(r, i)'
  BY <1>1 DEF Own, SameCopies
<1> QED
  BY <1>1, <1>2, <1>3 DEF CopyStep, FinDefs, Stage1, Stage2, Asked, Answered, Runs, Ends, SameCopies

LEMMA StepEnd ==
  ASSUME NEW i, NEW b, EndBatch(b)
  PROVE  CopyStep(i)
  BY DEF EndBatch, pool, plane, CopyStep, FinDefs, Stage1, Stage2, Asked, Answered, Own, Runs, Ends

LEMMA StepExecFinish ==
  ASSUME NEW i, IndInv, NEW c \in copies, NEW ok \in BOOLEAN, ExecFinish(c, ok)
  PROVE  CopyStep(i)
<1>0. \A x \in copies :
        x = [id |-> x.id, kind |-> x.kind, o |-> x.o, p |-> x.p, k |-> x.k, g |-> x.g,
             read |-> x.read, write |-> x.write, fill |-> x.fill, parts |-> x.parts,
             seq |-> x.seq, done |-> x.done, stopped |-> x.stopped]
  BY CopyShape
<1>1. \A x \in copies : \E y \in copies' : y.id = x.id /\ y.g = x.g
  BY <1>0 DEF ExecFinish
<1>2. \A y \in copies' : \E x \in copies : y.id = x.id
  BY <1>0 DEF ExecFinish
<1>3. requests \subseteq requests' /\ UNCHANGED deferred
  BY DEF ExecFinish
<1>4. \A r : Own(r, i) => Own(r, i)'
  BY <1>1 DEF Own
<1> QED
  BY <1>1, <1>2, <1>3, <1>4 DEF CopyStep, FinDefs, Stage1, Stage2, Asked, Answered, Runs, Ends

(* A stamp of copy i's finish request of its session leaves the request   *)
(* stamped, or, for a copy whose Finish returned, leaves what that Finish  *)
(* left (CopyAux).                                                        *)
LEMMA StepStamp ==
  ASSUME NEW i, Inv, Inv', NEW g \in Groups, NEW r \in requests, ExecStamp(g, r)
  PROVE  CopyStep(i)
<1>0. /\ \A c \in copies :
           c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
                read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
                seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
      /\ r = [kind |-> r.kind, e |-> r.e, o |-> r.o, ps |-> r.ps, p |-> r.p, k |-> r.k,
              c |-> r.c, ok |-> r.ok, to |-> r.to, after |-> r.after, by |-> r.by, sg |-> r.sg]
  BY CopyShape DEF Inv
<1> DEFINE r2 == [r EXCEPT !.after[g] = launched[g], !.by = @ \cup {g}]
<1>1. r2.kind = r.kind /\ r2.c = r.c /\ r2.e = r.e /\ r2.sg = r.sg /\ r2.by = r.by \cup {g}
  BY <1>0
<1>2. g \in r.sg /\ g \notin r.by
  BY DEF ExecStamp, StampGroups
<1>3. SameCopies
  BY <1>0 DEF ExecStamp, SameCopies
<1>4. UNCHANGED deferred
  BY DEF ExecStamp
<1>5. \A x : Own(x, i) <=> Own(x, i)'
  BY <1>3 DEF Own, SameCopies
<1>6. CASE r.kind = "finish" /\ \E c \in copies : c.id = r.c /\ c.done
  <2>1. requests' = requests \ {r} /\ copies' = copies
    BY <1>6 DEF ExecStamp
  <2> QED
    BY <1>2, <1>4, <1>5, <1>6, <2>1 DEF CopyStep, FinDefs, Stage1, Stage2, Asked, Answered,
       Runs, Ends, Own, Inv, CopyAux
  \* PICK the done copy; it stays, so CopyAux' gives its deferred end or a
  \* stamped request.
<1>7. CASE ~(r.kind = "finish" /\ \E c \in copies : c.id = r.c /\ c.done)
  <2>1. requests' = (requests \ {r}) \cup {r2}
    BY <1>7 DEF ExecStamp
  <2>2. Own(r, i) => r2.sg \subseteq r2.by
    \* r's groups are its copy's group (CopyAux), and g is among them.
    BY <1>1, <1>2 DEF Own, Inv, CopyAux
  \* Stated of r2 unprimed: Own(r2, i)' would prime the launched words in r2.
  <2>3. Own(r, i) => \E x \in copies' : x.id = i /\ r2.e = GroupEpoch[x.g]
    BY <1>1, <1>3 DEF Own, SameCopies
  <2>4. \A x \in requests : x # r => x \in requests'
    BY <2>1
  <2>5. r2 \in requests'
    BY <2>1
  <2>6. Ends(i) => Ends(i)'
    BY <1>4 DEF Ends
  <2>7. Answered(i) => Answered(i)'
    <3>1. SUFFICES ASSUME NEW x \in requests, Own(x, i), x.sg \subseteq x.by
                   PROVE  Answered(i)'
      BY DEF Answered
    <3>2. x # r
      BY <1>2, <3>1
    <3> QED
      BY <3>1, <3>2, <2>4, <1>5 DEF Answered
  <2>8. Asked(i) => Asked(i)' \/ Answered(i)'
    <3>1. SUFFICES ASSUME NEW x \in requests, Own(x, i), ~(x.sg \subseteq x.by)
                   PROVE  Asked(i)' \/ Answered(i)'
      BY DEF Asked
    <3>2. CASE x = r
      BY <3>1, <3>2, <1>1, <2>2, <2>3, <2>5 DEF Answered, Own
    <3>3. CASE x # r
      BY <3>1, <3>3, <2>4, <1>5 DEF Asked
    <3> QED
      BY <3>2, <3>3
  <2>9. \A d \in FinDefs : d \in deferred'
    BY <1>4 DEF FinDefs
  <2> QED
    BY <2>6, <2>7, <2>8, <2>9 DEF CopyStep, Stage1, Stage2
<1> QED
  BY <1>6, <1>7

LEMMA StepTakeFinish ==
  ASSUME NEW i, IndInv, NEW r \in requests, TakeFinish(r)
  PROVE  CopyStep(i)
<1>1. requests' = requests \ {r} /\ UNCHANGED copies /\ deferred \subseteq deferred'
      /\ r.kind = "finish" /\ Submittable(r)
  BY DEF TakeFinish
<1>2. On("R1")
  BY Design DEF On, AllRules
<1>3. Own(r, i) /\ ~Ends(i) => Ends(i)'
  BY <1>2 DEF TakeFinish, Ends, Own
<1>4. \A x \in requests : Own(x, i) /\ ~(x.sg \subseteq x.by) => x # r
  BY <1>1 DEF Submittable, StampGroups
<1>5. \A x : Own(x, i) <=> Own(x, i)'
  BY <1>1 DEF Own
<1>6. Ends(i) => Ends(i)'
  BY <1>1 DEF Ends
<1> QED
  BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF CopyStep, FinDefs, Stage1, Stage2, Asked, Answered, Runs

LEMMA StepFinishDue ==
  ASSUME NEW i, IndInv, NEW d0 \in deferred, FinishDue(d0)
  PROVE  CopyStep(i)
<1>1. PICK c0 \in copies : c0.id = d0.c /\ copies' = copies \ {c0}
  BY FinishShape
<1>2. d0.kind = "finish" /\ deferred' = deferred \ {d0} /\ UNCHANGED requests
  BY FinishShape
<1>3. \A c1, x \in copies : x.id = c1.id => x = c1
  BY DEF IndInv, CopiesOk
<1>4. \A d \in FinDefs : d \in deferred' \/ ~Runs(d.c)'
  BY <1>1, <1>2, <1>3 DEF FinDefs, Runs
<1>5. CASE c0.id = i
  BY <1>1, <1>3, <1>4, <1>5 DEF CopyStep, Runs
<1>6. CASE c0.id # i
  <2>1. \A x : Own(x, i) <=> Own(x, i)'
    BY <1>1, <1>6 DEF Own
  <2>2. Ends(i) <=> Ends(i)'
    BY <1>1, <1>2, <1>6 DEF Ends
  <2> QED
    BY <1>2, <1>4, <2>1, <2>2 DEF CopyStep, Stage1, Stage2, Asked, Answered
<1> QED
  BY <1>5, <1>6

LEMMA StepLose ==
  ASSUME NEW i, IndInv, NEW e \in Epochs, Lose(e)
  PROVE  CopyStep(i)
<1> DEFINE cps == {c \in copies : ~(GroupEpoch[c.g] = e)}
<1>1. /\ requests' = {r \in requests : r.e # e}
      /\ copies' = cps
      /\ \A d \in deferred : (d.kind = "finish" /\ \A c \in copies \ cps : c.id # d.c) => d \in deferred'
      /\ deferred' \subseteq deferred
  BY DEF Lose
<1>2. \A c1, x \in copies : x.id = c1.id => x = c1
  BY DEF IndInv, CopiesOk
<1>3. \A d \in FinDefs : d \in deferred' \/ ~Runs(d.c)'
  BY <1>1, <1>2 DEF FinDefs, Runs
<1>4. CASE \E c \in copies : c.id = i /\ GroupEpoch[c.g] = e
  BY <1>1, <1>2, <1>3, <1>4 DEF CopyStep, Runs
<1>5. CASE ~\E c \in copies : c.id = i /\ GroupEpoch[c.g] = e
  <2>1. \A x \in requests : Own(x, i) => x \in requests' /\ Own(x, i)'
    BY <1>1, <1>5 DEF Own
  <2>2. Ends(i) => Ends(i)'
    BY <1>1, <1>2, <1>5 DEF Ends
  <2> QED
    BY <1>3, <2>1, <2>2 DEF CopyStep, Stage1, Stage2, Asked, Answered
<1> QED
  BY <1>4, <1>5

LEMMA StepAll ==
  ASSUME NEW i, Inv, Inv', [Next]_vars
  PROVE  CopyStep(i)
<1>1. CopyMoves
  BY CopyNext DEF Inv
<1> QED
  BY <1>1, StepFrame, StepCreate, StepTakeOther, StepIssue, StepStamp, StepLaunch, StepEnd,
     StepExecFinish, StepTakeFinish, StepFinishDue, StepLose
  DEF CopyMoves, Inv

-----------------------------------------------------------------------------
(* The batches in flight end: a stamp is reached. The measure counts each  *)
(* batch in flight once and each batch a group may still launch twice; a   *)
(* launch takes one of the latter and adds one of the former, an end      *)
(* takes one of the former.                                                *)

BatchKeys == {<<b.g, b.seq>> : b \in inflight}
Ahead == {x \in Groups \X (1 .. MaxBatch) : x[2] > launched[x[1]]}
Mb == Cardinality(BatchKeys) + 2 * Cardinality(Ahead)

(* A stamp no group has passed: each group launched what it names.         *)
Bounded(a) == \A g \in Groups : a[g] <= launched[g]

BatchMoves ==
    \/ inflight' = inflight /\ launched' = launched
    \/ \E g \in Groups : Launch(g)
    \/ \E b \in inflight : EndBatch(b)
    \/ \E e \in Epochs : Lose(e)

LEMMA BatchNext ==
  ASSUME IndInv, [Next]_vars
  PROVE  BatchMoves
<1>1. CopyMoves
  BY CopyNext
<1>2. Issue => UNCHANGED <<inflight, launched>>
  BY IssueShape
<1>3. \A g \in Groups, r \in requests : ExecStamp(g, r) => UNCHANGED <<inflight, launched>>
  BY DEF ExecStamp
<1>4. \A c \in copies, ok \in BOOLEAN : ExecFinish(c, ok) => UNCHANGED <<inflight, launched>>
  BY DEF ExecFinish
<1>5. \A r \in requests : TakeFinish(r) => UNCHANGED <<inflight, launched>>
  BY DEF TakeFinish
<1>6. \A d \in deferred : FinishDue(d) => UNCHANGED <<inflight, launched>>
  BY FinishShape
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF CopyMoves, BatchMoves, CopyFrame, Create, TakeOther

LEMMA BatchFinite ==
  ASSUME IndInv
  PROVE  /\ IsFiniteSet(BatchKeys) /\ IsFiniteSet(Ahead) /\ Mb \in Nat
         /\ BatchKeys \subseteq Groups \X (1 .. MaxBatch)
<1>1. IsFiniteSet(Groups \X (1 .. MaxBatch))
  BY CopyBounds, FS_Interval, FS_Product, Sizes
<1>2. BatchKeys \subseteq Groups \X (1 .. MaxBatch)
  <2>1. \A b \in inflight : b.g \in Groups /\ b.seq \in 1 .. launched[b.g]
    BY DEF IndInv, BatchesOk
  <2>2. launched \in [Groups -> 0 .. MaxBatch]
    BY DEF IndInv, TypeInv, TypeOK
  <2> QED
    BY <2>1, <2>2, Sizes DEF BatchKeys
<1>3. Ahead \subseteq Groups \X (1 .. MaxBatch)
  BY DEF Ahead
<1> QED
  BY <1>1, <1>2, <1>3, FS_Subset, FS_CardinalityType DEF Mb

LEMMA BatchStep ==
  ASSUME IndInv, IndInv', [Next]_vars
  PROVE  /\ Mb' \in Nat /\ Mb' <= Mb
         /\ (\E b \in inflight : EndBatch(b)) => Mb' < Mb
<1>0. IsFiniteSet(Groups \X (1 .. MaxBatch))
  BY CopyBounds, FS_Interval, FS_Product, Sizes
<1>1. /\ IsFiniteSet(BatchKeys) /\ IsFiniteSet(Ahead) /\ Mb \in Nat
      /\ IsFiniteSet(BatchKeys') /\ IsFiniteSet(Ahead') /\ Mb' \in Nat
  <2>1. IsFiniteSet(BatchKeys) /\ IsFiniteSet(Ahead) /\ Mb \in Nat
    BY BatchFinite
  <2>2. BatchKeys' \subseteq Groups \X (1 .. MaxBatch) /\ Ahead' \subseteq Groups \X (1 .. MaxBatch)
    <3>1. \A b \in inflight' : b.g \in Groups /\ b.seq \in 1 .. launched'[b.g]
      BY DEF IndInv, BatchesOk
    <3>2. launched' \in [Groups -> 0 .. MaxBatch]
      BY DEF IndInv, TypeInv, TypeOK
    <3> QED
      BY <3>1, <3>2, Sizes DEF BatchKeys, Ahead
  <2>3. IsFiniteSet(BatchKeys') /\ IsFiniteSet(Ahead')
    BY <1>0, <2>2, FS_Subset
  <2> QED
    BY <2>1, <2>3, FS_CardinalityType DEF Mb
<1>2. BatchMoves
  BY BatchNext
<1>3. CASE inflight' = inflight /\ launched' = launched
  <2>1. Mb' = Mb
    BY <1>3 DEF Mb, BatchKeys, Ahead
  <2>2. ~\E b \in inflight : EndBatch(b)
    BY <1>3 DEF EndBatch
  <2> QED
    BY <1>1, <2>1, <2>2
<1>4. ASSUME NEW g \in Groups, Launch(g)
      PROVE  Mb' < Mb
  <2> DEFINE x == <<g, launched[g] + 1>>
  <2>1. launched[g] < MaxBatch /\ launched' = [launched EXCEPT ![g] = @ + 1]
    BY <1>4 DEF Launch
  <2>2. launched \in [Groups -> 0 .. MaxBatch]
    BY DEF IndInv, TypeInv, TypeOK
  <2>3. BatchKeys' \subseteq BatchKeys \cup {x}
    BY <1>4 DEF Launch, BatchKeys
  <2>4. Ahead' = Ahead \ {x} /\ x \in Ahead
    <3>1. launched[g] \in 0 .. MaxBatch - 1
      BY <2>1, <2>2, Sizes
    <3>2. x \in Ahead
      BY <3>1, Sizes DEF Ahead
    <3>3. ASSUME NEW y \in Groups \X (1 .. MaxBatch)
          PROVE  y \in Ahead' <=> y \in Ahead /\ y # x
      <4>1. y = <<y[1], y[2]>> /\ y[1] \in Groups /\ y[2] \in 1 .. MaxBatch
        OBVIOUS
      <4>2. CASE y[1] = g
        <5>1. launched'[y[1]] = launched[g] + 1
          BY <2>1, <2>2, <4>2
        <5>2. y # x <=> y[2] # launched[g] + 1
          BY <4>1, <4>2
        <5> QED
          BY <3>1, <4>1, <4>2, <5>1, <5>2, Sizes DEF Ahead
      <4>3. CASE y[1] # g
        <5>1. launched'[y[1]] = launched[y[1]]
          BY <2>1, <2>2, <4>1, <4>3
        <5>2. y # x
          BY <4>3
        <5> QED
          BY <4>1, <5>1, <5>2 DEF Ahead
      <4> QED
        BY <4>2, <4>3
    <3>4. Ahead' \subseteq Groups \X (1 .. MaxBatch) /\ Ahead \subseteq Groups \X (1 .. MaxBatch)
      BY DEF Ahead
    <3> QED
      BY <3>2, <3>3, <3>4
  <2>5. IsFiniteSet(BatchKeys) /\ IsFiniteSet(Ahead)
    BY BatchFinite
  <2>6. Cardinality(BatchKeys') <= Cardinality(BatchKeys) + 1
    <3>1. IsFiniteSet(BatchKeys \cup {x})
          /\ Cardinality(BatchKeys \cup {x}) <= Cardinality(BatchKeys) + 1
      BY <2>5, FS_AddElement, FS_CardinalityType
    <3>2. Cardinality(BatchKeys') <= Cardinality(BatchKeys \cup {x})
      BY <2>3, <3>1, FS_Subset
    <3>3. Cardinality(BatchKeys') \in Nat /\ Cardinality(BatchKeys \cup {x}) \in Nat
          /\ Cardinality(BatchKeys) \in Nat
      BY <1>1, <2>5, <3>1, FS_CardinalityType
    <3> QED
      BY <3>1, <3>2, <3>3
  <2>7. Cardinality(Ahead') = Cardinality(Ahead) - 1
    BY <2>4, <2>5, FS_RemoveElement
  <2>8. Cardinality(BatchKeys) \in Nat /\ Cardinality(Ahead) \in Nat /\ Cardinality(BatchKeys') \in Nat
        /\ Cardinality(Ahead') \in Nat
    BY <1>1, FS_CardinalityType
  <2> QED
    BY <2>6, <2>7, <2>8 DEF Mb
<1>5. ASSUME NEW b \in inflight, EndBatch(b)
      PROVE  Mb' < Mb
  <2>1. inflight' = inflight \ {b} /\ launched' = launched
    BY <1>5 DEF EndBatch
  <2>2. \A x \in inflight : (x.g = b.g /\ x.seq = b.seq) => x = b
    BY DEF IndInv, BatchesOk
  <2>3. BatchKeys' = BatchKeys \ {<<b.g, b.seq>>} /\ <<b.g, b.seq>> \in BatchKeys
    BY <2>1, <2>2 DEF BatchKeys
  <2>4. Ahead' = Ahead
    BY <2>1 DEF Ahead
  <2>5. Cardinality(BatchKeys') = Cardinality(BatchKeys) - 1
    BY <2>3, <1>1, FS_RemoveElement
  <2>6. Cardinality(BatchKeys) \in Nat /\ Cardinality(Ahead) \in Nat
    BY <1>1, FS_CardinalityType
  <2> QED
    BY <2>4, <2>5, <2>6 DEF Mb
<1>6. ASSUME NEW e \in Epochs, Lose(e)
      PROVE  Mb' <= Mb
  <2>1. inflight' \subseteq inflight /\ launched' = launched
    BY <1>6 DEF Lose
  <2>2. BatchKeys' \subseteq BatchKeys /\ Ahead' = Ahead
    BY <2>1 DEF BatchKeys, Ahead
  <2>3. Cardinality(BatchKeys') <= Cardinality(BatchKeys)
    BY <2>2, <1>1, FS_Subset
  <2>4. Cardinality(BatchKeys) \in Nat /\ Cardinality(Ahead) \in Nat /\ Cardinality(BatchKeys') \in Nat
    BY <1>1, FS_CardinalityType
  <2> QED
    BY <2>2, <2>3, <2>4 DEF Mb
<1>7. (\E b \in inflight : EndBatch(b)) => Mb' < Mb
  BY <1>5
<1>8. Mb \in Nat /\ Mb' \in Nat
  BY <1>1
<1> QED
  BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF BatchMoves

(* A stamp that bounds what its groups launched is reached once no batch  *)
(* in flight is one of those it names; then it stays reached, as a launch *)
(* takes the next batch.                                                   *)
LEMMA ReachedIff ==
  ASSUME IndInv, NEW a, Bounded(a)
  PROVE  Reached(a) <=> \A b \in inflight : a[b.g] < b.seq
  BY DEF Reached, Bounded, IndInv, BatchesOk

LEMMA ReachedKept ==
  ASSUME IndInv, NEW a \in [Groups -> Nat], Bounded(a), Reached(a), [Next]_vars
  PROVE  Bounded(a)' /\ Reached(a)'
<1>1. BatchMoves
  BY BatchNext
<1>2. launched \in [Groups -> 0 .. MaxBatch]
  BY DEF IndInv, TypeInv, TypeOK
<1>3. ASSUME NEW g \in Groups, Launch(g) PROVE Bounded(a)' /\ Reached(a)'
  BY <1>3, <1>2 DEF Launch, Bounded, Reached
<1>4. ASSUME NEW b \in inflight, EndBatch(b) PROVE Bounded(a)' /\ Reached(a)'
  BY <1>4 DEF EndBatch, Bounded, Reached
<1>5. ASSUME NEW e \in Epochs, Lose(e) PROVE Bounded(a)' /\ Reached(a)'
  BY <1>5 DEF Lose, Bounded, Reached
<1>6. CASE inflight' = inflight /\ launched' = launched
  BY <1>6 DEF Bounded, Reached
<1> QED
  BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF BatchMoves

-----------------------------------------------------------------------------
(* The requests under way drain while the control plane may issue none.   *)
(* The measure counts each request, each stamp a request still waits for, *)
(* twice each copy whose Finish may still come and three times each copy  *)
(* the pool may still create: a stamp takes a stamp, a take a request, a  *)
(* copy's Finish adds a request for a copy whose Finish may come no more, *)
(* each new copy (a swap asks for several in one step) adds one whose     *)
(* Finish may come and takes one the pool may still create, and nothing   *)
(* else grows it.                                                          *)

PairsOf(R) == {x \in R \X Groups : x[2] \in x[1].sg \ x[1].by}
Pairs == PairsOf(requests)
Undone == {x \in 1 .. MaxCopies : \E c \in copies : c.id = x /\ ~c.done}
Full == Cardinality(requests) >= MaxRequests
Mr == Cardinality(requests) + Cardinality(Pairs) + 2 * Cardinality(Undone)
        + 3 * (MaxCopies - ncopy)

LEMMA InvNext ==
  ASSUME Inv, [Next]_vars
  PROVE  Inv'
  BY Step, AuxKept DEF Inv

LEMMA CopyCount ==
  ASSUME NEW S, S \subseteq 1 .. MaxCopies
  PROVE  IsFiniteSet(S) /\ Cardinality(S) \in Nat
<1>1. IsFiniteSet(1 .. MaxCopies)
  BY Sizes, FS_Interval
<1>2. IsFiniteSet(S)
  BY <1>1, FS_Subset
<1> QED
  BY <1>2, FS_CardinalityType

LEMMA PairsCount ==
  ASSUME NEW R, IsFiniteSet(R)
  PROVE  IsFiniteSet(PairsOf(R)) /\ Cardinality(PairsOf(R)) \in Nat
<1>1. IsFiniteSet(R \X Groups)
  BY CopyBounds, FS_Product
<1>2. PairsOf(R) \subseteq R \X Groups
  BY DEF PairsOf
<1> QED
  BY <1>1, <1>2, FS_Subset, FS_CardinalityType

(* Fewer requests: no more of them, and no more stamps they wait for.      *)
LEMMA PairsLess ==
  ASSUME NEW R, NEW R2, IsFiniteSet(R), R2 \subseteq R
  PROVE  /\ IsFiniteSet(R2) /\ Cardinality(R2) \in Nat /\ Cardinality(R) \in Nat
         /\ Cardinality(R2) <= Cardinality(R)
         /\ R2 # R => Cardinality(R2) < Cardinality(R)
         /\ Cardinality(PairsOf(R2)) <= Cardinality(PairsOf(R))
         /\ Cardinality(PairsOf(R2)) \in Nat /\ Cardinality(PairsOf(R)) \in Nat
<1>1. IsFiniteSet(R2) /\ Cardinality(R2) <= Cardinality(R)
      /\ (Cardinality(R) = Cardinality(R2) => R = R2)
  BY FS_Subset
<1>2. PairsOf(R2) \subseteq PairsOf(R)
  BY DEF PairsOf
<1>3. IsFiniteSet(PairsOf(R)) /\ Cardinality(PairsOf(R)) \in Nat
  BY PairsCount
<1>4. Cardinality(PairsOf(R2)) <= Cardinality(PairsOf(R)) /\ IsFiniteSet(PairsOf(R2))
  BY <1>2, <1>3, FS_Subset
<1>5. Cardinality(R2) \in Nat /\ Cardinality(R) \in Nat /\ Cardinality(PairsOf(R2)) \in Nat
  BY <1>1, <1>4, FS_CardinalityType
<1> QED
  BY <1>1, <1>3, <1>4, <1>5

(* The pairs of one request with each of a finite set of groups are as     *)
(* many as the groups.                                                     *)
LEMMA TagCard ==
  ASSUME NEW x, NEW S, IsFiniteSet(S)
  PROVE  /\ IsFiniteSet({<<x, h>> : h \in S})
         /\ Cardinality({<<x, h>> : h \in S}) = Cardinality(S)
<1> DEFINE T == {<<x, h>> : h \in S}
           f == [h \in S |-> <<x, h>>]
<1>1. f \in Bijection(S, T)
  <2>1. f \in [S -> T]
    OBVIOUS
  <2>2. \A a, b \in S : f[a] = f[b] => a = b
    OBVIOUS
  <2>3. \A t \in T : \E h \in S : f[h] = t
    OBVIOUS
  <2>4. f \in Injection(S, T)
    BY <2>1, <2>2 DEF Injection, IsInjective
  <2>5. f \in Surjection(S, T)
    BY <2>1, <2>3 DEF Surjection
  <2> QED
    BY <2>4, <2>5 DEF Bijection
<1>2. ExistsBijection(S, T)
  BY <1>1 DEF ExistsBijection
<1> QED
  BY <1>2, FS_Bijection

(* A stamp takes one stamp a request waits for: the stamped request's      *)
(* record waits for the others.                                            *)
LEMMA PairsStamp ==
  ASSUME NEW R, IsFiniteSet(R), NEW r \in R, NEW g, g \in r.sg \ r.by, r.sg \subseteq Groups,
         NEW r2, r2.sg = r.sg, r2.by = r.by \cup {g}
  PROVE  /\ IsFiniteSet(PairsOf((R \ {r}) \cup {r2}))
         /\ Cardinality(PairsOf((R \ {r}) \cup {r2})) < Cardinality(PairsOf(R))
         /\ Cardinality(PairsOf((R \ {r}) \cup {r2})) \in Nat
<1> DEFINE S == r.sg \ r.by
           A == {<<r, h>> : h \in S}
           B == {<<r2, h>> : h \in S \ {g}}
           P == PairsOf(R)
           Q2 == PairsOf((R \ {r}) \cup {r2})
<1>1. IsFiniteSet(P) /\ Cardinality(P) \in Nat
  BY PairsCount
<1>2. IsFiniteSet(S) /\ IsFiniteSet(S \ {g}) /\ Cardinality(S \ {g}) = Cardinality(S) - 1
  BY CopyBounds, FS_Subset, FS_RemoveElement
<1>3. IsFiniteSet(A) /\ Cardinality(A) = Cardinality(S)
  BY <1>2, TagCard
<1>4. IsFiniteSet(B) /\ Cardinality(B) = Cardinality(S) - 1
  BY <1>2, TagCard
<1>5. A \subseteq P
  BY DEF PairsOf
<1>6. Q2 \subseteq (P \ A) \cup B
  <2> SUFFICES ASSUME NEW x \in Q2 PROVE x \in (P \ A) \cup B
    OBVIOUS
  <2>1. x = <<x[1], x[2]>> /\ x[1] \in (R \ {r}) \cup {r2} /\ x[2] \in Groups
        /\ x[2] \in x[1].sg \ x[1].by
    BY DEF PairsOf
  <2>2. CASE x[1] \in R \ {r}
    BY <2>1, <2>2 DEF PairsOf
  <2>3. CASE x[1] = r2 /\ x[1] \notin R \ {r}
    BY <2>1, <2>3
  <2> QED
    BY <2>1, <2>2, <2>3
<1>7. IsFiniteSet(P \ A) /\ Cardinality(P \ A) = Cardinality(P) - Cardinality(A)
  <2>1. P \cap A = A
    BY <1>5
  <2> QED
    BY <1>1, <2>1, FS_Difference
<1>8. Cardinality(A) \in Nat /\ Cardinality(B) \in Nat /\ Cardinality(S) \in Nat
      /\ Cardinality(P \ A) \in Nat
  BY <1>2, <1>3, <1>4, <1>7, FS_CardinalityType
<1>9. IsFiniteSet((P \ A) \cup B)
      /\ Cardinality((P \ A) \cup B) <= Cardinality(P \ A) + Cardinality(B)
  <2>1. IsFiniteSet((P \ A) \cup B)
        /\ Cardinality((P \ A) \cup B) = Cardinality(P \ A) + Cardinality(B) - Cardinality((P \ A) \cap B)
    BY <1>4, <1>7, FS_Union
  <2>2. IsFiniteSet((P \ A) \cap B) /\ Cardinality((P \ A) \cap B) \in Nat
    BY <1>7, FS_Intersection, FS_CardinalityType
  <2> QED
    BY <1>8, <2>1, <2>2
<1>10. IsFiniteSet(Q2) /\ Cardinality(Q2) <= Cardinality((P \ A) \cup B)
  BY <1>6, <1>9, FS_Subset
<1>11. Cardinality(Q2) \in Nat /\ Cardinality((P \ A) \cup B) \in Nat
  BY <1>9, <1>10, FS_CardinalityType
<1>12. S # {} /\ Cardinality(S) >= 1
  <2>1. g \in S
    OBVIOUS
  <2> QED
    BY <1>2, <1>8, <2>1, FS_EmptySet
<1> QED
  BY <1>1, <1>3, <1>4, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12

LEMMA DrainFinite ==
  ASSUME Inv
  PROVE  /\ IsFiniteSet(requests) /\ IsFiniteSet(Pairs) /\ IsFiniteSet(Undone)
         /\ Cardinality(requests) \in Nat /\ Cardinality(Pairs) \in Nat
         /\ Cardinality(Undone) \in Nat /\ ncopy \in 0 .. MaxCopies /\ Mr \in Nat
<1>1. IsFiniteSet(requests) /\ Cardinality(requests) \in Nat
  BY FS_CardinalityType DEF Inv, CopyAux
<1>2. IsFiniteSet(Pairs) /\ Cardinality(Pairs) \in Nat
  BY <1>1, PairsCount DEF Pairs
<1>3. IsFiniteSet(Undone) /\ Cardinality(Undone) \in Nat
  BY CopyCount DEF Undone
<1>4. ncopy \in 0 .. MaxCopies
  BY DEF Inv, IndInv, TypeInv, TypeOK
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, Sizes DEF Mr

(* Under a full set of requests every step keeps the measure in Nat and    *)
(* does not raise it; one that changes the requests lowers it.            *)
DrainOk == Mr' \in Nat /\ Mr' <= Mr /\ (requests' # requests => Mr' < Mr)

LEMMA UndoneCount ==
  /\ IsFiniteSet(Undone) /\ Cardinality(Undone) \in Nat
  /\ IsFiniteSet(Undone') /\ Cardinality(Undone') \in Nat
<1>1. Undone \subseteq 1 .. MaxCopies /\ Undone' \subseteq 1 .. MaxCopies
  BY DEF Undone
<1> QED
  BY <1>1, CopyCount

(* The measure before and after a step, term by term, with each term in    *)
(* Nat: the steps below compare the terms and leave Mr unexpanded.         *)
LEMMA MrParts ==
  ASSUME Inv
  PROVE  /\ Mr = Cardinality(requests) + Cardinality(Pairs) + 2 * Cardinality(Undone)
                 + 3 * (MaxCopies - ncopy)
         /\ Mr' = Cardinality(requests') + Cardinality(Pairs') + 2 * Cardinality(Undone')
                  + 3 * (MaxCopies - ncopy')
         /\ Cardinality(requests) \in Nat /\ Cardinality(Pairs) \in Nat
         /\ Cardinality(Undone) \in Nat /\ Cardinality(Undone') \in Nat
         /\ MaxCopies \in Nat /\ ncopy \in 0 .. MaxCopies
<1>1. Mr = Cardinality(requests) + Cardinality(Pairs) + 2 * Cardinality(Undone)
           + 3 * (MaxCopies - ncopy)
  BY DEF Mr
<1>2. Mr' = Cardinality(requests') + Cardinality(Pairs') + 2 * Cardinality(Undone')
            + 3 * (MaxCopies - ncopy')
  BY DEF Mr
<1> QED
  BY <1>1, <1>2, DrainFinite, UndoneCount, Sizes

(* A step that keeps the requests, the copies' Finish and their number.    *)
LEMMA DrainSame ==
  ASSUME Inv, requests' = requests, ncopy' = ncopy, Undone' = Undone
  PROVE  DrainOk
<1>1. Mr' = Mr
  BY DEF Mr, Pairs
<1> QED
  BY <1>1, DrainFinite DEF DrainOk

(* A step that removes one request and may stamp or drop others, keeping   *)
(* the copies' Finish and their number.                                    *)
LEMMA DrainLess ==
  ASSUME Inv, requests' \subseteq requests, ncopy' = ncopy, Undone' \subseteq Undone
  PROVE  DrainOk
<1>1. IsFiniteSet(requests)
  BY DrainFinite
<1>2. /\ Cardinality(requests') \in Nat /\ Cardinality(requests') <= Cardinality(requests)
      /\ requests' # requests => Cardinality(requests') < Cardinality(requests)
      /\ Cardinality(Pairs') \in Nat /\ Cardinality(Pairs') <= Cardinality(Pairs)
  BY <1>1, PairsLess DEF Pairs
<1>3. Cardinality(Undone') <= Cardinality(Undone)
  BY UndoneCount, FS_Subset
<1> QED
  BY <1>2, <1>3, MrParts DEF DrainOk

(* A step that asks for k copies adds at most k copies whose Finish may    *)
(* come, 2 * k to the measure, and takes k of those the pool may still     *)
(* create, 3 * k from it: the measure falls by at least k, and k >= 1.     *)
LEMMA DrainCreate ==
  ASSUME Inv, Create
  PROVE  DrainOk
<1> DEFINE New == (ncopy + 1) .. ncopy'
<1>0. ncopy \in 0 .. MaxCopies /\ MaxCopies \in Nat /\ ncopy' \in (ncopy + 1) .. MaxCopies
  BY Sizes DEF Create, Inv, IndInv, TypeInv, TypeOK
<1>1. Undone' \subseteq Undone \cup New
  BY DEF Create, Undone
<1>2. IsFiniteSet(New) /\ Cardinality(New) = ncopy' - ncopy
  BY <1>0, FS_Interval
<1>3. Cardinality(Undone') <= Cardinality(Undone) + (ncopy' - ncopy)
  <2>1. IsFiniteSet(Undone) /\ Cardinality(Undone) \in Nat
    BY UndoneCount
  <2>2. IsFiniteSet(Undone \cup New)
        /\ Cardinality(Undone \cup New) = Cardinality(Undone) + Cardinality(New)
                                           - Cardinality(Undone \cap New)
    BY <1>2, <2>1, FS_Union
  <2>3. IsFiniteSet(Undone \cap New) /\ Cardinality(Undone \cap New) \in Nat
    BY <2>1, FS_Intersection, FS_CardinalityType
  <2>4. Cardinality(Undone \cup New) <= Cardinality(Undone) + (ncopy' - ncopy)
    BY <1>0, <1>2, <2>1, <2>2, <2>3
  <2>5. Cardinality(Undone') <= Cardinality(Undone \cup New)
    BY <1>1, <2>2, FS_Subset
  <2>6. Cardinality(Undone') \in Nat /\ Cardinality(Undone \cup New) \in Nat
    BY <2>2, UndoneCount, FS_CardinalityType
  <2> QED
    BY <1>0, <2>1, <2>4, <2>5, <2>6
<1>4. requests' = requests
  BY DEF Create
<1>5. Mr' < Mr /\ Mr' \in Nat
  <2>1. Cardinality(Pairs') = Cardinality(Pairs)
    BY <1>4 DEF Pairs
  <2>2. /\ Mr = Cardinality(requests) + Cardinality(Pairs) + 2 * Cardinality(Undone)
                + 3 * (MaxCopies - ncopy)
        /\ Mr' = Cardinality(requests') + Cardinality(Pairs') + 2 * Cardinality(Undone')
                 + 3 * (MaxCopies - ncopy')
        /\ Cardinality(requests) \in Nat /\ Cardinality(Pairs) \in Nat
        /\ Cardinality(Undone) \in Nat /\ Cardinality(Undone') \in Nat
    BY MrParts
  <2> QED
    BY <1>0, <1>3, <1>4, <2>1, <2>2
<1> QED
  BY <1>4, <1>5 DEF DrainOk

LEMMA DrainTakeOther ==
  ASSUME Inv, NEW r \in requests, TakeOther(r)
  PROVE  DrainOk
  BY DrainLess DEF TakeOther, Undone

(* A stamp leaves the stamped request with one stamp fewer to wait for,    *)
(* or, a give-up for a copy whose Finish returned, discards it.            *)
LEMMA DrainStamp ==
  ASSUME Inv, NEW g \in Groups, NEW r \in requests, ExecStamp(g, r)
  PROVE  DrainOk /\ requests' # requests
<1>0. /\ \A c \in copies :
           c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
                read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
                seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
      /\ r = [kind |-> r.kind, e |-> r.e, o |-> r.o, ps |-> r.ps, p |-> r.p, k |-> r.k,
              c |-> r.c, ok |-> r.ok, to |-> r.to, after |-> r.after, by |-> r.by, sg |-> r.sg]
  BY CopyShape DEF Inv
<1> DEFINE r2 == [r EXCEPT !.after[g] = launched[g], !.by = @ \cup {g}]
<1>1. r2.sg = r.sg /\ r2.by = r.by \cup {g} /\ g \in r.sg \ r.by /\ r.sg \subseteq Groups
  <2>1. g \in r.sg \ r.by
    BY DEF ExecStamp, StampGroups
  <2>2. r.sg \subseteq Groups
    BY DEF Inv, IndInv, RequestsOk
  <2> QED
    BY <1>0, <2>1, <2>2
<1>2. Undone' = Undone /\ ncopy' = ncopy
  BY <1>0 DEF ExecStamp, Undone
<1>3. requests' # requests
  <2>1. r \notin requests'
    <3>1. CASE requests' = requests \ {r}
      BY <3>1
    <3>2. CASE requests' = (requests \ {r}) \cup {r2}
      BY <1>1, <3>2
    <3> QED
      BY <3>1, <3>2 DEF ExecStamp
  <2> QED
    BY <2>1
<1>4. CASE requests' = requests \ {r}
  BY <1>2, <1>3, <1>4, DrainLess
<1>5. CASE requests' = (requests \ {r}) \cup {r2}
  <2>1. IsFiniteSet(requests) /\ Cardinality(requests) \in Nat
    BY DrainFinite
  <2>2. Cardinality(Pairs') < Cardinality(Pairs) /\ Cardinality(Pairs') \in Nat
    BY <1>1, <1>5, <2>1, PairsStamp DEF Pairs
  <2>3. IsFiniteSet(requests \ {r}) /\ Cardinality(requests \ {r}) = Cardinality(requests) - 1
    BY <2>1, FS_RemoveElement
  <2>4. Cardinality(requests') <= Cardinality(requests) /\ Cardinality(requests') \in Nat
    <3>1. IsFiniteSet(requests')
          /\ Cardinality(requests') <= Cardinality(requests \ {r}) + 1
      BY <1>5, <2>1, <2>3, FS_AddElement
    <3> QED
      BY <2>1, <2>3, <3>1, FS_CardinalityType
  <2>5. r \notin requests'
    BY <1>1, <1>5
  <2>6. Cardinality(Undone') = Cardinality(Undone) /\ ncopy' = ncopy
    BY <1>2
  \* The comparison goes term by term: z3 does not find it in one step.
  <2>7. Mr' < Mr /\ Mr' \in Nat
    <3>0. Cardinality(requests) \in Nat /\ Cardinality(Pairs) \in Nat
      BY MrParts
    <3>1. Cardinality(requests') + Cardinality(Pairs') < Cardinality(requests) + Cardinality(Pairs)
      BY <2>2, <2>4, <3>0
    <3>2. 2 * Cardinality(Undone') + 3 * (MaxCopies - ncopy')
            = 2 * Cardinality(Undone) + 3 * (MaxCopies - ncopy)
      BY <2>6
    <3>3. 2 * Cardinality(Undone) + 3 * (MaxCopies - ncopy) \in Nat
      BY MrParts
    <3>6. Mr = Cardinality(requests) + Cardinality(Pairs) + 2 * Cardinality(Undone)
               + 3 * (MaxCopies - ncopy)
      BY MrParts
    <3>7. Mr' = Cardinality(requests') + Cardinality(Pairs') + 2 * Cardinality(Undone')
                + 3 * (MaxCopies - ncopy')
      BY MrParts
    <3>8. /\ Cardinality(Undone) \in Nat /\ Cardinality(Undone') \in Nat
          /\ MaxCopies - ncopy \in Nat /\ MaxCopies - ncopy' \in Nat
      BY <2>6, MrParts
    <3>4. Mr' < Mr
      BY <2>2, <2>4, <3>0, <3>1, <3>2, <3>3, <3>6, <3>7, <3>8
    <3>5. Mr' \in Nat
      BY <2>2, <2>4, <2>6, MrParts
    <3> QED
      BY <3>4, <3>5
  <2> QED
    BY <2>5, <2>7 DEF DrainOk
<1> QED
  BY <1>4, <1>5 DEF ExecStamp

LEMMA DrainLaunch ==
  ASSUME Inv, NEW g \in Groups, Launch(g)
  PROVE  DrainOk
<1>0. \A c \in copies :
        c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
             read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
             seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
  BY CopyShape DEF Inv
<1>1. Undone' = Undone /\ requests' = requests /\ ncopy' = ncopy
  BY <1>0 DEF Launch, Undone
<1> QED
  BY <1>1, DrainSame

(* A copy's Finish: one request more, one copy fewer whose Finish may come. *)
LEMMA DrainExecFinish ==
  ASSUME Inv, NEW c \in copies, NEW ok \in BOOLEAN, ExecFinish(c, ok)
  PROVE  DrainOk
<1>0. /\ \A x \in copies : x.id = c.id => x = c
      /\ c.id \in 1 .. ncopy /\ ncopy \in 0 .. MaxCopies
      /\ c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
              read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
              seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
  BY CopyShape DEF Inv, IndInv, CopiesOk, TypeInv, TypeOK
<1> DEFINE q == [Request("finish", GroupEpoch[c.g], NONE, {}, NONE, NONE, c.id, ok)
                   EXCEPT !.after[c.g] = launched[c.g], !.by = {c.g}, !.sg = {c.g}]
<1>1. /\ requests' = requests \cup {q} /\ q.sg = {c.g} /\ q.by = {c.g}
      /\ copies' = (copies \ {c}) \cup {[c EXCEPT !.done = TRUE]} /\ ~c.done /\ ncopy' = ncopy
  BY DEF ExecFinish, Request
<1>2. Pairs' = Pairs
  BY <1>1 DEF Pairs, PairsOf
<1>3. Undone' = Undone \ {c.id} /\ c.id \in Undone
  <2>1. [c EXCEPT !.done = TRUE].id = c.id /\ [c EXCEPT !.done = TRUE].done = TRUE
    BY <1>0
  <2>2. c.id \in 1 .. MaxCopies
    BY <1>0, Sizes
  <2>3. c.id \in Undone
    BY <1>1, <2>2 DEF Undone
  \* A copy left undone after the step is another copy, of another number.
  <2>4. \A y \in Undone' : y \in Undone /\ y # c.id
    BY <1>0, <1>1, <2>1 DEF Undone
  <2>5. \A y \in Undone : y # c.id => y \in Undone'
    BY <1>1 DEF Undone
  <2> QED
    BY <2>3, <2>4, <2>5
<1>4. IsFiniteSet(requests') /\ Cardinality(requests') <= Cardinality(requests) + 1
  <2>1. IsFiniteSet(requests) /\ Cardinality(requests) \in Nat
    BY DrainFinite
  <2> QED
    BY <1>1, <2>1, FS_AddElement
<1>5. Cardinality(Undone') = Cardinality(Undone) - 1
  BY <1>3, UndoneCount, FS_RemoveElement
<1>6. Cardinality(requests') \in Nat
  BY <1>4, FS_CardinalityType
<1> QED
  BY <1>1, <1>2, <1>4, <1>5, <1>6, UndoneCount, DrainFinite, Sizes DEF DrainOk, Mr

LEMMA DrainTakeFinish ==
  ASSUME Inv, NEW r \in requests, TakeFinish(r)
  PROVE  DrainOk
  BY DrainLess DEF TakeFinish, Undone

LEMMA DrainFinishDue ==
  ASSUME Inv, NEW d \in deferred, FinishDue(d)
  PROVE  DrainOk
<1>1. (\E c \in copies : copies' = copies \ {c}) /\ UNCHANGED <<requests, ncopy>>
  BY FinishShape
<1>2. Undone' \subseteq Undone
  BY <1>1 DEF Undone
<1> QED
  BY <1>1, <1>2, DrainLess

LEMMA DrainLose ==
  ASSUME Inv, NEW e \in Epochs, Lose(e)
  PROVE  DrainOk
<1>1. requests' \subseteq requests /\ copies' \subseteq copies /\ ncopy' = ncopy
  BY DEF Lose
<1>2. Undone' \subseteq Undone
  BY <1>1 DEF Undone
<1> QED
  BY <1>1, <1>2, DrainLess

LEMMA DrainStep ==
  ASSUME Inv, [Next]_vars, Full
  PROVE  DrainOk
<1>1. CopyMoves
  BY CopyNext DEF Inv
<1>2. ~Issue
  <2>1. Cardinality(requests) \in Nat
    BY DrainFinite
  <2> QED
    BY <2>1, Sizes, IssueShape DEF Full, Inv
<1>3. CopyFrame => DrainOk
  BY DrainSame DEF CopyFrame, Undone
<1>4. ASSUME NEW b \in inflight, EndBatch(b) PROVE DrainOk
  BY <1>4, DrainSame DEF EndBatch, Undone, pool, plane
<1>5. \A g \in Groups, r \in requests : ExecStamp(g, r) => DrainOk
  BY DrainStamp
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, DrainCreate, DrainTakeOther, DrainLaunch,
     DrainExecFinish, DrainTakeFinish, DrainFinishDue, DrainLose
  DEF CopyMoves

-----------------------------------------------------------------------------
(* The stamps and the takes are enabled while the requests wait.           *)

StampAll == (\E g \in Groups, r \in requests : ExecStamp(g, r)) /\ UNCHANGED rare
TakeAll ==
    (\E r \in requests :
       TakeRelease(r) \/ TakeDetach(r) \/ TakeCommit(r) \/ TakeFinish(r)
         \/ TakeLend(r) \/ TakeReplicate(r)) /\ UNCHANGED rare

LEMMA EnFinish ==
  ASSUME NEW r
  PROVE  (r \in requests /\ r.kind = "finish" /\ Submittable(r)) => ENABLED (TakeFinish(r) /\ UNCHANGED rare)
  BY ExpandENABLED DEF TakeFinish, rare

LEMMA EnCommit ==
  ASSUME NEW r
  PROVE  (r \in requests /\ r.kind = "commit" /\ Submittable(r)) => ENABLED (TakeCommit(r) /\ UNCHANGED rare)
  BY ExpandENABLED DEF TakeCommit, rare

LEMMA EnLend ==
  ASSUME NEW r
  PROVE  (r \in requests /\ r.kind = "lend" /\ Submittable(r)) => ENABLED (TakeLend(r) /\ UNCHANGED rare)
  BY ExpandENABLED DEF TakeLend, rare

LEMMA EnRelease ==
  ASSUME NEW r
  PROVE  (r \in requests /\ r.kind = "release" /\ Submittable(r)) => ENABLED (TakeRelease(r) /\ UNCHANGED rare)
  BY ExpandENABLED DEF TakeRelease, ReleaseUnits, DropWith, rare, pool

LEMMA EnReplicate ==
  ASSUME NEW r
  PROVE  (r \in requests /\ r.kind = "replicate" /\ Submittable(r)) => ENABLED (TakeReplicate(r) /\ UNCHANGED rare)
  BY ExpandENABLED DEF TakeReplicate, rare

(* A detach: refused (R1), or the owner's blocks wait for its stamps (R3), *)
(* or they are let go at once. Each is a step that gives every variable    *)
(* its next value, so it is enabled.                                       *)
LEMMA EnDetach ==
  ASSUME NEW r \in requests, r.kind = "detach", Submittable(r)
  PROVE  ENABLED (TakeDetach(r) /\ UNCHANGED rare)
<1>0. On("R1") /\ On("R3") /\ On("R9") /\ "H1" \notin Hazards /\ "H5" \notin Hazards
  BY Design DEF On, AllRules
<1> DEFINE X == {x \in tasks : ~(x.kind = "lend" /\ x.o = r.o)}
           \* The host blocks a swap gave the owner's lend, which end with it.
           dLent == UNION {t.units : t \in {x \in tasks : x.kind = "lend" /\ x.o = r.o}}
           U == ({table[r.o][p].u : p \in Positions} \cup {oslot[r.o]} \cup dLent) \ {NONE}
           tbl == [table EXCEPT ![r.o] = [p \in Positions |-> Empty]]
           slt == [oslot EXCEPT ![r.o] = NONE]
           rel == [kind |-> "release", units |-> U, after |-> r.after,
                   o |-> NONE, p |-> NONE, k |-> NONE, c |-> 0, ok |-> FALSE,
                   g |-> NONE, to |-> NONE]
           \* The values TakeDetach's LET gives, written as it writes them, so
           \* that the drop below is its ELSE branch letter for letter.
           dMine == {t \in tasks : t.kind \in {"import", "replicate"} /\ t.o = r.o /\ t.held}
           dKeeps == On("R9") /\ "H1" \notin Hazards
           dTsk == {IF t \in dMine /\ ~dKeeps THEN [t EXCEPT !.held = FALSE] ELSE t :
                      t \in {x \in tasks : ~(x.kind = "lend" /\ x.o = r.o)}}
           dExtra == IF dKeeps THEN {} ELSE UNION {t.units : t \in dMine}
           dCps == IF "H5" \in Hazards THEN {c \in copies : c.o # r.o} ELSE copies
           dLet == UNION {{c.read, c.write} : c \in copies \ dCps}
           dU == ({table[r.o][p].u : p \in Positions} \cup {oslot[r.o]} \cup dExtra \cup dLet
                    \cup dLent) \ {NONE}
           gone == ReclaimedWith(dU, tbl, slt, cache, hcache, deferred, dCps, dTsk)
           ost == [ostate EXCEPT ![r.o] = IF @ = "live" THEN "gone" ELSE @]
           Refused == /\ requests' = requests \ {r} /\ handoff' = Kept(r)
                      /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred,
                                     copies, ncopy, tasks, valid, vis, trial, member,
                                     alloc, sharedKey, dbt, launched, inflight, remote, lost, bad>>
           Defers == /\ requests' = requests \ {r} /\ handoff' = Kept(r)
                     /\ tasks' = X /\ copies' = copies /\ table' = tbl /\ oslot' = slt
                     /\ deferred' = deferred \cup {rel} /\ ostate' = ost
                     /\ UNCHANGED <<free, alloc, sharedKey, ogroup, cache, hcache, ncopy, valid, vis,
                                    trial, member, dbt, launched, inflight, remote, lost, bad>>
           Drops == /\ requests' = requests \ {r} /\ handoff' = Kept(r)
                    /\ tasks' = dTsk /\ copies' = dCps /\ table' = tbl /\ oslot' = slt
                    /\ free' = free \cup gone /\ alloc' = Reset(alloc, gone)
                    /\ sharedKey' = Reset(sharedKey, gone) /\ ostate' = ost
                    /\ UNCHANGED <<deferred, ogroup, cache, hcache, ncopy, valid, vis,
                                   trial, member, dbt, launched, inflight, remote, lost, bad>>
<1>1. (TakeDetach(r) /\ UNCHANGED rare) \in BOOLEAN
  BY DEF TakeDetach
<1>2. CASE ~(ostate[r.o] = "live" /\ OwnSession(r.o, r.e))
  <2>1. Refused => (TakeDetach(r) /\ UNCHANGED rare)
    BY <1>0, <1>2 DEF TakeDetach, pool, rare
  <2>2. ENABLED Refused
    BY ExpandENABLED
  <2>3. Refused \in BOOLEAN
    OBVIOUS
  <2>4. (ENABLED Refused) => ENABLED (TakeDetach(r) /\ UNCHANGED rare)
    BY <1>1, <2>1, <2>3, ENABLEDaxioms
  <2> QED
    BY <2>2, <2>4
<1>3. CASE (ostate[r.o] = "live" /\ OwnSession(r.o, r.e)) /\ ~Reached(r.after) /\ U # {}
  <2>1. Defers => (TakeDetach(r) /\ UNCHANGED rare)
    BY <1>0, <1>3 DEF TakeDetach, ReleaseUnits, rare
  <2>2. ENABLED Defers
    BY ExpandENABLED
  <2>3. Defers \in BOOLEAN
    OBVIOUS
  <2>4. (ENABLED Defers) => ENABLED (TakeDetach(r) /\ UNCHANGED rare)
    BY <1>1, <2>1, <2>3, ENABLEDaxioms
  <2> QED
    BY <2>2, <2>4
<1>4. CASE (ostate[r.o] = "live" /\ OwnSession(r.o, r.e)) /\ ~(~Reached(r.after) /\ U # {})
  <2>0. dU = U
    <3>1. dExtra = {} /\ dCps = copies
      BY <1>0
    <3>2. dLet = {}
      BY <3>1
    <3> QED
      BY <3>1, <3>2
  <2>1. Drops => (TakeDetach(r) /\ UNCHANGED rare)
    BY <1>0, <1>4, <2>0 DEF TakeDetach, ReleaseUnits, DropWith, rare
  <2>2. ENABLED Drops
    BY ExpandENABLED
  <2>3. Drops \in BOOLEAN
    OBVIOUS
  <2>4. (ENABLED Drops) => ENABLED (TakeDetach(r) /\ UNCHANGED rare)
    BY <1>1, <2>1, <2>3, ENABLEDaxioms
  <2> QED
    BY <2>2, <2>4
<1> QED
  BY <1>2, <1>3, <1>4

LEMMA StampEnabled ==
  ASSUME Inv, Pairs # {}
  PROVE  ENABLED <<StampAll>>_vars
<1>1. PICK x \in Pairs : TRUE
  OBVIOUS
<1> DEFINE r == x[1]
           g == x[2]
<1>2. r \in requests /\ g \in Groups /\ g \in StampGroups(r) \ r.by
  BY <1>1 DEF Pairs, PairsOf, StampGroups
<1>3. (ExecStamp(g, r) /\ UNCHANGED rare) => <<StampAll>>_vars
  <2>1. ExecStamp(g, r) => requests' # requests
    BY <1>2, DrainStamp
  <2> QED
    BY <1>2, <2>1 DEF StampAll, vars, plane
<1>4. (ExecStamp(g, r) /\ UNCHANGED rare) \in BOOLEAN /\ <<StampAll>>_vars \in BOOLEAN
  BY DEF ExecStamp
<1>5. ENABLED (ExecStamp(g, r) /\ UNCHANGED rare)
  BY <1>2, ExpandENABLED DEF ExecStamp, rare
<1>18. (ExecStamp(g, r) /\ UNCHANGED rare) \in BOOLEAN
  BY <1>4
<1>19. <<StampAll>>_vars \in BOOLEAN
  BY <1>4
<1>20. (ENABLED (ExecStamp(g, r) /\ UNCHANGED rare)) => ENABLED <<StampAll>>_vars
  BY <1>3, <1>18, <1>19, ENABLEDaxioms
<1> QED
  BY <1>5, <1>20

(* A take removes its request.                                             *)
LEMMA TakeChanges ==
  ASSUME NEW r \in requests,
         TakeRelease(r) \/ TakeDetach(r) \/ TakeCommit(r) \/ TakeFinish(r) \/ TakeLend(r)
           \/ TakeReplicate(r)
  PROVE  requests' = requests \ {r} /\ requests' # requests
  BY DEF TakeRelease, TakeDetach, TakeCommit, TakeFinish, TakeLend, TakeReplicate

LEMMA TakeEnabled ==
  ASSUME Inv, Pairs = {}, requests # {}
  PROVE  ENABLED <<TakeAll>>_vars
<1>1. PICK r \in requests : TRUE
  OBVIOUS
<1>2. Submittable(r)
  <2>1. r.sg \subseteq Groups
    BY DEF Inv, IndInv, RequestsOk
  \* A group of r's that has not stamped it would make a pair of Pairs.
  <2>2. \A g \in r.sg : g \in r.by
    <3> SUFFICES ASSUME NEW g \in r.sg, g \notin r.by PROVE FALSE
      OBVIOUS
    <3>1. <<r, g>> \in Pairs
      BY <2>1 DEF Pairs, PairsOf
    <3> QED
      BY <3>1
  <2> QED
    BY <2>2 DEF Submittable, StampGroups
<1>3. r.kind \in {"release", "detach", "commit", "lend", "replicate", "finish"}
  BY DEF Inv, IndInv, RequestsOk
<1>5. <<TakeAll>>_vars \in BOOLEAN
  OBVIOUS
<1>6. CASE r.kind = "release"
  <2>1. (TakeRelease(r) /\ UNCHANGED rare) => <<TakeAll>>_vars
    BY TakeChanges DEF TakeAll, vars, plane
  <2>2. (TakeRelease(r) /\ UNCHANGED rare) \in BOOLEAN
    BY DEF TakeRelease
  <2>3. ENABLED (TakeRelease(r) /\ UNCHANGED rare)
    BY <1>2, <1>6, EnRelease
  <2>4. (ENABLED (TakeRelease(r) /\ UNCHANGED rare)) => ENABLED <<TakeAll>>_vars
    BY <1>5, <2>1, <2>2, ENABLEDaxioms
  <2> QED
    BY <2>3, <2>4
<1>7. CASE r.kind = "detach"
  <2>1. (TakeDetach(r) /\ UNCHANGED rare) => <<TakeAll>>_vars
    BY TakeChanges DEF TakeAll, vars, plane
  <2>2. (TakeDetach(r) /\ UNCHANGED rare) \in BOOLEAN
    BY DEF TakeDetach
  <2>3. ENABLED (TakeDetach(r) /\ UNCHANGED rare)
    BY <1>2, <1>7, EnDetach
  <2>4. (ENABLED (TakeDetach(r) /\ UNCHANGED rare)) => ENABLED <<TakeAll>>_vars
    BY <1>5, <2>1, <2>2, ENABLEDaxioms
  <2> QED
    BY <2>3, <2>4
<1>8. CASE r.kind = "commit"
  <2>1. (TakeCommit(r) /\ UNCHANGED rare) => <<TakeAll>>_vars
    BY TakeChanges DEF TakeAll, vars, plane
  <2>2. (TakeCommit(r) /\ UNCHANGED rare) \in BOOLEAN
    BY DEF TakeCommit
  <2>3. ENABLED (TakeCommit(r) /\ UNCHANGED rare)
    BY <1>2, <1>8, EnCommit
  <2>4. (ENABLED (TakeCommit(r) /\ UNCHANGED rare)) => ENABLED <<TakeAll>>_vars
    BY <1>5, <2>1, <2>2, ENABLEDaxioms
  <2> QED
    BY <2>3, <2>4
<1>9. CASE r.kind = "lend"
  <2>1. (TakeLend(r) /\ UNCHANGED rare) => <<TakeAll>>_vars
    BY TakeChanges DEF TakeAll, vars, plane
  <2>2. (TakeLend(r) /\ UNCHANGED rare) \in BOOLEAN
    BY DEF TakeLend
  <2>3. ENABLED (TakeLend(r) /\ UNCHANGED rare)
    BY <1>2, <1>9, EnLend
  <2>4. (ENABLED (TakeLend(r) /\ UNCHANGED rare)) => ENABLED <<TakeAll>>_vars
    BY <1>5, <2>1, <2>2, ENABLEDaxioms
  <2> QED
    BY <2>3, <2>4
<1>10. CASE r.kind = "replicate"
  <2>1. (TakeReplicate(r) /\ UNCHANGED rare) => <<TakeAll>>_vars
    BY TakeChanges DEF TakeAll, vars, plane
  <2>2. (TakeReplicate(r) /\ UNCHANGED rare) \in BOOLEAN
    BY DEF TakeReplicate
  <2>3. ENABLED (TakeReplicate(r) /\ UNCHANGED rare)
    BY <1>2, <1>10, EnReplicate
  <2>4. (ENABLED (TakeReplicate(r) /\ UNCHANGED rare)) => ENABLED <<TakeAll>>_vars
    BY <1>5, <2>1, <2>2, ENABLEDaxioms
  <2> QED
    BY <2>3, <2>4
<1>11. CASE r.kind = "finish"
  <2>1. (TakeFinish(r) /\ UNCHANGED rare) => <<TakeAll>>_vars
    BY TakeChanges DEF TakeAll, vars, plane
  <2>2. (TakeFinish(r) /\ UNCHANGED rare) \in BOOLEAN
    BY DEF TakeFinish
  <2>3. ENABLED (TakeFinish(r) /\ UNCHANGED rare)
    BY <1>2, <1>11, EnFinish
  <2>4. (ENABLED (TakeFinish(r) /\ UNCHANGED rare)) => ENABLED <<TakeAll>>_vars
    BY <1>5, <2>1, <2>2, ENABLEDaxioms
  <2> QED
    BY <2>3, <2>4
<1> QED
  BY <1>3, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11

-----------------------------------------------------------------------------
(* Full ~> ~Full: WF1 on the stamps while a request waits for a stamp, and *)
(* on the takes once none does, lowers the measure; the lattice rule on    *)
(* the natural numbers ends it.                                            *)

D(n) == Full /\ Mr = n
DrainGoal(n) == ~Full \/ \E m \in 0 .. (n - 1) : D(m)

LEMMA DrainLower ==
  ASSUME NEW n \in Nat, Inv, D(n), [Next]_vars
  PROVE  /\ D(n)' \/ DrainGoal(n)'
         /\ requests' = requests \/ DrainGoal(n)'
<1>1. DrainOk
  BY DrainStep DEF D
<1>2. CASE Mr' < n
  BY <1>1, <1>2 DEF DrainOk, DrainGoal, D
<1>3. CASE Mr' = n
  <2>1. requests' = requests
    BY <1>1, <1>3 DEF DrainOk, D
  <2> QED
    BY <1>3, <2>1 DEF D, Full
<1> QED
  BY <1>1, <1>2, <1>3 DEF DrainOk, D

LEMMA DrainLeads ==
  ASSUME NEW n \in Nat
  PROVE  LiveSpec => (D(n) ~> DrainGoal(n))
\* Taking negates Stamping's second conjunct as written, so that PTL sees
\* D(n) as their disjunction.
<1> DEFINE Stamping == D(n) /\ Pairs # {}
           Taking == D(n) /\ ~(Pairs # {})
<1>1. LiveSpec => []Inv /\ [][Next]_vars /\ WF_vars(StampAll) /\ WF_vars(TakeAll)
  <2>1. LiveSpec => []Inv
    BY CopyInvariant DEF LiveSpec, Inv
  <2>2. LiveSpec => [][Next]_vars /\ WF_vars(StampAll) /\ WF_vars(TakeAll)
    BY DEF LiveSpec, Spec, Fairness, StampAll, TakeAll
  <2> QED
    BY <2>1, <2>2
<1>2. Inv /\ Stamping /\ [Next]_vars => Stamping' \/ DrainGoal(n)'
  BY DrainLower DEF Pairs
<1>3. Inv /\ Stamping /\ <<Next /\ StampAll>>_vars => DrainGoal(n)'
  <2> SUFFICES ASSUME Inv, Stamping, <<Next /\ StampAll>>_vars PROVE DrainGoal(n)'
    OBVIOUS
  <2>1. requests' # requests
    BY DrainStamp DEF StampAll
  <2> QED
    BY <2>1, DrainLower
<1>4. Inv /\ Stamping => ENABLED <<StampAll>>_vars
  BY StampEnabled
<1>5. Inv /\ Taking /\ [Next]_vars => Taking' \/ DrainGoal(n)'
  BY DrainLower DEF Pairs
<1>6. Inv /\ Taking /\ <<Next /\ TakeAll>>_vars => DrainGoal(n)'
  <2> SUFFICES ASSUME Inv, Taking, <<Next /\ TakeAll>>_vars PROVE DrainGoal(n)'
    OBVIOUS
  <2>1. requests' # requests
    BY TakeChanges DEF TakeAll
  <2> QED
    BY <2>1, DrainLower
<1>7. Inv /\ Taking => ENABLED <<TakeAll>>_vars
  <2> SUFFICES ASSUME Inv, Taking PROVE ENABLED <<TakeAll>>_vars
    OBVIOUS
  <2>1. requests # {}
    <3>1. Cardinality(requests) >= 1
      BY CopyBounds, Sizes, DrainFinite DEF D, Full
    <3> QED
      BY <3>1, FS_EmptySet
  <2> QED
    BY <2>1, TakeEnabled
<1>8. LiveSpec => (Stamping ~> DrainGoal(n))
  BY <1>1, <1>2, <1>3, <1>4, PTL
<1>9. LiveSpec => (Taking ~> DrainGoal(n))
  BY <1>1, <1>5, <1>6, <1>7, PTL
<1> QED
  BY <1>8, <1>9, PTL

-----------------------------------------------------------------------------
(* The end of a copy whose stamp is reached is enabled: each arm of        *)
(* FinishDue is a step that gives every variable its next value. The pool  *)
(* does every due work at the end of each input it handles (`settle`), so  *)
(* the end, once enabled, takes effect: the fairness of FinishDue per copy *)
(* in KvFinality.                                                          *)

LEMMA EnDue ==
  ASSUME Inv, NEW d \in deferred, d.kind = "finish", Reached(d.after),
         NEW c \in copies, c.id = d.c
  PROVE  ENABLED (FinishDue(d) /\ UNCHANGED rare)
<1>0. /\ On("R3") /\ On("R4") /\ "H17" \notin Hazards
      /\ c.kind \in {"clone", "load", "store", "save", "restore", "swap"}
      /\ c.fill => c.kind \in {"load", "store", "restore"}
  BY Design DEF On, AllRules, Inv, IndInv, CopiesOk, CopyAux
<1> DEFINE dfr == deferred \ {d}
           cps == copies \ {c}
           target == c.o # NONE /\ ostate[c.o] = "live" /\ table[c.o][c.p] = Empty
           cached == On("R4") /\ cache[c.k] # NONE
           hcached == On("R4") /\ hcache[c.k] # NONE
           \* A swap copy lands: its owner's lend stands and the position still
           \* names the block the copy read.
           lands == ostate[c.o] = "live" /\ Standing(c.o) /\ table[c.o][c.p].u = c.read
           A1 == ~d.ok
           A2 == d.ok /\ c.kind = "clone" /\ target
           A3 == d.ok /\ c.kind = "clone" /\ ~target
           A4 == d.ok /\ c.kind = "load" /\ c.fill /\ target
           A5 == d.ok /\ c.kind = "load" /\ c.fill /\ ~target
           A6 == d.ok /\ c.kind = "load" /\ ~c.fill /\ cached /\ target
           A7 == d.ok /\ c.kind = "load" /\ ~c.fill /\ cached /\ ~target
           A8 == d.ok /\ c.kind = "load" /\ ~c.fill /\ ~cached /\ target
           A9 == d.ok /\ c.kind = "load" /\ ~c.fill /\ ~cached /\ ~target
           A10 == d.ok /\ c.kind = "restore"
           A11 == d.ok /\ c.kind = "store" /\ c.fill
           A12 == d.ok /\ c.kind \in {"store", "save"} /\ ~c.fill /\ hcached
           A13 == d.ok /\ c.kind \in {"store", "save"} /\ ~c.fill /\ ~hcached
           A14 == d.ok /\ c.kind = "swap" /\ lands
           A15 == d.ok /\ c.kind = "swap" /\ ~lands
           TP == [table EXCEPT ![c.o][c.p] = Private(c.write)]
           TS == [table EXCEPT ![c.o][c.p] = Shared(c.write)]
           \* The swap's position leaves the table; its lend holds the host block.
           TE == [table EXCEPT ![c.o][c.p] = Empty]
           TL == {IF t.kind = "lend" /\ t.o = c.o
                  THEN [t EXCEPT !.units = @ \cup {c.write},
                                 !.places = @ \cup {<<c.p, c.write>>}]
                  ELSE t : t \in tasks}
           HC == [hcache EXCEPT ![c.k] = c.write]
           hT == [g |-> c.g, o |-> c.o, p |-> c.p, u |-> c.write, w |-> TRUE]
           hF == [g |-> c.g, o |-> c.o, p |-> c.p, u |-> c.write, w |-> FALSE]
           GH(h) == IF Eager THEN handoff ELSE handoff \cup {h}
           GD(h) == IF Eager
                    THEN IF \E r \in requests : Names(r, h)
                         THEN dbt
                         ELSE [dbt EXCEPT ![h.g][h.o][h.p] = [u |-> h.u, w |-> h.w]]
                    ELSE dbt
           TBL == IF A2 \/ A6 THEN TP ELSE IF A4 \/ A8 THEN TS ELSE IF A14 THEN TE ELSE table
           TSK == IF A14 THEN TL ELSE tasks
           CCH == IF A8 \/ A9 THEN [cache EXCEPT ![c.k] = c.write] ELSE cache
           HCH == IF A13 THEN HC ELSE hcache
           VAL == IF A2 \/ A6 \/ A7 \/ A8 \/ A9
                  THEN [valid EXCEPT ![c.write] = {LiesIn(c.write, c.g)}]
                  ELSE IF A4 \/ A5 THEN [valid EXCEPT ![c.write] = @ \cup {LiesIn(c.write, c.g)}]
                  ELSE IF A11 THEN [valid EXCEPT ![c.write] = @ \cup c.parts]
                  ELSE IF A13 \/ A14 THEN [valid EXCEPT ![c.write] = GroupParts[c.g]]
                  ELSE valid
           VIS == IF d.ok /\ c.kind = "load" /\ ~c.fill /\ ~(On("R4") /\ cache[c.k] # NONE)
                  THEN [vis EXCEPT ![c.k].d = MadeBy(GroupEpoch[c.g])]
                  ELSE IF /\ d.ok /\ c.kind \in {"store", "save"}
                          /\ ~(On("R4") /\ hcache[c.k] # NONE)
                  THEN [vis EXCEPT ![c.k].h = MadeBy(GroupEpoch[c.g])]
                  ELSE vis
           HO == IF A2 THEN GH(hT) ELSE IF A4 \/ A6 \/ A8 THEN GH(hF) ELSE handoff
           DB == IF A2 THEN GD(hT) ELSE IF A4 \/ A6 \/ A8 THEN GD(hF) ELSE dbt
           GONE == IF A1 \/ A3 \/ A7 \/ A10 \/ A12 \/ A15
                   THEN ReclaimedWith({c.read, c.write}, table, oslot, cache, hcache, dfr, cps, tasks)
                   ELSE IF A2 \/ A6
                   THEN ReclaimedWith({c.read}, TP, oslot, cache, hcache, dfr, cps, tasks)
                   ELSE IF A11
                   THEN ReclaimedWith({c.read}, table, oslot, cache, hcache, dfr, cps, tasks)
                   ELSE IF A14
                   THEN ReclaimedWith({c.read}, TE, oslot, cache, hcache, dfr, cps, TL)
                   ELSE ReclaimedWith({c.read}, table, oslot, cache, HC, dfr, cps, tasks)
           FREE == IF A4 \/ A5 \/ A8 \/ A9 THEN free ELSE free \cup GONE
           ALLOC == IF A4 \/ A5 THEN alloc
                    ELSE IF A8 \/ A9 THEN [alloc EXCEPT ![c.write] = "shared"]
                    ELSE IF A13 THEN [Reset(alloc, GONE) EXCEPT ![c.write] = "shared"]
                    ELSE Reset(alloc, GONE)
           SK == IF A4 \/ A5 THEN sharedKey
                 ELSE IF A8 \/ A9 THEN [sharedKey EXCEPT ![c.write] = c.k]
                 ELSE IF A13 THEN [Reset(sharedKey, GONE) EXCEPT ![c.write] = c.k]
                 ELSE Reset(sharedKey, GONE)
           W == /\ free' = FREE /\ ostate' = ostate /\ ogroup' = ogroup /\ oslot' = oslot
                /\ table' = TBL /\ cache' = CCH /\ hcache' = HCH /\ deferred' = dfr
                /\ copies' = cps /\ ncopy' = ncopy /\ tasks' = TSK /\ valid' = VAL
                /\ vis' = VIS /\ trial' = trial /\ member' = member /\ dbt' = DB
                /\ launched' = launched /\ inflight' = inflight /\ handoff' = HO
                /\ requests' = requests /\ alloc' = ALLOC /\ sharedKey' = SK
                /\ remote' = remote /\ lost' = lost /\ bad' = bad
<1>1. A1 \/ A2 \/ A3 \/ A4 \/ A5 \/ A6 \/ A7 \/ A8 \/ A9 \/ A10 \/ A11 \/ A12 \/ A13 \/ A14 \/ A15
  BY <1>0
<1> DEFINE Goal == FinishDue(d) /\ UNCHANGED rare
           Common == /\ d \in deferred /\ d.kind = "finish" /\ Reached(d.after) /\ c \in copies
                     /\ c.id = d.c /\ On("R3") /\ On("R4")
<1>2. Common
  BY <1>0
<1>3. W => Goal
  \* Each arm proves the implication itself: ENABLEDaxioms admits <1>3
  \* only if no primed formula is assumed on the way to it.
  <2>1. CASE A1
    BY <1>2, <2>1 DEF FinishDue, Drop, DropWith, rare
  <2>2. CASE A2
    BY <1>2, <2>2 DEF FinishDue, Drop, DropWith, Give, rare
  <2>3. CASE A3
    BY <1>2, <2>3 DEF FinishDue, Drop, DropWith, rare
  <2>4. CASE A4
    BY <1>2, <2>4 DEF FinishDue, Give, rare
  <2>5. CASE A5
    BY <1>2, <2>5 DEF FinishDue, rare
  <2>6. CASE A6
    BY <1>2, <2>6 DEF FinishDue, Drop, DropWith, Give, rare
  <2>7. CASE A7
    BY <1>2, <2>7 DEF FinishDue, Drop, DropWith, rare
  <2>8. CASE A8
    BY <1>2, <2>8 DEF FinishDue, Give, rare
  <2>9. CASE A9
    BY <1>2, <2>9 DEF FinishDue, rare
  <2>10. CASE A10
    BY <1>2, <2>10 DEF FinishDue, Drop, DropWith, rare
  <2>11. CASE A11
    BY <1>2, <2>11 DEF FinishDue, Drop, DropWith, rare
  <2>12. CASE A12
    BY <1>2, <2>12 DEF FinishDue, Drop, DropWith, rare
  <2>13. CASE A13
    BY <1>2, <2>13 DEF FinishDue, rare
  <2>14. CASE A14
    BY <1>0, <1>2, <2>14 DEF FinishDue, DropWith, rare
  <2>15. CASE A15
    BY <1>2, <2>15 DEF FinishDue, Drop, DropWith, rare
  <2> QED
    BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11, <2>12, <2>13,
       <2>14, <2>15
\* W gives each variable one next value; with those values hidden the
\* solvers need not read the arms' expressions to see that.
<1>4. ENABLED W
  <2> HIDE DEF FREE, TBL, TSK, CCH, HCH, VAL, VIS, HO, DB, ALLOC, SK, dfr, cps
  <2> QED
    BY ExpandENABLED
<1>5. W \in BOOLEAN /\ Goal \in BOOLEAN
  BY DEF FinishDue
<1>18. W \in BOOLEAN
  BY <1>5
<1>19. Goal \in BOOLEAN
  BY <1>5
<1>20. (ENABLED W) => ENABLED (FinishDue(d) /\ UNCHANGED rare)
  BY <1>3, <1>18, <1>19, ENABLEDaxioms
<1> QED
  BY <1>4, <1>20

LEMMA EnEnd ==
  ASSUME NEW b
  PROVE  b \in inflight => ENABLED (EndBatch(b) /\ UNCHANGED rare)
  BY ExpandENABLED DEF EndBatch, rare, pool

-----------------------------------------------------------------------------
(* Copy i ends. The scheduler gives it up (GiveUp, strongly fair: enabled *)
(* whenever the requests under way drop below the bound, which they do,    *)
(* Full ~> ~Full); its finish request of its own session is stamped and    *)
(* taken (the per-copy fairness of KvFinality); its end, deferred, comes   *)
(* due once its group's batches end, and takes effect.                     *)

StampOwn(c) ==
    (\E g \in Groups, r \in requests : r.kind = "finish" /\ r.c = c /\ ExecStamp(g, r))
      /\ UNCHANGED rare
TakeOwn(c) ==
    (\E r \in requests, x \in copies :
       /\ r.kind = "finish" /\ r.c = c /\ x.id = c /\ r.e = GroupEpoch[x.g]
       /\ TakeFinish(r))
      /\ UNCHANGED rare
DueOwn(c) == (\E d \in deferred : d.kind = "finish" /\ d.c = c /\ FinishDue(d)) /\ UNCHANGED rare
EndAll == (\E b \in inflight : EndBatch(b)) /\ UNCHANGED rare

LEMMA CopyFair ==
  ASSUME NEW i \in 1 .. MaxCopies
  PROVE  LiveSpec => /\ []Inv /\ [][Next]_vars
                     /\ SF_vars(GiveUp(i)) /\ WF_vars(StampOwn(i)) /\ WF_vars(TakeOwn(i))
                     /\ WF_vars(DueOwn(i)) /\ WF_vars(EndAll)
<1>1. LiveSpec => []Inv
  BY CopyInvariant DEF LiveSpec, Inv
<1>2. LiveSpec => [][Next]_vars
  BY DEF LiveSpec, Spec
<1>3. LiveSpec => SF_vars(GiveUp(i))
  BY DEF LiveSpec, Fairness
<1>4. LiveSpec => WF_vars(StampOwn(i))
  BY DEF LiveSpec, Fairness, StampOwn
\* Fairness states these for every copy; the instance for copy i is taken
\* from the quantified conjunct, its definition hidden.
<1>5. LiveSpec => WF_vars(TakeOwn(i))
  <2>1. Fairness => \A c \in 1 .. MaxCopies : WF_vars(TakeOwn(c))
    BY DEF Fairness, TakeOwn
  <2>2. (\A c \in 1 .. MaxCopies : WF_vars(TakeOwn(c))) => WF_vars(TakeOwn(i))
    OBVIOUS
  <2> QED
    BY <2>1, <2>2 DEF LiveSpec
<1>6. LiveSpec => WF_vars(DueOwn(i))
  <2>1. Fairness => \A c \in 1 .. MaxCopies : WF_vars(DueOwn(c))
    BY DEF Fairness, DueOwn
  <2>2. (\A c \in 1 .. MaxCopies : WF_vars(DueOwn(c))) => WF_vars(DueOwn(i))
    OBVIOUS
  <2> QED
    BY <2>1, <2>2 DEF LiveSpec
<1>7. LiveSpec => WF_vars(EndAll)
  BY DEF LiveSpec, Fairness, EndAll
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7

LEMMA CopyStepNext ==
  ASSUME NEW i, Inv, [Next]_vars
  PROVE  CopyStep(i)
<1>1. Inv'
  BY InvNext
<1> QED
  BY <1>1, StepAll

-----------------------------------------------------------------------------
(* The lattice rule and the existential rule for leads-to, for the        *)
(* measures and families below.                                           *)

LEMMA DrainLattice ==
  (\A n \in Nat : D(n) ~> (~Full \/ \E m \in 0 .. (n - 1) : D(m))) => \A n \in Nat : D(n) ~> ~Full
<1> DEFINE H(n) == D(n) ~> ~Full
           LT(n) == D(n) ~> (~Full \/ \E m \in 0 .. (n - 1) : D(m))
<1>1. ASSUME NEW z \in Nat
      PROVE  (\A n \in Nat : LT(n)) => ((\A m \in 0 .. (z - 1) : H(m)) => H(z))
  <2>0. (\A n \in Nat : LT(n)) => LT(z)
    <3> HIDE DEF LT
    <3> QED
      OBVIOUS
  <2>1. (\A m \in 0 .. (z - 1) : D(m) => <>~Full) <=> ((\E m \in 0 .. (z - 1) : D(m)) => <>~Full)
    OBVIOUS
  <2>2. [](\A m \in 0 .. (z - 1) : D(m) => <>~Full) <=> []((\E m \in 0 .. (z - 1) : D(m)) => <>~Full)
    BY <2>1, PTL
  <2>3. (\A m \in 0 .. (z - 1) : [](D(m) => <>~Full)) <=> [](\A m \in 0 .. (z - 1) : D(m) => <>~Full)
    OBVIOUS
  <2> QED
    BY <2>0, <2>2, <2>3, PTL
<1> QED
  <2> HIDE DEF H
  <2>1. (\A n \in Nat : LT(n)) => \A n \in Nat : H(n)
    BY <1>1, GeneralNatInduction, IsaM("blast")
  <2> QED
    BY <2>1 DEF H

LEMMA DrainExists ==
  (\A n \in Nat : D(n) ~> ~Full) => ((\E n \in Nat : D(n)) ~> ~Full)
<1>1. (\A n \in Nat : D(n) => <>~Full) <=> ((\E n \in Nat : D(n)) => <>~Full)
  OBVIOUS
<1>2. [](\A n \in Nat : D(n) => <>~Full) <=> [](((\E n \in Nat : D(n))) => <>~Full)
  BY <1>1, PTL
<1>3. (\A n \in Nat : [](D(n) => <>~Full)) <=> [](\A n \in Nat : D(n) => <>~Full)
  OBVIOUS
<1> QED
  BY <1>2, <1>3, PTL


LEMMA Drain == LiveSpec => (Full ~> ~Full)
<1> DEFINE LD(n) == D(n) ~> DrainGoal(n)
<1>1. \A n \in Nat : LiveSpec => LD(n)
  BY DrainLeads
<1>2. LiveSpec => \A n \in Nat : LD(n)
  <2> HIDE DEF LD
  <2> QED
    BY <1>1
<1>3. (\A n \in Nat : LD(n)) => \A n \in Nat : D(n) ~> ~Full
  BY DrainLattice DEF DrainGoal
<1>4. (\A n \in Nat : D(n) ~> ~Full) => ((\E n \in Nat : D(n)) ~> ~Full)
  BY DrainExists
<1>5. Inv /\ Full => \E n \in Nat : D(n)
  BY DrainFinite DEF D
<1>6. LiveSpec => []Inv
  BY CopyInvariant DEF LiveSpec, Inv
<1> QED
  BY <1>2, <1>3, <1>4, <1>5, <1>6, PTL

(* The scheduler gives copy i up, unless it ended or was asked already.    *)
LEMMA GiveUpEnabled ==
  ASSUME NEW i, Inv, Runs(i), ~Stage1(i), ~Full
  PROVE  ENABLED <<GiveUp(i)>>_vars
<1>1. PICK x \in copies : x.id = i
  BY DEF Runs
<1> DEFINE q == Issued(Request("finish", GroupEpoch[x.g], NONE, {}, NONE, NONE, i, FALSE))
           W == /\ requests' = requests \cup {q}
                /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies,
                               ncopy, tasks, valid, vis, trial, member, dbt, launched, inflight,
                               handoff, alloc, sharedKey, remote, lost, bad>>
<1>2. GroupEpoch[x.g] \notin lost /\ "H13" \notin Hazards /\ Cardinality(requests) < MaxRequests
  <2>1. GroupEpoch[x.g] \notin lost
    BY <1>1 DEF Inv, IndInv, CopiesOk
  <2>2. "H13" \notin Hazards
    BY Design
  <2>3. Cardinality(requests) \in Nat
    BY DrainFinite
  <2> QED
    BY <2>1, <2>2, <2>3, Sizes DEF Full
<1>3. q \notin requests
  <2>1. q.kind = "finish" /\ q.c = i /\ q.e = GroupEpoch[x.g]
    BY DEF Issued, Request
  <2>2. Own(q, i)
    BY <1>1, <2>1 DEF Own
  <2> QED
    BY <2>2 DEF Stage1, Asked, Answered
<1>4. W => <<GiveUp(i)>>_vars
  BY <1>1, <1>2, <1>3 DEF GiveUp, vars, pool, plane, rare
<1>5. ENABLED W
  BY ExpandENABLED
<1>6. W \in BOOLEAN /\ <<GiveUp(i)>>_vars \in BOOLEAN
  OBVIOUS
<1>18. W \in BOOLEAN
  BY <1>6
<1>19. <<GiveUp(i)>>_vars \in BOOLEAN
  BY <1>6
<1>20. (ENABLED W) => ENABLED <<GiveUp(i)>>_vars
  BY <1>4, <1>18, <1>19, ENABLEDaxioms
<1> QED
  BY <1>5, <1>20

LEMMA GiveUpStep ==
  ASSUME NEW i, <<GiveUp(i)>>_vars
  PROVE  Stage1(i)'
<1>1. PICK x \in copies :
        /\ x.id = i
        /\ requests' = requests \cup
             {Issued(Request("finish", GroupEpoch[x.g], NONE, {}, NONE, NONE, i, FALSE))}
        /\ copies' = copies
  BY DEF GiveUp, pool
<1> DEFINE q == Issued(Request("finish", GroupEpoch[x.g], NONE, {}, NONE, NONE, i, FALSE))
<1>2. q \in requests' /\ q.kind = "finish" /\ q.c = i /\ q.e = GroupEpoch[x.g] /\ x \in copies'
  BY <1>1 DEF Issued, Request
\* Stated of q unprimed: q names the copies, and Own(q, i)' would prime them.
<1>3. \E r \in requests' : r.kind = "finish" /\ r.c = i
                          /\ \E y \in copies' : y.id = i /\ r.e = GroupEpoch[y.g]
  BY <1>1, <1>2
<1> QED
  BY <1>3 DEF Stage1, Asked, Answered, Own

LEMMA GiveUpLeads ==
  ASSUME NEW i \in 1 .. MaxCopies
  PROVE  LiveSpec => ((Runs(i) /\ ~Stage1(i)) ~> (Stage1(i) \/ ~Runs(i)))
<1> DEFINE P == Runs(i) /\ ~Stage1(i)
           Q == Stage1(i) \/ ~Runs(i)
<1>1. LiveSpec => []Inv /\ [][Next]_vars /\ SF_vars(GiveUp(i))
  BY CopyFair
<1>2. P /\ [Next]_vars => P' \/ Q'
  OBVIOUS
<1>3. P /\ <<Next /\ GiveUp(i)>>_vars => Q'
  BY GiveUpStep
<1>4. Inv /\ P /\ ~Full => ENABLED <<GiveUp(i)>>_vars
  BY GiveUpEnabled
<1>5. LiveSpec => (Full ~> ~Full)
  BY Drain
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, PTL

(* Its finish request of its own session is stamped.                       *)
LEMMA StampOwnEnabled ==
  ASSUME NEW i, Inv, Stage1(i), ~Stage2(i)
  PROVE  ENABLED <<StampOwn(i)>>_vars
<1>1. PICK r \in requests : Own(r, i) /\ ~(r.sg \subseteq r.by)
  BY DEF Stage1, Stage2, Asked
<1>2. PICK g \in r.sg : g \notin r.by
  BY <1>1
<1>3. g \in Groups /\ g \in StampGroups(r) \ r.by /\ r.kind = "finish" /\ r.c = i
  BY <1>1, <1>2 DEF Inv, IndInv, RequestsOk, StampGroups, Own
<1>4. (ExecStamp(g, r) /\ UNCHANGED rare) => <<StampOwn(i)>>_vars
  <2>1. ExecStamp(g, r) => requests' # requests
    BY <1>3, DrainStamp
  <2> QED
    BY <1>3, <2>1 DEF StampOwn, vars, plane
<1>5. (ExecStamp(g, r) /\ UNCHANGED rare) \in BOOLEAN /\ <<StampOwn(i)>>_vars \in BOOLEAN
  BY DEF ExecStamp
<1>6. ENABLED (ExecStamp(g, r) /\ UNCHANGED rare)
  BY <1>3, ExpandENABLED DEF ExecStamp, rare
<1>18. (ExecStamp(g, r) /\ UNCHANGED rare) \in BOOLEAN
  BY <1>5
<1>19. <<StampOwn(i)>>_vars \in BOOLEAN
  BY <1>5
<1>20. (ENABLED (ExecStamp(g, r) /\ UNCHANGED rare)) => ENABLED <<StampOwn(i)>>_vars
  BY <1>4, <1>18, <1>19, ENABLEDaxioms
<1> QED
  BY <1>6, <1>20

(* A stamp of copy i's finish request: the copy has not returned its       *)
(* Finish (CopyAux, as no stamped request of its session waits), so the    *)
(* request is stamped by the copy's group, the one group that stamps it.   *)
LEMMA StampOwnStep ==
  ASSUME NEW i, Inv, Runs(i), ~Stage2(i), <<StampOwn(i)>>_vars
  PROVE  Stage2(i)'
<1>1. PICK g \in Groups, r \in requests : r.kind = "finish" /\ r.c = i /\ ExecStamp(g, r)
  BY DEF StampOwn
<1>2. PICK x \in copies : x.id = i
  BY DEF Runs
<1>3. /\ \A y \in copies : y.id = x.id => y = x
      /\ x = [id |-> x.id, kind |-> x.kind, o |-> x.o, p |-> x.p, k |-> x.k, g |-> x.g,
              read |-> x.read, write |-> x.write, fill |-> x.fill, parts |-> x.parts,
              seq |-> x.seq, done |-> x.done, stopped |-> x.stopped]
      /\ r = [kind |-> r.kind, e |-> r.e, o |-> r.o, ps |-> r.ps, p |-> r.p, k |-> r.k,
              c |-> r.c, ok |-> r.ok, to |-> r.to, after |-> r.after, by |-> r.by, sg |-> r.sg]
  BY CopyShape DEF Inv, IndInv, CopiesOk
<1>4. ~x.done
  <2>1. x.done => Ends(i) \/ \E r1 \in requests :
                    r1.kind = "finish" /\ r1.c = i /\ r1.e = GroupEpoch[x.g] /\ r1.sg \subseteq r1.by
    BY <1>2 DEF Inv, CopyAux
  <2>2. ~Ends(i) /\ ~Answered(i)
    BY DEF Stage2
  <2> QED
    BY <1>2, <2>1, <2>2 DEF Answered, Own
<1>5. g \in r.sg /\ g \notin r.by /\ r.sg \subseteq {x.g} /\ r.e = GroupEpoch[g]
  <2>1. g \in r.sg /\ g \notin r.by
    BY <1>1 DEF ExecStamp, StampGroups
  <2>2. r.sg \subseteq {x.g}
    BY <1>1, <1>2 DEF Inv, CopyAux
  <2>3. r.e = GroupEpoch[g]
    BY <2>1 DEF Inv, IndInv, RequestsOk
  <2> QED
    BY <2>1, <2>2, <2>3
<1> DEFINE r2 == [r EXCEPT !.after[g] = launched[g], !.by = @ \cup {g}]
           x2 == [x EXCEPT !.stopped = TRUE]
<1>6. requests' = (requests \ {r}) \cup {r2}
      /\ copies' = {IF y.id = r.c THEN [y EXCEPT !.stopped = TRUE] ELSE y : y \in copies}
  BY <1>1, <1>2, <1>3, <1>4 DEF ExecStamp
<1>7. x2 \in copies' /\ x2.id = i /\ x2.g = x.g
  BY <1>1, <1>2, <1>3, <1>6
<1>8. r2 \in requests' /\ r2.kind = "finish" /\ r2.c = i /\ r2.e = GroupEpoch[x.g]
      /\ r2.sg \subseteq r2.by
  BY <1>1, <1>3, <1>5, <1>6
<1> QED
  BY <1>7, <1>8 DEF Stage2, Answered, Own

LEMMA StampLeads ==
  ASSUME NEW i \in 1 .. MaxCopies
  PROVE  LiveSpec => ((Runs(i) /\ Stage1(i) /\ ~Stage2(i)) ~> (Stage2(i) \/ ~Runs(i)))
<1> DEFINE P == Runs(i) /\ Stage1(i) /\ ~Stage2(i)
           Q == Stage2(i) \/ ~Runs(i)
<1>1. LiveSpec => []Inv /\ [][Next]_vars /\ WF_vars(StampOwn(i))
  BY CopyFair
<1>2. Inv /\ P /\ [Next]_vars => P' \/ Q'
  BY CopyStepNext DEF CopyStep
<1>3. Inv /\ P /\ <<Next /\ StampOwn(i)>>_vars => Q'
  BY StampOwnStep
<1>4. Inv /\ P => ENABLED <<StampOwn(i)>>_vars
  BY StampOwnEnabled
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

(* It is taken: R1 defers the end of a copy of the request's session.      *)
LEMMA TakeOwnEnabled ==
  ASSUME NEW i, Inv, Stage2(i), ~Stage3(i)
  PROVE  ENABLED <<TakeOwn(i)>>_vars
<1>1. PICK r \in requests : Own(r, i) /\ r.sg \subseteq r.by
  BY DEF Stage2, Stage3, Answered
<1>2. PICK x \in copies : x.id = i /\ r.e = GroupEpoch[x.g]
  BY <1>1 DEF Own
<1>3. r.kind = "finish" /\ r.c = i /\ Submittable(r)
  BY <1>1 DEF Own, Submittable, StampGroups
<1>4. (TakeFinish(r) /\ UNCHANGED rare) => <<TakeOwn(i)>>_vars
  <2>1. TakeFinish(r) => requests' # requests
    BY DEF TakeFinish
  <2> QED
    BY <1>2, <1>3, <2>1 DEF TakeOwn, vars, plane
<1>5. (TakeFinish(r) /\ UNCHANGED rare) \in BOOLEAN /\ <<TakeOwn(i)>>_vars \in BOOLEAN
  BY DEF TakeFinish
<1>6. ENABLED (TakeFinish(r) /\ UNCHANGED rare)
  BY <1>3, EnFinish
<1>18. (TakeFinish(r) /\ UNCHANGED rare) \in BOOLEAN
  BY <1>5
<1>19. <<TakeOwn(i)>>_vars \in BOOLEAN
  BY <1>5
<1>20. (ENABLED (TakeFinish(r) /\ UNCHANGED rare)) => ENABLED <<TakeOwn(i)>>_vars
  BY <1>4, <1>18, <1>19, ENABLEDaxioms
<1> QED
  BY <1>6, <1>20

LEMMA TakeOwnStep ==
  ASSUME NEW i, ~Stage3(i), <<TakeOwn(i)>>_vars
  PROVE  Stage3(i)'
<1>1. PICK r \in requests, x \in copies :
        /\ r.kind = "finish" /\ r.c = i /\ x.id = i /\ r.e = GroupEpoch[x.g]
        /\ TakeFinish(r)
  BY DEF TakeOwn
<1>2. On("R1")
  BY Design DEF On, AllRules
<1> QED
  BY <1>1, <1>2 DEF TakeFinish, Stage3, Ends

LEMMA TakeLeads ==
  ASSUME NEW i \in 1 .. MaxCopies
  PROVE  LiveSpec => ((Runs(i) /\ Stage2(i) /\ ~Stage3(i)) ~> (Stage3(i) \/ ~Runs(i)))
<1> DEFINE P == Runs(i) /\ Stage2(i) /\ ~Stage3(i)
           Q == Stage3(i) \/ ~Runs(i)
<1>1. LiveSpec => []Inv /\ [][Next]_vars /\ WF_vars(TakeOwn(i))
  BY CopyFair
<1>2. Inv /\ P /\ [Next]_vars => P' \/ Q'
  BY CopyStepNext DEF CopyStep, Stage3
<1>3. Inv /\ P /\ <<Next /\ TakeOwn(i)>>_vars => Q'
  BY TakeOwnStep
<1>4. Inv /\ P => ENABLED <<TakeOwn(i)>>_vars
  BY TakeOwnEnabled
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

(* Its deferred end d waits for its stamp: the batches it names end.       *)
Pend(i, d) == Runs(i) /\ d \in deferred /\ d.kind = "finish" /\ d.c = i
BF(i, d, n) == Pend(i, d) /\ ~Reached(d.after) /\ Mb = n
BG(i, d) == ~Runs(i) \/ (Pend(i, d) /\ Reached(d.after))
BGoal(i, d, n) == BG(i, d) \/ \E m \in 0 .. (n - 1) : BF(i, d, m)

LEMMA BatchLattice ==
  ASSUME NEW i, NEW d
  PROVE  (\A n \in Nat : BF(i, d, n) ~> (BG(i, d) \/ \E m \in 0 .. (n - 1) : BF(i, d, m))) => \A n \in Nat : BF(i, d, n) ~> BG(i, d)
<1> DEFINE H(n) == BF(i, d, n) ~> BG(i, d)
           LT(n) == BF(i, d, n) ~> (BG(i, d) \/ \E m \in 0 .. (n - 1) : BF(i, d, m))
<1>1. ASSUME NEW z \in Nat
      PROVE  (\A n \in Nat : LT(n)) => ((\A m \in 0 .. (z - 1) : H(m)) => H(z))
  <2>0. (\A n \in Nat : LT(n)) => LT(z)
    <3> HIDE DEF LT
    <3> QED
      OBVIOUS
  <2>1. (\A m \in 0 .. (z - 1) : BF(i, d, m) => <>BG(i, d)) <=> ((\E m \in 0 .. (z - 1) : BF(i, d, m)) => <>BG(i, d))
    OBVIOUS
  <2>2. [](\A m \in 0 .. (z - 1) : BF(i, d, m) => <>BG(i, d)) <=> []((\E m \in 0 .. (z - 1) : BF(i, d, m)) => <>BG(i, d))
    BY <2>1, PTL
  <2>3. (\A m \in 0 .. (z - 1) : [](BF(i, d, m) => <>BG(i, d))) <=> [](\A m \in 0 .. (z - 1) : BF(i, d, m) => <>BG(i, d))
    OBVIOUS
  <2> QED
    BY <2>0, <2>2, <2>3, PTL
<1> QED
  <2> HIDE DEF H
  <2>1. (\A n \in Nat : LT(n)) => \A n \in Nat : H(n)
    BY <1>1, GeneralNatInduction, IsaM("blast")
  <2> QED
    BY <2>1 DEF H

LEMMA BatchExists ==
  ASSUME NEW i, NEW d
  PROVE  (\A n \in Nat : BF(i, d, n) ~> BG(i, d)) => ((\E n \in Nat : BF(i, d, n)) ~> BG(i, d))
<1>1. (\A n \in Nat : BF(i, d, n) => <>BG(i, d)) <=> ((\E n \in Nat : BF(i, d, n)) => <>BG(i, d))
  OBVIOUS
<1>2. [](\A n \in Nat : BF(i, d, n) => <>BG(i, d)) <=> [](((\E n \in Nat : BF(i, d, n))) => <>BG(i, d))
  BY <1>1, PTL
<1>3. (\A n \in Nat : [](BF(i, d, n) => <>BG(i, d))) <=> [](\A n \in Nat : BF(i, d, n) => <>BG(i, d))
  OBVIOUS
<1> QED
  BY <1>2, <1>3, PTL

LEMMA PendExists ==
  ASSUME NEW i
  PROVE  (\A d : Pend(i, d) ~> ~Runs(i)) => ((\E d : Pend(i, d)) ~> ~Runs(i))
<1>1. (\A d : Pend(i, d) => <>~Runs(i)) <=> ((\E d : Pend(i, d)) => <>~Runs(i))
  OBVIOUS
<1>2. [](\A d : Pend(i, d) => <>~Runs(i)) <=> [](((\E d : Pend(i, d))) => <>~Runs(i))
  BY <1>1, PTL
<1>3. (\A d : [](Pend(i, d) => <>~Runs(i))) <=> [](\A d : Pend(i, d) => <>~Runs(i))
  OBVIOUS
<1> QED
  BY <1>2, <1>3, PTL


LEMMA PendKept ==
  ASSUME NEW i, NEW d, Inv, Pend(i, d), [Next]_vars
  PROVE  Pend(i, d)' \/ ~Runs(i)'
<1>1. CopyStep(i)
  BY CopyStepNext
<1> QED
  BY <1>1 DEF CopyStep, Pend, FinDefs

LEMMA BatchLower ==
  ASSUME NEW i, NEW d, NEW n \in Nat, Inv, BF(i, d, n), [Next]_vars
  PROVE  /\ BF(i, d, n)' \/ BGoal(i, d, n)'
         /\ (\E b \in inflight : EndBatch(b)) => BGoal(i, d, n)'
<1>1. Inv'
  BY InvNext
<1>2. Mb' \in Nat /\ Mb' <= Mb /\ ((\E b \in inflight : EndBatch(b)) => Mb' < Mb)
  BY <1>1, BatchStep DEF Inv
<1>3. Pend(i, d)' \/ ~Runs(i)'
  BY PendKept DEF BF
<1> QED
  BY <1>2, <1>3 DEF BF, BGoal, BG

LEMMA BatchEnabled ==
  ASSUME NEW i, NEW d, NEW n, Inv, BF(i, d, n)
  PROVE  ENABLED <<EndAll>>_vars
<1>1. Bounded(d.after)
  BY DEF BF, Pend, Inv, CopyAux, FinDefs, Bounded
<1>2. PICK b \in inflight : ~(d.after[b.g] < b.seq)
  BY <1>1, ReachedIff DEF BF, Inv
<1>3. (EndBatch(b) /\ UNCHANGED rare) => <<EndAll>>_vars
  BY DEF EndBatch, EndAll, vars, plane
<1>4. (EndBatch(b) /\ UNCHANGED rare) \in BOOLEAN /\ <<EndAll>>_vars \in BOOLEAN
  BY DEF EndBatch
<1>5. ENABLED (EndBatch(b) /\ UNCHANGED rare)
  BY EnEnd
<1>18. (EndBatch(b) /\ UNCHANGED rare) \in BOOLEAN
  BY <1>4
<1>19. <<EndAll>>_vars \in BOOLEAN
  BY <1>4
<1>20. (ENABLED (EndBatch(b) /\ UNCHANGED rare)) => ENABLED <<EndAll>>_vars
  BY <1>3, <1>18, <1>19, ENABLEDaxioms
<1> QED
  BY <1>5, <1>20

LEMMA BatchLeads ==
  ASSUME NEW i \in 1 .. MaxCopies, NEW d, NEW n \in Nat
  PROVE  LiveSpec => (BF(i, d, n) ~> BGoal(i, d, n))
<1>1. LiveSpec => []Inv /\ [][Next]_vars /\ WF_vars(EndAll)
  BY CopyFair
<1>2. Inv /\ BF(i, d, n) /\ [Next]_vars => BF(i, d, n)' \/ BGoal(i, d, n)'
  BY BatchLower
<1>3. Inv /\ BF(i, d, n) /\ <<Next /\ EndAll>>_vars => BGoal(i, d, n)'
  BY BatchLower DEF EndAll
<1>4. Inv /\ BF(i, d, n) => ENABLED <<EndAll>>_vars
  BY BatchEnabled
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

(* The end comes due and takes effect.                                     *)
LEMMA DueEnabled ==
  ASSUME NEW i, NEW d, Inv, Pend(i, d), Reached(d.after)
  PROVE  ENABLED <<DueOwn(i)>>_vars
<1>1. PICK c \in copies : c.id = i
  BY DEF Pend, Runs
<1>2. (FinishDue(d) /\ UNCHANGED rare) => <<DueOwn(i)>>_vars
  <2>1. FinishDue(d) => copies' # copies
    BY FinishShape
  <2> QED
    BY <2>1 DEF Pend, DueOwn, vars, pool
<1>3. (FinishDue(d) /\ UNCHANGED rare) \in BOOLEAN /\ <<DueOwn(i)>>_vars \in BOOLEAN
  BY DEF FinishDue
<1>4. ENABLED (FinishDue(d) /\ UNCHANGED rare)
  BY <1>1, EnDue DEF Pend
<1>18. (FinishDue(d) /\ UNCHANGED rare) \in BOOLEAN
  BY <1>3
<1>19. <<DueOwn(i)>>_vars \in BOOLEAN
  BY <1>3
<1>20. (ENABLED (FinishDue(d) /\ UNCHANGED rare)) => ENABLED <<DueOwn(i)>>_vars
  BY <1>2, <1>18, <1>19, ENABLEDaxioms
<1> QED
  BY <1>4, <1>20

LEMMA DueStep ==
  ASSUME NEW i, Inv, <<DueOwn(i)>>_vars
  PROVE  ~Runs(i)'
<1>1. PICK d \in deferred : d.kind = "finish" /\ d.c = i /\ FinishDue(d)
  BY DEF DueOwn
<1>2. PICK c \in copies : c.id = d.c /\ copies' = copies \ {c}
  BY <1>1, FinishShape
<1>3. \A x \in copies : x.id = c.id => x = c
  BY DEF Inv, IndInv, CopiesOk
<1> QED
  BY <1>1, <1>2, <1>3 DEF Runs

LEMMA DueLeads ==
  ASSUME NEW i \in 1 .. MaxCopies, NEW d
  PROVE  LiveSpec => ((Pend(i, d) /\ Reached(d.after)) ~> ~Runs(i))
<1> DEFINE P == Pend(i, d) /\ Reached(d.after)
<1>1. LiveSpec => []Inv /\ [][Next]_vars /\ WF_vars(DueOwn(i))
  BY CopyFair
<1>2. Inv /\ P /\ [Next]_vars => P' \/ ~Runs(i)'
  <2> SUFFICES ASSUME Inv, P, [Next]_vars PROVE P' \/ ~Runs(i)'
    OBVIOUS
  <2>1. d.after \in [Groups -> Nat] /\ Bounded(d.after)
    <3>1. d \in FinDefs /\ d \in deferred
      BY DEF P, Pend, FinDefs
    <3>2. d.after \in Stamps
      BY <3>1 DEF Inv, IndInv, TypeInv
    <3>3. d.after \in [Groups -> Nat]
      BY <3>2 DEF Stamps
    <3>4. Bounded(d.after)
      BY <3>1 DEF Inv, CopyAux, Bounded
    <3> QED
      BY <3>3, <3>4
  <2>2. Reached(d.after)'
    BY <2>1, ReachedKept DEF Inv
  <2> QED
    BY <2>2, PendKept
<1>3. Inv /\ P /\ <<Next /\ DueOwn(i)>>_vars => ~Runs(i)'
  BY DueStep
<1>4. Inv /\ P => ENABLED <<DueOwn(i)>>_vars
  BY DueEnabled
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, PTL

LEMMA PendLeads ==
  ASSUME NEW i \in 1 .. MaxCopies, NEW d
  PROVE  LiveSpec => (Pend(i, d) ~> ~Runs(i))
<1> DEFINE LB(n) == BF(i, d, n) ~> BGoal(i, d, n)
<1>1. LiveSpec => \A n \in Nat : LB(n)
  <2>1. \A n \in Nat : LiveSpec => LB(n)
    BY BatchLeads
  <2> HIDE DEF LB
  <2> QED
    BY <2>1
<1>2. (\A n \in Nat : LB(n)) => \A n \in Nat : BF(i, d, n) ~> BG(i, d)
  BY BatchLattice DEF BGoal
<1>3. (\A n \in Nat : BF(i, d, n) ~> BG(i, d)) => ((\E n \in Nat : BF(i, d, n)) ~> BG(i, d))
  BY BatchExists
<1>4. Inv /\ Pend(i, d) /\ ~Reached(d.after) => \E n \in Nat : BF(i, d, n)
  BY BatchFinite DEF BF, Inv
<1>5. LiveSpec => ((Pend(i, d) /\ Reached(d.after)) ~> ~Runs(i))
  BY DueLeads
<1>6. LiveSpec => []Inv
  BY CopyFair
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, PTL DEF BG

LEMMA EndLeads ==
  ASSUME NEW i \in 1 .. MaxCopies
  PROVE  LiveSpec => ((Runs(i) /\ Stage3(i)) ~> ~Runs(i))
<1> DEFINE LP(d) == Pend(i, d) ~> ~Runs(i)
<1>1. LiveSpec => \A d : LP(d)
  <2>1. \A d : LiveSpec => (Pend(i, d) ~> ~Runs(i))
    BY PendLeads
  <2>2. \A d : LiveSpec => LP(d)
    BY <2>1 DEF LP
  <2> HIDE DEF LP
  <2> QED
    BY <2>2
<1>2. (\A d : Pend(i, d) ~> ~Runs(i)) => ((\E d : Pend(i, d)) ~> ~Runs(i))
  BY PendExists
<1>3. Runs(i) /\ Stage3(i) => \E d : Pend(i, d)
  BY DEF Stage3, Ends, Pend
<1> QED
  BY <1>1, <1>2, <1>3, PTL

LEMMA CopyEnds ==
  ASSUME NEW i \in 1 .. MaxCopies
  PROVE  LiveSpec => (Runs(i) ~> ~Runs(i))
<1>1. LiveSpec => ((Runs(i) /\ ~Stage1(i)) ~> (Stage1(i) \/ ~Runs(i)))
  BY GiveUpLeads
<1>2. LiveSpec => ((Runs(i) /\ Stage1(i) /\ ~Stage2(i)) ~> (Stage2(i) \/ ~Runs(i)))
  BY StampLeads
<1>3. LiveSpec => ((Runs(i) /\ Stage2(i) /\ ~Stage3(i)) ~> (Stage3(i) \/ ~Runs(i)))
  BY TakeLeads
<1>4. LiveSpec => ((Runs(i) /\ Stage3(i)) ~> ~Runs(i))
  BY EndLeads
<1>5. (Stage3(i) => Stage2(i)) /\ (Stage2(i) => Stage1(i))
  BY DEF Stage1, Stage2, Stage3
<1>6. [](Stage3(i) => Stage2(i)) /\ [](Stage2(i) => Stage1(i))
  BY <1>5, PTL
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>6, PTL

THEOREM CopyFinal == LiveSpec => CopyFinality
<1>1. ASSUME NEW i \in 1 .. MaxCopies
      PROVE  LiveSpec => ((\E c \in copies : c.id = i) ~> ~(\E c \in copies : c.id = i))
  <2>1. LiveSpec => (Runs(i) ~> ~Runs(i))
    BY CopyEnds
  <2> QED
    BY <2>1 DEF Runs
<1> QED
  BY <1>1 DEF CopyFinality

=============================================================================
