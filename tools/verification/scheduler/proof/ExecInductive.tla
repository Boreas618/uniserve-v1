--------------------------- MODULE ExecInductive ----------------------------
(***************************************************************************)
(* The inductive invariant of `KvExecutor` (no hazard): `ExecIndInv` holds *)
(* initially, is kept by every step of `Next`, and implies `Safety`        *)
(* (X1 `Mapped`, X2 `Stamped`, X3 `Completed`, X4 `Isolated`). `Rising`    *)
(* (X3) is an action property proved directly for `[Next]_vars`.           *)
(***************************************************************************)
EXTENDS ExecutorSafety

Design == Hazards = {}

Sizes ==
    /\ Ranks # {}
    /\ None \notin Units
    /\ None \notin Positions
    /\ MaxBatch \in Nat
    /\ MaxJobs \in Nat

AllJobs ==
    [k : {"map"}, p : Positions, u : Units, id : {0}]
    \cup [k : {"stamp"}, p : Positions, u : Units, id : Nat \ {0}]
    \cup [k : {"batch"}, n : Nat \ {0}, p : {None}, u : {None}, id : {0}]

ExecTypeInv ==
    /\ free \subseteq Units
    /\ owner \in [Positions -> Units \cup {None}]
    /\ pending \subseteq [p : Positions, u : Units, s : Nat]
    /\ jobs \in Seq(AllJobs)
    /\ Len(jobs) <= MaxJobs
    /\ nbatch \in 0..MaxBatch
    /\ at \in [Ranks -> 0..Len(jobs)]
    /\ tbl \in [Ranks -> [Positions -> Units \cup {None}]]
    /\ launched \in [Ranks -> 0..nbatch]
    /\ done \in [Ranks -> 0..nbatch]
    /\ ended \in [Ranks -> 0..nbatch]
    /\ DOMAIN running = Ranks
    /\ running = [rx \in Ranks |-> running[rx]]
    /\ \A r \in Ranks : \A b \in running[r] :
          /\ b = [n |-> b.n, reads |-> b.reads]
          /\ b.n \in 1..launched[r]
          /\ b.reads \subseteq Positions \X Units
    /\ stamps \in Seq([Ranks -> {-1} \cup (0..nbatch)])
    /\ releasing \subseteq Positions
    /\ sent \subseteq 1..Len(stamps)
    /\ word \in 0..nbatch

(* Units held by positions are not free, are pairwise distinct, and every  *)
(* releasing position still holds its unit at the pool.                    *)
PoolInv ==
    /\ \A p \in Positions : owner[p] # None => owner[p] \notin free
    /\ \A p1, p2 \in Positions : p1 # p2 /\ owner[p1] # None => owner[p1] # owner[p2]
    /\ \A p \in releasing : owner[p] # None

(* Batch numbers strictly increase along `jobs`; each rank's `launched`,   *)
(* `running`, `done`, `ended` and the group's `word` stay ordered.         *)
BatchOrderInv ==
    /\ \A i \in 1..Len(jobs) : jobs[i].k = "batch" => jobs[i].n \in 1..nbatch
    /\ \A i, j \in 1..Len(jobs) :
          jobs[i].k = "batch" /\ jobs[j].k = "batch" /\ i < j => jobs[i].n < jobs[j].n
    /\ \A r \in Ranks :
          /\ \A i \in 1..at[r] : jobs[i].k = "batch" => jobs[i].n <= launched[r]
          /\ \A i \in (at[r] + 1)..Len(jobs) : jobs[i].k = "batch" => jobs[i].n > launched[r]
          /\ \A b \in running[r] : b.n > done[r] /\ b.n <= launched[r]
          /\ \A b1, b2 \in running[r] : b1.n = b2.n => b1 = b2
          /\ done[r] <= launched[r]
          /\ ended[r] <= done[r]
          /\ word <= ended[r]

(* Every stamp job has a unique slot in `stamps`, filled for rank `r`      *)
(* exactly once `r` has taken that job; only an active release can remain  *)
(* unsent.                                                                 *)
StampIdInv ==
    /\ \A i \in 1..Len(jobs) : jobs[i].k = "stamp" => jobs[i].id \in 1..Len(stamps)
    /\ \A i, j \in 1..Len(jobs) :
          jobs[i].k = "stamp" /\ jobs[j].k = "stamp" /\ jobs[i].id = jobs[j].id => i = j
    /\ \A id \in 1..Len(stamps) :
          \E i \in 1..Len(jobs) : jobs[i].k = "stamp" /\ jobs[i].id = id
    /\ \A i \in 1..Len(jobs) : jobs[i].k = "stamp" =>
          \A r \in Ranks : stamps[jobs[i].id][r] >= 0 <=> i <= at[r]
    /\ \A i \in 1..Len(jobs) : jobs[i].k = "stamp" /\ jobs[i].id \notin sent =>
          /\ jobs[i].p \in releasing
          /\ jobs[i].u = owner[jobs[i].p]
          /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # jobs[i].p

(* Per-position alignment between `owner`, `releasing`, `jobs` and every   *)
(* rank's device block table `tbl`.                                        *)
PosFree(p) ==
    \A r \in Ranks :
        /\ tbl[r][p] = None
        /\ \A m \in (at[r] + 1)..Len(jobs) : jobs[m].p # p

PosHeld(p) ==
    \A r \in Ranks :
        /\ tbl[r][p] \in {None, owner[p]}
        /\ \A m \in (at[r] + 1)..Len(jobs) :
              /\ (jobs[m].k = "map" /\ jobs[m].p = p => jobs[m].u = owner[p])
              /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = p)

PosReleasing(p) ==
    \E i \in 1..Len(jobs) :
        /\ jobs[i].k = "stamp" /\ jobs[i].p = p /\ jobs[i].u = owner[p]
        /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # p
        /\ \A r \in Ranks :
              /\ at[r] < i =>
                    /\ tbl[r][p] \in {None, owner[p]}
                    /\ \A m \in (at[r] + 1)..(i - 1) :
                          /\ (jobs[m].k = "map" /\ jobs[m].p = p => jobs[m].u = owner[p])
                          /\ ~(jobs[m].k = "stamp" /\ jobs[m].p = p)
              /\ at[r] >= i =>
                    /\ tbl[r][p] = None
                    /\ \A b \in running[r] : <<p, owner[p]>> \in b.reads => b.n <= stamps[jobs[i].id][r]

TableInv ==
    \A p \in Positions :
        /\ (owner[p] = None => PosFree(p))
        /\ (owner[p] # None /\ p \notin releasing => PosHeld(p))
        /\ (p \in releasing => PosReleasing(p))

(* Every pending pool release corresponds to the active, sent stamp job of *)
(* a releasing position, whose ranks all passed the stamp job with stamps  *)
(* at most `q.s`, at most one pending release per position.                *)
PendingInv ==
    /\ \A q \in pending :
          /\ q.p \in releasing
          /\ q.u = owner[q.p]
          /\ \E i \in 1..Len(jobs) :
                /\ jobs[i].k = "stamp" /\ jobs[i].p = q.p /\ jobs[i].u = q.u
                /\ jobs[i].id \in sent
                /\ \A m \in (i + 1)..Len(jobs) : jobs[m].p # q.p
                /\ \A r \in Ranks : at[r] >= i /\ stamps[jobs[i].id][r] <= q.s
    /\ \A q1, q2 \in pending : q1.p = q2.p => q1 = q2

ExecIndInv ==
    /\ ExecTypeInv
    /\ PoolInv
    /\ BatchOrderInv
    /\ StampIdInv
    /\ TableInv
    /\ PendingInv
    /\ Isolated
=============================================================================
