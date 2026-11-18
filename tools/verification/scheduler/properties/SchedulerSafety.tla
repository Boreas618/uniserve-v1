---------------------------- MODULE SchedulerSafety ----------------------------
(***************************************************************************)
(* The properties of the scheduler's side, over `KvScheduler`.             *)
(*                                                                         *)
(* S1 A wrong belief costs reuse alone: whatever the scheduler believes of *)
(*    the cache, every position a running request has computed or reads   *)
(*    holds what it needs, a block its call writes is a private block the  *)
(*    pool allocated to it and the executor's table maps (A1, A4), and no  *)
(*    request it submits names an owner, a position or a key it has no    *)
(*    right to: the pool refuses none.                                     *)
(* S2 A request that is ready and has room is batched: a step taken while  *)
(*    one exists forms a batch.                                            *)
(* S3 A `Full` answered against a stale view is followed by a view that    *)
(*    agrees: a request's `Allocate` is not answered `Full` twice with     *)
(*    nothing changed at the pool by another queue pair in between.       *)
(* S4 A stamped request is submitted with a stamp no earlier than the last *)
(*    batch launched when it was handed to the executor (A2).              *)
(* S5 A block whose store stored nothing is offered to the host again only *)
(*    once the host region changed.                                        *)
(* S6 Every request ends (liveness, under `FairSpec`).                     *)
(***************************************************************************)
EXTENDS KvScheduler, SchedulerObservation

TypeOK ==
    /\ s.st \in [Req -> {"wait", "adm", "run", "drop", "done"}]
    /\ s.comp \in [Req -> 0..MaxT]
    /\ s.avail \in Nat
    /\ p.free \in 0..Units
    /\ p.cached \subseteq Keys
    /\ x.batch \subseteq Req

\* S1. Every position a request computed or reads holds its own private block or the shared
\* block of the key its prompt names there.
Reads ==
    \A r \in Req : s.st[r] \in {"run", "drop"} =>
        \A i \in 0..(s.comp[r] - 1) :
            p.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})

\* S1, A1 and A4. The block a call in flight writes is a private block the pool holds for the
\* request, at a position the executor's table maps.
Writes ==
    \A r \in x.batch :
        LET i == s.comp[r] - 1
        IN s.st[r] \in {"run", "drop"} => (p.pos[r][i] = Priv /\ i \in x.table[r])

\* S1. The pool refused no request, and no row was formed outside the table.
NoDefect == ~h.defect

\* The model's last step as the scheduler's step trace states it: one region, the device KV
\* region of the queue pair.
Obs == [ready |-> IF h.ready THEN 1 ELSE 0,
        answered |-> 1,
        formed |-> IF h.formed THEN 1 ELSE 0,
        regions |-> <<[avail |-> s.seen, word |-> s.wA,
                       stale |-> IF s.stale THEN 1 ELSE 0, fulls |-> h.fulls]>>]

\* S2.
Batched == ObsBatched(Obs)

\* S3. A `Full` leaves the view stale, a stale view counts no unit beyond the pool's word, and
\* no `Allocate` of a request is answered `Full` twice with nothing changed at the pool by
\* another queue pair in between.
FullStale == ObsFullStale(Obs) /\ ObsAgrees(Obs)
NoFullLoop == ~h.loop

\* S4 (A2).
StampedReqs ==
    {q \in Range(s.held) \cup Range(s.out) \cup Range(sq) \cup p.defer : q.t \in Stamped}
Stamps == \A q \in StampedReqs : q.s >= q.min

\* S5.
NoStoreLoop == ~h.storeLoop

\* S6.
Progress == \A r \in Req : <>(s.st[r] = "done")

(***************************************************************************)
(* Witnesses: behaviours the model must reach, each stated as its absence, *)
(* which TLC must violate.                                                 *)
(***************************************************************************)
NoStaleFull == h.staleFulls = 0
NoShortPin == h.shortPins = 0
NoListing == h.lists = 0
NoDuplicate == h.duplicates = 0
NoPreempt == s.preempts = 0
NoHostCopy == p.hcached = {}
NoDone == \E r \in Req : s.st[r] # "done"

=============================================================================
