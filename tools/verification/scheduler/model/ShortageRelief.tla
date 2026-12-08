---------------------------- MODULE ShortageRelief ----------------------------
(***************************************************************************)
(* Formal model of concurrent-shortage relief crediting and batched        *)
(* eviction in the serving scheduler driver                                *)
(* (`backends/engine/src/scheduler/serving/relief.rs`: `Scheduler::relieve`,      *)
(* `Scheduler::adjust_credited`, `Scheduler::reclaimed`,                   *)
(* `Scheduler::flush_evicts`, `Scheduler::preempt_yielding`;               *)
(* `backends/engine/src/scheduler/queue.rs`: `Pair::submit_evicts`).       *)
(*                                                                         *)
(* Multiple running requests on one worker group may have unanswered       *)
(* `Grow` requests queued ahead of one another in the FIFO submission      *)
(* queue `sq`. When the first receives `Shortage`, `Relieve` reclaims      *)
(* unheld cached blocks up to `Lack[r] + Reserve` (removing them from      *)
(* `unheld` at once and flushing them to `sq` in chunks of at most         *)
(* `EvictChunk`) and only preempts (or marks yielding if a batch is in     *)
(* flight) a running request if unheld blocks, prior credit and yielding   *)
(* units do not cover `Lack[r]`. The relief credits newly freed units      *)
(* minus `r`'s own claim (`consumed`) to every other unanswered `Grow`, so *)
(* concurrent shortages in the same wave reuse the in-flight eviction      *)
(* wave without falsely preempting running requests and without            *)
(* double-counting a small eviction.                                       *)
(*                                                                         *)
(* Hazards switched on by name in `Hazards`:                               *)
(*   - `NoCredit`: `Relieve` omits adding newly freed eviction/preemption  *)
(*     units to `credited` (pre-fix concurrent-shortage cascade).          *)
(*   - `NoDeduct`: `adjust_credited` omits subtracting `consumed`,         *)
(*     double-counting one small relief across concurrent shortages.       *)
(*   - `DoubleCountYield`: `Relieve` adds a newly yielding request's held  *)
(*     units to `credited` immediately while it is still counted in        *)
(*     `YieldingUnits`.                                                    *)
(*   - `OversizeEvict`: `FlushEvict` submits all `pendingEvicts` in one    *)
(*     `Evict` request without chunking to `EvictChunk`.                   *)
(*   - `KeepUnheld`: `Relieve` leaves reclaimed keys in `unheld` until     *)
(*     the pool processes `Evict`, permitting duplicate evictions.         *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, SeqOps

CONSTANTS
    Order,      \* distinct sequence of requests on the group
    BlockOrder, \* distinct sequence of initially unheld cached blocks (LRU order)
    Units,      \* total device units of the group's arena
    Held,       \* [Reqs -> Nat]: units held by each active request (>= 1)
    Lack,       \* [Reqs -> Nat]: units each request's Grow needs (>= 1)
    Reserve,    \* step_reserve: extra unheld blocks reclaimed on a shortage
    EvictChunk, \* max keys per Request::Evict batch (ring / 4, >= 1)
    Hazards     \* active hazard names ({} for the design)

Reqs == Elems(Order)
Blocks == Elems(BlockOrder)
On(hz) == hz \in Hazards

SatSub(a, b) == IF a >= b THEN a - b ELSE 0

SumReqs(Test(_), F(_)) ==
    SumSeq(Order, LAMBDA r : IF Test(r) THEN F(r) ELSE 0)

\* Queue request constructors for the FIFO submission queue `sq`.
GrowReq(r) == [t |-> "grow", r |-> r]
EvictReq(ks) == [t |-> "evict", keys |-> ks]
ReleaseReq(r) == [t |-> "release", r |-> r]

\* Deterministic prefix of `k` elements from `set` in `BlockOrder` (LRU order).
TakeBlocks(set, k) ==
    LET ordered == FilterSeq(BlockOrder, LAMBDA b : b \in set)
    IN Elems(SubSeq(ordered, 1, Min(k, Len(ordered))))

\* Units returning to `free` from an item of `sq`.
ReliefUnit(q) ==
    IF q.t = "evict" THEN Cardinality(q.keys)
    ELSE IF q.t = "release" THEN Held[q.r]
    ELSE 0

SqReliefUnits(qseq) == SumSeq(qseq, ReliefUnit)

VARIABLES
    free,              \* pool free units
    cached,            \* unheld blocks still occupying units at the pool
    unheld,            \* unheld blocks the scheduler still considers reclaimable
    pendingEvicts,     \* reclaimed blocks buffered for chunked FlushEvict
    sq,                \* FIFO submission queue (grow, evict, release)
    shortAns,          \* requests whose Grow got Shortage and await Relieve
    st,                \* [Reqs -> {"run","grow","short","yield","placed","releasing","preempted","done"}]
    inflight,          \* [Reqs -> BOOLEAN]: request has an active batch in flight
    batched,           \* subset of Reqs that already exercised a concurrent batch
    credited,          \* [Reqs -> Nat]: pending relief credit for unanswered Grow
    totalFreed,        \* ghost/accounting: cumulative units freed by reclaim + preempt
    totalRelieved,     \* ghost/accounting: cumulative non-yield relief claimed
    claimedSinceDrain, \* ghost/accounting: surviving claims since last relief drain
    falsePreempt,      \* history flag: a Relieve preempted despite sufficient supply
    creditHits,        \* history counter: shortages relieved by credit fast path
    multiChunk,        \* history flag: a reclaim spanned multiple Evict chunks
    yieldPreempts      \* history counter: yielding requests preempted after batch end

vars == <<free, cached, unheld, pendingEvicts, sq, shortAns, st, inflight, batched,
          credited, totalFreed, totalRelieved, claimedSinceDrain,
          falsePreempt, creditHits, multiChunk, yieldPreempts>>

ActiveReqs == {r \in Reqs : st[r] \in {"run", "grow", "short", "yield", "placed"}}
YieldingUnits == SumReqs(LAMBDA r : st[r] = "yield", LAMBDA r : Held[r])
ShortDemand == SumReqs(LAMBDA r : st[r] = "short", LAMBDA r : Lack[r])

NoReliefInFlight ==
    /\ pendingEvicts = {}
    /\ ~\E i \in 1..Len(sq) : sq[i].t \in {"evict", "release"}

\* Physical relief supply not yet deposited in `free`: unheld blocks plus every
\* in-flight eviction, release and yielding request committed to give way.
ReliefSupply ==
    Cardinality(unheld) + Cardinality(pendingEvicts) + SqReliefUnits(sq) + YieldingUnits

Init ==
    /\ free = Units - Cardinality(Blocks) - SumReqs(LAMBDA r : TRUE, LAMBDA r : Held[r])
    /\ cached = Blocks
    /\ unheld = Blocks
    /\ pendingEvicts = {}
    /\ sq = <<>>
    /\ shortAns = {}
    /\ st = [r \in Reqs |-> "run"]
    /\ inflight = [r \in Reqs |-> FALSE]
    /\ batched = {}
    /\ credited = [r \in Reqs |-> 0]
    /\ totalFreed = 0
    /\ totalRelieved = 0
    /\ claimedSinceDrain = 0
    /\ falsePreempt = FALSE
    /\ creditHits = 0
    /\ multiChunk = FALSE
    /\ yieldPreempts = 0

-----------------------------------------------------------------------------
(* Batches in flight (non-preemptible while running, yielding on shortage). *)

StartBatch(r) ==
    /\ r \in Reqs
    /\ st[r] \in {"run", "grow"}
    /\ ~inflight[r] /\ r \notin batched
    /\ inflight' = [inflight EXCEPT ![r] = TRUE]
    /\ batched' = batched \cup {r}
    /\ UNCHANGED <<free, cached, unheld, pendingEvicts, sq, shortAns, st, credited,
                   totalFreed, totalRelieved, claimedSinceDrain,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

EndBatch(r) ==
    /\ r \in Reqs
    /\ inflight[r]
    /\ inflight' = [inflight EXCEPT ![r] = FALSE]
    /\ UNCHANGED <<free, cached, unheld, pendingEvicts, sq, shortAns, st, batched, credited,
                   totalFreed, totalRelieved, claimedSinceDrain,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

-----------------------------------------------------------------------------
(* Grow submission, retry after relief drains, and readmission.            *)

SubmitGrow(r) ==
    /\ r \in Reqs
    /\ st[r] = "run"
    /\ pendingEvicts = {}
    /\ st' = [st EXCEPT ![r] = "grow"]
    /\ credited' = [credited EXCEPT ![r] = 0]
    /\ sq' = Append(sq, GrowReq(r))
    /\ UNCHANGED <<free, cached, unheld, pendingEvicts, shortAns, inflight, batched,
                   totalFreed, totalRelieved, claimedSinceDrain,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

Retry(r) ==
    /\ r \in Reqs
    /\ st[r] = "short"
    /\ NoReliefInFlight
    /\ st' = [st EXCEPT ![r] = "grow"]
    /\ credited' = [credited EXCEPT ![r] = 0]
    /\ sq' = Append(sq, GrowReq(r))
    /\ UNCHANGED <<free, cached, unheld, pendingEvicts, shortAns, inflight, batched,
                   totalFreed, totalRelieved, claimedSinceDrain,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

\* Once a placed request finishes its step it returns all of its units.
FinishPlaced(r) ==
    /\ r \in Reqs
    /\ st[r] = "placed"
    /\ ~inflight[r]
    /\ st' = [st EXCEPT ![r] = "done"]
    /\ free' = free + Held[r] + Lack[r]
    /\ UNCHANGED <<cached, unheld, pendingEvicts, sq, shortAns, inflight, batched, credited,
                   totalFreed, totalRelieved, claimedSinceDrain,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

\* A preempted request readmits cleanly once the active wave has cleared and
\* room holds its prompt and next step.
Readmit(r) ==
    /\ r \in Reqs
    /\ st[r] = "preempted"
    /\ NoReliefInFlight
    /\ \A u \in Reqs : st[u] \in {"preempted", "done"}
    /\ free >= Held[r] + Lack[r]
    /\ st' = [st EXCEPT ![r] = "run"]
    /\ free' = free - Held[r]
    /\ UNCHANGED <<cached, unheld, pendingEvicts, sq, shortAns, inflight, batched, credited,
                   totalFreed, totalRelieved, claimedSinceDrain,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

-----------------------------------------------------------------------------
(* Chunked eviction flushing (`Scheduler::flush_evicts` / `submit_evicts`). *)

FlushEvict ==
    /\ pendingEvicts # {}
    /\ LET size == IF On("OversizeEvict")
                   THEN Cardinality(pendingEvicts)
                   ELSE Min(Cardinality(pendingEvicts), EvictChunk)
           chunk == TakeBlocks(pendingEvicts, size)
           rest == pendingEvicts \ chunk
       IN /\ pendingEvicts' = rest
          /\ sq' = Append(sq, EvictReq(chunk))
          /\ multiChunk' = (multiChunk \/ rest # {})
    /\ UNCHANGED <<free, cached, unheld, shortAns, st, inflight, batched, credited,
                   totalFreed, totalRelieved, claimedSinceDrain,
                   falsePreempt, creditHits, yieldPreempts>>

-----------------------------------------------------------------------------
(* Yielding preemption (`Scheduler::preempt_yielding`).                    *)

PreemptYielding(v) ==
    /\ v \in Reqs
    /\ st[v] = "yield"
    /\ ~inflight[v]
    /\ st' = [st EXCEPT ![v] = "releasing"]
    /\ sq' = Append(sq, ReleaseReq(v))
    /\ credited' = [u \in Reqs |->
            IF st[u] = "grow" /\ u # v
            THEN credited[u] + (IF On("NoCredit") THEN 0 ELSE Held[v])
            ELSE credited[u]]
    /\ totalFreed' = totalFreed + Held[v]
    /\ yieldPreempts' = yieldPreempts + 1
    /\ UNCHANGED <<free, cached, unheld, pendingEvicts, shortAns, inflight, batched,
                   totalRelieved, claimedSinceDrain, falsePreempt, creditHits, multiChunk>>

-----------------------------------------------------------------------------
(* Shortage relief (`Scheduler::relieve` + `Scheduler::adjust_credited`).  *)

\* Update pending relief credit of every other unanswered Grow in `st`.
AdjustCredited(st1, exclude, added, consumed) ==
    LET addAmt == IF On("NoCredit") THEN 0 ELSE added
        subAmt == IF On("NoDeduct") THEN 0 ELSE consumed
    IN [u \in Reqs |->
          IF st1[u] = "grow" /\ u # exclude
          THEN SatSub(credited[u] + addAmt, subAmt)
          ELSE 0]

\* Fast path: existing credit + yielding units already cover Lack[r].
RelieveCovered(r) ==
    /\ r \in shortAns
    /\ st[r] = "grow"
    /\ credited[r] + YieldingUnits >= Lack[r]
    /\ LET st1 == [st EXCEPT ![r] = "short"]
           surplus == SatSub(totalFreed, totalRelieved)
       IN /\ shortAns' = shortAns \ {r}
          /\ st' = st1
          /\ credited' = AdjustCredited(st1, r, 0, Lack[r])
          /\ totalRelieved' = totalRelieved + Min(surplus, Lack[r])
          /\ claimedSinceDrain' = claimedSinceDrain + Lack[r]
          /\ creditHits' = creditHits + (IF credited[r] > 0 THEN 1 ELSE 0)
    /\ UNCHANGED <<free, cached, unheld, pendingEvicts, sq, inflight, batched,
                   totalFreed, falsePreempt, multiChunk, yieldPreempts>>

\* Victim path: reclaim unheld blocks up to Lack[r] + Reserve; if still short
\* of Lack[r], preempt or mark yielding a running candidate.
RelieveUnheldEnough(r) ==
    /\ r \in shortAns
    /\ st[r] = "grow"
    /\ LET freed0 == credited[r] + YieldingUnits
           target == Lack[r] + Reserve
           evNeed == SatSub(target, freed0)
           ev == TakeBlocks(unheld, evNeed)
           evN == Cardinality(ev)
       IN /\ freed0 < Lack[r]
          /\ freed0 + evN >= Lack[r]
          /\ LET st1 == [st EXCEPT ![r] = "short"]
                 surplus == SatSub(totalFreed, totalRelieved)
             IN /\ shortAns' = shortAns \ {r}
                /\ st' = st1
                /\ unheld' = IF On("KeepUnheld") THEN unheld ELSE unheld \ ev
                /\ pendingEvicts' = pendingEvicts \cup ev
                /\ credited' = AdjustCredited(st1, r, evN, Lack[r])
                /\ totalFreed' = totalFreed + evN
                /\ totalRelieved' = totalRelieved + Min(surplus + evN, Lack[r])
                /\ claimedSinceDrain' = claimedSinceDrain + Lack[r]
    /\ UNCHANGED <<free, cached, sq, inflight, batched,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

VictimCands(r) ==
    {v \in Reqs : st[v] \in {"run", "grow", "short"} /\ ~(ActiveReqs = {r} /\ v = r)}

RelievePreempt(r, v) ==
    /\ r \in shortAns
    /\ st[r] = "grow"
    /\ v \in VictimCands(r)
    /\ LET freed0 == credited[r] + YieldingUnits
           target == Lack[r] + Reserve
           evNeed == SatSub(target, freed0)
           ev == TakeBlocks(unheld, evNeed)
           evN == Cardinality(ev)
           immediate == ~inflight[v]
           selfGaveWay == (v = r) /\ immediate
           preemptN == IF immediate THEN Held[v] ELSE 0
           creditAdd == evN + preemptN + (IF ~immediate /\ On("DoubleCountYield") THEN Held[v] ELSE 0)
           consumed == IF selfGaveWay THEN 0 ELSE Lack[r]
           stV == IF immediate THEN "releasing" ELSE "yield"
           st1 == IF v = r
                  THEN [st EXCEPT ![r] = stV]
                  ELSE [st EXCEPT ![r] = "short", ![v] = stV]
           surplus == SatSub(totalFreed, totalRelieved)
       IN /\ freed0 < Lack[r]
          /\ freed0 + evN < Lack[r]
          /\ shortAns' = shortAns \ {r, v}
          /\ st' = st1
          /\ unheld' = IF On("KeepUnheld") THEN unheld ELSE unheld \ ev
          /\ pendingEvicts' = pendingEvicts \cup ev
          /\ sq' = IF immediate THEN Append(sq, ReleaseReq(v)) ELSE sq
          /\ credited' = AdjustCredited(st1, r, creditAdd, consumed)
          /\ totalFreed' = totalFreed + evN + preemptN
          /\ totalRelieved' = totalRelieved + Min(surplus + evN + preemptN, consumed)
          /\ claimedSinceDrain' = claimedSinceDrain + consumed
          /\ falsePreempt' = (falsePreempt \/ (ReliefSupply >= claimedSinceDrain + Lack[r]))
    /\ UNCHANGED <<free, cached, inflight, batched, creditHits, multiChunk, yieldPreempts>>

\* Running alone with no unheld blocks (e.g. waiting for earlier evicts/releases
\* to return to `free`): mark short without self-preempting.
RelieveAlone(r) ==
    /\ r \in shortAns
    /\ st[r] = "grow"
    /\ VictimCands(r) = {}
    /\ LET freed0 == credited[r] + YieldingUnits
           target == Lack[r] + Reserve
           evNeed == SatSub(target, freed0)
           ev == TakeBlocks(unheld, evNeed)
           evN == Cardinality(ev)
           st1 == [st EXCEPT ![r] = "short"]
           surplus == SatSub(totalFreed, totalRelieved)
       IN /\ freed0 < Lack[r]
          /\ freed0 + evN < Lack[r]
          /\ shortAns' = shortAns \ {r}
          /\ st' = st1
          /\ unheld' = IF On("KeepUnheld") THEN unheld ELSE unheld \ ev
          /\ pendingEvicts' = pendingEvicts \cup ev
          /\ credited' = AdjustCredited(st1, r, evN, Lack[r])
          /\ totalFreed' = totalFreed + evN
          /\ totalRelieved' = totalRelieved + Min(surplus + evN, Lack[r])
          /\ claimedSinceDrain' = claimedSinceDrain + Lack[r]
    /\ UNCHANGED <<free, cached, sq, inflight, batched,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

-----------------------------------------------------------------------------
(* Buffer pool taking the head of the FIFO submission queue `sq`.          *)

PoolTake ==
    /\ sq # <<>>
    /\ LET q == Head(sq)
           rest == Tail(sq)
           drained == pendingEvicts = {} /\ ~\E i \in 1..Len(rest) : rest[i].t \in {"evict", "release"}
       IN /\ sq' = rest
          /\ claimedSinceDrain' = IF drained THEN 0 ELSE claimedSinceDrain
          /\ CASE q.t = "grow" ->
                    IF st[q.r] # "grow"
                    \* Preempted while its Grow was still queued: drop cleanly.
                    THEN UNCHANGED <<free, cached, unheld, shortAns, st, credited>>
                    ELSE IF free >= Lack[q.r]
                    THEN /\ free' = free - Lack[q.r]
                         /\ st' = [st EXCEPT ![q.r] = "placed"]
                         /\ credited' = [credited EXCEPT ![q.r] = 0]
                         /\ UNCHANGED <<cached, unheld, shortAns>>
                    ELSE /\ shortAns' = shortAns \cup {q.r}
                         /\ UNCHANGED <<free, cached, unheld, st, credited>>
               [] q.t = "evict" ->
                    LET ev == q.keys \cap cached
                    IN /\ cached' = cached \ ev
                       /\ unheld' = unheld \ ev
                       /\ free' = free + Cardinality(ev)
                       /\ UNCHANGED <<shortAns, st, credited>>
               [] q.t = "release" ->
                    /\ free' = free + Held[q.r]
                    /\ st' = [st EXCEPT ![q.r] = "preempted"]
                    /\ UNCHANGED <<cached, unheld, shortAns, credited>>
    /\ UNCHANGED <<pendingEvicts, inflight, batched, totalFreed, totalRelieved,
                   falsePreempt, creditHits, multiChunk, yieldPreempts>>

-----------------------------------------------------------------------------
(* Specification and fairness.                                             *)

Next ==
    \/ \E r \in Reqs : StartBatch(r) \/ EndBatch(r) \/ SubmitGrow(r) \/ Retry(r)
                       \/ FinishPlaced(r) \/ Readmit(r) \/ PreemptYielding(r)
                       \/ RelieveCovered(r) \/ RelieveUnheldEnough(r) \/ RelieveAlone(r)
    \/ \E r \in Reqs, v \in Reqs : RelievePreempt(r, v)
    \/ FlushEvict
    \/ PoolTake

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ WF_vars(FlushEvict)
    /\ WF_vars(PoolTake)
    /\ \A r \in Reqs :
         /\ WF_vars(EndBatch(r))
         /\ WF_vars(SubmitGrow(r))
         /\ WF_vars(Retry(r))
         /\ WF_vars(FinishPlaced(r))
         /\ WF_vars(Readmit(r))
         /\ WF_vars(PreemptYielding(r))
         /\ WF_vars(RelieveCovered(r) \/ RelieveUnheldEnough(r) \/ RelieveAlone(r)
                    \/ \E v \in Reqs : RelievePreempt(r, v))

=============================================================================
