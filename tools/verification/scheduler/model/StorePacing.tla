----------------------------- MODULE StorePacing -----------------------------
(***************************************************************************)
(* Formal model of host-tier `copy_budget` store pacing, deferred eviction *)
(* behind in-flight stores (`behind_stores`), and coalesced carrier        *)
(* batches (`pending_carriers`) in the serving scheduler driver            *)
(* (`backends/engine/src/scheduler/serving/tier/mod.rs`: `Scheduler::store`,        *)
(* `Scheduler::flush_stores`, `Scheduler::stored`, `Scheduler::reclaimed`; *)
(* `backends/engine/src/scheduler/mod.rs`: `Scheduler::step`).             *)
(*                                                                         *)
(* Published device blocks offered to the host tier are queued in          *)
(* `pendingQ` and flushed in bounded waves sized to the group's remaining  *)
(* `CopyBudget` (always allowing 1 block when `inFlightBytes = 0` so a     *)
(* block larger than `CopyBudget` still makes progress) and capped at      *)
(* `MaxWave`. Each wave completes directly (`Stored` or `Failed`) or via   *)
(* an async `Copy` on a subset of keys (ending skipped keys immediately    *)
(* and setting the coalesced `pendingCarrier` flag) followed by `Finish`   *)
(* once a real or carrier batch within `QueueDepth` carries the copy. A    *)
(* reclaimed block whose store is queued or in flight waits in             *)
(* `behindStores` until its store ends, then submits `Evict`.              *)
(*                                                                         *)
(* Hazards switched on by name in `Hazards`:                               *)
(*   - `UnpacedStore`: `FlushStores` ignores `CopyBudget` and submits      *)
(*     excess keys beyond `CopyBudget` (pre-fix host-store timeout storm). *)
(*   - `OversizeWave`: `FlushStores` ignores `MaxWave`.                    *)
(*   - `LeakOnSkip`: partial `Completion::Copy` omits decrementing         *)
(*     `inFlightBytes` for skipped keys, drifting byte accounting and      *)
(*     stalling subsequent waves.                                          *)
(*   - `EvictBeforeStore`: `Reclaim` emits `Evict` immediately without     *)
(*     waiting in `behindStores` while the block is in `storing`.          *)
(*   - `CarrierStorm`: `Completion::Copy` launches an uncoalesced carrier  *)
(*     immediately without checking `QueueDepth` (pre-fix carrier storm).  *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, SeqOps

CONSTANTS
    KeyOrder,   \* distinct sequence of device blocks eligible for host tier
    BlockBytes, \* bytes of one device block (>= 1)
    CopyBudget, \* group copy_budget in bytes (>= 1)
    MaxWave,    \* max keys per Request::Store wave (>= 1)
    QueueDepth, \* max batches in flight on the group (>= 1)
    Hazards     \* active hazard names ({} for the design)

Keys == Elems(KeyOrder)
On(hz) == hz \in Hazards
SatSub(a, b) == IF a >= b THEN a - b ELSE 0
BudgetCap == Max(BlockBytes, CopyBudget)

StoreReq(ks) == [t |-> "store", keys |-> ks]
FinishReq(ks, ok) == [t |-> "finish", keys |-> ks, ok |-> ok]
EvictReq(ks) == [t |-> "evict", keys |-> ks]

VARIABLES
    dev,             \* blocks holding device copies at the pool
    host,            \* blocks stored on the host tier
    offered,         \* blocks offered via Offer (at most once)
    failed,          \* blocks whose store failed and may re-offer
    retried,         \* bounded retry budget (at most one re-offer exercised)
    reclaimed,       \* blocks reclaimed by Contexts::reclaim
    pendingQ,        \* FIFO queue of keys waiting to flush (`pending_stores`)
    storing,         \* keys queued or in flight for store (`storing`)
    inFlightKeys,    \* keys submitted to pool and not yet ended (`store_key_bytes`)
    inFlightBytes,   \* bytes of in-flight stores (`store_bytes_in_flight`)
    behindStores,    \* reclaimed keys waiting for their store to end (`behind_stores`)
    sq,              \* FIFO submission queue (store, finish, evict)
    uncarried,       \* async copy key-sets waiting for a carrier/real batch
    carried,         \* async copy key-sets carried by an in-flight batch
    pendingCarrier,  \* coalesced per-group carrier flag (`pending_carriers`)
    batchesInFlight  \* active batches on the group (`group.in_flight`)

vars == <<dev, host, offered, failed, retried, reclaimed, pendingQ, storing,
          inFlightKeys, inFlightBytes, behindStores, sq, uncarried, carried,
          pendingCarrier, batchesInFlight>>

Init ==
    /\ dev = Keys
    /\ host = {}
    /\ offered = {}
    /\ failed = {}
    /\ retried = FALSE
    /\ reclaimed = {}
    /\ pendingQ = <<>>
    /\ storing = {}
    /\ inFlightKeys = {}
    /\ inFlightBytes = 0
    /\ behindStores = {}
    /\ sq = <<>>
    /\ uncarried = {}
    /\ carried = {}
    /\ pendingCarrier = FALSE
    /\ batchesInFlight = 0

-----------------------------------------------------------------------------
(* Offering, re-offering after failure, and reclaiming device blocks.      *)

\* Blocks are offered in prompt block order (`KeyOrder`, as `Scheduler::offer`
\* walks committed blocks in index order); any key may be reclaimed at any time.
Offer(k) ==
    /\ \E i \in 1..Len(KeyOrder) :
          /\ KeyOrder[i] = k
          /\ k \notin offered
          /\ \A j \in 1..(i - 1) : KeyOrder[j] \in offered
    /\ k \in dev /\ k \notin reclaimed
    /\ offered' = offered \cup {k}
    /\ storing' = storing \cup {k}
    /\ pendingQ' = Append(pendingQ, k)
    /\ UNCHANGED <<dev, host, failed, retried, reclaimed, inFlightKeys, inFlightBytes,
                   behindStores, sq, uncarried, carried, pendingCarrier, batchesInFlight>>

Reoffer(k) ==
    /\ ~retried
    /\ k \in failed /\ k \in dev /\ k \notin storing /\ k \notin reclaimed
    /\ retried' = TRUE
    /\ failed' = failed \ {k}
    /\ storing' = storing \cup {k}
    /\ pendingQ' = Append(pendingQ, k)
    /\ UNCHANGED <<dev, host, offered, reclaimed, inFlightKeys, inFlightBytes,
                   behindStores, sq, uncarried, carried, pendingCarrier, batchesInFlight>>

Reclaim(k) ==
    /\ k \in Keys
    /\ k \in dev /\ k \notin reclaimed
    /\ reclaimed' = reclaimed \cup {k}
    /\ failed' = failed \ {k}
    /\ IF k \in storing /\ ~On("EvictBeforeStore")
       THEN /\ behindStores' = behindStores \cup {k}
            /\ UNCHANGED sq
       ELSE /\ sq' = Append(sq, EvictReq({k}))
            /\ UNCHANGED behindStores
    /\ UNCHANGED <<dev, host, offered, retried, pendingQ, storing, inFlightKeys, inFlightBytes,
                   uncarried, carried, pendingCarrier, batchesInFlight>>

-----------------------------------------------------------------------------
(* Paced wave submission (`Scheduler::flush_stores`).                      *)

FlushStores ==
    /\ pendingQ # <<>>
    /\ LET remaining == SatSub(CopyBudget, inFlightBytes)
           byBudget == IF On("UnpacedStore")
                       THEN Len(pendingQ)
                       ELSE IF inFlightBytes = 0
                            THEN Max(1, remaining \div BlockBytes)
                            ELSE remaining \div BlockBytes
           waveCap == IF On("OversizeWave") THEN Len(pendingQ) ELSE MaxWave
           limit == Min(byBudget, Min(waveCap, Len(pendingQ)))
       IN /\ limit > 0
          /\ LET batch == SubSeq(pendingQ, 1, limit)
                 ks == Elems(batch)
                 rest == SubSeq(pendingQ, limit + 1, Len(pendingQ))
             IN /\ pendingQ' = rest
                /\ inFlightKeys' = inFlightKeys \cup ks
                /\ inFlightBytes' = inFlightBytes + Cardinality(ks) * BlockBytes
                /\ sq' = Append(sq, StoreReq(ks))
    /\ UNCHANGED <<dev, host, offered, failed, retried, reclaimed, storing, behindStores,
                   uncarried, carried, pendingCarrier, batchesInFlight>>

-----------------------------------------------------------------------------
(* Pool processing of `sq` (`Store`, `Finish`, `Evict`) and `stored()`.    *)

\* Complete `ended` keys in `Scheduler::stored`, flushing any deferred
\* `behindStores` evictions whose store just ended.
ApplyEnded(ended, newHost, isFailed, leakBytes, restSq) ==
    LET dropBytes == IF leakBytes THEN 0 ELSE Cardinality(ended) * BlockBytes
        evictNow == behindStores \cap ended
    IN /\ inFlightKeys' = inFlightKeys \ ended
       /\ inFlightBytes' = SatSub(inFlightBytes, dropBytes)
       /\ storing' = storing \ ended
       /\ host' = host \cup newHost
       /\ failed' = IF isFailed THEN failed \cup (ended \ reclaimed) ELSE failed
       /\ behindStores' = behindStores \ evictNow
       /\ sq' = IF evictNow # {} THEN Append(restSq, EvictReq(evictNow)) ELSE restSq

\* Direct `Completion::Stored` (all keys settled without async copy: either all
\* held on host or all skipped).
PoolStoreDirect(allHeld) ==
    /\ sq # <<>> /\ Head(sq).t = "store"
    /\ LET ks == Head(sq).keys
           held == IF allHeld THEN ks \cap dev ELSE {}
       IN ApplyEnded(ks, held, FALSE, FALSE, Tail(sq))
    /\ UNCHANGED <<dev, offered, retried, reclaimed, pendingQ, uncarried, carried,
                   pendingCarrier, batchesInFlight>>

\* Direct `Completion::Failed` / `Shortage` / `Refused` for the wave.
PoolStoreFailed ==
    /\ sq # <<>> /\ Head(sq).t = "store"
    /\ ApplyEnded(Head(sq).keys, {}, TRUE, FALSE, Tail(sq))
    /\ UNCHANGED <<dev, offered, retried, reclaimed, pendingQ, uncarried, carried,
                   pendingCarrier, batchesInFlight>>

\* Async `Completion::Copy { keys: copied }` on a non-empty subset `copied`:
\* skipped keys end immediately via `stored(skipped)`; `copied` queues for a
\* carrier/real batch.
PoolStoreCopy(copied) ==
    /\ sq # <<>> /\ Head(sq).t = "store"
    /\ LET ks == Head(sq).keys
           skipped == ks \ copied
       IN /\ copied # {} /\ copied \subseteq ks \cap dev
          /\ ApplyEnded(skipped, {}, FALSE, On("LeakOnSkip"), Tail(sq))
          /\ IF On("CarrierStorm")
             THEN /\ batchesInFlight' = batchesInFlight + 1
                  /\ carried' = carried \cup {copied}
                  /\ UNCHANGED <<uncarried, pendingCarrier>>
             ELSE /\ uncarried' = uncarried \cup {copied}
                  /\ pendingCarrier' = TRUE
                  /\ UNCHANGED <<carried, batchesInFlight>>
    /\ UNCHANGED <<dev, offered, retried, reclaimed, pendingQ>>

\* Pool answers a copy's `Request::Finish { ok }` (`Stored` or `Failed`).
PoolFinish ==
    /\ sq # <<>> /\ Head(sq).t = "finish"
    /\ LET q == Head(sq)
       IN ApplyEnded(q.keys, IF q.ok THEN q.keys \cap dev ELSE {}, ~q.ok, FALSE, Tail(sq))
    /\ UNCHANGED <<dev, offered, retried, reclaimed, pendingQ, uncarried, carried,
                   pendingCarrier, batchesInFlight>>

\* Pool processes `Request::Evict { keys }`.
PoolEvict ==
    /\ sq # <<>> /\ Head(sq).t = "evict"
    /\ dev' = dev \ Head(sq).keys
    /\ sq' = Tail(sq)
    /\ UNCHANGED <<host, offered, failed, retried, reclaimed, pendingQ, storing,
                   inFlightKeys, inFlightBytes, behindStores, uncarried, carried,
                   pendingCarrier, batchesInFlight>>

-----------------------------------------------------------------------------
(* Coalesced carrier/real batches and worker copy completion.              *)

\* Either a real batch (which clears `pendingCarrier` without emitting an empty
\* carrier) or one coalesced empty carrier batch carries all `uncarried` copies.
LaunchBatch ==
    /\ pendingCarrier
    /\ batchesInFlight < QueueDepth
    /\ batchesInFlight' = batchesInFlight + 1
    /\ carried' = carried \cup uncarried
    /\ uncarried' = {}
    /\ pendingCarrier' = FALSE
    /\ UNCHANGED <<dev, host, offered, failed, retried, reclaimed, pendingQ, storing,
                   inFlightKeys, inFlightBytes, behindStores, sq>>

FinishCopy(ks, ok) ==
    /\ ks \in carried
    /\ carried' = carried \ {ks}
    /\ sq' = Append(sq, FinishReq(ks, ok))
    /\ UNCHANGED <<dev, host, offered, failed, retried, reclaimed, pendingQ, storing,
                   inFlightKeys, inFlightBytes, behindStores, uncarried,
                   pendingCarrier, batchesInFlight>>

EndBatch ==
    /\ batchesInFlight > 0
    /\ (batchesInFlight = 1 => carried = {})
    /\ batchesInFlight' = batchesInFlight - 1
    /\ UNCHANGED <<dev, host, offered, failed, retried, reclaimed, pendingQ, storing,
                   inFlightKeys, inFlightBytes, behindStores, sq, uncarried, carried,
                   pendingCarrier>>

-----------------------------------------------------------------------------
(* Specification and fairness.                                             *)

PoolTake ==
    \/ \E allHeld \in BOOLEAN : PoolStoreDirect(allHeld)
    \/ PoolStoreFailed
    \/ \E copied \in SUBSET Keys : PoolStoreCopy(copied)
    \/ PoolFinish
    \/ PoolEvict

Next ==
    \/ \E k \in Keys : Offer(k) \/ Reoffer(k) \/ Reclaim(k)
    \/ FlushStores
    \/ PoolTake
    \/ LaunchBatch
    \/ \E ks \in carried, ok \in BOOLEAN : FinishCopy(ks, ok)
    \/ EndBatch

Spec == Init /\ [][Next]_vars

FairSpec ==
    /\ Spec
    /\ WF_vars(FlushStores)
    /\ WF_vars(PoolTake)
    /\ WF_vars(LaunchBatch)
    /\ WF_vars(EndBatch)
    /\ WF_vars(\E ks \in carried, ok \in BOOLEAN : FinishCopy(ks, ok))

=============================================================================
