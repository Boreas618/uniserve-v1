----------------------------- MODULE KvScheduler -----------------------------
(***************************************************************************)
(* The design model of the scheduler's side of the buffer pool             *)
(* (specs/scheduler-design.md §3.4 to §3.6, §4.4, §4.5; specs/core.md      *)
(* §4.1 to §4.3, §6.2, §6.3): what the scheduler believes of the cache     *)
(* (`Kv::cache`, the eviction order and its installed head), its capacity  *)
(* view (`available`), admission, the asks ahead (`allocate_ahead`), a     *)
(* shortage and its victims (`preempt`), the schedule's choice of a step's *)
(* work (an arbitrary untrusted schedule answer validated by `Check`, with *)
(* illegal answers refused whole and leaving state unchanged, and a        *)
(* watchdog that counts consecutive passes over ready requests while the   *)
(* group is free, raising `Stalled` and unregistering to the built-in fair *)
(* `arrival` schedule beyond `Stall`), the step's batch, the requests it   *)
(* submits through the queue pair with the completion queue's room         *)
(* (`post`), `Victims`, `List`, and what it offers the host tier (the      *)
(* write policy and its offers again).                                     *)
(*                                                                         *)
(* Its neighbours: the buffer pool of specs/buffer-pool.md §11, which      *)
(* answers each request from its own cache in the order taken and defers a *)
(* stamped request until its group's `completed` reaches the stamp (R3);   *)
(* an executor with one batch in flight that stamps the requests handed to *)
(* it with its last launched batch (A2) and maps every completion's        *)
(* positions (A1); and another queue pair of the same region, an epoch of  *)
(* the same layout or another data-parallel rank, that caches, pins,       *)
(* unpins and evicts blocks and takes units at any time, a bounded number  *)
(* of times. A block is one unit and one step's call computes one block.   *)
(*                                                                         *)
(* The scheduler's loop is one action, `Step`, as `Scheduler::step` is one *)
(* pass of one thread: the outputs and completions read, the capacity      *)
(* words read, the schedule's checked answer and watchdog, the step's      *)
(* batch, the asks ahead, admissions, the head installed, and the requests *)
(* posted. An illegal schedule answer is `PickRefused`: refused whole by   *)
(* `Check` without changing request, cache, executor or queue state,       *)
(* emitting a fault and unregistering to `arrival`. Each hazard is         *)
(* switched on by its name in `Hazards`.                                   *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, SeqOps

CONSTANTS
    Order,      \* the scheduler's requests in the order they arrived: a sequence
    Prompt,     \* [requests -> Nat]: the blocks of a request's prompt
    Total,      \* [requests -> Nat]: the blocks it computes, prompt and output
    Prefix,     \* [requests -> Seq(Keys)]: the keys of its prompt's blocks, in order
    Keys,       \* the keys a block of the region may be cached under
    Units,      \* the units of the device KV region
    HostUnits,  \* the units of the host KV region; 0: no host tier
    Ring,       \* the completion queue's room, in answers; a `Listing` takes all of it
    Reserve,    \* the units the installed head covers beyond what a step takes
    MaxOther,   \* the most actions the other queue pair takes
    MaxPreempt, \* the most requests a shortage ends as migratable
    Stall,      \* consecutive steps a ready request may be passed over while the group is free
    Hazards     \* the hazards switched on, by name

Req == {Order[i] : i \in 1..Len(Order)}
MaxT == CHOOSE t \in {Total[r] : r \in Req} : \A r \in Req : Total[r] <= t
Pos == 0..(MaxT - 1)
Other == "other"
BadReq == "bad"         \* a missing request id, for illegal schedule answers
LW == 1                 \* the low watermark: blocks asked beyond the next call
None == "-"
Priv == "p"

\* The key of block `i` of request `r`'s prompt.
KeyAt(r, i) == Prefix[r][i + 1]

\* The leading blocks of `r`'s prompt, at most `n`, whose keys lie in `set`.
Lead(r, n, set) ==
    CHOOSE m \in 0..n :
        /\ \A i \in 0..(m - 1) : KeyAt(r, i) \in set
        /\ (m < n => KeyAt(r, m) \notin set)

\* The hit a request's prefix may reach: never its prompt's last block.
Reach(r) == Prompt[r] - 1

(***************************************************************************)
(* Requests of the queue pair, as records with a kind `t`.                 *)
(***************************************************************************)
Alloc(r, at, n) == [t |-> "alloc", r |-> r, at |-> at, n |-> n]
PinReq(r, n) == [t |-> "pin", r |-> r, n |-> n]
Commit(r, at, k) == [t |-> "commit", r |-> r, at |-> at, k |-> k, s |-> 0, min |-> 0]
Release(r, at, n) == [t |-> "release", r |-> r, at |-> at, n |-> n, s |-> 0, min |-> 0]
Detach(r) == [t |-> "detach", r |-> r, s |-> 0, min |-> 0]
VictimsReq(keys) == [t |-> "victims", keys |-> keys]
EvictReq(keys) == [t |-> "evict", keys |-> keys]
ListReq == [t |-> "list"]
\* `again`: offered again after a store of it stored nothing (`Scheduler::unstored`).
StoreReq(k, again) == [t |-> "store", k |-> k, again |-> again]

Stamped == {"commit", "release", "detach"}

\* The room an answer takes in the completion queue (`answer_bytes`): a `Listing` has no bound
\* and takes the whole ring.
Cost(q) == IF q.t = "list" THEN Ring ELSE 1

VARIABLES
    s,      \* the scheduler: its requests, its view of the cache, its schedule/watchdog, queues
    p,      \* the buffer pool: free units, each owner's positions, the cache, the installed order
    x,      \* the executor: the batch in flight, its table, the requests it stamps
    sq,     \* the submission queue: requests posted, in order
    cq,     \* the completion queue: answers, in order
    h       \* history: what the properties read; no guard reads it

vars == <<s, p, x, sq, cq, h>>

(***************************************************************************)
(* The buffer pool's words (specs/buffer-pool.md §12.5).                   *)
(***************************************************************************)
Evictable(pp) == {k \in pp.cached : pp.pins[k] = {}}
\* `available`: free units and those of unpinned blocks of the order this queue pair installed.
WordAvailable(pp) == pp.free + Cardinality(Elems(pp.inst) \cap Evictable(pp))
\* `evictable`: every unpinned shared block, in any order or none.
WordEvictable(pp) == Cardinality(Evictable(pp))

Init ==
    /\ s = [st |-> [r \in Req |-> "wait"],
            comp |-> [r \in Req |-> 0],     \* blocks scheduled (`num_computed_tokens`)
            asked |-> [r \in Req |-> 0],    \* blocks asked for (`blocks.asked`)
            exp |-> [r \in Req |-> 0],      \* the hit `cache` expected at admission
            hit |-> [r \in Req |-> 0],      \* the hit the answers stated
            shr |-> [r \in Req |-> 0],      \* `blocks.shared`: positions below are read-only
            know |-> [r \in Req |-> {}],    \* the positions the answers gave
            infl |-> [r \in Req |-> FALSE], \* a call in flight
            short |-> [r \in Req |-> 0],    \* units it waits to see since a shortage; 0: none
            pend |-> [r \in Req |-> 0],     \* answers its admission's round waits for
            adm |-> <<>>,                   \* running requests in the order admitted
            vC |-> {},                      \* keys believed cached on the device
            vPin |-> [k \in Keys |-> {}],   \* this scheduler's requests holding each
            vOrd |-> <<>>,                  \* the eviction order, least recently used first
            vInst |-> <<>>,                 \* the head installed by `Victims`, as last sent
            vLive |-> <<>>,                 \* the head of the last `Victims` answered
            vH |-> {},                      \* keys believed on the host
            refused |-> [k \in Keys |-> <<>>], \* where the host stood when a store of it stored nothing
            stores |-> 0,                   \* stores into the host region that stored a block
            wA |-> Units, wE |-> 0, wH |-> HostUnits,
            avail |-> Units,                \* `available` as the step's asks left it
            seen |-> Units,                 \* `available` as the step read it
            stale |-> FALSE,                \* a `Full` showed the view counts units the pool has not
            held |-> <<>>,                  \* requests not yet posted
            out |-> <<>>,                   \* requests posted and not answered
            preempts |-> 0,
            det |-> [r \in Req |-> FALSE],  \* a `Detach` of its owner not yet answered
            sched |-> "custom",             \* active schedule: "custom" until unregistered to "arrival"
            idle |-> [r \in Req |-> 0]]     \* consecutive ready skips under the custom schedule
    /\ p = [free |-> Units,
            pos |-> [r \in Req |-> [i \in Pos |-> None]],
            cached |-> {},
            pins |-> [k \in Keys |-> {}],
            inst |-> <<>>,
            defer |-> {},
            hcached |-> {},
            hfree |-> HostUnits,
            hstores |-> 0,                  \* stores into the host region that stored a block
            otherPriv |-> 0]
    /\ x = [launched |-> 0, done |-> 0, batch |-> {}, finished |-> FALSE,
            table |-> [r \in Req |-> {}], stamping |-> <<>>]
    /\ sq = <<>>
    /\ cq = <<>>
    /\ h = [ready |-> FALSE, formed |-> FALSE, answered |-> TRUE, defect |-> FALSE,
            env |-> 0, fullAt |-> [r \in Req |-> 0], loop |-> FALSE, staleFulls |-> 0,
            storeAt |-> [k \in Keys |-> <<>>], storeLoop |-> FALSE,
            shortPins |-> 0, lists |-> 0, duplicates |-> 0,
            fulls |-> 0, fault |-> "none", spin |-> FALSE]

(***************************************************************************)
(* The scheduler's view, computed from `s`.                                *)
(***************************************************************************)
\* The positions of `r` the answers gave, contiguous from 0: where its calls may write up to.
End(ss, r) ==
    CHOOSE m \in 0..MaxT :
        /\ \A i \in 0..(m - 1) : i \in ss.know[r]
        /\ m \notin ss.know[r]

Running(ss) == {r \in Req : ss.st[r] = "run"}

\* A request that is ready and has room: running, nothing in flight, a block left to compute,
\* the block its next call writes held and writable, its group's queue open.
Ready(ss, xx, r) ==
    /\ ss.st[r] = "run"
    /\ ~ss.infl[r]
    /\ ss.comp[r] < Total[r]
    /\ ss.comp[r] \in ss.know[r]
    /\ ss.comp[r] >= ss.shr[r]
    /\ xx.batch = {}

\* The phase the built-in `arrival` schedule's view of a request states (`package::pending`).
\* By the design, a prompt chunk is stated only when the block it writes is held
\* (`Request::callable`); a decode is stated whatever it holds, since `arrival`'s token pass
\* names every token call. The hazard `ViewUnheld` states a prompt chunk whatever it holds.
Callable(ss, r) ==
    /\ ss.st[r] = "run"
    /\ ~ss.infl[r]
    /\ ss.comp[r] < Total[r]
    /\ \/ ss.comp[r] >= Prompt[r]
       \/ "ViewUnheld" \in Hazards \/ "PastEnd" \in Hazards
       \/ ss.comp[r] \in ss.know[r]

Prefilling(ss, r) == ss.comp[r] < Prompt[r]

\* The units of the eviction order beyond the installed head, which the pool evicts for this
\* queue pair once a later `Victims` names them.
BeyondHead(ss) == Cardinality(Elems(ss.vOrd) \ Elems(ss.vInst))

\* The units of the installed head the order no longer holds (pinned since, evicted, or gone
\* from the view): the pool's word counts those it can still evict, and a `Victims` ahead of the
\* step's requests takes them out of the head. The head the pool holds is the last `Victims` it
\* took: the one last sent, or, while that one is unanswered, the last answered.
LeftHead(ss) == Cardinality((Elems(ss.vInst) \cup Elems(ss.vLive)) \ Elems(ss.vOrd))

\* The units the requests not yet answered take, which the pool's word may not show yet.
Taking(ss) ==
    LET q == ss.held \o ss.out
        F(r) == IF r.t = "alloc" THEN r.n
                ELSE IF r.t = "pin" THEN Cardinality({i \in 0..(r.n - 1) : KeyAt(r.r, i) \in Elems(ss.vInst)})
                ELSE 0
    IN SumSeq(q, F)

\* Whether units given up may still come back to the region (`returning`).
Returning(ss, pp, xx) ==
    \/ \E i \in 1..Len(ss.held \o ss.out) : (ss.held \o ss.out)[i].t \in {"release", "detach", "evict"}
    \/ \E i \in 1..Len(xx.stamping) : xx.stamping[i].t \in {"release", "detach"}
    \/ \E q \in pp.defer : q.t \in {"release", "detach"}
    \/ \E r \in Req : ss.st[r] = "drop"

HasAlloc(ss, r) ==
    \E i \in 1..Len(ss.held \o ss.out) :
        (ss.held \o ss.out)[i].t = "alloc" /\ (ss.held \o ss.out)[i].r = r

(***************************************************************************)
(* The scheduler hands a stamped request to the executor: `min` is the     *)
(* last batch launched, which every batch that may name its entries        *)
(* precedes (A2).                                                          *)
(***************************************************************************)
Hand(ss, xx, q) ==
    LET stamped == [q EXCEPT !.min = xx.launched]
    IN IF "Unstamped" \in Hazards
       THEN <<[ss EXCEPT !.held = Append(@, stamped)], xx>>
       ELSE <<ss, [xx EXCEPT !.stamping = Append(@, stamped)]>>

\* A request leaves an admission or its life: its owner's `Detach` is handed to the executor,
\* whose workers remove the owner's entries from their tables. The model names an owner by its
\* request, so the request is admitted again only once that `Detach` is answered (`det`); the
\* scheduler draws a new owner instead and admits it at once.
HandDetach(ss, xx, r) ==
    Hand([ss EXCEPT !.det[r] = TRUE], [xx EXCEPT !.table[r] = {}], Detach(r))

\* The keys `r` pins, and the order they rejoin when it gives them up: a key whose last
\* holder of this scheduler gave it up joins the order last (`Kv::unpin`).
JoinOrder(q, r, freed) ==
    Fold(Prompt[r], q,
         LAMBDA acc, i :
             IF KeyAt(r, i - 1) \in freed /\ KeyAt(r, i - 1) \notin Elems(acc)
             THEN Append(acc, KeyAt(r, i - 1))
             ELSE acc)

Unpin(ss, r) ==
    LET mine == {k \in Keys : r \in ss.vPin[k]}
        freed == {k \in mine : ss.vPin[k] = {r} /\ k \in ss.vC}
    IN [ss EXCEPT !.vPin = [k \in Keys |-> ss.vPin[k] \ {r}],
                  !.vOrd = JoinOrder(@, r, freed)]

\* A request leaves its admission or its life: its owner's `Detach` is handed to the executor
\* and everything it held is forgotten.
ForgetFields(u, r) ==
    [u EXCEPT !.comp  = [u.comp  EXCEPT ![r] = 0],
              !.asked = [u.asked EXCEPT ![r] = 0],
              !.exp   = [u.exp   EXCEPT ![r] = 0],
              !.hit   = [u.hit   EXCEPT ![r] = 0],
              !.shr   = [u.shr   EXCEPT ![r] = 0],
              !.know  = [u.know  EXCEPT ![r] = {}],
              !.infl  = [u.infl  EXCEPT ![r] = FALSE],
              !.short = [u.short EXCEPT ![r] = 0],
              !.pend  = [u.pend  EXCEPT ![r] = 0],
              !.idle  = [u.idle  EXCEPT ![r] = 0],
              !.adm   = Drop(u.adm, r)]

Forget(ss, r) == ForgetFields(Unpin(ss, r), r)

(***************************************************************************)
(* The outputs of the batch that ended (`update`): each row's block is     *)
(* computed; a full prompt block is committed through the executor; a      *)
(* request that computed its last block ends and is detached; one a        *)
(* shortage ended while its call was in flight is detached and waits again *)
(* (its resubmission).                                                     *)
(***************************************************************************)
ApplyRow(ss, xx, r) ==
    LET b == ss.comp[r] - 1
        s1 == [ss EXCEPT !.infl[r] = FALSE]
    IN IF s1.st[r] = "drop"
       THEN HandDetach([Forget(s1, r) EXCEPT !.st[r] = "wait"], xx, r)
       ELSE LET committing == b < Prompt[r]
                c == IF committing
                     THEN Hand([s1 EXCEPT !.shr[r] = b + 1], xx, Commit(r, b, KeyAt(r, b)))
                     ELSE <<s1, xx>>
            IN IF c[1].comp[r] = Total[r]
               THEN HandDetach([Forget(c[1], r) EXCEPT !.st[r] = "done"], c[2], r)
               ELSE c

ApplyRows(ss, xx, rows) ==
    Fold(Len(Order), <<ss, xx>>,
         LAMBDA acc, i : IF Order[i] \in rows THEN ApplyRow(acc[1], acc[2], Order[i]) ELSE acc)

ApplyOutputs(ss, xx) ==
    IF xx.finished
    THEN LET res == ApplyRows(ss, xx, xx.batch)
         IN <<res[1], [res[2] EXCEPT !.batch = {}, !.finished = FALSE]>>
    ELSE <<ss, xx>>

(***************************************************************************)
(* A shortage (`preempt`): units the view does not cover are taken from    *)
(* victims the policy names, pages of the order first and then the request *)
(* admitted last; then the request waits for the units it needs.           *)
(***************************************************************************)
Needed(ss, r) == IF ss.asked[r] > ss.comp[r] THEN 0 ELSE ss.comp[r] + 1 - ss.asked[r]

PreemptNeed(ss, r) == Needed(ss, r) - ss.avail

PreemptPages(ss, r) ==
    SubSeq(ss.vOrd, 1, Min(Max(PreemptNeed(ss, r), 0), Len(ss.vOrd)))

PreemptEvict(ss, r) ==
    IF PreemptNeed(ss, r) > 0 /\ PreemptPages(ss, r) # <<>>
    THEN [ss EXCEPT !.held = Append(@, EvictReq(Elems(PreemptPages(ss, r))))]
    ELSE ss

PreemptCands(s1) == {i \in 1..Len(s1.adm) : s1.st[s1.adm[i]] = "run"}

\* The policy's request victim: the running request admitted last, but not the short
\* request while it runs alone (`preempt`).
PreemptVictim(s1, r) ==
    IF PreemptCands(s1) = {} THEN r
    ELSE s1.adm[CHOOSE i \in PreemptCands(s1) : \A j \in PreemptCands(s1) : j <= i]

PreemptDropAt(s1, xx, r, rest, v) ==
    IF ~(rest > 0 /\ PreemptCands(s1) # {} /\ s1.preempts < MaxPreempt
         /\ ~(v = r /\ Running(s1) = {r}))
    THEN <<s1, xx>>
    ELSE IF s1.infl[v]
    \* A call in flight: it is detached once the call's output is applied.
    THEN <<[s1 EXCEPT !.st[v] = "drop", !.preempts = @ + 1, !.adm = Drop(@, v)], xx>>
    ELSE HandDetach([Forget(s1, v) EXCEPT !.st[v] = "wait", !.preempts = @ + 1], xx, v)

PreemptMark(s3, x2, r) ==
    IF s3.st[r] = "run"
    THEN <<[s3 EXCEPT !.short[r] = Max(1, Needed(s3, r))], x2>>
    ELSE <<s3, x2>>

Preempt(ss, xx, r) ==
    LET s1 == PreemptEvict(ss, r)
        d == PreemptDropAt(s1, xx, r, PreemptNeed(ss, r) - Len(PreemptPages(ss, r)), PreemptVictim(s1, r))
    IN PreemptMark(d[1], d[2], r)

(***************************************************************************)
(* One completion applied (`answered`, `Kv::learn`). A completion of a     *)
(* request whose owner the scheduler forgot is dropped, but what it states *)
(* of the cache holds all the same. The positions of `Allocated` and       *)
(* `Pinned` are mapped by the executor before anything reads them (A1).    *)
(***************************************************************************)
Forgotten(ss, r) == ss.st[r] \in {"wait", "done"}

Positions(at, n) == {i \in at..(at + n - 1) : TRUE}

PrependKeys(acc, ks) ==
    Fold(Cardinality(ks), <<acc, ks>>,
         LAMBDA st, i :
             LET k == CHOOSE y \in st[2] : TRUE
             IN << <<k>> \o st[1], st[2] \ {k} >>)[1]

ApplyAllocated(s0, xx, hh, c) ==
    LET q == c.q
        s1 == [s0 EXCEPT !.vC = @ \ c.ev, !.vOrd = DropAll(@, c.ev)]
        r == q.r
    IN IF Forgotten(s1, r) THEN <<s1, xx, hh>>
       ELSE <<[s1 EXCEPT !.know[r] = @ \cup Positions(q.at, q.n),
                         !.pend[r] = IF s1.st[r] = "adm" THEN @ - 1 ELSE @],
              [xx EXCEPT !.table[r] = @ \cup Positions(q.at, q.n)],
              [hh EXCEPT !.fullAt[r] = 0]>>

\* Every `Full` shows the view stale for the rest of the session: the scheduler asked
\* within its `available`, and no later answer shows the blocks it could not take gone.
ApplyFull(s0, xx, hh, c) ==
    LET r == c.q.r
        sf == [s0 EXCEPT !.stale = IF "NoResync" \in Hazards THEN @ ELSE TRUE]
        hf == [hh EXCEPT !.fulls = IF "NoResync" \in Hazards THEN @ ELSE @ + 1]
    IN IF Forgotten(s0, r) THEN <<sf, xx, hf>>
       ELSE IF s0.st[r] = "adm"
       \* An admission's `Full`: the request waits again at its place, detached.
       THEN LET d == HandDetach([Forget(sf, r) EXCEPT !.st[r] = "wait"], xx, r)
            IN <<d[1], d[2], hf>>
       \* A running request's `Allocate`: asked falls back to what it holds, and the view that
       \* counted the units is stale.
       ELSE LET pr == Preempt([sf EXCEPT !.asked[r] = End(sf, r)], xx, r)
            IN <<pr[1], pr[2],
                 [hf EXCEPT !.loop = @ \/ hh.fullAt[r] = hh.env + 1,
                            !.fullAt[r] = hh.env + 1,
                            !.staleFulls = @ + 1]>>

ApplyPinned(s0, xx, hh, c) ==
    LET q == c.q
        r == q.r
        lost == {KeyAt(r, i) : i \in c.m..(q.n - 1)}
        s1 == [s0 EXCEPT !.vC = @ \ lost]
        hh1 == IF c.m < q.n THEN [hh EXCEPT !.shortPins = @ + 1] ELSE hh
    IN IF Forgotten(s1, r) THEN <<s1, xx, hh1>>
       ELSE <<[s1 EXCEPT !.know[r] = @ \cup Positions(0, c.m),
                         !.hit[r] = c.m,
                         !.pend[r] = @ - 1,
                         !.vPin = [k \in Keys |-> IF k \in lost THEN @[k] \ {r} ELSE @[k]]],
              [xx EXCEPT !.table[r] = @ \cup Positions(0, c.m)], hh1>>

ApplyCommitted(s0, xx, hh, c) ==
    LET q == c.q
        r == q.r
        k == q.k
        mine == s0.st[r] = "run"
        s1 == IF c.t = "committed"
              THEN [s0 EXCEPT !.vC = @ \cup {k},
                              !.vPin[k] = IF mine THEN @ \cup {r} ELSE @,
                              !.vOrd = IF ~mine /\ s0.vPin[k] = {} /\ k \notin Elems(@)
                                       THEN Append(@, k) ELSE @]
              ELSE s0
        \* The write policy: a committed block is offered to the host.
        s2 == IF c.t = "committed" /\ HostUnits > 0 /\ k \notin s1.vH
              THEN [s1 EXCEPT !.held = Append(@, StoreReq(k, FALSE))] ELSE s1
    IN <<s2, xx, IF c.t = "duplicate" THEN [hh EXCEPT !.duplicates = @ + 1] ELSE hh>>

ApplyListing(s0, xx, hh, c) ==
    \* The listing states the whole cache: keys it does not state leave the view, and
    \* keys this scheduler never used enter the order ahead of every key it used.
    LET gone == s0.vC \ c.keys
        new == {k \in c.keys \ s0.vC : s0.vPin[k] = {}}
    IN <<[s0 EXCEPT !.vC = c.keys,
                    !.vOrd = PrependKeys(DropAll(@, gone), new)], xx,
         [hh EXCEPT !.lists = @ + 1]>>

ApplyStored(s0, xx, hh, c) ==
    LET q == c.q
        k == q.k
    IN IF c.ok THEN <<[s0 EXCEPT !.vH = @ \cup {k}, !.stores = @ + 1, !.refused[k] = <<>>], xx, hh>>
       \* A store that stored nothing for its key: offered again only once a store into the host
       \* region stored a block, or, after a `Full`, once the region's `available` word rose
       \* above its value when the `Full` was read (`Kv::store_refused`). A store that found no
       \* device copy, or the key on the host already, waits for a store alone.
       ELSE <<[s0 EXCEPT !.refused[k] = <<s0.stores, IF c.full THEN s0.wH ELSE HostUnits + 1>>], xx,
              \* A loop: an offer again refused with the host region as the refusal before it.
              [hh EXCEPT !.storeLoop = @ \/ (q.again /\ hh.storeAt[k] = c.host),
                         !.storeAt[k] = c.host]>>

ApplyAnswer(ss, xx, hh, c) ==
    LET q == c.q
        s0 == [ss EXCEPT !.out = RemoveFirst(@, q)]
    IN
    CASE c.t = "allocated" -> ApplyAllocated(s0, xx, hh, c)
      [] c.t = "full" -> ApplyFull(s0, xx, hh, c)
      [] c.t = "pinned" -> ApplyPinned(s0, xx, hh, c)
      [] c.t \in {"committed", "duplicate"} -> ApplyCommitted(s0, xx, hh, c)
      [] c.t = "evicted" ->
        <<[s0 EXCEPT !.vC = @ \ c.keys, !.vOrd = DropAll(@, c.keys)], xx, hh>>
      [] c.t = "listing" -> ApplyListing(s0, xx, hh, c)
      [] c.t = "stored" -> ApplyStored(s0, xx, hh, c)
      [] c.t = "done" /\ q.t = "detach" -> <<[s0 EXCEPT !.det[q.r] = FALSE], xx, hh>>
      [] c.t = "done" /\ q.t = "victims" -> <<[s0 EXCEPT !.vLive = q.keys], xx, hh>>
      [] OTHER -> <<s0, xx, hh>>

ApplyAnswers(ss, xx, hh, q) ==
    Fold(Len(q), <<ss, xx, hh>>,
         LAMBDA acc, i : ApplyAnswer(acc[1], acc[2], acc[3], q[i]))

(***************************************************************************)
(* Schedule validation (`Scheduler::check`), watchdog (`judge_stall`), and *)
(* the built-in fair `arrival` schedule (`specs/core.md` §4.1 to §4.3).    *)
(***************************************************************************)
\* What `Scheduler::check` accepts of a schedule's answer `ans`:
\*   - every named request belongs to `Req` (no missing request, each once, 1 block each),
\*   - if non-empty, the group has no batch in flight (`NoGroup`),
\*   - every named request is running, has no call in flight (`NoRequest`), has a block waiting
\*     (`BeyondPending`), whose block is held (omitted under `PastEnd`) and writable.
\* Hazard `NoCheck`: accepts any subset of `Req` whose requests still have a block in `Pos`,
\* bypassing `NoGroup`, `NoRequest`, held and writable checks.
Check(ss, xx, ans) ==
    /\ ans \subseteq Req
    /\ IF "NoCheck" \in Hazards
       THEN \A r \in ans : ss.comp[r] < Total[r]
       ELSE /\ ans # {} => xx.batch = {}
            /\ \A r \in ans :
                  /\ ss.st[r] = "run"
                  /\ ~ss.infl[r]
                  /\ ss.comp[r] < Total[r]
                  /\ ("PastEnd" \in Hazards \/ ss.comp[r] \in ss.know[r])
                  /\ ss.comp[r] >= ss.shr[r]

\* The built-in fair `arrival` schedule: its prefill pass, or, when no prompt chunk is
\* callable, its token pass, filtered to ready requests unless `PastEnd` is switched on.
ArrivalBatch(ss, xx) ==
    LET open == xx.batch = {}
        pass == IF \E r \in Req : Callable(ss, r) /\ Prefilling(ss, r) THEN "prefill" ELSE "token"
        named == {r \in Req : Callable(ss, r) /\ (Prefilling(ss, r) <=> pass = "prefill")}
    IN IF ~open THEN {}
       ELSE IF "PastEnd" \in Hazards THEN named
       ELSE {r \in named : Ready(ss, xx, r)}

\* Watchdog counter step, capped at `Stall + 1` so `NoWatchdog` stays finite-state.
IncIdle(n) == IF n <= Stall THEN n + 1 ELSE n

\* The watchdog (`Scheduler::judge_stall`): while the custom schedule is active and the group
\* is free, every ready request given a block starts over, and every ready request passed over
\* moves one step closer to `Stall`. Exceeding `Stall` raises `Stalled` and unregisters the
\* custom schedule so built-in `arrival` takes over. Hazard `NoWatchdog` never unregisters it.
JudgeStall(ss, xx, rows) ==
    IF ss.sched # "custom" \/ xx.batch # {}
    THEN <<ss, FALSE>>
    ELSE LET nextIdle == [r \in Req |->
                            IF Ready(ss, xx, r)
                            THEN IF r \in rows THEN 0 ELSE IncIdle(ss.idle[r])
                            ELSE ss.idle[r]]
             stalled == \E r \in Req : Ready(ss, xx, r) /\ r \notin rows /\ nextIdle[r] > Stall
         IN IF stalled /\ "NoWatchdog" \notin Hazards
            THEN <<[ss EXCEPT !.sched = "arrival", !.idle = [r \in Req |-> 0]], TRUE>>
            ELSE <<[ss EXCEPT !.idle = nextIdle], stalled>>

(***************************************************************************)
(* The asks ahead of the running requests (`allocate_ahead`): the blocks   *)
(* that cover the next call and the low watermark, or those of the next    *)
(* call alone, or a shortage.                                              *)
(***************************************************************************)
Ask(ss, r, n) ==
    [ss EXCEPT !.held = Append(@, Alloc(r, ss.asked[r], n)),
               !.asked[r] = @ + n,
               !.avail = @ - n]

AheadOne(ss, xx, pp, r) ==
    IF ss.st[r] # "run" THEN <<ss, xx>>
    ELSE LET waits == ss.short[r] > 0 /\ ss.avail < ss.short[r] /\ Returning(ss, pp, xx)
         IN IF waits THEN <<ss, xx>>
         ELSE LET s0 == [ss EXCEPT !.short[r] = 0]
                  target == Min(Total[r], s0.comp[r] + 1 + LW)
                  count == target - s0.asked[r]
                  needed == Needed(s0, r)
              IN IF count <= 0 \/ HasAlloc(s0, r) THEN <<s0, xx>>
                 ELSE IF s0.avail >= count THEN <<Ask(s0, r, count), xx>>
                 ELSE IF needed > 0 /\ s0.avail >= needed THEN <<Ask(s0, r, needed), xx>>
                 ELSE IF needed > 0 THEN Preempt(s0, xx, r)
                 ELSE <<s0, xx>>

AheadAll(ss, xx, pp) ==
    Fold(Len(Order), <<ss, xx>>,
         LAMBDA acc, i : AheadOne(acc[1], acc[2], pp, Order[i]))

(***************************************************************************)
(* Admission (`admit`, `allocate_admission`): from the hit `cache`         *)
(* expects, a `Pin` and an `Allocate` of the first call and the low        *)
(* watermark in one round; once every answer arrived, one more round for   *)
(* the positions a short `Pin` left empty; running once its positions are  *)
(* held. The first request that does not fit stops the queue.              *)
(***************************************************************************)
Admitted(ss, r) ==
    /\ ss.st[r] = "adm" /\ ss.pend[r] = 0
    /\ \A i \in 0..(ss.asked[r] - 1) : i \in ss.know[r]

AdmitRound1Apply(ss, r, e, c, pins, ordCard) ==
    [ss EXCEPT !.st = [ss.st EXCEPT ![r] = "adm"],
               !.exp = [ss.exp EXCEPT ![r] = e],
               !.asked = [ss.asked EXCEPT ![r] = e + c],
               !.pend = [ss.pend EXCEPT ![r] = IF e > 0 THEN 2 ELSE 1],
               !.held = IF e > 0 THEN ss.held \o <<PinReq(r, e), Alloc(r, e, c)>>
                        ELSE Append(ss.held, Alloc(r, e, c)),
               !.avail = ss.avail - c - ordCard,
               !.vPin = [k \in Keys |-> IF k \in pins THEN ss.vPin[k] \cup {r} ELSE ss.vPin[k]],
               !.vOrd = DropAll(ss.vOrd, pins)]

AdmitRound1(ss, r, e) ==
    LET c == Min(Total[r], e + 1 + LW) - e
        pins == {KeyAt(r, j) : j \in 0..(e - 1)}
        ordCard == Cardinality(pins \cap {k \in Keys : ss.vPin[k] = {}})
    IN IF ss.avail >= c + ordCard
       THEN <<AdmitRound1Apply(ss, r, e, c, pins, ordCard), FALSE>>
       ELSE <<ss, TRUE>>

AdmitOne(ss, r) ==
    CASE ss.st[r] = "wait" /\ ss.det[r] -> <<ss, FALSE>>
      [] ss.st[r] = "wait" /\ ~ss.det[r] -> AdmitRound1(ss, r, Lead(r, Reach(r), ss.vC))
      [] ss.st[r] = "adm" /\ ss.pend[r] = 0 /\ ~Admitted(ss, r) ->
        \* One more round: the positions the answers left empty, from the hit on.
        LET gap == ss.exp[r] - ss.hit[r]
            fits == ss.avail >= gap
        IN IF fits
           THEN <<[ss EXCEPT !.held = Append(@, Alloc(r, ss.hit[r], gap)),
                             !.pend[r] = 1, !.exp[r] = ss.hit[r],
                             !.avail = @ - gap], FALSE>>
           ELSE <<ss, TRUE>>
      [] OTHER -> <<ss, FALSE>>

AdmitAll(ss) ==
    Fold(Len(Order), <<ss, FALSE>>,
         LAMBDA acc, i : IF acc[2] THEN acc ELSE AdmitOne(acc[1], Order[i]))[1]

\* Admissions whose answers all arrived with their positions held start running from their hit.
\* By `TrustView`, a request starts from the hit `cache` expected instead of the one the
\* answers stated.
Start(ss) ==
    LET done == {r \in Req : Admitted(ss, r) \/ ("TrustView" \in Hazards /\ ss.st[r] = "adm" /\ ss.pend[r] = 0)}
        from(r) == IF "TrustView" \in Hazards THEN ss.exp[r] ELSE ss.hit[r]
    IN [ss EXCEPT !.st = [r \in Req |-> IF r \in done THEN "run" ELSE @[r]],
                  !.comp = [r \in Req |-> IF r \in done THEN from(r) ELSE @[r]],
                  !.shr = [r \in Req |-> IF r \in done THEN from(r) ELSE @[r]],
                  !.adm = @ \o FilterSeq(Order, LAMBDA r : r \in done)]

(***************************************************************************)
(* The head installed (`install_victims`, `Kv::victims`), ahead of every   *)
(* request not yet written, and `List` when the pool counts evictable      *)
(* units the view does not account for. By the design, a region whose view *)
(* is stale installs its whole order.                                      *)
(***************************************************************************)
Install(ss) ==
    LET taking == SumSeq(ss.held, LAMBDA q : IF q.t = "alloc" THEN q.n ELSE 0)
        cover == IF ss.stale THEN Len(ss.vOrd) ELSE Max(Reserve, taking)
        head == SubSeq(ss.vOrd, 1, Min(cover, Len(ss.vOrd)))
        held1 == IF head # ss.vInst
                 THEN <<VictimsReq(head)>> \o FilterSeq(ss.held, LAMBDA q : q.t # "victims")
                 ELSE ss.held
        pending == SumSeq(ss.out, LAMBDA q : IF q.t = "commit" THEN 1 ELSE 0)
        asked == \E i \in 1..Len(held1 \o ss.out) : (held1 \o ss.out)[i].t = "list"
        list == ss.wE > Len(ss.vOrd) + pending /\ ~asked
    IN [ss EXCEPT !.vInst = head, !.held = IF list THEN Append(held1, ListReq) ELSE held1]

(***************************************************************************)
(* The offers to the host again (`Scheduler::unstored`): a block whose     *)
(* store stored nothing, once the host region stored a block or its        *)
(* `available` word rose, while no request holds it, it has a device copy  *)
(* and no host copy. By `StoreLoop`, offered again at every step.          *)
(***************************************************************************)
OfferKeys(q, ks) ==
    Fold(Cardinality(ks), <<q, ks>>,
         LAMBDA st, i :
             LET k == CHOOSE y \in st[2] : TRUE
             IN << Append(st[1], StoreReq(k, TRUE)), st[2] \ {k} >>)[1]

Reoffer(ss) ==
    LET storing == {k \in Keys : \E i \in 1..Len(ss.held \o ss.out) :
                                    (ss.held \o ss.out)[i].t = "store" /\ (ss.held \o ss.out)[i].k = k}
        again(k) == /\ ss.refused[k] # <<>>
                    /\ k \in ss.vC /\ k \notin ss.vH /\ ss.vPin[k] = {} /\ k \notin storing
                    /\ ("StoreLoop" \in Hazards \/ ss.stores > ss.refused[k][1] \/ ss.wH > ss.refused[k][2])
        ks == {k \in Keys : again(k)}
    IN [ss EXCEPT !.held = OfferKeys(@, ks)]

(***************************************************************************)
(* `post`: the held requests written in order while the completion queue   *)
(* has room for every answer outstanding and the one written; the first    *)
(* that does not fit holds every one behind it.                            *)
(***************************************************************************)
PostStep(acc, q) ==
    LET rest == acc[1]
        curOut == acc[2]
        posted == acc[3]
        waiting == acc[4]
        owed == SumSeq(curOut, Cost)
    IN IF waiting \/ owed + Cost(q) > Ring
       THEN <<Append(rest, q), curOut, posted, TRUE>>
       ELSE <<rest, Append(curOut, q), Append(posted, q), FALSE>>

PostAll(held, out) ==
    Fold(Len(held), << <<>>, out, <<>>, FALSE >>,
         LAMBDA acc, i : PostStep(acc, held[i]))

(***************************************************************************)
(* One pass of the scheduler's loop (`Scheduler::step`).                   *)
(***************************************************************************)
ReadCapWords(s1, pp) ==
    [s1 EXCEPT !.wA = WordAvailable(pp), !.wE = WordEvictable(pp), !.wH = pp.hfree]

\* The capacity words, read after the completions (`read_capacity`).
ReadCap(s1, pp) ==
    LET s2 == ReadCapWords(s1, pp)
        read == Max(0, s2.wA + (IF s2.stale THEN 0 ELSE BeyondHead(s2)) - LeftHead(s2) - Taking(s2))
    IN [s2 EXCEPT !.avail = read, !.seen = read]

StepChoices(s4, x1) ==
    IF s4.sched = "custom"
    THEN {ans \in SUBSET Req : Check(s4, x1, ans)}
    ELSE {ArrivalBatch(s4, x1)}

StepLaunchS(s4w, rows) ==
    [s4w EXCEPT !.comp = [r \in Req |-> IF r \in rows THEN @[r] + 1 ELSE @[r]],
                !.infl = [r \in Req |-> IF r \in rows THEN TRUE ELSE @[r]]]

StepLaunchX(x1, rows) ==
    IF rows = {} THEN x1 ELSE [x1 EXCEPT !.batch = rows, !.launched = @ + 1]

StepHist(s4, x1, h1, rows, stalled) ==
    [h1 EXCEPT !.ready = x1.batch = {} /\ \E r \in Req : Ready(s4, x1, r),
               !.formed = rows # {},
               !.answered = s4.sched # "custom" \/ rows # {},
               !.fault = IF stalled /\ "NoWatchdog" \notin Hazards THEN "stalled" ELSE @,
               !.spin = IF "NoWatchdog" \in Hazards /\ stalled /\ rows = {} THEN ~@ ELSE @,
               !.defect = @ \/ \E r \in rows : s4.comp[r] \notin x1.table[r]]

StepApplyChoice(s4, x1, h1, pp, rows) ==
    LET wd == JudgeStall(s4, x1, rows)
        ah == AheadAll(StepLaunchS(wd[1], rows), StepLaunchX(x1, rows), pp)
    IN <<Reoffer(Install(AdmitAll(ah[1]))), ah[2], StepHist(s4, x1, h1, rows, wd[2])>>

Step ==
    LET o == ApplyOutputs(s, x)
        a == ApplyAnswers(o[1], o[2], [h EXCEPT !.fulls = 0], cq)
        s4 == Start(ReadCap(a[1], p))
    IN \E rows \in StepChoices(s4, a[2]) :
       LET res == StepApplyChoice(s4, a[2], a[3], p, rows)
           post == PostAll(res[1].held, res[1].out)
       IN /\ s' = [res[1] EXCEPT !.held = post[1], !.out = post[2]]
          /\ x' = res[2]
          /\ sq' = sq \o post[3]
          /\ cq' = <<>>
          /\ h' = res[3]
          /\ UNCHANGED p

\* The custom schedule returns an illegal answer (`~Check`): refused whole, leaving all
\* request, cache, executor and queue state unchanged, emitting a fault, and unregistering
\* to the built-in fair `arrival` schedule (`specs/core.md` §4.1, §4.3).
PickRefused ==
    /\ s.sched = "custom"
    /\ \E ans \in SUBSET (Req \cup {BadReq}) : ~Check(s, x, ans)
    /\ s' = [s EXCEPT !.sched = "arrival", !.idle = [r \in Req |-> 0]]
    /\ h' = [h EXCEPT !.fault = "refused"]
    /\ UNCHANGED <<p, x, sq, cq>>

(***************************************************************************)
(* The buffer pool takes the next request of the submission queue (§11).   *)
(* A stamped request is deferred until `completed` reaches its stamp (R3). *)
(***************************************************************************)
Answer(c) == cq' = Append(cq, c)

TakeAlloc(q) ==
    LET r == q.r
        evictable == FilterSeq(p.inst, LAMBDA k : k \in Evictable(p))
        obtain == p.free + Len(evictable)
        occupied == \E i \in Positions(q.at, q.n) : i \notin Pos \/ p.pos[r][i] # None
    IN IF occupied
       THEN /\ Answer([t |-> "refused", q |-> q])
            /\ h' = [h EXCEPT !.defect = TRUE]
            /\ UNCHANGED p
       ELSE IF obtain < q.n
       THEN /\ Answer([t |-> "full", q |-> q])
            /\ UNCHANGED <<p, h>>
       ELSE LET f == Min(p.free, q.n)
                ev == Elems(SubSeq(evictable, 1, q.n - f))
            IN /\ p' = [p EXCEPT !.free = @ - f,
                                 !.cached = @ \ ev,
                                 !.pos[r] = [i \in Pos |-> IF i \in Positions(q.at, q.n) THEN Priv ELSE @[i]]]
               /\ Answer([t |-> "allocated", q |-> q, ev |-> ev])
               /\ UNCHANGED h

TakePin(q) ==
    LET r == q.r
        m == Lead(r, q.n, p.cached)
        ks == {KeyAt(r, i) : i \in 0..(m - 1)}
    IN /\ p' = [p EXCEPT !.pins = [k \in Keys |-> IF k \in ks THEN @[k] \cup {r} ELSE @[k]],
                         !.pos[r] = [i \in Pos |-> IF i < m THEN KeyAt(r, i) ELSE @[i]]]
       /\ Answer([t |-> "pinned", q |-> q, m |-> m])
       /\ UNCHANGED h

TakeEvict(q) ==
    LET ev == q.keys \cap Evictable(p)
    IN /\ p' = [p EXCEPT !.cached = @ \ ev, !.free = @ + Cardinality(ev)]
       /\ Answer([t |-> "evicted", q |-> q, keys |-> ev])
       /\ UNCHANGED h

TakeStore(q) ==
    LET k == q.k
        fits == k \in p.cached /\ k \notin p.hcached /\ p.hfree > 0
    IN /\ p' = IF fits THEN [p EXCEPT !.hcached = @ \cup {k}, !.hfree = @ - 1, !.hstores = @ + 1]
                ELSE p
       \* `host`: the host region as the pool found it when it answered: the stores into it that
       \* stored a block, and its free units. `full`: the region had no room for the key.
       /\ Answer([t |-> "stored", q |-> q, ok |-> fits, host |-> <<p.hstores, p.hfree>>,
                  full |-> k \in p.cached /\ k \notin p.hcached /\ p.hfree = 0])
       /\ UNCHANGED h

PoolTake ==
    /\ sq # <<>>
    /\ LET q == Head(sq) IN
       /\ sq' = Tail(sq)
       /\ CASE q.t \in Stamped ->
                 /\ p' = [p EXCEPT !.defer = @ \cup {q}]
                 /\ UNCHANGED <<cq, h>>
            [] q.t = "alloc" -> TakeAlloc(q)
            [] q.t = "pin" -> TakePin(q)
            [] q.t = "evict" -> TakeEvict(q)
            [] q.t = "store" -> TakeStore(q)
            [] q.t = "victims" ->
                 /\ p' = [p EXCEPT !.inst = q.keys]
                 /\ Answer([t |-> "done", q |-> q])
                 /\ UNCHANGED h
            [] q.t = "list" ->
                 /\ Answer([t |-> "listing", q |-> q, keys |-> p.cached])
                 /\ UNCHANGED <<p, h>>
    /\ UNCHANGED <<s, x>>

\* A stamped request takes effect once `completed` has reached its stamp (R3).
ReleasePositions(pp, r, ps) ==
    LET priv == {i \in ps : pp.pos[r][i] = Priv}
        ks == {pp.pos[r][i] : i \in {j \in ps : pp.pos[r][j] \notin {None, Priv}}}
    IN [pp EXCEPT !.free = @ + Cardinality(priv),
                  !.pins = [k \in Keys |-> IF k \in ks THEN @[k] \ {r} ELSE @[k]],
                  !.pos[r] = [i \in Pos |-> IF i \in ps THEN None ELSE @[i]]]

\* The deferred work of one owner takes effect in the order it was taken: by its stamps, and a
\* `Detach`, which ends the owner, after its others of the same stamp (R3, R6).
Before(q2, q) == q2.r = q.r /\ (q2.s < q.s \/ (q2.s = q.s /\ q.t = "detach" /\ q2.t # "detach"))

PoolDue ==
    \E q \in p.defer :
        /\ x.done >= q.s
        /\ ~\E q2 \in p.defer : Before(q2, q)
        /\ LET p0 == [p EXCEPT !.defer = @ \ {q}] IN
           CASE q.t = "commit" ->
                  IF q.k \notin p0.cached /\ p0.pos[q.r][q.at] = Priv
                  THEN /\ p' = [p0 EXCEPT !.cached = @ \cup {q.k},
                                          !.pins[q.k] = {q.r},
                                          !.pos[q.r][q.at] = q.k]
                       /\ Answer([t |-> "committed", q |-> q])
                  ELSE /\ p' = p0
                       /\ Answer([t |-> "duplicate", q |-> q])
             [] q.t = "release" ->
                  /\ p' = ReleasePositions(p0, q.r, Positions(q.at, q.n))
                  /\ Answer([t |-> "done", q |-> q])
             [] q.t = "detach" ->
                  /\ p' = ReleasePositions(p0, q.r, Pos)
                  /\ Answer([t |-> "done", q |-> q])
        /\ UNCHANGED <<s, x, sq, h>>

(***************************************************************************)
(* The executor: the batch in flight ends (A3), and a request handed to it *)
(* is stamped with the last batch it launched and returned (A2).           *)
(***************************************************************************)
Finish ==
    /\ x.batch # {} /\ ~x.finished
    /\ x' = [x EXCEPT !.finished = TRUE, !.done = x.launched]
    /\ UNCHANGED <<s, p, sq, cq, h>>

Stamp ==
    /\ x.stamping # <<>>
    /\ LET q == [Head(x.stamping) EXCEPT !.s = x.launched]
       IN /\ x' = [x EXCEPT !.stamping = Tail(@)]
          /\ s' = [s EXCEPT !.held = Append(@, q)]
    /\ UNCHANGED <<p, sq, cq, h>>

(***************************************************************************)
(* The other queue pair of the region: a bounded number of times it caches *)
(* a block (pinned by it or not), pins or evicts one, takes a free unit    *)
(* for a private block, or evicts a host copy; and it gives back what it   *)
(* holds, an unpin or a private unit returned, at any time, each give-back *)
(* matching what it took, so that its steps are finitely many.             *)
(***************************************************************************)
EnvStep(pp) == /\ h.env < MaxOther
               /\ p' = pp
               /\ h' = [h EXCEPT !.env = @ + 1]
               /\ UNCHANGED <<s, x, sq, cq>>
\* A give-back is a change at the pool by the other queue pair, counted as one in `env`
\* (S3 reads it), and outside the bound: each matches a pin or a unit it took.
GiveStep(pp) == /\ p' = pp
                /\ h' = [h EXCEPT !.env = @ + 1]
                /\ UNCHANGED <<s, x, sq, cq>>

OtherCache == \E k \in Keys, pin \in BOOLEAN :
    /\ k \notin p.cached /\ p.free > 0
    /\ EnvStep([p EXCEPT !.cached = @ \cup {k}, !.free = @ - 1,
                         !.pins[k] = IF pin THEN {Other} ELSE {}])
OtherPin == \E k \in p.cached : Other \notin p.pins[k] /\ EnvStep([p EXCEPT !.pins[k] = @ \cup {Other}])
OtherUnpin == \E k \in p.cached : Other \in p.pins[k] /\ GiveStep([p EXCEPT !.pins[k] = @ \ {Other}])
OtherEvict == \E k \in Evictable(p) : EnvStep([p EXCEPT !.cached = @ \ {k}, !.free = @ + 1])
OtherTake == p.free > 0 /\ EnvStep([p EXCEPT !.free = @ - 1, !.otherPriv = @ + 1])
OtherGive == p.otherPriv > 0 /\ GiveStep([p EXCEPT !.free = @ + 1, !.otherPriv = @ - 1])
HostEvict == \E k \in p.hcached : EnvStep([p EXCEPT !.hcached = @ \ {k}, !.hfree = @ + 1])

Environment == OtherCache \/ OtherPin \/ OtherUnpin \/ OtherEvict \/ OtherTake \/ OtherGive \/ HostEvict

Next == Step \/ PickRefused \/ PoolTake \/ PoolDue \/ Finish \/ Stamp \/ Environment

Spec == Init /\ [][Next]_vars

\* Every neighbour of the scheduler and the scheduler's own loop go on, and the other queue
\* pair gives back in the end what it holds (its own requests end, S6 of its scheduler); its
\* other steps have no fairness and are bounded in number. `PickRefused` has no fairness: a
\* custom schedule that never returns an illegal answer still finishes or is unregistered by
\* the watchdog (`Stalled`).
FairSpec == Spec /\ WF_vars(Step) /\ WF_vars(PoolTake) /\ WF_vars(PoolDue)
                 /\ WF_vars(Finish) /\ WF_vars(Stamp)
                 /\ WF_vars(OtherUnpin) /\ WF_vars(OtherGive)

=============================================================================
