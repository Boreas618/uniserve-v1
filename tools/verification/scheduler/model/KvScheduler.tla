----------------------------- MODULE KvScheduler -----------------------------
(***************************************************************************)
(* The design model of the scheduler's side of the buffer pool             *)
(* (specs/scheduler-design.md §3.4 to §3.6, §4.4, §4.5): what the          *)
(* scheduler believes of the cache (`Kv::cache`, the eviction order and    *)
(* its installed head), its capacity view (`available`), admission, the    *)
(* running requests' asks ahead (`allocate_ahead`), a shortage and its     *)
(* victims (`preempt`), the policy's choice of a step's work over its view *)
(* of each request (the `arrival` schedule's two passes), the             *)
(* step's batch, the requests it submits through the queue pair with the   *)
(* completion queue's room (`post`), `Victims`, `List`, and what it offers *)
(* the host tier (the write policy and its offers again).                  *)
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
(* words read, the step's batch, the asks ahead, admissions, the head      *)
(* installed, and the requests posted. Each hazard of the system as built  *)
(* is switched on by its name in `Hazards`.                                *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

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
    Hazards     \* the hazards switched on, by name

Req == {Order[i] : i \in 1..Len(Order)}
MaxT == CHOOSE t \in {Total[r] : r \in Req} : \A r \in Req : Total[r] <= t
Pos == 0..(MaxT - 1)
Other == "other"
LW == 1                 \* the low watermark: blocks asked beyond the next call
None == "-"
Priv == "p"

\* The key of block `i` of request `r`'s prompt.
KeyAt(r, i) == Prefix[r][i + 1]

Min(a, b) == IF a < b THEN a ELSE b
Max(a, b) == IF a > b THEN a ELSE b
Range(q) == {q[i] : i \in 1..Len(q)}

\* The leading blocks of `r`'s prompt, at most `n`, whose keys lie in `set`.
RECURSIVE LeadFrom(_, _, _, _)
LeadFrom(r, n, set, i) ==
    IF i >= n \/ KeyAt(r, i) \notin set THEN i ELSE LeadFrom(r, n, set, i + 1)
Lead(r, n, set) == LeadFrom(r, n, set, 0)

\* The hit a request's prefix may reach: never its prompt's last block.
Reach(r) == Prompt[r] - 1

RECURSIVE SumNat(_)
SumNat(q) == IF q = <<>> THEN 0 ELSE Head(q) + SumNat(Tail(q))
SumSeq(q, F(_)) == SumNat([i \in 1..Len(q) |-> F(q[i])])

Drop(q, x) == SelectSeq(q, LAMBDA y : y # x)
DropAll(q, set) == SelectSeq(q, LAMBDA y : y \notin set)

\* The first occurrence of `x` in `q` removed.
RECURSIVE RemoveFirst(_, _)
RemoveFirst(q, x) ==
    IF q = <<>> THEN <<>>
    ELSE IF Head(q) = x THEN Tail(q) ELSE <<Head(q)>> \o RemoveFirst(Tail(q), x)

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
    s,      \* the scheduler: its requests, its view of the cache, its held and outstanding requests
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
WordAvailable(pp) == pp.free + Cardinality(Range(pp.inst) \cap Evictable(pp))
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
            det |-> [r \in Req |-> FALSE]]  \* a `Detach` of its owner not yet answered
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
    /\ h = [ready |-> FALSE, formed |-> FALSE, defect |-> FALSE,
            env |-> 0, fullAt |-> [r \in Req |-> 0], loop |-> FALSE, staleFulls |-> 0,
            storeAt |-> [k \in Keys |-> <<>>], storeLoop |-> FALSE,
            shortPins |-> 0, lists |-> 0, duplicates |-> 0,
            fulls |-> 0]

(***************************************************************************)
(* The scheduler's view, computed from `s`.                                *)
(***************************************************************************)
\* The positions of `r` the answers gave, contiguous from 0: where its calls may write up to.
RECURSIVE EndFrom(_, _, _)
EndFrom(ss, r, i) == IF i \in ss.know[r] THEN EndFrom(ss, r, i + 1) ELSE i
End(ss, r) == EndFrom(ss, r, 0)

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

\* The phase the policy's view of a request states (`package::pending`): the call it is ready for.
\* By the design, a prompt chunk is stated only when the block it writes is held
\* (`Request::callable`); a decode is stated whatever it holds, since the policy's token pass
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
BeyondHead(ss) == Cardinality(Range(ss.vOrd) \ Range(ss.vInst))

\* The units of the installed head the order no longer holds (pinned since, evicted, or gone
\* from the view): the pool's word counts those it can still evict, and a `Victims` ahead of the
\* step's requests takes them out of the head. The head the pool holds is the last `Victims` it
\* took: the one last sent, or, while that one is unanswered, the last answered.
LeftHead(ss) == Cardinality((Range(ss.vInst) \cup Range(ss.vLive)) \ Range(ss.vOrd))

\* The units the requests not yet answered take, which the pool's word may not show yet.
Taking(ss) ==
    LET q == ss.held \o ss.out
        F(r) == IF r.t = "alloc" THEN r.n
                ELSE IF r.t = "pin" THEN Cardinality({i \in 0..(r.n - 1) : KeyAt(r.r, i) \in Range(ss.vInst)})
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
Unpin(ss, r) ==
    LET mine == {k \in Keys : r \in ss.vPin[k]}
        freed == {k \in mine : ss.vPin[k] = {r} /\ k \in ss.vC}
        \* The keys freed in a fixed order: the keys' order in `Prefix[r]`.
        RECURSIVE Join(_, _)
        Join(q, i) == IF i >= Prompt[r] THEN q
                      ELSE IF KeyAt(r, i) \in freed /\ KeyAt(r, i) \notin Range(q)
                           THEN Join(Append(q, KeyAt(r, i)), i + 1)
                           ELSE Join(q, i + 1)
    IN [ss EXCEPT !.vPin = [k \in Keys |-> ss.vPin[k] \ {r}],
                  !.vOrd = Join(@, 0)]

\* A request leaves its admission or its life: its owner's `Detach` is handed to the executor
\* and everything it held is forgotten.
Forget(ss, r) ==
    [Unpin(ss, r) EXCEPT !.comp[r] = 0, !.asked[r] = 0, !.exp[r] = 0, !.hit[r] = 0,
                         !.shr[r] = 0, !.know[r] = {}, !.infl[r] = FALSE, !.short[r] = 0,
                         !.pend[r] = 0, !.adm = Drop(@, r)]

(***************************************************************************)
(* The outputs of the batch that ended (`update`): each row's block is     *)
(* computed; a full prompt block is committed through the executor; a     *)
(* request that computed its last block ends and is detached; one a        *)
(* shortage ended while its call was in flight is detached and waits again *)
(* (its resubmission).                                                     *)
(***************************************************************************)
RECURSIVE ApplyRows(_, _, _)
ApplyRows(ss, xx, rows) ==
    IF rows = {} THEN <<ss, xx>>
    ELSE LET r == CHOOSE r \in rows : TRUE
             b == ss.comp[r] - 1
             s1 == [ss EXCEPT !.infl[r] = FALSE]
         IN IF s1.st[r] = "drop"
            THEN LET d == HandDetach([Forget(s1, r) EXCEPT !.st[r] = "wait"], xx, r)
                 IN ApplyRows(d[1], d[2], rows \ {r})
            ELSE LET committing == b < Prompt[r]
                     c == IF committing
                          THEN Hand([s1 EXCEPT !.shr[r] = b + 1], xx, Commit(r, b, KeyAt(r, b)))
                          ELSE <<s1, xx>>
                 IN IF c[1].comp[r] = Total[r]
                    THEN LET d == HandDetach([Forget(c[1], r) EXCEPT !.st[r] = "done"], c[2], r)
                         IN ApplyRows(d[1], d[2], rows \ {r})
                    ELSE ApplyRows(c[1], c[2], rows \ {r})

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

Preempt(ss, xx, r) ==
    LET need == Needed(ss, r) - ss.avail
        pages == SubSeq(ss.vOrd, 1, Min(Max(need, 0), Len(ss.vOrd)))
        s1 == IF need > 0 /\ pages # <<>>
              THEN [ss EXCEPT !.held = Append(@, EvictReq(Range(pages)))] ELSE ss
        rest == need - Len(pages)
        \* The policy's request victim: the running request admitted last, but not the short
        \* request while it runs alone (`preempt`).
        cands == {i \in 1..Len(s1.adm) : s1.st[s1.adm[i]] = "run"}
        v == IF cands = {} THEN r ELSE s1.adm[CHOOSE i \in cands : \A j \in cands : j <= i]
        ends == rest > 0 /\ cands # {} /\ s1.preempts < MaxPreempt
                /\ ~(v = r /\ Running(s1) = {r})
        s2 == IF ~ends THEN s1
              ELSE IF s1.infl[v]
              \* A call in flight: it is detached once the call's output is applied.
              THEN [s1 EXCEPT !.st[v] = "drop", !.preempts = @ + 1, !.adm = Drop(@, v)]
              ELSE [Forget(s1, v) EXCEPT !.st[v] = "wait", !.preempts = @ + 1]
        d == IF ends /\ ~s1.infl[v] THEN HandDetach(s2, xx, v) ELSE <<s2, xx>>
        s3 == d[1]
        x2 == d[2]
        s4 == IF s3.st[r] = "run" THEN [s3 EXCEPT !.short[r] = Max(1, Needed(s3, r))] ELSE s3
    IN <<s4, x2>>

(***************************************************************************)
(* One completion applied (`answered`, `Kv::learn`). A completion of a     *)
(* request whose owner the scheduler forgot is dropped, but what it states *)
(* of the cache holds all the same. The positions of `Allocated` and       *)
(* `Pinned` are mapped by the executor before anything reads them (A1).    *)
(***************************************************************************)
Forgotten(ss, r) == ss.st[r] \in {"wait", "done"}

Positions(at, n) == {i \in at..(at + n - 1) : TRUE}

ApplyAnswer(ss, xx, hh, c) ==
    LET q == c.q
        s0 == [ss EXCEPT !.out = RemoveFirst(@, q)]
    IN
    CASE c.t = "allocated" ->
        LET s1 == [s0 EXCEPT !.vC = @ \ c.ev, !.vOrd = DropAll(@, c.ev)]
            r == q.r
        IN IF Forgotten(s1, r) THEN <<s1, xx, hh>>
           ELSE LET s2 == [s1 EXCEPT !.know[r] = @ \cup Positions(q.at, q.n),
                                     !.pend[r] = IF s1.st[r] = "adm" THEN @ - 1 ELSE @]
                IN <<s2, [xx EXCEPT !.table[r] = @ \cup Positions(q.at, q.n)],
                     [hh EXCEPT !.fullAt[r] = 0]>>
      [] c.t = "full" ->
        \* Every `Full` shows the view stale for the rest of the session: the scheduler asked
        \* within its `available`, and no later answer shows the blocks it could not take gone.
        LET r == q.r
            sf == [s0 EXCEPT !.stale = IF "NoResync" \in Hazards THEN @ ELSE TRUE]
            hf == [hh EXCEPT !.fulls = IF "NoResync" \in Hazards THEN @ ELSE @ + 1]
        IN
        IF Forgotten(s0, r) THEN <<sf, xx, hf>>
        ELSE IF s0.st[r] = "adm"
        \* An admission's `Full`: the request waits again at its place, detached.
        THEN LET d == HandDetach([Forget(sf, r) EXCEPT !.st[r] = "wait"], xx, r)
             IN <<d[1], d[2], hf>>
        \* A running request's `Allocate`: asked falls back to what it holds, and the view that
        \* counted the units is stale.
        ELSE LET s1 == [sf EXCEPT !.asked[r] = End(sf, r)]
                 pr == Preempt(s1, xx, r)
             IN <<pr[1], pr[2],
                  [hf EXCEPT !.loop = @ \/ hh.fullAt[r] = hh.env + 1,
                             !.fullAt[r] = hh.env + 1,
                             !.staleFulls = @ + 1]>>
      [] c.t = "pinned" ->
        LET r == q.r
            lost == {KeyAt(r, i) : i \in c.m..(q.n - 1)}
            s1 == [s0 EXCEPT !.vC = @ \ lost]
            hh1 == IF c.m < q.n THEN [hh EXCEPT !.shortPins = @ + 1] ELSE hh
        IN IF Forgotten(s1, r) THEN <<s1, xx, hh1>>
           ELSE <<[s1 EXCEPT !.know[r] = @ \cup Positions(0, c.m),
                             !.hit[r] = c.m,
                             !.pend[r] = @ - 1,
                             !.vPin = [k \in Keys |-> IF k \in lost THEN @[k] \ {r} ELSE @[k]]],
                  [xx EXCEPT !.table[r] = @ \cup Positions(0, c.m)], hh1>>
      [] c.t \in {"committed", "duplicate"} ->
        LET r == q.r
            k == q.k
            mine == s0.st[r] = "run"
            s1 == IF c.t = "committed"
                  THEN [s0 EXCEPT !.vC = @ \cup {k},
                                  !.vPin[k] = IF mine THEN @ \cup {r} ELSE @,
                                  !.vOrd = IF ~mine /\ s0.vPin[k] = {} /\ k \notin Range(@)
                                           THEN Append(@, k) ELSE @]
                  ELSE s0
            \* The write policy: a committed block is offered to the host.
            s2 == IF c.t = "committed" /\ HostUnits > 0 /\ k \notin s1.vH
                  THEN [s1 EXCEPT !.held = Append(@, StoreReq(k, FALSE))] ELSE s1
        IN <<s2, xx, IF c.t = "duplicate" THEN [hh EXCEPT !.duplicates = @ + 1] ELSE hh>>
      [] c.t = "evicted" ->
        <<[s0 EXCEPT !.vC = @ \ c.keys, !.vOrd = DropAll(@, c.keys)], xx, hh>>
      [] c.t = "listing" ->
        \* The listing states the whole cache: keys it does not state leave the view, and
        \* keys this scheduler never used enter the order ahead of every key it used.
        LET known == s0.vC
            gone == known \ c.keys
            new == {k \in c.keys \ known : s0.vPin[k] = {}}
            RECURSIVE Front(_, _)
            Front(acc, ks) == IF ks = {} THEN acc
                              ELSE LET k == CHOOSE k \in ks : TRUE
                                   IN Front(<<k>> \o acc, ks \ {k})
        IN <<[s0 EXCEPT !.vC = c.keys,
                        !.vOrd = Front(DropAll(@, gone), new)], xx, [hh EXCEPT !.lists = @ + 1]>>
      [] c.t = "stored" ->
        LET k == q.k IN
        IF c.ok THEN <<[s0 EXCEPT !.vH = @ \cup {k}, !.stores = @ + 1, !.refused[k] = <<>>], xx, hh>>
        \* A store that stored nothing for its key: offered again only once a store into the host
        \* region stored a block, or, after a `Full`, once the region's `available` word rose
        \* above its value when the `Full` was read (`Kv::store_refused`). A store that found no
        \* device copy, or the key on the host already, waits for a store alone.
        ELSE <<[s0 EXCEPT !.refused[k] = <<s0.stores, IF c.full THEN s0.wH ELSE HostUnits + 1>>], xx,
               \* A loop: an offer again refused with the host region as the refusal before it.
               [hh EXCEPT !.storeLoop = @ \/ (q.again /\ hh.storeAt[k] = c.host),
                          !.storeAt[k] = c.host]>>
      [] c.t = "done" /\ q.t = "detach" -> <<[s0 EXCEPT !.det[q.r] = FALSE], xx, hh>>
      [] c.t = "done" /\ q.t = "victims" -> <<[s0 EXCEPT !.vLive = q.keys], xx, hh>>
      [] OTHER -> <<s0, xx, hh>>

RECURSIVE ApplyAnswers(_, _, _, _)
ApplyAnswers(ss, xx, hh, q) ==
    IF q = <<>> THEN <<ss, xx, hh>>
    ELSE LET res == ApplyAnswer(ss, xx, hh, Head(q))
         IN ApplyAnswers(res[1], res[2], res[3], Tail(q))

(***************************************************************************)
(* The step's batch (`schedule`, `schedule_call`): the policy's passes     *)
(* over its view, then the mechanism's checks.                             *)
(***************************************************************************)
Batch(ss, xx) ==
    LET open == xx.batch = {}
        pass == IF \E r \in Req : Callable(ss, r) /\ Prefilling(ss, r) THEN "prefill" ELSE "token"
        named == {r \in Req : Callable(ss, r) /\ (Prefilling(ss, r) <=> pass = "prefill")}
        rows == IF ~open THEN {}
                ELSE IF "PastEnd" \in Hazards THEN named
                ELSE {r \in named : Ready(ss, xx, r)}
    IN rows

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

RECURSIVE AheadAll(_, _, _, _)
AheadAll(ss, xx, pp, i) ==
    IF i > Len(Order) THEN <<ss, xx>>
    ELSE LET res == AheadOne(ss, xx, pp, Order[i]) IN AheadAll(res[1], res[2], pp, i + 1)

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

RECURSIVE AdmitFrom(_, _, _)
AdmitFrom(ss, xx, i) ==
    IF i > Len(Order) THEN ss
    ELSE LET r == Order[i] IN
    CASE ss.st[r] = "wait" /\ ss.det[r] -> AdmitFrom(ss, xx, i + 1)
      [] ss.st[r] = "wait" ->
        LET e == Lead(r, Reach(r), ss.vC)
            c == Min(Total[r], e + 1 + LW) - e
            ordered == {KeyAt(r, j) : j \in 0..(e - 1)} \cap {k \in Keys : ss.vPin[k] = {}}
            fits == ss.avail >= c + Cardinality(ordered)
            pins == {KeyAt(r, j) : j \in 0..(e - 1)}
            s1 == [ss EXCEPT !.st[r] = "adm", !.exp[r] = e, !.asked[r] = e + c,
                             !.pend[r] = IF e > 0 THEN 2 ELSE 1,
                             !.held = IF e > 0 THEN @ \o <<PinReq(r, e), Alloc(r, e, c)>>
                                      ELSE Append(@, Alloc(r, e, c)),
                             !.avail = @ - c - Cardinality(ordered),
                             !.vPin = [k \in Keys |-> IF k \in pins THEN @[k] \cup {r} ELSE @[k]],
                             !.vOrd = DropAll(@, pins)]
        IN IF fits THEN AdmitFrom(s1, xx, i + 1) ELSE ss
      [] ss.st[r] = "adm" /\ ss.pend[r] = 0 /\ ~Admitted(ss, r) ->
        \* One more round: the positions the answers left empty, from the hit on.
        LET gap == ss.exp[r] - ss.hit[r]
            fits == ss.avail >= gap
        IN IF fits
           THEN AdmitFrom([ss EXCEPT !.held = Append(@, Alloc(r, ss.hit[r], gap)),
                                     !.pend[r] = 1, !.exp[r] = ss.hit[r],
                                     !.avail = @ - gap], xx, i + 1)
           ELSE ss
      [] OTHER -> AdmitFrom(ss, xx, i + 1)

\* Admissions whose answers all arrived with their positions held start running from their hit.
\* By `TrustView`, a request starts from the hit `cache` expected instead of the one the
\* answers stated.
Start(ss) ==
    LET done == {r \in Req : Admitted(ss, r) \/ ("TrustView" \in Hazards /\ ss.st[r] = "adm" /\ ss.pend[r] = 0)}
        RECURSIVE AppendAll(_, _)
        AppendAll(q, i) == IF i > Len(Order) THEN q
                           ELSE AppendAll(IF Order[i] \in done THEN Append(q, Order[i]) ELSE q, i + 1)
        from(r) == IF "TrustView" \in Hazards THEN ss.exp[r] ELSE ss.hit[r]
    IN [ss EXCEPT !.st = [r \in Req |-> IF r \in done THEN "run" ELSE @[r]],
                  !.comp = [r \in Req |-> IF r \in done THEN from(r) ELSE @[r]],
                  !.shr = [r \in Req |-> IF r \in done THEN from(r) ELSE @[r]],
                  !.adm = AppendAll(@, 1)]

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
                 THEN <<VictimsReq(head)>> \o SelectSeq(ss.held, LAMBDA q : q.t # "victims")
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
Reoffer(ss) ==
    LET storing == {k \in Keys : \E i \in 1..Len(ss.held \o ss.out) :
                                    (ss.held \o ss.out)[i].t = "store" /\ (ss.held \o ss.out)[i].k = k}
        again(k) == /\ ss.refused[k] # <<>>
                    /\ k \in ss.vC /\ k \notin ss.vH /\ ss.vPin[k] = {} /\ k \notin storing
                    /\ ("StoreLoop" \in Hazards \/ ss.stores > ss.refused[k][1] \/ ss.wH > ss.refused[k][2])
        ks == {k \in Keys : again(k)}
        RECURSIVE Offer(_, _)
        Offer(q, set) == IF set = {} THEN q
                         ELSE LET k == CHOOSE k \in set : TRUE IN Offer(Append(q, StoreReq(k, TRUE)), set \ {k})
    IN [ss EXCEPT !.held = Offer(@, ks)]

(***************************************************************************)
(* `post`: the held requests written in order while the completion queue  *)
(* has room for every answer outstanding and the one written; the first    *)
(* that does not fit holds every one behind it.                            *)
(***************************************************************************)
RECURSIVE PostFrom(_, _, _, _, _)
PostFrom(held, out, posted, rest, waiting) ==
    IF held = <<>> THEN <<rest, out, posted>>
    ELSE LET q == Head(held)
             owed == SumSeq(out, Cost)
         IN IF waiting \/ owed + Cost(q) > Ring
            THEN PostFrom(Tail(held), out, posted, Append(rest, q), TRUE)
            ELSE PostFrom(Tail(held), Append(out, q), Append(posted, q), rest, FALSE)

(***************************************************************************)
(* One pass of the scheduler's loop (`Scheduler::step`).                   *)
(***************************************************************************)
Step ==
    LET o == ApplyOutputs(s, x)
        a == ApplyAnswers(o[1], o[2], [h EXCEPT !.fulls = 0], cq)
        s1 == a[1]
        x1 == a[2]
        h1 == a[3]
        \* The capacity words, read after the completions (`read_capacity`).
        wA == WordAvailable(p)
        wE == WordEvictable(p)
        s2 == [s1 EXCEPT !.wA = wA, !.wE = wE, !.wH = p.hfree]
        read == Max(0, wA + (IF s2.stale THEN 0 ELSE BeyondHead(s2)) - LeftHead(s2) - Taking(s2))
        s3 == [s2 EXCEPT !.avail = read, !.seen = read]
        s4 == Start(s3)
        rows == Batch(s4, x1)
        ready == x1.batch = {} /\ \E r \in Req : Ready(s4, x1, r)
        s5 == [s4 EXCEPT !.comp = [r \in Req |-> IF r \in rows THEN @[r] + 1 ELSE @[r]],
                         !.infl = [r \in Req |-> IF r \in rows THEN TRUE ELSE @[r]]]
        x2 == IF rows = {} THEN x1 ELSE [x1 EXCEPT !.batch = rows, !.launched = @ + 1]
        writes == {<<r, s4.comp[r]>> : r \in rows}
        ah == AheadAll(s5, x2, p, 1)
        s6 == AdmitFrom(ah[1], ah[2], 1)
        s7 == Reoffer(Install(s6))
        post == PostFrom(s7.held, s7.out, <<>>, <<>>, FALSE)
    IN /\ s' = [s7 EXCEPT !.held = post[1], !.out = post[2]]
       /\ x' = ah[2]
       /\ sq' = sq \o post[3]
       /\ cq' = <<>>
       /\ h' = [h1 EXCEPT !.ready = ready, !.formed = rows # {},
                          !.defect = @ \/ \E w \in writes : w[2] \notin x1.table[w[1]]]
       /\ UNCHANGED p

(***************************************************************************)
(* The buffer pool takes the next request of the submission queue (§11).   *)
(* A stamped request is deferred until `completed` reaches its stamp (R3). *)
(***************************************************************************)
Answer(c) == cq' = Append(cq, c)

TakeAlloc(q) ==
    LET r == q.r
        evictable == SelectSeq(p.inst, LAMBDA k : k \in Evictable(p))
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
                ev == Range(SubSeq(evictable, 1, q.n - f))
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
(* is stamped with the last batch it launched and returned (A2).          *)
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

Next == Step \/ PoolTake \/ PoolDue \/ Finish \/ Stamp \/ Environment

Spec == Init /\ [][Next]_vars

\* Every neighbour of the scheduler and the scheduler's own loop go on, and the other queue
\* pair gives back in the end what it holds (its own requests end, S6 of its scheduler); its
\* other steps have no fairness and are bounded in number.
FairSpec == Spec /\ WF_vars(Step) /\ WF_vars(PoolTake) /\ WF_vars(PoolDue)
                 /\ WF_vars(Finish) /\ WF_vars(Stamp)
                 /\ WF_vars(OtherUnpin) /\ WF_vars(OtherGive)

=============================================================================
