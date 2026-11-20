--------------------------- MODULE SchedInductive ---------------------------
(***************************************************************************)
(* The inductive invariant of `KvScheduler` under `Design` (no hazard      *)
(* switched on) and `Sizes` (well-formed constants): `SchedIndInv` holds   *)
(* initially, is kept by every step of `Next`, and implies `Safety`        *)
(* (S1 `Reads`, `Writes`, `NoDefect`; S2 `Batched`; S3 `FullStale`,       *)
(* `NoFullLoop`; S4 `Stamps`; S5 `NoStoreLoop`).                           *)
(*                                                                         *)
(* Every sub-invariant is parameterized on `(ss, pp, xx, sqq, cqq, hh)` so *)
(* the 8 stages of `Step` (`ApplyOutputs`, `ApplyAnswers` over remaining   *)
(* `cq`, capacity read + `Start`, `Check` + `JudgeStall` + launch,         *)
(* `AheadAll`, `AdmitAll`, `Install` + `Reoffer`, `PostAll`) reuse the     *)
(* same predicates directly.                                               *)
(***************************************************************************)
EXTENDS Integers, SchedulerSafety

Design == Hazards = {}

Sizes ==
    /\ IsFiniteSet(Keys)
    /\ Order \in Seq(Req)
    /\ Len(Order) > 0
    /\ DistinctSeq(Order)
    /\ Other \notin Req
    /\ BadReq \notin Req
    /\ None \notin Keys
    /\ Priv \notin Keys
    /\ None # Priv
    /\ Prompt \in [Req -> Nat]
    /\ Total \in [Req -> Nat]
    /\ \A r \in Req : Prompt[r] >= 1 /\ Total[r] >= Prompt[r]
    /\ Prefix \in [Req -> Seq(Keys)]
    /\ \A r \in Req : Len(Prefix[r]) = Prompt[r]
    /\ Units \in Nat
    /\ HostUnits \in Nat
    /\ Ring \in Nat /\ Ring >= 1
    /\ Reserve \in Nat
    /\ MaxOther \in Nat
    /\ MaxPreempt \in Nat
    /\ Stall \in Nat

-----------------------------------------------------------------------------
(* Typed domains of queue requests and completions.                        *)

AllocReqs   == [t : {"alloc"}, r : Req, at : Nat, n : Nat]
PinReqs     == [t : {"pin"}, r : Req, n : Nat]
CommitReqs  == [t : {"commit"}, r : Req, at : Nat, k : Keys, s : Nat, min : Nat]
ReleaseReqs == [t : {"release"}, r : Req, at : Nat, n : Nat, s : Nat, min : Nat]
DetachReqs  == [t : {"detach"}, r : Req, s : Nat, min : Nat]
VictimsReqs == [t : {"victims"}, keys : Seq(Keys)]
EvictReqs   == [t : {"evict"}, keys : SUBSET Keys]
ListReqs    == [t : {"list"}]
StoreReqs   == [t : {"store"}, k : Keys, again : BOOLEAN]

StampedReqSet == CommitReqs \cup ReleaseReqs \cup DetachReqs

AllReqs ==
    AllocReqs \cup PinReqs \cup StampedReqSet
    \cup VictimsReqs \cup EvictReqs \cup ListReqs \cup StoreReqs

HostSnap == Nat \X (0..HostUnits)

AllAns ==
    [t : {"allocated"}, q : AllocReqs, ev : SUBSET Keys]
    \cup [t : {"full"}, q : AllocReqs]
    \cup [t : {"refused"}, q : AllocReqs]
    \cup [t : {"pinned"}, q : PinReqs, m : Nat]
    \cup [t : {"committed", "duplicate"}, q : CommitReqs]
    \cup [t : {"evicted"}, q : EvictReqs, keys : SUBSET Keys]
    \cup [t : {"listing"}, q : ListReqs, keys : SUBSET Keys]
    \cup [t : {"stored"}, q : StoreReqs, ok : BOOLEAN, host : HostSnap, full : BOOLEAN]
    \cup [t : {"done"}, q : ReleaseReqs \cup DetachReqs \cup VictimsReqs]

-----------------------------------------------------------------------------
(* Shared sequence helpers for invariants.                                 *)

HasReq(q, r) ==
    q.t \in {"alloc", "pin", "commit", "release", "detach"} /\ q.r = r

AllocN(q) == IF q.t = "alloc" THEN q.n ELSE 0

OkStore(c) == IF c.t = "stored" /\ c.ok THEN 1 ELSE 0

CountReq(qseq, q) == SumSeq(qseq, LAMBDA y : IF y = q THEN 1 ELSE 0)
CountAns(cseq, q) == SumSeq(cseq, LAMBDA c : IF c.q = q THEN 1 ELSE 0)

CountAllocPinReq(qseq, r) ==
    SumSeq(qseq, LAMBDA q : IF q.t \in {"alloc", "pin"} /\ q.r = r THEN 1 ELSE 0)

CountAllocPinAns(cseq, r) ==
    SumSeq(cseq, LAMBDA c : IF c.t \in {"allocated", "full", "pinned"} /\ c.q.r = r THEN 1 ELSE 0)

LastVictims(init, qseq) ==
    Fold(Len(qseq), init,
         LAMBDA acc, i : IF qseq[i].t = "victims" THEN qseq[i].keys ELSE acc)

LastDoneVictims(init, cseq) ==
    Fold(Len(cseq), init,
         LAMBDA acc, i : IF cseq[i].t = "done" /\ cseq[i].q.t = "victims"
                         THEN cseq[i].q.keys ELSE acc)

AllocPipePos(pipe, r) ==
    UNION {Positions(pipe[i].at, pipe[i].n) :
           i \in {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r}}

PinPipePos(pipe, r) ==
    UNION {Positions(0, pipe[i].n) :
           i \in {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r}}

AllocAnsPos(cqq, r) ==
    UNION {Positions(cqq[i].q.at, cqq[i].q.n) :
           i \in {j \in 1..Len(cqq) : cqq[j].t = "allocated" /\ cqq[j].q.r = r}}

PinAnsPos(cqq, r) ==
    UNION {Positions(0, cqq[i].m) :
           i \in {j \in 1..Len(cqq) : cqq[j].t = "pinned" /\ cqq[j].q.r = r}}

PinAnsFullPos(cqq, r) ==
    UNION {Positions(0, cqq[i].q.n) :
           i \in {j \in 1..Len(cqq) : cqq[j].t = "pinned" /\ cqq[j].q.r = r}}

FullAnsPos(cqq, r) ==
    UNION {Positions(cqq[i].q.at, cqq[i].q.n) :
           i \in {j \in 1..Len(cqq) : cqq[j].t = "full" /\ cqq[j].q.r = r}}

-----------------------------------------------------------------------------
(* 1. Type and record-shape invariant, split into small <=10-field pieces  *)
(*    so no SMT obligation expands more than ~20 record fields at once.    *)

SchedPosShape(ss) ==
    /\ ss = [k \in DOMAIN ss |-> ss[k]]
    /\ {"st", "comp", "asked", "exp", "hit", "shr", "know"} \subseteq DOMAIN ss

SchedRunShape(ss) ==
    /\ ss = [k \in DOMAIN ss |-> ss[k]]
    /\ {"infl", "short", "pend", "adm", "det"} \subseteq DOMAIN ss

SchedCacheShape(ss) ==
    /\ ss = [k \in DOMAIN ss |-> ss[k]]
    /\ {"vC", "vPin", "vOrd", "vInst", "vLive", "vH", "refused", "stores"} \subseteq DOMAIN ss

SchedCapShape(ss) ==
    /\ ss = [k \in DOMAIN ss |-> ss[k]]
    /\ {"wA", "wE", "wH", "avail", "seen", "stale"} \subseteq DOMAIN ss

SchedCtrlShape(ss) ==
    /\ ss = [k \in DOMAIN ss |-> ss[k]]
    /\ {"held", "out", "preempts", "sched", "idle"} \subseteq DOMAIN ss

PoolShape(pp) ==
    /\ pp = [k \in DOMAIN pp |-> pp[k]]
    /\ {"free", "pos", "cached", "pins", "inst", "defer", "hcached", "hfree", "hstores", "otherPriv"} \subseteq DOMAIN pp

ExecShape(xx) ==
    /\ xx = [k \in DOMAIN xx |-> xx[k]]
    /\ {"launched", "done", "batch", "finished", "table", "stamping"} \subseteq DOMAIN xx

HistFlagShape(hh) ==
    /\ hh = [k \in DOMAIN hh |-> hh[k]]
    /\ {"ready", "formed", "answered", "defect", "loop", "storeLoop", "spin", "fault"} \subseteq DOMAIN hh

HistStatShape(hh) ==
    /\ hh = [k \in DOMAIN hh |-> hh[k]]
    /\ {"env", "fullAt", "staleFulls", "storeAt", "shortPins", "lists", "duplicates", "fulls"} \subseteq DOMAIN hh

SchedRecordShape(ss, pp, xx, hh) ==
    /\ SchedPosShape(ss)
    /\ SchedRunShape(ss)
    /\ SchedCacheShape(ss)
    /\ SchedCapShape(ss)
    /\ SchedCtrlShape(ss)
    /\ PoolShape(pp)
    /\ ExecShape(xx)
    /\ HistFlagShape(hh)
    /\ HistStatShape(hh)

SchedPosType(ss) ==
    /\ SchedPosShape(ss)
    /\ ss.st \in [Req -> {"wait", "adm", "run", "drop", "done"}]
    /\ ss.comp \in [Req -> 0..MaxT]
    /\ ss.asked \in [Req -> 0..MaxT]
    /\ ss.exp \in [Req -> 0..MaxT]
    /\ ss.hit \in [Req -> 0..MaxT]
    /\ ss.shr \in [Req -> 0..MaxT]
    /\ ss.know \in [Req -> SUBSET Pos]

SchedRunType(ss) ==
    /\ SchedRunShape(ss)
    /\ ss.infl \in [Req -> BOOLEAN]
    /\ ss.short \in [Req -> Nat]
    /\ ss.pend \in [Req -> Nat]
    /\ ss.adm \in Seq(Req)
    /\ ss.det \in [Req -> BOOLEAN]

SchedCacheType(ss) ==
    /\ SchedCacheShape(ss)
    /\ ss.vC \subseteq Keys
    /\ ss.vPin \in [Keys -> SUBSET Req]
    /\ ss.vOrd \in Seq(Keys) /\ DistinctSeq(ss.vOrd)
    /\ ss.vInst \in Seq(Keys) /\ DistinctSeq(ss.vInst)
    /\ ss.vLive \in Seq(Keys) /\ DistinctSeq(ss.vLive)
    /\ ss.vH \subseteq Keys
    /\ ss.refused \in [Keys -> {<<>>} \cup (Nat \X (0..(HostUnits + 1)))]
    /\ ss.stores \in Nat

SchedCapType(ss) ==
    /\ SchedCapShape(ss)
    /\ ss.wA \in Nat /\ ss.wE \in Nat /\ ss.wH \in 0..HostUnits
    /\ ss.avail \in Nat /\ ss.seen \in Nat
    /\ ss.stale \in BOOLEAN

SchedCtrlType(ss) ==
    /\ SchedCtrlShape(ss)
    /\ ss.held \in Seq(AllReqs)
    /\ ss.out \in Seq(AllReqs)
    /\ ss.preempts \in Nat
    /\ ss.sched \in {"custom", "arrival"}
    /\ ss.idle \in [Req -> 0..(Stall + 1)]

PoolType(pp) ==
    /\ PoolShape(pp)
    /\ pp.free \in Nat
    /\ pp.pos \in [Req -> [Pos -> {None, Priv} \cup Keys]]
    /\ pp.cached \subseteq Keys
    /\ pp.pins \in [Keys -> SUBSET (Req \cup {Other})]
    /\ pp.inst \in Seq(Keys) /\ DistinctSeq(pp.inst)
    /\ pp.defer \subseteq StampedReqSet
    /\ pp.hcached \subseteq Keys
    /\ pp.hfree \in 0..HostUnits
    /\ pp.hfree + Cardinality(pp.hcached) = HostUnits
    /\ pp.hstores \in Nat
    /\ pp.otherPriv \in Nat

ExecType(xx) ==
    /\ ExecShape(xx)
    /\ xx.launched \in Nat
    /\ xx.done \in 0..xx.launched
    /\ xx.batch \subseteq Req
    /\ xx.finished \in BOOLEAN
    /\ xx.table \in [Req -> SUBSET Pos]
    /\ xx.stamping \in Seq(StampedReqSet)

HistFlagType(hh) ==
    /\ HistFlagShape(hh)
    /\ hh.ready \in BOOLEAN /\ hh.formed \in BOOLEAN /\ hh.answered \in BOOLEAN
    /\ hh.defect \in BOOLEAN /\ hh.loop \in BOOLEAN /\ hh.storeLoop \in BOOLEAN
    /\ hh.spin \in BOOLEAN
    /\ hh.fault \in {"none", "refused", "stalled"}

HistStatType(hh) ==
    /\ HistStatShape(hh)
    /\ hh.env \in Nat /\ hh.staleFulls \in Nat /\ hh.shortPins \in Nat
    /\ hh.lists \in Nat /\ hh.duplicates \in Nat /\ hh.fulls \in Nat
    /\ hh.fullAt \in [Req -> Nat]
    /\ hh.storeAt \in [Keys -> {<<>>} \cup HostSnap]

QueueType(ss, pp, xx, sqq, cqq) ==
    /\ sqq \in Seq(AllReqs)
    /\ cqq \in Seq(AllAns)
    /\ \A q \in Elems(ss.held) \cup Elems(ss.out) \cup Elems(sqq) \cup pp.defer \cup Elems(xx.stamping) :
          q.t # "release"
    /\ \A c \in Elems(cqq) : c.q.t # "release" /\ c.t # "refused"

SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh) ==
    /\ SchedPosType(ss)
    /\ SchedRunType(ss)
    /\ SchedCacheType(ss)
    /\ SchedCapType(ss)
    /\ SchedCtrlType(ss)
    /\ PoolType(pp)
    /\ ExecType(xx)
    /\ HistFlagType(hh)
    /\ HistStatType(hh)
    /\ QueueType(ss, pp, xx, sqq, cqq)

-----------------------------------------------------------------------------
(* 2. Stamps (S4) and step observations (S2, S3 part 1, flags).            *)

StampInvAt(ss, pp, xx, sqq) ==
    /\ \A q \in Elems(ss.held) \cup Elems(ss.out) \cup Elems(sqq) \cup pp.defer :
          q.t \in Stamped => q.s >= q.min /\ q.s <= xx.launched
    /\ \A q \in Elems(xx.stamping) : q.t \in Stamped /\ q.min <= xx.launched

ObsInvAt(ss, hh) ==
    /\ (hh.ready /\ hh.answered => hh.formed)
    /\ (ss.sched = "custom" => \A r \in Req : ss.idle[r] <= Stall)
    /\ (hh.fulls > 0 => ss.stale)
    /\ (ss.stale => ss.seen <= ss.wA)
    /\ ~hh.defect
    /\ ~hh.loop
    /\ ~hh.storeLoop

-----------------------------------------------------------------------------
(* 3. Queue-out multiset accounting.                                       *)

OutInvAt(ss, pp, sqq, cqq) ==
    /\ \A q \in AllReqs :
          CountReq(ss.out, q) =
              CountReq(sqq, q) + (IF q \in pp.defer THEN 1 ELSE 0) + CountAns(cqq, q)
    /\ \A q \in Elems(sqq) : q.t \in Stamped => q \notin pp.defer
    /\ \A i, j \in 1..Len(sqq) :
          i # j /\ sqq[i].t \in Stamped => sqq[i] # sqq[j]
    /\ SumSeq(ss.out, AllocN) =
          SumSeq(sqq, AllocN) + SumSeq(cqq, LAMBDA c : AllocN(c.q))

-----------------------------------------------------------------------------
(* 4. Host store reoffer invariant (S5 `NoStoreLoop`).                     *)

StoreInvAt(ss, pp, sqq, cqq, hh) ==
    LET pipe == sqq \o ss.held IN
    /\ ss.stores + SumSeq(cqq, OkStore) = pp.hstores
    /\ \A i \in 1..Len(cqq) :
          cqq[i].t = "stored" /\ ~cqq[i].ok =>
             /\ cqq[i].host[1] = ss.stores + SumSeq(SubSeq(cqq, 1, i - 1), OkStore)
             /\ (cqq[i].full => cqq[i].host[2] = 0)
    /\ \A k \in Keys :
          hh.storeAt[k] # <<>> => hh.storeAt[k][1] <= pp.hstores
    /\ \A k \in Keys :
          ss.refused[k] # <<>> =>
             /\ hh.storeAt[k] # <<>>
             /\ ss.refused[k][1] = hh.storeAt[k][1]
             /\ ss.refused[k][1] <= ss.stores
             /\ (ss.refused[k][2] <= HostUnits => hh.storeAt[k][2] = 0)
    /\ \A i \in 1..Len(pipe) :
          pipe[i].t = "store" /\ pipe[i].again =>
             /\ hh.storeAt[pipe[i].k] # <<>>
             /\ (pp.hstores > hh.storeAt[pipe[i].k][1]
                 \/ (hh.storeAt[pipe[i].k][2] = 0 /\ pp.hfree > 0))
             /\ ~\E j \in 1..Len(cqq) : cqq[j].t = "stored" /\ cqq[j].q.k = pipe[i].k
             /\ ~\E j \in 1..(i - 1) : pipe[j].t = "store" /\ pipe[j].k = pipe[i].k
    /\ \A i \in 1..Len(cqq) :
          cqq[i].t = "stored" /\ cqq[i].q.again =>
             /\ ~\E j \in 1..(i - 1) : cqq[j].t = "stored" /\ cqq[j].q.k = cqq[i].q.k
             /\ (~cqq[i].ok => cqq[i].host # hh.storeAt[cqq[i].q.k])

-----------------------------------------------------------------------------
(* 5. Per-request ownership, positions, executor table, detach pipeline    *)
(*    (S1 `Reads`, `Writes`, `NoDefect`).                                  *)

\* Unique-location specification for an active `Detach(r)` in flight.
DetachLoc(pp, xx, pipe, cqq, r) ==
    \/ \E d \in 1..Len(xx.stamping) :
          /\ xx.stamping[d].t = "detach" /\ xx.stamping[d].r = r
          /\ ~\E j \in 1..Len(xx.stamping) : j # d /\ xx.stamping[j].t = "detach" /\ xx.stamping[j].r = r
          /\ ~\E j \in (d + 1)..Len(xx.stamping) : HasReq(xx.stamping[j], r)
          /\ ~\E q \in Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r
          /\ ~\E c \in Elems(cqq) : c.q.t = "detach" /\ c.q.r = r
    \/ \E d \in 1..Len(pipe) :
          /\ pipe[d].t = "detach" /\ pipe[d].r = r
          /\ ~\E q \in Elems(xx.stamping) : HasReq(q, r)
          /\ ~\E j \in 1..Len(pipe) : j # d /\ pipe[j].t = "detach" /\ pipe[j].r = r
          /\ ~\E j \in (d + 1)..Len(pipe) : HasReq(pipe[j], r)
          /\ ~\E q \in pp.defer : q.t = "detach" /\ q.r = r
          /\ ~\E c \in Elems(cqq) : c.q.t = "detach" /\ c.q.r = r
          /\ \A j \in 1..(d - 1) : pipe[j].t = "commit" /\ pipe[j].r = r => pipe[j].s <= pipe[d].s
          /\ \A q \in pp.defer : q.t = "commit" /\ q.r = r => q.s <= pipe[d].s
    \/ \E dq \in pp.defer :
          /\ dq.t = "detach" /\ dq.r = r
          /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) : HasReq(q, r)
          /\ \A q \in pp.defer : q.t = "detach" /\ q.r = r => q = dq
          /\ ~\E c \in Elems(cqq) : c.q.t = "detach" /\ c.q.r = r
          /\ \A q \in pp.defer : q.t = "commit" /\ q.r = r => q.s <= dq.s
    \/ \E d \in 1..Len(cqq) :
          /\ cqq[d].t = "done" /\ cqq[d].q.t = "detach" /\ cqq[d].q.r = r
          /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
          /\ ~\E j \in 1..Len(cqq) : j # d /\ cqq[j].q.t = "detach" /\ cqq[j].q.r = r
          /\ ~\E j \in (d + 1)..Len(cqq) : HasReq(cqq[j].q, r)
          /\ \A i \in Pos : pp.pos[r][i] = None

\* Disjoint valid positions for pending `Alloc` and `Pin` requests in `pipe` for `r`.
PipeAllocValid(pp, pipe, r) ==
    /\ \A i \in 1..Len(pipe) :
          pipe[i].t = "alloc" /\ pipe[i].r = r =>
             /\ pipe[i].n >= 1
             /\ pipe[i].at + pipe[i].n <= Total[r]
             /\ \A pos \in Positions(pipe[i].at, pipe[i].n) : pp.pos[r][pos] = None
    /\ \A i \in 1..Len(pipe) :
          pipe[i].t = "pin" /\ pipe[i].r = r =>
             /\ pipe[i].n >= 1
             /\ pipe[i].n <= Prompt[r] - 1
             /\ \A pos \in Positions(0, pipe[i].n) : pp.pos[r][pos] = None
    /\ \A i, j \in 1..Len(pipe) :
          i # j /\ HasReq(pipe[i], r) /\ HasReq(pipe[j], r) =>
             /\ (pipe[i].t = "alloc" /\ pipe[j].t = "alloc" =>
                    Positions(pipe[i].at, pipe[i].n) \cap Positions(pipe[j].at, pipe[j].n) = {})
             /\ (pipe[i].t = "alloc" /\ pipe[j].t = "pin" =>
                    Positions(pipe[i].at, pipe[i].n) \cap Positions(0, pipe[j].n) = {})
             /\ ~(pipe[i].t = "pin" /\ pipe[j].t = "pin")

\* Uniqueness of `(r, at)` across all in-flight `Commit` requests for `r`.
CommitUnique(pp, xx, pipe, r) ==
    /\ \A i, j \in 1..Len(xx.stamping) :
          i # j /\ xx.stamping[i].t = "commit" /\ xx.stamping[j].t = "commit"
          /\ xx.stamping[i].r = r /\ xx.stamping[j].r = r =>
             xx.stamping[i].at # xx.stamping[j].at
    /\ \A i, j \in 1..Len(pipe) :
          i # j /\ pipe[i].t = "commit" /\ pipe[j].t = "commit"
          /\ pipe[i].r = r /\ pipe[j].r = r =>
             pipe[i].at # pipe[j].at
    /\ \A q1, q2 \in pp.defer :
          q1.t = "commit" /\ q2.t = "commit" /\ q1.r = r /\ q2.r = r /\ q1 # q2 =>
             q1.at # q2.at
    /\ \A q1 \in Elems(xx.stamping), q2 \in Elems(pipe) \cup pp.defer :
          q1.t = "commit" /\ q2.t = "commit" /\ q1.r = r /\ q2.r = r => q1.at # q2.at
    /\ \A q1 \in Elems(pipe), q2 \in pp.defer :
          q1.t = "commit" /\ q2.t = "commit" /\ q1.r = r /\ q2.r = r => q1.at # q2.at
    /\ \A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
          q.t = "commit" /\ q.r = r => q.at < Prompt[r] /\ q.k = KeyAt(r, q.at)

ReqIdleInv(ss, pp, xx, pipe, cqq, r) ==
    /\ ss.comp[r] = 0 /\ ss.asked[r] = 0 /\ ss.exp[r] = 0 /\ ss.hit[r] = 0
    /\ ss.shr[r] = 0 /\ ss.know[r] = {} /\ ~ss.infl[r] /\ ss.pend[r] = 0
    /\ IF ~ss.det[r]
       THEN /\ \A i \in Pos : pp.pos[r][i] = None
            /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : HasReq(q, r)
            /\ ~\E c \in Elems(cqq) : HasReq(c.q, r)
       ELSE /\ DetachLoc(pp, xx, pipe, cqq, r)
            /\ ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r
            /\ ~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r

ReqAdmInv(ss, pp, xx, pipe, cqq, r) ==
    /\ ~ss.det[r]
    /\ ss.comp[r] = 0 /\ ss.shr[r] = 0 /\ ~ss.infl[r]
    /\ ss.exp[r] <= Prompt[r] - 1
    /\ ss.hit[r] <= ss.exp[r]
    /\ ss.asked[r] >= ss.exp[r] + 1 /\ ss.asked[r] <= Total[r]
    /\ ss.pend[r] = CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq, r)
    /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
          q.t \in {"detach", "commit"} /\ q.r = r
    /\ ~\E c \in Elems(cqq) : c.q.t \in {"detach", "commit"} /\ c.q.r = r
    /\ \A i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r => pipe[i].n = ss.exp[r]
    /\ \A i \in 1..Len(cqq) : cqq[i].t = "pinned" /\ cqq[i].q.r = r =>
          cqq[i].q.n = ss.exp[r] /\ cqq[i].m <= cqq[i].q.n
    /\ ~\E i, j \in 1..Len(cqq) : i # j /\ cqq[i].t = "pinned" /\ cqq[j].t = "pinned"
                                   /\ cqq[i].q.r = r /\ cqq[j].q.r = r
    /\ ~(\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
       \/ ~(\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r)
    \* If a `Pin` is still in `pipe`, it precedes any `Alloc` for `r` in `pipe` and no `Alloc`
    \* answer for `r` is already in `cqq`.
    /\ (\E i \in 1..Len(pipe) : pipe[i].t = "pin" /\ pipe[i].r = r) =>
          /\ ~\E c \in Elems(cqq) : c.t \in {"allocated", "full"} /\ c.q.r = r
          /\ \A i, j \in 1..Len(pipe) :
                pipe[i].t = "pin" /\ pipe[i].r = r /\ pipe[j].t = "alloc" /\ pipe[j].r = r => i < j
    /\ \A i, j \in 1..Len(cqq) :
          cqq[i].t = "pinned" /\ cqq[i].q.r = r /\ cqq[j].t \in {"allocated", "full"} /\ cqq[j].q.r = r => i < j
    \* Position sets are pairwise disjoint subsets of 0..(asked[r] - 1).
    /\ ss.know[r] \subseteq 0..(ss.asked[r] - 1)
    /\ AllocPipePos(pipe, r) \subseteq 0..(ss.asked[r] - 1)
    /\ PinPipePos(pipe, r) \subseteq 0..(ss.asked[r] - 1)
    /\ AllocAnsPos(cqq, r) \subseteq 0..(ss.asked[r] - 1)
    /\ PinAnsFullPos(cqq, r) \subseteq 0..(ss.asked[r] - 1)
    /\ FullAnsPos(cqq, r) \subseteq 0..(ss.asked[r] - 1)
    /\ ss.know[r] \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                        \cup AllocAnsPos(cqq, r) \cup PinAnsFullPos(cqq, r)) = {}
    /\ AllocAnsPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)
                                 \cup PinAnsFullPos(cqq, r)) = {}
    /\ PinAnsFullPos(cqq, r) \cap (AllocPipePos(pipe, r) \cup PinPipePos(pipe, r)) = {}
    /\ \A i, j \in 1..Len(cqq) :
          i # j /\ cqq[i].t = "allocated" /\ cqq[j].t = "allocated"
          /\ cqq[i].q.r = r /\ cqq[j].q.r = r =>
             Positions(cqq[i].q.at, cqq[i].q.n) \cap Positions(cqq[j].q.at, cqq[j].q.n) = {}
    \* Coverage: `hit` prefix is held in `know`, and without a pending `full`, `exp..(asked-1)`
    \* is covered by `know`, `Alloc`, or `Pin`.
    /\ (\A i \in 0..(ss.hit[r] - 1) : i \in ss.know[r])
    /\ ((\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r)
        \/ (\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r)) => ss.hit[r] = 0
    /\ (~\E c \in Elems(cqq) : c.t = "full" /\ c.q.r = r) =>
          \A i \in ss.exp[r]..(ss.asked[r] - 1) :
             i \in ss.know[r] \cup AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r)
    /\ (\A i \in ss.hit[r]..(ss.exp[r] - 1) : i \notin ss.know[r])
    /\ (ss.hit[r]..(ss.exp[r] - 1)) \cap (AllocPipePos(pipe, r) \cup AllocAnsPos(cqq, r)) = {}
    \* Pool position contents for `r`.
    /\ \A i \in Pos :
          CASE i \in ss.know[r] ->
                 IF i < ss.hit[r] THEN pp.pos[r][i] = KeyAt(r, i) ELSE pp.pos[r][i] = Priv
            [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
            [] i \in PinAnsPos(cqq, r) -> i < Prompt[r] /\ pp.pos[r][i] = KeyAt(r, i)
            [] OTHER -> pp.pos[r][i] = None

ReqRunInv(ss, pp, xx, pipe, cqq, r) ==
    /\ ~ss.det[r]
    /\ ss.shr[r] <= ss.comp[r] /\ ss.comp[r] <= Total[r]
    /\ ss.shr[r] <= Prompt[r]
    /\ ss.asked[r] <= Total[r]
    /\ ~\E q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer : q.t = "detach" /\ q.r = r
    /\ ~\E c \in Elems(cqq) : c.q.t = "detach" /\ c.q.r = r
    /\ ~\E q \in Elems(pipe) : q.t = "pin" /\ q.r = r
    /\ ~\E c \in Elems(cqq) : c.t = "pinned" /\ c.q.r = r
    /\ \A q \in Elems(xx.stamping) \cup Elems(pipe) \cup pp.defer :
          q.t = "commit" /\ q.r = r => q.at < ss.shr[r]
    \* `know[r]` is a contiguous prefix `0..(End(ss, r) - 1)` covering `0..(comp[r] - 1)`.
    /\ ss.know[r] = 0..(End(ss, r) - 1)
    /\ ss.comp[r] <= End(ss, r) /\ End(ss, r) <= ss.asked[r]
    \* At most one `Alloc` in flight across `pipe` and `cqq`.
    /\ CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq, r) <= 1
    /\ (CountAllocPinReq(pipe, r) + CountAllocPinAns(cqq, r) = 0) => End(ss, r) = ss.asked[r]
    /\ \A q \in Elems(pipe) : q.t = "alloc" /\ q.r = r =>
          q.at = End(ss, r) /\ q.n >= 1 /\ q.at + q.n = ss.asked[r]
    /\ \A c \in Elems(cqq) : c.t \in {"allocated", "full"} /\ c.q.r = r =>
          c.q.at = End(ss, r) /\ c.q.n >= 1 /\ c.q.at + c.q.n = ss.asked[r]
    \* Pool position contents for `r`.
    /\ \A i \in Pos :
          CASE i \in ss.know[r] ->
                 IF i < ss.shr[r]
                 THEN pp.pos[r][i] \in {Priv} \cup (IF i < Prompt[r] THEN {KeyAt(r, i)} ELSE {})
                 ELSE pp.pos[r][i] = Priv
            [] i \in AllocAnsPos(cqq, r) -> pp.pos[r][i] = Priv
            [] OTHER -> pp.pos[r][i] = None

OwnerInvAt(ss, pp, xx, sqq, cqq) ==
    LET pipe == sqq \o ss.held IN
    /\ xx.table = ss.know
    /\ \A r \in Req : ss.infl[r] <=> r \in xx.batch
    /\ \A r \in xx.batch :
          /\ ss.st[r] \in {"run", "drop"}
          /\ ss.comp[r] >= 1
          /\ (ss.comp[r] - 1) \in ss.know[r]
          /\ (ss.comp[r] - 1) >= ss.shr[r]
    /\ (xx.finished => xx.batch # {} /\ xx.done = xx.launched)
    /\ (~xx.finished /\ xx.batch # {} => xx.done < xx.launched)
    /\ \A r \in Req :
          /\ PipeAllocValid(pp, pipe, r)
          /\ CommitUnique(pp, xx, pipe, r)
          /\ (ss.st[r] \in {"wait", "done"} => ReqIdleInv(ss, pp, xx, pipe, cqq, r))
          /\ (ss.st[r] = "adm" => ReqAdmInv(ss, pp, xx, pipe, cqq, r))
          /\ (ss.st[r] \in {"run", "drop"} => ReqRunInv(ss, pp, xx, pipe, cqq, r))

-----------------------------------------------------------------------------
(* 6. Stale capacity & Victims pipeline invariant (S3 `NoFullLoop`).       *)

FreshAt(ss, hh, r) ==
    ss.st[r] \in {"run", "drop"} /\ hh.fullAt[r] = hh.env + 1

AnsDropsKey(c, k) ==
    \/ (c.t = "allocated" /\ k \in c.ev)
    \/ (c.t = "evicted" /\ k \in c.keys)
    \/ (c.t = "listing" /\ k \notin c.keys)

StaleInvAt(ss, pp, sqq, cqq, hh) ==
    LET pipe == sqq \o ss.held IN
    \* Victims pipeline exact alignment.
    /\ LastDoneVictims(ss.vLive, cqq) = pp.inst
    /\ LastVictims(pp.inst, pipe) = ss.vInst
    /\ \A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys)
    /\ \A i \in 2..Len(ss.held) : ss.held[i].t # "victims"
    /\ \A c \in Elems(cqq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys)
    \* `vOrd` / `vPin` / `PinReq` / `pp.pins` alignment.
    /\ Elems(ss.vOrd) \subseteq ss.vC
    /\ \A k \in Keys : k \notin pp.cached => pp.pins[k] = {}
    /\ \A k \in Elems(ss.vOrd) : \A r \in ss.vPin[k] : r \in pp.pins[k]
    /\ \A q \in Elems(pipe) :
          q.t = "pin" => \A j \in 0..(q.n - 1) :
             q.r \in ss.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(ss.vOrd)
    /\ \A c \in Elems(cqq) :
          c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
             c.q.r \in ss.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(ss.vOrd)
    /\ \A r \in Req : ss.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin ss.vPin[k]
    /\ \A r \in Req, i \in Pos : pp.pos[r][i] \in Keys => r \in pp.pins[pp.pos[r][i]]
    /\ \A c \in Elems(cqq) :
          c.t = "committed" /\ ss.st[c.q.r] \in {"run", "drop"} => c.q.r \in pp.pins[c.q.k]
    \* `fullAt` bounds and `stale` persistence.
    /\ \A r \in Req : hh.fullAt[r] <= hh.env + 1
    /\ (\E r \in Req : hh.fullAt[r] > 0) => ss.stale
    /\ \A r \in Req : ss.st[r] = "adm" /\ ss.exp[r] \in ss.know[r] => hh.fullAt[r] = 0
    \* No `full` completion in `cq` for a request whose `fullAt` is already `env + 1`.
    /\ \A c \in Elems(cqq) : c.t = "full" => ~FreshAt(ss, hh, c.q.r)
    \* Capacity guarantee for every `Alloc` of a `FreshAt` request in `pipe`:
    \* the prefix of `Alloc`s up to it fits inside `pp.free + |H \cap Evictable(pp)|`,
    \* where `H` is the head installed by the time that `Alloc` runs.
    /\ \A idx \in 1..Len(pipe) :
          pipe[idx].t = "alloc" /\ FreshAt(ss, hh, pipe[idx].r) =>
             LET H == LastVictims(pp.inst, SubSeq(pipe, 1, idx - 1)) IN
             /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                <= pp.free + Cardinality(Elems(H) \cap Evictable(pp))
             /\ \A j \in 1..(idx - 1) :
                   pipe[j].t = "pin" =>
                      \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
             /\ (idx > Len(sqq) =>
                    /\ H = ss.vOrd
                    /\ \A j \in 1..Len(cqq), k \in pp.cached :
                          AnsDropsKey(cqq[j], k) =>
                             \E j2 \in (j + 1)..Len(cqq) :
                                /\ cqq[j2].t = "committed"
                                /\ cqq[j2].q.k = k
                                /\ (k \in Evictable(pp) => ss.st[cqq[j2].q.r] \in {"wait", "done"}))

-----------------------------------------------------------------------------
(* Complete inductive invariant of `KvScheduler`.                          *)

SchedIndInvAt(ss, pp, xx, sqq, cqq, hh) ==
    /\ SchedTypeInvAt(ss, pp, xx, sqq, cqq, hh)
    /\ StampInvAt(ss, pp, xx, sqq)
    /\ ObsInvAt(ss, hh)
    /\ OutInvAt(ss, pp, sqq, cqq)
    /\ StoreInvAt(ss, pp, sqq, cqq, hh)
    /\ OwnerInvAt(ss, pp, xx, sqq, cqq)
    /\ StaleInvAt(ss, pp, sqq, cqq, hh)

SchedIndInv == SchedIndInvAt(s, p, x, sq, cq, h)
=============================================================================
