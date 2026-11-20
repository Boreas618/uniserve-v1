---------------------------- MODULE SchedStepEnv ----------------------------
(***************************************************************************)
(* Inductive preservation of `SchedIndInv` by `PickRefused`, `Finish`,     *)
(* `Stamp`, and `Environment` (`OtherCache`, `OtherPin`, `OtherUnpin`,     *)
(* `OtherEvict`, `OtherTake`, `OtherGive`, `HostEvict`).                   *)
(***************************************************************************)
EXTENDS SchedBase

THEOREM PickRefusedStep == SchedIndInv /\ PickRefused => SchedIndInv'
  <1> SUFFICES ASSUME SchedIndInv, PickRefused PROVE SchedIndInv' OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes, PickRefused
  <1>0. /\ SchedTypeInvAt(s, p, x, sq, cq, h)
        /\ StampInvAt(s, p, x, sq)
        /\ ObsInvAt(s, h)
        /\ OutInvAt(s, p, sq, cq)
        /\ StoreInvAt(s, p, sq, cq, h)
        /\ OwnerInvAt(s, p, x, sq, cq)
        /\ StaleInvAt(s, p, sq, cq, h)
    BY DEF SchedIndInv, SchedIndInvAt
  <1>u. p' = p /\ x' = x /\ sq' = sq /\ cq' = cq OBVIOUS
  <1>s1. s'.st = s.st /\ s'.comp = s.comp /\ s'.asked = s.asked /\ s'.exp = s.exp
         /\ s'.hit = s.hit /\ s'.shr = s.shr /\ s'.know = s.know
    BY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>s2. s'.infl = s.infl /\ s'.short = s.short /\ s'.pend = s.pend
         /\ s'.adm = s.adm /\ s'.det = s.det
    BY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>s3. s'.vC = s.vC /\ s'.vPin = s.vPin /\ s'.vOrd = s.vOrd /\ s'.vInst = s.vInst
         /\ s'.vLive = s.vLive /\ s'.vH = s.vH /\ s'.refused = s.refused /\ s'.stores = s.stores
    BY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>s4. s'.wA = s.wA /\ s'.wE = s.wE /\ s'.wH = s.wH
         /\ s'.avail = s.avail /\ s'.seen = s.seen /\ s'.stale = s.stale
    BY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>s5. s'.held = s.held /\ s'.out = s.out /\ s'.preempts = s.preempts
         /\ s'.sched = "arrival" /\ s'.idle = [r \in Req |-> 0]
    BY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>h1. h'.ready = h.ready /\ h'.formed = h.formed /\ h'.answered = h.answered
         /\ h'.defect = h.defect /\ h'.loop = h.loop /\ h'.storeLoop = h.storeLoop
         /\ h'.spin = h.spin /\ h'.fault = "refused"
    BY <1>0 DEF SchedTypeInvAt, HistFlagType, HistFlagShape
  <1>h2. h'.env = h.env /\ h'.fullAt = h.fullAt /\ h'.staleFulls = h.staleFulls
         /\ h'.storeAt = h.storeAt /\ h'.shortPins = h.shortPins /\ h'.lists = h.lists
         /\ h'.duplicates = h.duplicates /\ h'.fulls = h.fulls
    BY <1>0 DEF SchedTypeInvAt, HistStatType, HistStatShape
  <1>1. SchedTypeInvAt(s', p', x', sq', cq', h')
    <2>1. SchedPosType(s') BY <1>0, <1>s1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>2. SchedRunType(s') BY <1>0, <1>s2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>3. SchedCacheType(s') BY <1>0, <1>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>4. SchedCapType(s') BY <1>0, <1>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>5. SchedCtrlType(s') BY <1>0, <1>s5 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>6. PoolType(p') /\ ExecType(x') BY <1>0 DEF SchedTypeInvAt
    <2>7. HistFlagType(h') BY <1>0, <1>h1 DEF SchedTypeInvAt, HistFlagType, HistFlagShape
    <2>8. HistStatType(h') BY <1>0, <1>h2 DEF SchedTypeInvAt, HistStatType, HistStatShape
    <2>9. QueueType(s', p', x', sq', cq') BY <1>0, <1>s5 DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9 DEF SchedTypeInvAt
  <1>2. StampInvAt(s', p', x', sq')
    BY ONLY <1>0, <1>u, <1>s5 DEF StampInvAt
  <1>3. ObsInvAt(s', h')
    <2>1. s'.seen = s.seen /\ s'.wA = s.wA /\ s'.stale = s.stale /\ s'.sched = "arrival" /\ h'.fulls = h.fulls
      BY ONLY <1>s4, <1>s5, <1>h2
    <2> QED BY ONLY <1>0, <1>h1, <2>1 DEF ObsInvAt
  <1>4. OutInvAt(s', p', sq', cq')
    BY ONLY <1>0, <1>u, <1>s5 DEF OutInvAt
  <1>5. StoreInvAt(s', p', sq', cq', h')
    <2>1. s'.stores = s.stores /\ s'.refused = s.refused /\ s'.held = s.held /\ h'.storeAt = h.storeAt
      BY ONLY <1>s3, <1>s5, <1>h2
    <2> QED BY ONLY <1>0, <1>u, <2>1 DEF StoreInvAt
  <1>6. OwnerInvAt(s', p', x', sq', cq')
    <2>0. s'.held = s.held BY ONLY <1>s5
    <2>1. \A r \in Req : End(s', r) = End(s, r) BY ONLY <1>s1, EndCong
    <2>2. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>u, <1>s1, <1>s2, <2>0 DEF ReqIdleInv
    <2>3. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] = "adm" => ReqAdmInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>u, <1>s1, <1>s2, <2>0 DEF ReqAdmInv
    <2>4. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>u, <1>s1, <1>s2, <2>0, <2>1 DEF ReqRunInv
    <2> QED BY ONLY <1>0, <1>u, <1>s1, <1>s2, <2>0, <2>2, <2>3, <2>4, Zenon DEF OwnerInvAt
  <1>7. StaleInvAt(s', p', sq', cq', h')
    <2>1. /\ LastDoneVictims(s'.vLive, cq') = p'.inst
          /\ LastVictims(p'.inst, sq' \o s'.held) = s'.vInst
          /\ (\A q \in Elems(sq' \o s'.held) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
          /\ (\A c \in Elems(cq') : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
          /\ Elems(s'.vOrd) \subseteq s'.vC
          /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
          /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
      <3>0. /\ LastDoneVictims(s.vLive, cq) = p.inst
            /\ LastVictims(p.inst, sq \o s.held) = s.vInst
            /\ (\A q \in Elems(sq \o s.held) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
            /\ (\A c \in Elems(cq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
            /\ Elems(s.vOrd) \subseteq s.vC
            /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
            /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3>1. s'.vLive = s.vLive /\ s'.vInst = s.vInst /\ s'.vOrd = s.vOrd /\ s'.vC = s.vC
            /\ s'.vPin = s.vPin /\ s'.held = s.held
        BY ONLY <1>s3, <1>s5
      <3> QED BY ONLY <3>0, <3>1, <1>u
    <2>2. /\ (\A q \in Elems(sq' \o s'.held) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s'.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s'.vOrd))
          /\ (\A c \in Elems(cq') :
                c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                   c.q.r \in s'.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s'.vOrd))
          /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
          /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
          /\ (\A c \in Elems(cq') :
                c.t = "committed" /\ s'.st[c.q.r] \in {"run", "drop"} => c.q.r \in p'.pins[c.q.k])
          /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
          /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
          /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
      <3>0. /\ (\A q \in Elems(sq \o s.held) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s.vOrd))
            /\ (\A c \in Elems(cq) :
                  c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                     c.q.r \in s.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s.vOrd))
            /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
            /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
            /\ (\A c \in Elems(cq) :
                  c.t = "committed" /\ s.st[c.q.r] \in {"run", "drop"} => c.q.r \in p.pins[c.q.k])
            /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
            /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
            /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3>1. s'.vOrd = s.vOrd /\ s'.vPin = s.vPin /\ s'.st = s.st /\ s'.exp = s.exp
            /\ s'.know = s.know /\ s'.stale = s.stale /\ s'.held = s.held
            /\ h'.fullAt = h.fullAt /\ h'.env = h.env
        BY ONLY <1>s1, <1>s3, <1>s4, <1>s5, <1>h2, Zenon
      <3> QED BY ONLY <3>0, <3>1, <1>u
    <2>3. /\ (\A c \in Elems(cq') : c.t = "full" => ~FreshAt(s', h', c.q.r))
          /\ (\A idx \in 1..Len(sq' \o s'.held) :
                (sq' \o s'.held)[idx].t = "alloc" /\ FreshAt(s', h', (sq' \o s'.held)[idx].r) =>
                   LET H == LastVictims(p'.inst, SubSeq(sq' \o s'.held, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(sq' \o s'.held, 1, idx), AllocN)
                      <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                   /\ \A j \in 1..(idx - 1) :
                         (sq' \o s'.held)[j].t = "pin" =>
                            \A m \in 0..((sq' \o s'.held)[j].n - 1) : KeyAt((sq' \o s'.held)[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq') =>
                          /\ H = s'.vOrd
                          /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                AnsDropsKey(cq'[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq') :
                                      /\ cq'[j2].t = "committed"
                                      /\ cq'[j2].q.k = k
                                      /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})))
      <3>0. /\ (\A c \in Elems(cq) : c.t = "full" => ~FreshAt(s, h, c.q.r))
            /\ (\A idx \in 1..Len(sq \o s.held) :
                  (sq \o s.held)[idx].t = "alloc" /\ FreshAt(s, h, (sq \o s.held)[idx].r) =>
                     LET H == LastVictims(p.inst, SubSeq(sq \o s.held, 1, idx - 1)) IN
                     /\ SumSeq(SubSeq(sq \o s.held, 1, idx), AllocN)
                        <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                     /\ \A j \in 1..(idx - 1) :
                           (sq \o s.held)[j].t = "pin" =>
                              \A m \in 0..((sq \o s.held)[j].n - 1) : KeyAt((sq \o s.held)[j].r, m) \notin Elems(H)
                     /\ (idx > Len(sq) =>
                            /\ H = s.vOrd
                            /\ \A j \in 1..Len(cq), k \in p.cached :
                                  AnsDropsKey(cq[j], k) =>
                                     \E j2 \in (j + 1)..Len(cq) :
                                        /\ cq[j2].t = "committed"
                                        /\ cq[j2].q.k = k
                                        /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"})))
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3>1. s'.st = s.st /\ s'.vOrd = s.vOrd /\ s'.held = s.held /\ h'.fullAt = h.fullAt /\ h'.env = h.env
        BY ONLY <1>s1, <1>s3, <1>s5, <1>h2, Zenon
      <3> QED BY ONLY <3>0, <3>1, <1>u DEF FreshAt
    <2> QED BY ONLY <2>1, <2>2, <2>3, Zenon DEF StaleInvAt
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF SchedIndInv, SchedIndInvAt

THEOREM FinishStep == SchedIndInv /\ Finish => SchedIndInv'
  <1> SUFFICES ASSUME SchedIndInv, Finish PROVE SchedIndInv' OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes, Finish
  <1>0. /\ SchedTypeInvAt(s, p, x, sq, cq, h)
        /\ StampInvAt(s, p, x, sq)
        /\ ObsInvAt(s, h)
        /\ OutInvAt(s, p, sq, cq)
        /\ StoreInvAt(s, p, sq, cq, h)
        /\ OwnerInvAt(s, p, x, sq, cq)
        /\ StaleInvAt(s, p, sq, cq, h)
    BY DEF SchedIndInv, SchedIndInvAt
  <1>u. s' = s /\ p' = p /\ sq' = sq /\ cq' = cq /\ h' = h OBVIOUS
  <1>x. x'.launched = x.launched /\ x'.done = x.launched /\ x'.batch = x.batch
        /\ x'.finished = TRUE /\ x'.table = x.table /\ x'.stamping = x.stamping
    BY <1>0 DEF SchedTypeInvAt, ExecType, ExecShape
  <1>1. SchedTypeInvAt(s', p', x', sq', cq', h')
    <2>1. ExecType(x') BY <1>0, <1>x DEF SchedTypeInvAt, ExecType, ExecShape
    <2>2. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>u, <1>x DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <1>0, <1>u, <2>1, <2>2 DEF SchedTypeInvAt
  <1>2. StampInvAt(s', p', x', sq')
    BY ONLY <1>0, <1>u, <1>x DEF StampInvAt
  <1>3. ObsInvAt(s', h') BY ONLY <1>0, <1>u
  <1>4. OutInvAt(s', p', sq', cq') BY ONLY <1>0, <1>u
  <1>5. StoreInvAt(s', p', sq', cq', h') BY ONLY <1>0, <1>u
  <1>6. OwnerInvAt(s', p', x', sq', cq')
    <2>1. \A r \in Req : CommitUnique(p', x', sq' \o s'.held, r)
      <3>1. \A r \in Req : CommitUnique(p, x, sq \o s.held, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>u, <1>x DEF CommitUnique
    <2>2. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>u, <1>x DEF ReqIdleInv, DetachLoc
    <2>3. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] = "adm" => ReqAdmInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3>2. x'.stamping = x.stamping BY ONLY <1>x
      <3> QED BY ONLY <3>1, <3>2, <1>u DEF ReqAdmInv
    <2>4. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>u, <1>x DEF ReqRunInv
    <2> QED BY ONLY <1>0, <1>u, <1>x, x.batch # {}, <2>1, <2>2, <2>3, <2>4, Zenon DEF OwnerInvAt
  <1>7. StaleInvAt(s', p', sq', cq', h') BY ONLY <1>0, <1>u
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF SchedIndInv, SchedIndInvAt

THEOREM StampStep == SchedIndInv /\ Stamp => SchedIndInv'
  <1> SUFFICES ASSUME SchedIndInv, Stamp PROVE SchedIndInv' OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes, Stamp
  <1> DEFINE q0 == Head(x.stamping)
             q1 == [q0 EXCEPT !.s = x.launched]
             pipe == sq \o s.held
             pipe2 == sq' \o s'.held
  <1>0. /\ SchedTypeInvAt(s, p, x, sq, cq, h)
        /\ StampInvAt(s, p, x, sq)
        /\ ObsInvAt(s, h)
        /\ OutInvAt(s, p, sq, cq)
        /\ StoreInvAt(s, p, sq, cq, h)
        /\ OwnerInvAt(s, p, x, sq, cq)
        /\ StaleInvAt(s, p, sq, cq, h)
    BY DEF SchedIndInv, SchedIndInvAt
  <1>u. p' = p /\ sq' = sq /\ cq' = cq /\ h' = h OBVIOUS
  <1>s1. s'.st = s.st /\ s'.comp = s.comp /\ s'.asked = s.asked /\ s'.exp = s.exp
         /\ s'.hit = s.hit /\ s'.shr = s.shr /\ s'.know = s.know
    BY <1>0 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
  <1>s2. s'.infl = s.infl /\ s'.short = s.short /\ s'.pend = s.pend
         /\ s'.adm = s.adm /\ s'.det = s.det
    BY <1>0 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
  <1>s3. s'.vC = s.vC /\ s'.vPin = s.vPin /\ s'.vOrd = s.vOrd /\ s'.vInst = s.vInst
         /\ s'.vLive = s.vLive /\ s'.vH = s.vH /\ s'.refused = s.refused /\ s'.stores = s.stores
    BY <1>0 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
  <1>s4. s'.wA = s.wA /\ s'.wE = s.wE /\ s'.wH = s.wH
         /\ s'.avail = s.avail /\ s'.seen = s.seen /\ s'.stale = s.stale
    BY <1>0 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
  <1>s5. s'.held = Append(s.held, q1) /\ s'.out = s.out /\ s'.preempts = s.preempts
         /\ s'.sched = s.sched /\ s'.idle = s.idle
    BY <1>0 DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
  <1>x. x'.launched = x.launched /\ x'.done = x.done /\ x'.batch = x.batch
        /\ x'.finished = x.finished /\ x'.table = x.table /\ x'.stamping = Tail(x.stamping)
    BY <1>0 DEF SchedTypeInvAt, ExecType, ExecShape
  <1>a. /\ x.stamping \in Seq(StampedReqSet)
        /\ Len(x.stamping) \in Nat /\ Len(x.stamping) >= 1
        /\ q0 \in StampedReqSet /\ x'.stamping \in Seq(StampedReqSet)
        /\ Len(x'.stamping) = Len(x.stamping) - 1
        /\ \A i \in 1..Len(x'.stamping) : x'.stamping[i] = x.stamping[i + 1]
        /\ q0 = x.stamping[1] /\ q0 \in Elems(x.stamping)
        /\ Elems(x'.stamping) \subseteq Elems(x.stamping)
    <2>1. x.stamping \in Seq(StampedReqSet) /\ x.stamping # <<>>
      BY <1>0 DEF SchedTypeInvAt, ExecType
    <2>2. q0 \in StampedReqSet /\ Tail(x.stamping) \in Seq(StampedReqSet)
          /\ Len(x.stamping) \in Nat /\ Len(x.stamping) >= 1
          /\ Len(Tail(x.stamping)) = Len(x.stamping) - 1
          /\ \A i \in 1..Len(Tail(x.stamping)) : Tail(x.stamping)[i] = x.stamping[i + 1]
          /\ q0 = x.stamping[1]
      BY ONLY <2>1, HeadTailProperties, LenProperties
    <2> QED BY ONLY <1>x, <2>1, <2>2 DEF Elems
  <1>b. /\ q0.t \in {"commit", "detach"}
        /\ q1 \in StampedReqSet /\ q1 \in AllReqs
        /\ q1.t = q0.t /\ q1.r = q0.r /\ q1.min = q0.min /\ q1.s = x.launched
        /\ (q0.t = "commit" => q1.at = q0.at /\ q1.k = q0.k)
        /\ q1.t \in Stamped /\ q1.t # "release"
        /\ q1.s >= q1.min /\ q1.s <= x'.launched
    <2>1. q0.t # "release" BY ONLY <1>0, <1>a DEF SchedTypeInvAt, QueueType
    <2>2. q0 \in CommitReqs \/ q0 \in DetachReqs
      BY ONLY <1>a, <2>1 DEF StampedReqSet, CommitReqs, ReleaseReqs, DetachReqs
    <2>3. x.launched \in Nat BY ONLY <1>0 DEF SchedTypeInvAt, ExecType
    <2>4. q0.min <= x.launched BY ONLY <1>0, <1>a DEF StampInvAt
    <2>5. CASE q0 \in CommitReqs
      BY ONLY <1>x, <2>3, <2>4, <2>5 DEF StampedReqSet, AllReqs, CommitReqs, Stamped
    <2>6. CASE q0 \in DetachReqs
      BY ONLY <1>x, <2>3, <2>4, <2>6 DEF StampedReqSet, AllReqs, DetachReqs, Stamped
    <2> QED BY ONLY <2>2, <2>5, <2>6
  <1>c. /\ s'.held = Append(s.held, q1)
        /\ s'.held \in Seq(AllReqs)
        /\ pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
        /\ pipe2 = Append(pipe, q1)
        /\ Len(pipe) \in Nat /\ Len(pipe2) = Len(pipe) + 1
        /\ (\A i \in 1..Len(pipe) : pipe2[i] = pipe[i])
        /\ pipe2[Len(pipe) + 1] = q1
        /\ Elems(pipe2) = Elems(pipe) \cup {q1}
        /\ Elems(s'.held) = Elems(s.held) \cup {q1}
    <2>1. s.held \in Seq(AllReqs) /\ sq \in Seq(AllReqs) /\ sq' = sq
      BY ONLY <1>0, <1>u DEF SchedTypeInvAt, SchedCtrlType, QueueType
    <2>2a. s'.held \in Seq(AllReqs) BY ONLY <1>b, <1>s5, <2>1, AppendProperties
    <2>2b. pipe \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
      BY ONLY <2>1, <2>2a, ConcatProperties
    <2>2c. Append(pipe, q1) \in Seq(AllReqs)
      BY ONLY <1>b, <2>2b, AppendProperties
    <2>2. pipe \in Seq(AllReqs) /\ s'.held \in Seq(AllReqs) /\ pipe2 \in Seq(AllReqs)
          /\ Append(pipe, q1) \in Seq(AllReqs)
      BY ONLY <2>2a, <2>2b, <2>2c
    <2>3. pipe2 = Append(pipe, q1)
      <3>1. Len(sq) \in Nat /\ Len(s.held) \in Nat BY ONLY <2>1, LenProperties
      <3>2. Len(Append(s.held, q1)) = Len(s.held) + 1
            /\ Len(pipe2) = Len(sq) + Len(s.held) + 1
            /\ Len(Append(pipe, q1)) = Len(sq) + Len(s.held) + 1
        BY ONLY <1>b, <1>s5, <2>1, <2>2, <3>1, ConcatProperties, AppendProperties
      <3>3. \A i \in 1..(Len(sq) + Len(s.held) + 1) : pipe2[i] = Append(pipe, q1)[i]
        <4> SUFFICES ASSUME NEW i \in 1..(Len(sq) + Len(s.held) + 1)
                     PROVE  pipe2[i] = Append(pipe, q1)[i] OBVIOUS
        <4>1. CASE i <= Len(sq)
          BY ONLY <4>1, <1>b, <1>s5, <2>1, <2>2, <3>1, ConcatProperties, AppendProperties
        <4>2. CASE i > Len(sq) /\ i <= Len(sq) + Len(s.held)
          <5>1. i - Len(sq) \in 1..Len(s.held) /\ i - Len(sq) \in 1..Len(Append(s.held, q1))
            BY ONLY <4>2, <3>1, <3>2
          <5>2. pipe2[i] = Append(s.held, q1)[i - Len(sq)]
            BY ONLY <4>2, <1>b, <1>s5, <2>1, <2>2, <3>1, <5>1, ConcatProperties, AppendProperties
          <5>3. Append(s.held, q1)[i - Len(sq)] = s.held[i - Len(sq)]
            BY ONLY <5>1, <1>b, <2>1, AppendProperties
          <5>4. Append(pipe, q1)[i] = pipe[i]
            BY ONLY <4>2, <1>b, <2>1, <2>2, <3>1, ConcatProperties, AppendProperties
          <5>5. pipe[i] = s.held[i - Len(sq)] BY ONLY <4>2, <2>1, <3>1, ConcatProperties
          <5> QED BY ONLY <5>2, <5>3, <5>4, <5>5
        <4>3. CASE i = Len(sq) + Len(s.held) + 1
          <5>1. pipe2[i] = Append(s.held, q1)[Len(s.held) + 1]
            BY ONLY <4>3, <1>b, <1>s5, <2>1, <2>2, <3>1, <3>2, ConcatProperties, AppendProperties
          <5>2. Append(s.held, q1)[Len(s.held) + 1] = q1 BY ONLY <1>b, <2>1, AppendProperties
          <5>3. Append(pipe, q1)[i] = q1
            BY ONLY <4>3, <1>b, <2>1, <2>2, <3>1, <3>2, ConcatProperties, AppendProperties
          <5> QED BY ONLY <5>1, <5>2, <5>3
        <4> QED BY ONLY <4>1, <4>2, <4>3, <3>1
      <3> QED BY ONLY <2>2, <3>2, <3>3, SeqEqual
    <2> QED BY ONLY <1>b, <1>s5, <2>1, <2>2, <2>3, LenProperties, AppendProperties, ElemsAppend
  <1>1. SchedTypeInvAt(s', p', x', sq', cq', h')
    <2>1. SchedPosType(s') BY <1>0, <1>s1 DEF SchedTypeInvAt, SchedPosType, SchedPosShape
    <2>2. SchedRunType(s') BY <1>0, <1>s2 DEF SchedTypeInvAt, SchedRunType, SchedRunShape
    <2>3. SchedCacheType(s') BY <1>0, <1>s3 DEF SchedTypeInvAt, SchedCacheType, SchedCacheShape
    <2>4. SchedCapType(s') BY <1>0, <1>s4 DEF SchedTypeInvAt, SchedCapType, SchedCapShape
    <2>5. SchedCtrlType(s') BY <1>0, <1>s5, <1>c DEF SchedTypeInvAt, SchedCtrlType, SchedCtrlShape
    <2>6. PoolType(p') /\ HistFlagType(h') /\ HistStatType(h') BY ONLY <1>0, <1>u DEF SchedTypeInvAt
    <2>7. ExecType(x') BY <1>0, <1>x, <1>a DEF SchedTypeInvAt, ExecType, ExecShape
    <2>8. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>u, <1>s5, <1>a, <1>b, <1>c DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8 DEF SchedTypeInvAt
  <1>2. StampInvAt(s', p', x', sq')
    BY ONLY <1>0, <1>u, <1>s5, <1>x, <1>a, <1>b, <1>c DEF StampInvAt
  <1>3. ObsInvAt(s', h')
    BY ONLY <1>0, <1>u, <1>s4, <1>s5 DEF ObsInvAt
  <1>4. OutInvAt(s', p', sq', cq')
    BY ONLY <1>0, <1>u, <1>s5 DEF OutInvAt
  <1>5. StoreInvAt(s', p', sq', cq', h')
    <2>1. q1.t # "store" BY ONLY <1>b
    <2> QED BY ONLY <1>0, <1>u, <1>s3, <1>c, <2>1 DEF StoreInvAt
  <1>6. OwnerInvAt(s', p', x', sq', cq')
    <2>1. \A r \in Req : End(s', r) = End(s, r) BY ONLY <1>s1, EndCong
    <2>2. \A r \in Req :
            /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
            /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
            /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
      <3> SUFFICES ASSUME NEW r \in Req PROVE
            /\ AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
            /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
            /\ CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r) OBVIOUS
      <3>1. q1.t \notin {"alloc", "pin"} BY ONLY <1>b
      <3>2. AllocPipePos(pipe2, r) = AllocPipePos(pipe, r)
            /\ PinPipePos(pipe2, r) = PinPipePos(pipe, r)
        <4>1. {j \in 1..Len(pipe2) : pipe2[j].t = "alloc" /\ pipe2[j].r = r}
              = {j \in 1..Len(pipe) : pipe[j].t = "alloc" /\ pipe[j].r = r}
          BY ONLY <1>c, <3>1
        <4>2. {j \in 1..Len(pipe2) : pipe2[j].t = "pin" /\ pipe2[j].r = r}
              = {j \in 1..Len(pipe) : pipe[j].t = "pin" /\ pipe[j].r = r}
          BY ONLY <1>c, <3>1
        <4> QED BY ONLY <1>c, <4>1, <4>2 DEF AllocPipePos, PinPipePos
      <3>3. CountAllocPinReq(pipe2, r) = CountAllocPinReq(pipe, r)
        <4> DEFINE F(y) == IF y.t \in {"alloc", "pin"} /\ y.r = r THEN 1 ELSE 0
        <4>1. SumSeq(Append(pipe, q1), F) = SumSeq(pipe, F) + F(q1)
          <5>0a. pipe \in Seq(AllReqs) BY ONLY <1>c
          <5>0b. q1 \in AllReqs BY ONLY <1>b
          <5>1. HIDE DEF F, pipe, q1
          <5> QED BY ONLY <5>0a, <5>0b, SumSeqAppend, Isa
        <4>2. F(q1) = 0 BY ONLY <3>1 DEF F
        <4>3. SumSeq(pipe, F) \in Nat
          <5>0a. pipe \in Seq(AllReqs) BY ONLY <1>c
          <5>0b. \A y \in AllReqs : F(y) \in Nat BY DEF F
          <5>1. HIDE DEF F, pipe
          <5> QED BY ONLY <5>0a, <5>0b, SumSeqNat, Isa
        <4>4. CountAllocPinReq(pipe2, r) = SumSeq(pipe2, F) /\ CountAllocPinReq(pipe, r) = SumSeq(pipe, F)
          BY ONLY Isa DEF CountAllocPinReq, F
        <4>5. SumSeq(pipe2, F) = SumSeq(pipe, F)
          BY ONLY <1>c, <4>1, <4>2, <4>3, Isa
        <4> QED BY ONLY <4>4, <4>5, Isa
      <3> QED BY ONLY <3>2, <3>3
    <2>3. \A r \in Req : PipeAllocValid(p', pipe2, r)
      <3>0. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"alloc", "pin"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
        BY ONLY <1>b, <1>c
      <3>1. \A r \in Req : PipeAllocValid(p, pipe, r) BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>0, <3>1, <1>u DEF PipeAllocValid, HasReq
    <2>4. \A r \in Req : CommitUnique(p', x', pipe2, r)
      <3> SUFFICES ASSUME NEW r \in Req PROVE CommitUnique(p', x', pipe2, r) OBVIOUS
      <3>1. CommitUnique(p, x, pipe, r) BY ONLY <1>0, r \in Req DEF OwnerInvAt
      <3>2. \A i, j \in 1..Len(x'.stamping) :
              i # j /\ x'.stamping[i].t = "commit" /\ x'.stamping[j].t = "commit"
              /\ x'.stamping[i].r = r /\ x'.stamping[j].r = r =>
                x'.stamping[i].at # x'.stamping[j].at
        BY ONLY <1>a, <3>1 DEF CommitUnique
      <3>3. \A i, j \in 1..Len(pipe2) :
              i # j /\ pipe2[i].t = "commit" /\ pipe2[j].t = "commit"
              /\ pipe2[i].r = r /\ pipe2[j].r = r =>
                pipe2[i].at # pipe2[j].at
        <4> SUFFICES ASSUME NEW i \in 1..Len(pipe2), NEW j \in 1..Len(pipe2), i # j,
                            pipe2[i].t = "commit", pipe2[j].t = "commit",
                            pipe2[i].r = r, pipe2[j].r = r
                     PROVE  pipe2[i].at # pipe2[j].at OBVIOUS
        <4>1. CASE i <= Len(pipe) /\ j <= Len(pipe)
          BY ONLY <4>1, <1>c, <3>1, i \in 1..Len(pipe2), j \in 1..Len(pipe2), i # j,
                  pipe2[i].t = "commit", pipe2[j].t = "commit", pipe2[i].r = r, pipe2[j].r = r
          DEF CommitUnique
        <4>2. CASE i <= Len(pipe) /\ j = Len(pipe) + 1
          <5>1. pipe[i] \in Elems(pipe) /\ pipe2[i] = pipe[i] BY ONLY <4>2, <1>c, i \in 1..Len(pipe2) DEF Elems
          <5>2. pipe2[j] = q1 /\ q0.t = "commit" /\ q0.r = r /\ q1.at = q0.at
            BY ONLY <4>2, <1>b, <1>c, pipe2[j].t = "commit", pipe2[j].r = r
          <5> QED BY ONLY <1>a, <3>1, <5>1, <5>2, pipe2[i].t = "commit", pipe2[i].r = r DEF CommitUnique
        <4>3. CASE j <= Len(pipe) /\ i = Len(pipe) + 1
          <5>1. pipe[j] \in Elems(pipe) /\ pipe2[j] = pipe[j] BY ONLY <4>3, <1>c, j \in 1..Len(pipe2) DEF Elems
          <5>2. pipe2[i] = q1 /\ q0.t = "commit" /\ q0.r = r /\ q1.at = q0.at
            BY ONLY <4>3, <1>b, <1>c, pipe2[i].t = "commit", pipe2[i].r = r
          <5> QED BY ONLY <1>a, <3>1, <5>1, <5>2, pipe2[j].t = "commit", pipe2[j].r = r DEF CommitUnique
        <4> QED BY ONLY <4>1, <4>2, <4>3, <1>c, i \in 1..Len(pipe2), j \in 1..Len(pipe2), i # j
      <3>4. \A q \in Elems(x'.stamping), qb \in Elems(pipe2) \cup p'.defer :
              q.t = "commit" /\ qb.t = "commit" /\ q.r = r /\ qb.r = r => q.at # qb.at
        <4> SUFFICES ASSUME NEW q \in Elems(x'.stamping), NEW qb \in Elems(pipe2) \cup p'.defer,
                            q.t = "commit", qb.t = "commit", q.r = r, qb.r = r
                     PROVE  q.at # qb.at OBVIOUS
        <4>1. CASE qb \in Elems(pipe) \cup p.defer
          BY ONLY <4>1, <1>a, <3>1, q \in Elems(x'.stamping), q.t = "commit", qb.t = "commit", q.r = r, qb.r = r
          DEF CommitUnique
        <4>2. CASE qb = q1
          <5>1. PICK idx \in 1..Len(x'.stamping) : x'.stamping[idx] = q BY ONLY q \in Elems(x'.stamping) DEF Elems
          <5>2. idx + 1 \in 1..Len(x.stamping) /\ idx + 1 # 1 /\ x.stamping[idx + 1] = q
            BY ONLY <5>1, <1>a
          <5> QED BY ONLY <5>2, <4>2, <1>a, <1>b, <3>1, q.t = "commit", qb.t = "commit", q.r = r, qb.r = r
                  DEF CommitUnique
        <4> QED BY ONLY <4>1, <4>2, <1>u, <1>c, qb \in Elems(pipe2) \cup p'.defer
      <3>5. \A q \in Elems(pipe2), qb \in p'.defer :
              q.t = "commit" /\ qb.t = "commit" /\ q.r = r /\ qb.r = r => q.at # qb.at
        BY ONLY <1>u, <1>a, <1>b, <1>c, <3>1 DEF CommitUnique
      <3>6. \A q \in Elems(x'.stamping) \cup Elems(pipe2) \cup p'.defer :
              q.t = "commit" /\ q.r = r => q.at < Prompt[r] /\ q.k = KeyAt(r, q.at)
        BY ONLY <1>u, <1>a, <1>b, <1>c, <3>1 DEF CommitUnique
      <3> QED BY ONLY <1>u, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6 DEF CommitUnique
    <2>5. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', pipe2, cq', r)
      <3> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"wait", "done"}
                   PROVE  ReqIdleInv(s', p', x', pipe2, cq', r) OBVIOUS
      <3>1. ReqIdleInv(s, p, x, pipe, cq, r) BY ONLY <1>0, <1>s1, r \in Req, s'.st[r] \in {"wait", "done"} DEF OwnerInvAt
      <3>2. CASE ~s.det[r]
        <4>0. ~\E q \in Elems(x.stamping) : HasReq(q, r) BY ONLY <3>1, <3>2 DEF ReqIdleInv
        <4>1. ~HasReq(q0, r) /\ ~HasReq(q1, r)
          BY ONLY <4>0, <1>a, <1>b DEF HasReq
        <4> QED BY ONLY <3>1, <3>2, <4>1, <1>u, <1>a, <1>c, <1>s1, <1>s2 DEF ReqIdleInv
      <3>3. CASE s.det[r]
        <4>1. DetachLoc(p, x, pipe, cq, r) BY ONLY <3>1, <3>3 DEF ReqIdleInv
        <4>2. DetachLoc(p', x', pipe2, cq', r)
          <5>1. CASE \E d \in 1..Len(x.stamping) :
                       /\ x.stamping[d].t = "detach" /\ x.stamping[d].r = r
                       /\ ~\E j \in 1..Len(x.stamping) : j # d /\ x.stamping[j].t = "detach" /\ x.stamping[j].r = r
                       /\ ~\E j \in (d + 1)..Len(x.stamping) : HasReq(x.stamping[j], r)
                       /\ ~\E q \in Elems(pipe) \cup p.defer : q.t = "detach" /\ q.r = r
                       /\ ~\E c \in Elems(cq) : c.q.t = "detach" /\ c.q.r = r
            <6>1. PICK d \in 1..Len(x.stamping) :
                       /\ x.stamping[d].t = "detach" /\ x.stamping[d].r = r
                       /\ ~\E j \in 1..Len(x.stamping) : j # d /\ x.stamping[j].t = "detach" /\ x.stamping[j].r = r
                       /\ ~\E j \in (d + 1)..Len(x.stamping) : HasReq(x.stamping[j], r)
                       /\ ~\E q \in Elems(pipe) \cup p.defer : q.t = "detach" /\ q.r = r
                       /\ ~\E c \in Elems(cq) : c.q.t = "detach" /\ c.q.r = r
              BY ONLY <5>1
            <6>2. CASE d = 1
              <7>1. q1.t = "detach" /\ q1.r = r /\ q1.s = x.launched BY ONLY <6>1, <6>2, <1>a, <1>b
              <7>2. ~\E q \in Elems(x'.stamping) : HasReq(q, r)
                <8> SUFFICES ASSUME NEW q \in Elems(x'.stamping), HasReq(q, r) PROVE FALSE OBVIOUS
                <8>1. PICK j \in 1..Len(x'.stamping) : x'.stamping[j] = q BY ONLY q \in Elems(x'.stamping) DEF Elems
                <8>2. j + 1 \in 2..Len(x.stamping) /\ x.stamping[j + 1] = q BY ONLY <8>1, <1>a
                <8> QED BY ONLY <6>1, <6>2, <8>2, HasReq(q, r)
              <7>3. \A j \in 1..Len(pipe) : pipe2[j].t = "commit" /\ pipe2[j].r = r => pipe2[j].s <= q1.s
                <8> SUFFICES ASSUME NEW j \in 1..Len(pipe), pipe2[j].t = "commit", pipe2[j].r = r
                             PROVE  pipe2[j].s <= q1.s OBVIOUS
                <8>0. sq \in Seq(AllReqs) /\ s.held \in Seq(AllReqs)
                  BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
                <8>1. pipe[j] \in Elems(pipe) BY ONLY <1>c, j \in 1..Len(pipe) DEF Elems
                <8>1b. pipe[j] \in Elems(sq) \cup Elems(s.held) BY ONLY <8>0, <8>1, ElemsConcat
                <8>2. pipe[j].t \in Stamped BY ONLY <1>c, j \in 1..Len(pipe), pipe2[j].t = "commit" DEF Stamped
                <8> QED BY ONLY <1>0, <1>c, <7>1, <8>1b, <8>2, j \in 1..Len(pipe) DEF StampInvAt
              <7>4. \A q \in p'.defer : q.t = "commit" /\ q.r = r => q.s <= q1.s
                BY ONLY <1>0, <1>u, <7>1 DEF StampInvAt, Stamped
              <7>5. LET d2 == Len(pipe) + 1 IN
                    /\ d2 \in 1..Len(pipe2)
                    /\ pipe2[d2].t = "detach" /\ pipe2[d2].r = r
                    /\ ~\E q \in Elems(x'.stamping) : HasReq(q, r)
                    /\ ~\E j \in 1..Len(pipe2) : j # d2 /\ pipe2[j].t = "detach" /\ pipe2[j].r = r
                    /\ ~\E j \in (d2 + 1)..Len(pipe2) : HasReq(pipe2[j], r)
                    /\ ~\E q \in p'.defer : q.t = "detach" /\ q.r = r
                    /\ ~\E c \in Elems(cq') : c.q.t = "detach" /\ c.q.r = r
                    /\ \A j \in 1..(d2 - 1) : pipe2[j].t = "commit" /\ pipe2[j].r = r => pipe2[j].s <= pipe2[d2].s
                    /\ \A q \in p'.defer : q.t = "commit" /\ q.r = r => q.s <= pipe2[d2].s
                BY ONLY <1>u, <1>c, <6>1, <7>1, <7>2, <7>3, <7>4 DEF Elems
              <7> QED BY ONLY <7>5 DEF DetachLoc
            <6>3. CASE d > 1
              <7>1. ~(q0.t = "detach" /\ q0.r = r) /\ ~(q1.t = "detach" /\ q1.r = r)
                BY ONLY <6>1, <6>3, <1>a, <1>b
              <7>2. LET d2 == d - 1 IN
                    /\ d2 \in 1..Len(x'.stamping)
                    /\ x'.stamping[d2].t = "detach" /\ x'.stamping[d2].r = r
                    /\ ~\E j \in 1..Len(x'.stamping) : j # d2 /\ x'.stamping[j].t = "detach" /\ x'.stamping[j].r = r
                    /\ ~\E j \in (d2 + 1)..Len(x'.stamping) : HasReq(x'.stamping[j], r)
                    /\ ~\E q \in Elems(pipe2) \cup p'.defer : q.t = "detach" /\ q.r = r
                    /\ ~\E c \in Elems(cq') : c.q.t = "detach" /\ c.q.r = r
                BY ONLY <1>u, <6>1, <6>3, <7>1, <1>a, <1>c
              <7> QED BY ONLY <7>2 DEF DetachLoc
            <6> QED BY ONLY <6>1, <6>2, <6>3
          <5>2. CASE ~(\E d \in 1..Len(x.stamping) :
                       /\ x.stamping[d].t = "detach" /\ x.stamping[d].r = r
                       /\ ~\E j \in 1..Len(x.stamping) : j # d /\ x.stamping[j].t = "detach" /\ x.stamping[j].r = r
                       /\ ~\E j \in (d + 1)..Len(x.stamping) : HasReq(x.stamping[j], r)
                       /\ ~\E q \in Elems(pipe) \cup p.defer : q.t = "detach" /\ q.r = r
                       /\ ~\E c \in Elems(cq) : c.q.t = "detach" /\ c.q.r = r)
            <6>1. ~\E q \in Elems(x.stamping) : HasReq(q, r)
              BY ONLY <4>1, <5>2 DEF DetachLoc
            <6>2. ~HasReq(q0, r) /\ ~HasReq(q1, r)
              BY ONLY <6>1, <1>a, <1>b DEF HasReq
            <6>3. ~(q1.t = "detach" /\ q1.r = r) /\ ~(q1.t = "commit" /\ q1.r = r)
              BY ONLY <6>2 DEF HasReq
            <6> QED BY ONLY <1>u, <4>1, <5>2, <6>1, <6>2, <6>3, <1>a, <1>c DEF DetachLoc
          <5> QED BY ONLY <5>1, <5>2
        <4>3. s'.comp[r] = s.comp[r] /\ s'.asked[r] = s.asked[r] /\ s'.exp[r] = s.exp[r]
              /\ s'.hit[r] = s.hit[r] /\ s'.shr[r] = s.shr[r] /\ s'.know[r] = s.know[r]
              /\ s'.infl[r] = s.infl[r] /\ s'.pend[r] = s.pend[r] /\ s'.det[r] = s.det[r]
          BY ONLY <1>s1, <1>s2
        <4> QED BY ONLY <3>1, <3>3, <4>2, <4>3, <1>u, <1>b, <1>c DEF ReqIdleInv
      <3> QED BY ONLY <3>2, <3>3
    <2>6. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', pipe2, cq', r)
      <3> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                   PROVE  ReqAdmInv(s', p', x', pipe2, cq', r) OBVIOUS
      <3>1. ReqAdmInv(s, p, x, pipe, cq, r) BY ONLY <1>0, <1>s1, r \in Req, s'.st[r] = "adm" DEF OwnerInvAt
      <3>2. ~(q0.t \in {"detach", "commit"} /\ q0.r = r)
        BY ONLY <3>1, <1>a DEF ReqAdmInv
      <3>3. ~(q1.t \in {"detach", "commit"} /\ q1.r = r) /\ q1.t \notin {"alloc", "pin"}
        BY ONLY <3>2, <1>b
      <3>3b. \A i \in 1..Len(pipe2) : pipe2[i].t \in {"alloc", "pin"} => i \in 1..Len(pipe) /\ pipe2[i] = pipe[i]
        BY ONLY <3>3, <1>c
      <3>3c. Elems(pipe2) = Elems(pipe) \cup {q1} /\ Elems(x'.stamping) \subseteq Elems(x.stamping)
        BY ONLY <1>a, <1>c
      <3>4. s'.comp[r] = s.comp[r] /\ s'.asked[r] = s.asked[r] /\ s'.exp[r] = s.exp[r]
            /\ s'.hit[r] = s.hit[r] /\ s'.shr[r] = s.shr[r] /\ s'.know[r] = s.know[r]
            /\ s'.det[r] = s.det[r] /\ s'.infl[r] = s.infl[r] /\ s'.pend[r] = s.pend[r]
        BY ONLY <1>s1, <1>s2
      <3> QED BY ONLY <3>1, <3>3, <3>3b, <3>3c, <3>4, <1>u, <2>2, r \in Req DEF ReqAdmInv
    <2>7. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', pipe2, cq', r)
      <3> SUFFICES ASSUME NEW r \in Req, s'.st[r] \in {"run", "drop"}
                   PROVE  ReqRunInv(s', p', x', pipe2, cq', r) OBVIOUS
      <3>1. ReqRunInv(s, p, x, pipe, cq, r) BY ONLY <1>0, <1>s1, r \in Req, s'.st[r] \in {"run", "drop"} DEF OwnerInvAt
      <3>2. ~(q1.t = "detach" /\ q1.r = r) /\ q1.t \notin {"alloc", "pin"}
            /\ (q1.t = "commit" /\ q1.r = r => q1.at < s.shr[r])
        BY ONLY <3>1, <1>a, <1>b DEF ReqRunInv
      <3>3. s'.det[r] = s.det[r] BY ONLY <1>s2
      <3> QED BY ONLY <3>1, <3>2, <3>3, <1>u, <1>a, <1>c, <1>s1, <2>1, <2>2, r \in Req DEF ReqRunInv
    <2> QED BY ONLY <1>0, <1>u, <1>s1, <1>s2, <1>x, <2>3, <2>4, <2>5, <2>6, <2>7 DEF OwnerInvAt
  <1>7. StaleInvAt(s', p', sq', cq', h')
    <2>0. s'.vLive = s.vLive /\ s'.vInst = s.vInst /\ s'.vOrd = s.vOrd /\ s'.vC = s.vC
          /\ s'.vPin = s.vPin /\ s'.st = s.st /\ s'.exp = s.exp /\ s'.know = s.know
          /\ s'.stale = s.stale
      BY ONLY <1>s1, <1>s3, <1>s4, Zenon
    <2>1. q1.t \notin {"victims", "alloc", "pin"}
          /\ \A i \in 2..Len(s'.held) : s'.held[i].t # "victims"
      <3>1. s.held \in Seq(AllReqs) /\ q1 \in AllReqs /\ q1.t \notin {"victims", "alloc", "pin"}
        BY ONLY <1>0, <1>b DEF SchedTypeInvAt, SchedCtrlType
      <3>2. \A i \in 2..Len(s.held) : s.held[i].t # "victims" BY ONLY <1>0, Zenon DEF StaleInvAt
      <3> QED BY ONLY <1>s5, <3>1, <3>2, AppendProperties, LenProperties
    <2>2. LastVictims(p'.inst, pipe2) = s'.vInst
      <3>0. LastVictims(p.inst, pipe) = s.vInst BY ONLY <1>0, Zenon DEF StaleInvAt
      <3>1. LastVictims(p.inst, Append(pipe, q1)) = LastVictims(p.inst, pipe)
        BY ONLY <1>b, <1>c, <2>1, LastVictimsAppend
      <3> QED BY ONLY <3>0, <1>u, <1>c, <2>0, <3>1
    <2>3. \A idx \in 1..Len(pipe2) :
            pipe2[idx].t = "alloc" /\ FreshAt(s', h', pipe2[idx].r) =>
               LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
               /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                  <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
               /\ \A j \in 1..(idx - 1) :
                     pipe2[j].t = "pin" =>
                        \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
               /\ (idx > Len(sq') =>
                      /\ H = s'.vOrd
                      /\ \A j \in 1..Len(cq'), k \in p'.cached :
                            AnsDropsKey(cq'[j], k) =>
                               \E j2 \in (j + 1)..Len(cq') :
                                  /\ cq'[j2].t = "committed"
                                  /\ cq'[j2].q.k = k
                                  /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
      <3>0. \A idx \in 1..Len(pipe) :
              pipe[idx].t = "alloc" /\ FreshAt(s, h, pipe[idx].r) =>
                 LET H == LastVictims(p.inst, SubSeq(pipe, 1, idx - 1)) IN
                 /\ SumSeq(SubSeq(pipe, 1, idx), AllocN)
                    <= p.free + Cardinality(Elems(H) \cap Evictable(p))
                 /\ \A j \in 1..(idx - 1) :
                       pipe[j].t = "pin" =>
                          \A m \in 0..(pipe[j].n - 1) : KeyAt(pipe[j].r, m) \notin Elems(H)
                 /\ (idx > Len(sq) =>
                        /\ H = s.vOrd
                        /\ \A j \in 1..Len(cq), k \in p.cached :
                              AnsDropsKey(cq[j], k) =>
                                 \E j2 \in (j + 1)..Len(cq) :
                                    /\ cq[j2].t = "committed"
                                    /\ cq[j2].q.k = k
                                    /\ (k \in Evictable(p) => s.st[cq[j2].q.r] \in {"wait", "done"}))
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3> SUFFICES ASSUME NEW idx \in 1..Len(pipe2),
                          pipe2[idx].t = "alloc", FreshAt(s', h', pipe2[idx].r)
                   PROVE  LET H == LastVictims(p'.inst, SubSeq(pipe2, 1, idx - 1)) IN
                          /\ SumSeq(SubSeq(pipe2, 1, idx), AllocN)
                             <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                          /\ \A j \in 1..(idx - 1) :
                                pipe2[j].t = "pin" =>
                                   \A m \in 0..(pipe2[j].n - 1) : KeyAt(pipe2[j].r, m) \notin Elems(H)
                          /\ (idx > Len(sq') =>
                                 /\ H = s'.vOrd
                                 /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                       AnsDropsKey(cq'[j], k) =>
                                          \E j2 \in (j + 1)..Len(cq') :
                                             /\ cq'[j2].t = "committed"
                                             /\ cq'[j2].q.k = k
                                             /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"}))
        OBVIOUS
      <3>1. idx \in 1..Len(pipe) /\ pipe[idx] = pipe2[idx] BY ONLY <1>c, <2>1, idx \in 1..Len(pipe2), pipe2[idx].t = "alloc"
      <3>2. SubSeq(pipe2, 1, idx - 1) = SubSeq(pipe, 1, idx - 1)
            /\ SubSeq(pipe2, 1, idx) = SubSeq(pipe, 1, idx)
        <4>1. \A m \in 0..Len(pipe) : SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m)
          <5> SUFFICES ASSUME NEW m \in 0..Len(pipe) PROVE SubSeq(pipe2, 1, m) = SubSeq(pipe, 1, m) OBVIOUS
          <5>1. 1 \in Int /\ m \in Int /\ 1 >= 1 /\ m <= Len(pipe) /\ m <= Len(pipe2) BY ONLY <1>c, m \in 0..Len(pipe)
          <5>2. CASE m = 0 BY ONLY <5>1, <5>2, <1>c, SubSeqProp
          <5>3. CASE m >= 1
            <6>0. 1 <= m /\ m - 1 + 1 = m /\ \A k \in 1..m : 1 + k - 1 = k BY ONLY <5>1, <5>3
            <6>1a. SubSeq(pipe, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe, 1, m)) = m - 1 + 1
                   /\ (\A k \in 1..(m - 1 + 1) : SubSeq(pipe, 1, m)[k] = pipe[1 + k - 1])
              BY ONLY <5>1, <6>0, <1>c, SubSeqProp
            <6>1b. SubSeq(pipe2, 1, m) \in Seq(AllReqs) /\ Len(SubSeq(pipe2, 1, m)) = m - 1 + 1
                   /\ (\A k \in 1..(m - 1 + 1) : SubSeq(pipe2, 1, m)[k] = pipe2[1 + k - 1])
              BY ONLY <5>1, <6>0, <1>c, SubSeqProp
            <6>1. SubSeq(pipe2, 1, m) \in Seq(AllReqs) /\ SubSeq(pipe, 1, m) \in Seq(AllReqs)
                  /\ Len(SubSeq(pipe2, 1, m)) = m /\ Len(SubSeq(pipe, 1, m)) = m
                  /\ (\A k \in 1..m : SubSeq(pipe2, 1, m)[k] = pipe2[k])
                  /\ (\A k \in 1..m : SubSeq(pipe, 1, m)[k] = pipe[k])
              BY ONLY <6>0, <6>1a, <6>1b
            <6> QED BY ONLY <6>1, <1>c, SeqEqual
          <5> QED BY ONLY <5>2, <5>3, m \in 0..Len(pipe)
        <4>2. idx - 1 \in 0..Len(pipe) /\ idx \in 0..Len(pipe) BY ONLY <1>c, <3>1
        <4> QED BY ONLY <4>1, <4>2
      <3>3. \A j \in 1..(idx - 1) : pipe2[j] = pipe[j] BY ONLY <1>c, <3>1
      <3>4. FreshAt(s, h, pipe[idx].r)
        BY ONLY <1>u, <2>0, <3>1, FreshAt(s', h', pipe2[idx].r) DEF FreshAt
      <3> QED BY ONLY <3>0, <1>u, <2>0, <3>1, <3>2, <3>3, <3>4, pipe2[idx].t = "alloc"
    <2>4. /\ (\A q \in Elems(pipe2) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A q \in Elems(pipe2) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s'.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s'.vOrd))
      <3>0. /\ (\A q \in Elems(pipe) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A q \in Elems(pipe) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s.vOrd))
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3> QED BY ONLY <3>0, <1>c, <2>0, <2>1
    <2>5. /\ LastDoneVictims(s'.vLive, cq') = p'.inst
          /\ (\A c \in Elems(cq') : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
          /\ Elems(s'.vOrd) \subseteq s'.vC
          /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
          /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
          /\ (\A c \in Elems(cq') :
                c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                   c.q.r \in s'.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s'.vOrd))
          /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
          /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
          /\ (\A c \in Elems(cq') :
                c.t = "committed" /\ s'.st[c.q.r] \in {"run", "drop"} => c.q.r \in p'.pins[c.q.k])
          /\ (\A r \in Req : h'.fullAt[r] <= h'.env + 1)
          /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
          /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
          /\ (\A c \in Elems(cq') : c.t = "full" => ~FreshAt(s', h', c.q.r))
      <3>0. /\ LastDoneVictims(s.vLive, cq) = p.inst
            /\ (\A c \in Elems(cq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
            /\ Elems(s.vOrd) \subseteq s.vC
            /\ (\A k \in Keys : k \notin p.cached => p.pins[k] = {})
            /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
            /\ (\A c \in Elems(cq) :
                  c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                     c.q.r \in s.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s.vOrd))
            /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
            /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
            /\ (\A c \in Elems(cq) :
                  c.t = "committed" /\ s.st[c.q.r] \in {"run", "drop"} => c.q.r \in p.pins[c.q.k])
            /\ (\A r \in Req : h.fullAt[r] <= h.env + 1)
            /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
            /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
            /\ (\A c \in Elems(cq) : c.t = "full" => ~FreshAt(s, h, c.q.r))
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3> QED BY ONLY <3>0, <1>u, <2>0 DEF FreshAt
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, Zenon DEF StaleInvAt
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF SchedIndInv, SchedIndInvAt

THEOREM EnvironmentStep == SchedIndInv /\ Environment => SchedIndInv'
  <1> SUFFICES ASSUME SchedIndInv, Environment PROVE SchedIndInv' OBVIOUS
  <1> USE SchedAssumptions, ReqProp, MaxTProp, PosProp DEF Design, Sizes
  <1>0. /\ SchedTypeInvAt(s, p, x, sq, cq, h)
        /\ StampInvAt(s, p, x, sq)
        /\ ObsInvAt(s, h)
        /\ OutInvAt(s, p, sq, cq)
        /\ StoreInvAt(s, p, sq, cq, h)
        /\ OwnerInvAt(s, p, x, sq, cq)
        /\ StaleInvAt(s, p, sq, cq, h)
    BY DEF SchedIndInv, SchedIndInvAt
  <1>0p. \A k \in Keys : k \notin p.cached => p.pins[k] = {}
    BY ONLY <1>0, Zenon DEF StaleInvAt
  <1>a. /\ s' = s /\ x' = x /\ sq' = sq /\ cq' = cq
        /\ h' = [h EXCEPT !.env = @ + 1]
        /\ PoolType(p')
        /\ p'.pos = p.pos /\ p'.inst = p.inst /\ p'.defer = p.defer /\ p'.hstores = p.hstores
        /\ p'.hfree >= p.hfree
        /\ \A k \in Keys, r \in Req : r \in p.pins[k] => r \in p'.pins[k]
        /\ \A k \in Keys : k \notin p'.cached => p'.pins[k] = {}
    <2>1. CASE OtherCache
      BY <1>0, <1>0p, <2>1 DEF OtherCache, EnvStep, SchedTypeInvAt, PoolType, PoolShape
    <2>2. CASE OtherPin
      BY <1>0, <1>0p, <2>2 DEF OtherPin, EnvStep, SchedTypeInvAt, PoolType, PoolShape
    <2>3. CASE OtherUnpin
      BY <1>0, <1>0p, <2>3 DEF OtherUnpin, GiveStep, SchedTypeInvAt, PoolType, PoolShape
    <2>4. CASE OtherEvict
      BY <1>0, <1>0p, <2>4 DEF OtherEvict, Evictable, EnvStep, SchedTypeInvAt, PoolType, PoolShape
    <2>5. CASE OtherTake
      BY <1>0, <1>0p, <2>5 DEF OtherTake, EnvStep, SchedTypeInvAt, PoolType, PoolShape
    <2>6. CASE OtherGive
      BY <1>0, <1>0p, <2>6 DEF OtherGive, GiveStep, SchedTypeInvAt, PoolType, PoolShape
    <2>7. CASE HostEvict
      <3>1. PICK k \in p.hcached : EnvStep([p EXCEPT !.hcached = @ \ {k}, !.hfree = @ + 1])
        BY <2>7 DEF HostEvict
      <3>2. IsFiniteSet(p.hcached)
        BY <1>0, FS_Subset DEF SchedTypeInvAt, PoolType
      <3>3. IsFiniteSet(p.hcached \ {k})
            /\ Cardinality(p.hcached \ {k}) = Cardinality(p.hcached) - 1
        BY <3>1, <3>2, FS_RemoveElement
      <3>4. Cardinality(p.hcached) \in Nat /\ Cardinality(p.hcached) >= 1
        <4>1. Cardinality(p.hcached) \in Nat BY <3>2, FS_CardinalityType
        <4>2. p.hcached # {} BY <3>1
        <4>3. Cardinality(p.hcached) # 0 BY <3>2, <4>2, FS_EmptySet
        <4> QED BY <4>1, <4>3
      <3>5. p.hfree + 1 \in 0..HostUnits /\ (p.hfree + 1) + Cardinality(p.hcached \ {k}) = HostUnits
        BY <1>0, <3>3, <3>4 DEF SchedTypeInvAt, PoolType
      <3> QED BY <1>0, <1>0p, <3>1, <3>5 DEF EnvStep, SchedTypeInvAt, PoolType, PoolShape
    <2> QED BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF Environment
  <1>h1. h'.ready = h.ready /\ h'.formed = h.formed /\ h'.answered = h.answered
         /\ h'.defect = h.defect /\ h'.loop = h.loop /\ h'.storeLoop = h.storeLoop
         /\ h'.spin = h.spin /\ h'.fault = h.fault
    BY ONLY <1>0, <1>a DEF SchedTypeInvAt, HistFlagType, HistFlagShape
  <1>h2. h'.env = h.env + 1 /\ h'.fullAt = h.fullAt /\ h'.staleFulls = h.staleFulls
         /\ h'.storeAt = h.storeAt /\ h'.shortPins = h.shortPins /\ h'.lists = h.lists
         /\ h'.duplicates = h.duplicates /\ h'.fulls = h.fulls
    BY ONLY <1>0, <1>a DEF SchedTypeInvAt, HistStatType, HistStatShape
  <1>1. SchedTypeInvAt(s', p', x', sq', cq', h')
    <2>1. HistFlagType(h') BY ONLY <1>0, <1>a, <1>h1 DEF SchedTypeInvAt, HistFlagType, HistFlagShape
    <2>2. HistStatType(h') BY ONLY <1>0, <1>a, <1>h2 DEF SchedTypeInvAt, HistStatType, HistStatShape
    <2>3. QueueType(s', p', x', sq', cq') BY ONLY <1>0, <1>a DEF SchedTypeInvAt, QueueType
    <2> QED BY ONLY <1>0, <1>a, <2>1, <2>2, <2>3 DEF SchedTypeInvAt
  <1>2. StampInvAt(s', p', x', sq')
    BY ONLY <1>0, <1>a DEF StampInvAt
  <1>3. ObsInvAt(s', h')
    <2>1. h'.fulls = h.fulls BY ONLY <1>h2
    <2> QED BY ONLY <1>0, <1>a, <1>h1, <2>1 DEF ObsInvAt
  <1>4. OutInvAt(s', p', sq', cq')
    BY ONLY <1>0, <1>a DEF OutInvAt
  <1>5. StoreInvAt(s', p', sq', cq', h')
    <2>0. s' = s /\ sq' = sq /\ cq' = cq /\ p'.hstores = p.hstores /\ p'.hfree >= p.hfree
          /\ p.hfree \in Nat /\ p'.hfree \in Nat
      BY ONLY <1>0, <1>a DEF SchedTypeInvAt, PoolType
    <2>1. h'.storeAt = h.storeAt BY ONLY <1>h2, Zenon
    <2> QED BY ONLY <1>0, <2>0, <2>1 DEF StoreInvAt
  <1>6. OwnerInvAt(s', p', x', sq', cq')
    <2>1. \A r \in Req : PipeAllocValid(p', sq' \o s'.held, r) /\ CommitUnique(p', x', sq' \o s'.held, r)
      <3>1. \A r \in Req : PipeAllocValid(p, sq \o s.held, r) /\ CommitUnique(p, x, sq \o s.held, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>a DEF PipeAllocValid, CommitUnique
    <2>2. \A r \in Req : s'.st[r] \in {"wait", "done"} => ReqIdleInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] \in {"wait", "done"} => ReqIdleInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>a DEF ReqIdleInv, DetachLoc
    <2>3. \A r \in Req : s'.st[r] = "adm" => ReqAdmInv(s', p', x', sq' \o s'.held, cq', r)
      <3> SUFFICES ASSUME NEW r \in Req, s'.st[r] = "adm"
                   PROVE  ReqAdmInv(s', p', x', sq' \o s'.held, cq', r) OBVIOUS
      <3>1. ReqAdmInv(s, p, x, sq \o s.held, cq, r)
        <4>1. \A r0 \in Req : s.st[r0] = "adm" => ReqAdmInv(s, p, x, sq \o s.held, cq, r0)
          BY ONLY <1>0, Zenon DEF OwnerInvAt
        <4>2. s' = s BY ONLY <1>a
        <4> QED BY ONLY <4>1, <4>2, r \in Req, s'.st[r] = "adm"
      <3>2. s' = s /\ x' = x /\ sq' = sq /\ cq' = cq /\ p'.pos = p.pos /\ p'.defer = p.defer
        BY ONLY <1>a
      <3> QED BY ONLY <3>1, <3>2 DEF ReqAdmInv
    <2>4. \A r \in Req : s'.st[r] \in {"run", "drop"} => ReqRunInv(s', p', x', sq' \o s'.held, cq', r)
      <3>1. \A r \in Req : s.st[r] \in {"run", "drop"} => ReqRunInv(s, p, x, sq \o s.held, cq, r)
        BY ONLY <1>0, Zenon DEF OwnerInvAt
      <3> QED BY ONLY <3>1, <1>a DEF ReqRunInv
    <2> QED BY ONLY <1>0, <1>a, <2>1, <2>2, <2>3, <2>4, Zenon DEF OwnerInvAt
  <1>7. StaleInvAt(s', p', sq', cq', h')
    <2>0. h.env \in Nat /\ h.fullAt \in [Req -> Nat] /\ h'.env = h.env + 1 /\ h'.fullAt = h.fullAt
      BY ONLY <1>0, <1>h2 DEF SchedTypeInvAt, HistStatType
    <2>0b. \A r \in Req : h.fullAt[r] <= h.env + 1 BY ONLY <1>0, Zenon DEF StaleInvAt
    <2>1. \A r \in Req : h'.fullAt[r] <= h'.env + 1 /\ ~FreshAt(s', h', r)
      BY ONLY <2>0, <2>0b DEF FreshAt
    <2>2. /\ (\A k \in Keys : k \notin p'.cached => p'.pins[k] = {})
          /\ (\A k \in Elems(s'.vOrd) : \A r \in s'.vPin[k] : r \in p'.pins[k])
          /\ (\A r \in Req, i \in Pos : p'.pos[r][i] \in Keys => r \in p'.pins[p'.pos[r][i]])
          /\ (\A c \in Elems(cq') :
                c.t = "committed" /\ s'.st[c.q.r] \in {"run", "drop"} => c.q.r \in p'.pins[c.q.k])
      <3>0. /\ (\A k \in Elems(s.vOrd) : \A r \in s.vPin[k] : r \in p.pins[k])
            /\ (\A r \in Req, i \in Pos : p.pos[r][i] \in Keys => r \in p.pins[p.pos[r][i]])
            /\ (\A c \in Elems(cq) :
                  c.t = "committed" /\ s.st[c.q.r] \in {"run", "drop"} => c.q.r \in p.pins[c.q.k])
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3>1. s.vOrd \in Seq(Keys) /\ s.vPin \in [Keys -> SUBSET Req] /\ cq \in Seq(AllAns)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCacheType, QueueType
      <3>2. \A k \in Elems(s.vOrd) : k \in Keys /\ s.vPin[k] \subseteq Req
        BY ONLY <3>1 DEF Elems
      <3>3. \A c \in Elems(cq) : c.t = "committed" => c.q.r \in Req /\ c.q.k \in Keys
        <4>1. \A c \in Elems(cq) : c \in AllAns BY ONLY <3>1 DEF Elems
        <4>2. \A c \in Elems(cq) : c.t = "committed" => c.q \in CommitReqs
          BY ONLY <4>1, AllAnsTag
        <4> QED BY ONLY <4>2 DEF CommitReqs
      <3> QED BY ONLY <3>0, <3>2, <3>3, <1>a
    <2>3. /\ (\A c \in Elems(cq') : c.t = "full" => ~FreshAt(s', h', c.q.r))
          /\ (\A idx \in 1..Len(sq' \o s'.held) :
                (sq' \o s'.held)[idx].t = "alloc" /\ FreshAt(s', h', (sq' \o s'.held)[idx].r) =>
                   LET H == LastVictims(p'.inst, SubSeq(sq' \o s'.held, 1, idx - 1)) IN
                   /\ SumSeq(SubSeq(sq' \o s'.held, 1, idx), AllocN)
                      <= p'.free + Cardinality(Elems(H) \cap Evictable(p'))
                   /\ \A j \in 1..(idx - 1) :
                         (sq' \o s'.held)[j].t = "pin" =>
                            \A m \in 0..((sq' \o s'.held)[j].n - 1) : KeyAt((sq' \o s'.held)[j].r, m) \notin Elems(H)
                   /\ (idx > Len(sq') =>
                          /\ H = s'.vOrd
                          /\ \A j \in 1..Len(cq'), k \in p'.cached :
                                AnsDropsKey(cq'[j], k) =>
                                   \E j2 \in (j + 1)..Len(cq') :
                                      /\ cq'[j2].t = "committed"
                                      /\ cq'[j2].q.k = k
                                      /\ (k \in Evictable(p') => s'.st[cq'[j2].q.r] \in {"wait", "done"})))
      <3>1. sq \in Seq(AllReqs) /\ s.held \in Seq(AllReqs) /\ cq \in Seq(AllAns)
        BY ONLY <1>0 DEF SchedTypeInvAt, SchedCtrlType, QueueType
      <3>2. sq \o s.held \in Seq(AllReqs) BY ONLY <3>1, ConcatProperties
      <3>3. \A c \in Elems(cq) : c.t = "full" => c.q.r \in Req
        <4>1. \A c \in Elems(cq) : c \in AllAns BY ONLY <3>1 DEF Elems
        <4>2. \A c \in Elems(cq) : c.t = "full" => c.q \in AllocReqs BY ONLY <4>1, AllAnsTag
        <4> QED BY ONLY <4>2 DEF AllocReqs
      <3>4. \A idx \in 1..Len(sq \o s.held) : (sq \o s.held)[idx].t = "alloc" => (sq \o s.held)[idx].r \in Req
        <4>1. \A idx \in 1..Len(sq \o s.held) : (sq \o s.held)[idx] \in AllReqs BY ONLY <3>2, ElementOfSeq
        <4>2. \A idx \in 1..Len(sq \o s.held) : (sq \o s.held)[idx].t = "alloc" => (sq \o s.held)[idx] \in AllocReqs
          BY ONLY <4>1, AllReqsTag
        <4> QED BY ONLY <4>2 DEF AllocReqs
      <3> QED BY ONLY <1>a, <2>1, <3>3, <3>4
    <2>4. /\ LastDoneVictims(s'.vLive, cq') = p'.inst
          /\ LastVictims(p'.inst, sq' \o s'.held) = s'.vInst
          /\ (\A q \in Elems(sq' \o s'.held) : q.t = "victims" => DistinctSeq(q.keys))
          /\ (\A i \in 2..Len(s'.held) : s'.held[i].t # "victims")
          /\ (\A c \in Elems(cq') : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
          /\ Elems(s'.vOrd) \subseteq s'.vC
          /\ (\A q \in Elems(sq' \o s'.held) :
                q.t = "pin" => \A j \in 0..(q.n - 1) :
                   q.r \in s'.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s'.vOrd))
          /\ (\A c \in Elems(cq') :
                c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                   c.q.r \in s'.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s'.vOrd))
          /\ (\A r \in Req : s'.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s'.vPin[k])
          /\ ((\E r \in Req : h'.fullAt[r] > 0) => s'.stale)
          /\ (\A r \in Req : s'.st[r] = "adm" /\ s'.exp[r] \in s'.know[r] => h'.fullAt[r] = 0)
      <3>0. /\ LastDoneVictims(s.vLive, cq) = p.inst
            /\ LastVictims(p.inst, sq \o s.held) = s.vInst
            /\ (\A q \in Elems(sq \o s.held) : q.t = "victims" => DistinctSeq(q.keys))
            /\ (\A i \in 2..Len(s.held) : s.held[i].t # "victims")
            /\ (\A c \in Elems(cq) : c.t = "done" /\ c.q.t = "victims" => DistinctSeq(c.q.keys))
            /\ Elems(s.vOrd) \subseteq s.vC
            /\ (\A q \in Elems(sq \o s.held) :
                  q.t = "pin" => \A j \in 0..(q.n - 1) :
                     q.r \in s.vPin[KeyAt(q.r, j)] /\ KeyAt(q.r, j) \notin Elems(s.vOrd))
            /\ (\A c \in Elems(cq) :
                  c.t = "pinned" => \A j \in 0..(c.q.n - 1) :
                     c.q.r \in s.vPin[KeyAt(c.q.r, j)] /\ KeyAt(c.q.r, j) \notin Elems(s.vOrd))
            /\ (\A r \in Req : s.st[r] \in {"wait", "done"} => \A k \in Keys : r \notin s.vPin[k])
            /\ ((\E r \in Req : h.fullAt[r] > 0) => s.stale)
            /\ (\A r \in Req : s.st[r] = "adm" /\ s.exp[r] \in s.know[r] => h.fullAt[r] = 0)
        BY ONLY <1>0, Zenon DEF StaleInvAt
      <3> QED BY ONLY <3>0, <1>a, <2>0
    <2> QED BY ONLY <2>1, <2>2, <2>3, <2>4, Zenon DEF StaleInvAt
  <1> QED BY ONLY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF SchedIndInv, SchedIndInvAt
=============================================================================
