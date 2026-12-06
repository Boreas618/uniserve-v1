---------------------------- MODULE StorageStep3 ----------------------------
(***************************************************************************)
(* The inductive step of IndInv for worker tensor and reservation actions: *)
(* Retain, GetWait, Get, Put, PromoteWait, Promote, ReleaseWrite, Reserve. *)
(***************************************************************************)
EXTENDS StorageProof

USE Assumptions DEF Design, WellFormed

-----------------------------------------------------------------------------
THEOREM StepRetain ==
  ASSUME IndInv, NEW p \in Procs, NEW K \in SUBSET Ids, Retain(p, K)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE r == Retainer(p)
             listed == Visible(p, K)
             tens == [id \in Ids |->
                        IF ~Exists(id) THEN NoTensor
                        ELSE IF id \in listed THEN [ten[id] EXCEPT !.ret = @ \cup {r}]
                        ELSE IF ten[id].ret = {r} THEN NoTensor
                        ELSE [ten[id] EXCEPT !.ret = @ \ {r}]]
  <1>1. /\ Connected(p) /\ Held(p)
        /\ Settle(tens)
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Retain
  <1>2. r \in Deployments \X Scopes \X Epochs /\ r[1] = Dep(p)
    BY <1>0, <1>1, RetainerType DEF Connected
  <1>3. /\ TenType'
        /\ StoType'
        /\ TensorInv'
        /\ \A d0 \in Deployments, g \in Gpus :
              /\ StoragesOf(d0, g)' \subseteq StoragesOf(d0, g)
              /\ \A s \in StoragesOf(d0, g)' : sto'[s].size = sto[s].size
    <2>1. ten' = [id \in Ids |-> ten'[id]]
      BY <1>1 DEF Settle
    <2>2. sto' = [s \in Storages |-> IF sto[s].on /\ (sto[s].st # "retained" \/ \E id \in Ids : ten'[id].on /\ ten'[id].sto = s) THEN sto[s] ELSE NoStorage]
      BY <1>1 DEF Settle
    <2>3. \A id \in Ids :
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r0 \in ret1 : r0[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
      <3> SUFFICES ASSUME NEW id \in Ids PROVE
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r0 \in ret1 : r0[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
        OBVIOUS
      <3>1. CASE ~Exists(id)
        BY <1>1, <3>1 DEF Settle
      <3>2. CASE Exists(id) /\ id \in listed
        <4>1. Reads(p, ten[id])
          BY <3>2, SeesIffReads DEF Visible
        <4>2. ten[id].pub[1] = Dep(p)
          BY <4>1 DEF Reads
        <4>3. (ten[id].ret \cup {r}) \in SUBSET (Deployments \X Scopes \X Epochs) /\ (ten[id].ret \cup {r}) # {}
          BY <1>0, <1>2 DEF TypeInv, TenType, TenRec
        <4>4. \A r0 \in ten[id].ret \cup {r} : r0[1] = ten[id].pub[1]
          BY <1>0, <1>2, <3>2, <4>2 DEF TensorInv, Exists
        <4> QED
          BY <1>1, <3>2, <4>3, <4>4 DEF Settle, Exists
      <3>3. CASE Exists(id) /\ id \notin listed /\ ten[id].ret = {r}
        BY <1>1, <3>3 DEF Settle
      <3>4. CASE Exists(id) /\ id \notin listed /\ ten[id].ret # {r}
        <4>1. ten[id].ret \ {r} # {}
          BY <1>0, <3>4 DEF TensorInv, Exists
        <4>2. (ten[id].ret \ {r}) \in SUBSET (Deployments \X Scopes \X Epochs)
          BY <1>0 DEF TypeInv, TenType, TenRec
        <4>3. \A r0 \in ten[id].ret \ {r} : r0[1] = ten[id].pub[1]
          BY <1>0, <3>4 DEF TensorInv, Exists
        <4> QED
          BY <1>1, <3>4, <4>1, <4>2, <4>3 DEF Settle, Exists
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, SettleSameDep DEF TypeInv
  <1>4. TypeInv'
    BY <1>0, <1>1, <1>3 DEF TypeInv, DepType, HconnType, ProcType, ShotType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>5. QuotaBound' /\ DeviceInv'
    <2>1. \A d0 \in Deployments, g \in Gpus :
            /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
            /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
                          /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
        OBVIOUS
      <3>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
        <4> SUFFICES ASSUME NEW s \in Scopes, NEW e0 \in Epochs, NEW i \in Items
                     PROVE  WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
          OBVIOUS
        <4>1. WorkerRes(d0, s, e0, <<g, i>>, res, lost)' = WorkerRes(d0, s, e0, <<g, i>>, res, lost)
          BY <1>1 DEF WorkerRes, Connected
        <4>2. WorkerRes(d0, s, e0, <<g, i>>, res, lost) \in Nat
          BY <1>0, WorkerResSetProps DEF TypeInv, ResType, LostType, Slots
        <4> QED
          BY <4>1, <4>2
      <3>2. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
      <3>3. \A s \in StoragesOf(d0, g)' : sto'[s].size <= sto[s].size
        <4> SUFFICES ASSUME NEW s \in StoragesOf(d0, g)' PROVE sto'[s].size <= sto[s].size
          OBVIOUS
        <4>1. s \in Storages /\ sto[s].size \in Nat
          BY <1>0 DEF TypeInv, StoType, StoRec, StoragesOf
        <4>2. sto'[s].size = sto[s].size
          BY <1>3
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <1>4, <1>1, <1>3, <3>1, <3>2, <3>3, UsageLe
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <1>0, <1>4, <2>1, <2>20, <1>1, BoundsMonotone DEF IndInv, CoreInv
  <1>6. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepGetWait ==
  ASSUME IndInv, NEW p \in Procs, NEW K \in SUBSET Ids, GetWait(p, K)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv
    BY DEF IndInv, CoreInv
  <1> DEFINE found == Visible(p, K)
  <1>1. /\ shot' = [q \in Procs |-> IF q \in WriteVictims(p, found) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
        /\ UNCHANGED <<sess, dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF GetWait
  <1>2. TypeInv'
    <2>1. ShotType'
      BY <1>0, <1>1 DEF TypeInv, ShotType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv'
    <2> SUFFICES ASSUME NEW q \in Procs
                 PROVE  /\ proc[q].st = "idle" => ~proc[q].alive /\ shot'[q] = "none"
                        /\ proc[q].st # "idle" => proc[q].e \in Epochs
                        /\ shot'[q] = "done" => proc[q].st # "idle" /\ ~proc[q].alive
      BY <1>1 DEF ProcInv
    <2>1. proc[q].st = "idle" => q \notin WriteVictims(p, found)
      BY <1>0 DEF WriteVictims, Visible, TensorInv, Exists
    <2>2. shot'[q] = "done" => shot[q] = "done"
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF ProcInv
  <1>4. TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepGet ==
  ASSUME IndInv, NEW p \in Procs, NEW K \in SUBSET Ids, NEW mode \in {"read", "write", "standby"},
         Get(p, K, mode)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE found == Visible(p, K)
             r == Retainer(p)
  <1>1. /\ Connected(p) /\ Holds(p)
        /\ mode = "write" => WriteVictims(p, found) = {}
        /\ ten' = [id \in Ids |->
                    IF id \notin found THEN ten[id]
                    ELSE [ten[id] EXCEPT
                            !.ret = @ \cup {r},
                            !.writer = IF mode = "write" /\ ten[id].acc = "x" THEN p ELSE @,
                            !.wrote = IF mode = "write" /\ ten[id].acc = "x" THEN @ \cup {p} ELSE @,
                            !.standby = IF mode = "standby" /\ ten[id].acc = "x" /\ ten[id].writer # p
                                        THEN @ \cup {p}
                                        ELSE IF mode = "write" /\ ten[id].acc = "x" THEN @ \ {p} ELSE @]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff, HeldIffHolds, TensorAdmittedIff DEF Get
  <1>2. proc[p].st # "idle" /\ r \in Deployments \X Scopes \X Epochs /\ r[1] = Dep(p)
    BY <1>0, <1>1, RetainerType DEF Connected
  (* Each copy keeps every field but its retainers, writer, standbys and past writers. *)
  <1>7. \A id \in Ids :
          /\ ten'[id].on = ten[id].on
          /\ ten[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].pub = ten[id].pub
                           /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off
                           /\ ten'[id].len = ten[id].len
    <2> SUFFICES ASSUME NEW id \in Ids
                 PROVE  /\ ten'[id].on = ten[id].on
                        /\ ten[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].pub = ten[id].pub
                                         /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off
                                         /\ ten'[id].len = ten[id].len
      OBVIOUS
    <2>1. ten[id] \in TenRec
      BY <1>0 DEF TypeInv, TenType
    <2> QED
      BY <1>1, <2>1 DEF TenRec
  <1>3. TypeInv'
    <2>1. TenType'
      <3> SUFFICES ASSUME NEW id \in Ids PROVE ten'[id] \in TenRec
        BY <1>1 DEF TenType
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <1>1, <1>2, <3>1 DEF TenRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>4. TensorInv'
    <2>0. /\ \A id \in Ids : ten'[id].on =>
               /\ ten'[id].pub[1] \in Deployments
               /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
               /\ sto'[ten'[id].sto].st = "retained" /\ sto'[ten'[id].sto].loc = id[2]
               /\ sto'[ten'[id].sto].dep = ten'[id].pub[1]
               /\ ten'[id].off + ten'[id].len <= sto'[ten'[id].sto].size
               /\ ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
          /\ \A s \in Storages : sto'[s].on =>
               /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
               /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
      BY <1>0, <1>1, <1>7, LayoutKept
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                 PROVE  /\ ten'[id].ret # {}
                        /\ \A r0 \in ten'[id].ret : r0[1] = ten'[id].pub[1]
                        /\ ten'[id].writer # None => proc'[ten'[id].writer].st # "idle"
                        /\ \A q \in ten'[id].standby : proc'[q].st # "idle"
                        /\ \A q \in ten'[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id].writer = q)
      BY <2>0 DEF TensorInv
    <2>1. CASE id \notin found
      BY <1>0, <1>1, <2>1 DEF TensorInv
    <2>2. CASE id \in found
      <3>1. ten[id].on /\ Reads(p, ten[id]) /\ ten[id].pub[1] = Dep(p)
        BY <2>2, SeesIffReads DEF Visible, Exists, Reads
      <3>2. /\ ten'[id].ret = ten[id].ret \cup {r}
            /\ ten'[id].pub = ten[id].pub
            /\ ten'[id].writer = IF mode = "write" /\ ten[id].acc = "x" THEN p ELSE ten[id].writer
            /\ ten'[id].wrote = IF mode = "write" /\ ten[id].acc = "x" THEN ten[id].wrote \cup {p} ELSE ten[id].wrote
            /\ ten'[id].standby \subseteq ten[id].standby \cup {p}
        <4>1. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4> QED
          BY <1>1, <2>2, <4>1 DEF TenRec
      <3>3. \A q \in ten'[id].wrote : proc[q].alive => ten'[id].writer = q
        <4> SUFFICES ASSUME NEW q \in ten'[id].wrote, proc[q].alive PROVE ten'[id].writer = q
          OBVIOUS
        <4>1. CASE mode = "write" /\ ten[id].acc = "x"
          <5>1. CASE q = p
            BY <3>2, <4>1, <5>1
          <5>2. CASE q # p
            <6>1. q \in ten[id].wrote /\ ten[id].writer = q
              BY <1>0, <3>1, <3>2, <4>1, <5>2 DEF TensorInv
            <6>2. q \in Procs /\ q # None
              BY <1>0, <6>1 DEF TypeInv, TenType, TenRec
            <6>3. shot[q] = "done"
              BY <1>1, <2>2, <4>1, <5>2, <6>1, <6>2 DEF WriteVictims
            <6>4. ~proc[q].alive
              BY <1>0, <6>2, <6>3 DEF ProcInv
            <6> QED
              BY <6>4
          <5> QED
            BY <5>1, <5>2
        <4>2. CASE ~(mode = "write" /\ ten[id].acc = "x")
          BY <1>0, <3>1, <3>2, <4>2 DEF TensorInv
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <1>1, <1>2, <3>1, <3>2, <3>3 DEF TensorInv
    <2> QED
      BY <2>1, <2>2
  <1>6. ProcInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>6 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepPut ==
  ASSUME IndInv, NEW p \in Procs, NEW puts \in SUBSET (Keys \X Locs \X Storages \X Nat \X Nat),
         NEW N \in SUBSET Storages, Put(p, puts, N)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == Dep(p)
             r == Retainer(p)
             idOf(pt) == <<pt[1], pt[2]>>
             replacing(pt) == Exists(idOf(pt)) /\ ~Sees(p, ten[idOf(pt)])
             creating(pt) == ~Exists(idOf(pt))
             fits(pt) ==
                 /\ sto[pt[3]].on /\ sto[pt[3]].st = "allocated" /\ sto[pt[3]].holder = p
                 /\ sto[pt[3]].dep = d /\ sto[pt[3]].loc = pt[2]
                 /\ pt[4] + pt[5] <= sto[pt[3]].size
             tens1 == [id \in Ids |->
                        IF \E pt \in puts : idOf(pt) = id
                        THEN LET pt == CHOOSE q \in puts : idOf(q) = id IN
                             IF creating(pt)
                             THEN [on |-> TRUE, acc |-> KeyAccess[pt[1]], ret |-> {r}, pub |-> <<d, proc[p].e>>,
                                   writer |-> IF KeyAccess[pt[1]] = "x" THEN p ELSE None, standby |-> {},
                                   sto |-> pt[3], wrote |-> IF KeyAccess[pt[1]] = "x" THEN {p} ELSE {},
                                   off |-> pt[4], len |-> pt[5]]
                             ELSE IF replacing(pt)
                             THEN [ten[id] EXCEPT !.ret = @ \cup {r}, !.pub = <<d, proc[p].e>>, !.sto = pt[3],
                                                  !.off = pt[4], !.len = pt[5]]
                             ELSE [ten[id] EXCEPT !.ret = @ \cup {r}]
                        ELSE ten[id]]
             named(s) == s \in N \/ \E pt \in puts : pt[3] = s
             lies(s) == \E id \in Ids : tens1[id].on /\ tens1[id].sto = s
  <1>1. /\ Connected(p) /\ Holds(p)
        /\ \A s \in N : sto[s].on /\ sto[s].st = "allocated" /\ sto[s].holder = p /\ sto[s].dep = d
        /\ \A pt \in puts : fits(pt)
        /\ \A pt, q \in puts : idOf(pt) = idOf(q) => pt = q
        /\ \A pt \in puts : Exists(idOf(pt)) => (ten[idOf(pt)].acc = "ro" /\ KeyAccess[pt[1]] = "ro")
        /\ \A pt \in puts : Exists(idOf(pt)) => ten[idOf(pt)].pub[1] = d
        /\ \A pt, q \in puts : (pt # q /\ KeyAccess[pt[1]] = "x") => q[3] # pt[3]
        /\ ten' = tens1
        /\ sto' = [s \in Storages |->
                    IF named(s) /\ lies(s)
                    THEN IF sto[s].on
                         THEN [sto[s] EXCEPT !.st = "retained", !.holder = None]
                         ELSE LET pt == CHOOSE q \in puts : q[3] = s IN
                              [on |-> TRUE, size |-> pt[4] + pt[5], loc |-> pt[2], dep |-> d,
                               st |-> "retained", holder |-> None, origin |-> None]
                    ELSE IF ~named(s) /\ sto[s].on /\ (sto[s].st # "retained" \/ lies(s))
                    THEN sto[s]
                    ELSE NoStorage]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff, HeldIffHolds DEF Put
  <1>2. /\ proc[p].st # "idle" /\ proc[p].e \in Epochs
        /\ r \in Deployments \X Scopes \X Epochs /\ r[1] = d /\ d \in Deployments
    BY <1>0, <1>1, RetainerType, ProcOfTypes DEF Connected
  (* The storages a put names are pending allocations of d, so no tensor lies in one. *)
  <1>3. \A s \in Storages : named(s) =>
          /\ sto[s].on /\ sto[s].st = "allocated" /\ sto[s].dep = d /\ sto[s].loc \in Locs
          /\ \A id \in Ids : ten[id].on => ten[id].sto # s
    BY <1>0, <1>1 DEF TensorInv
  (* Each copy a put names, with the put that names it. *)
  <1>4. \A id \in Ids : (\E pt \in puts : idOf(pt) = id) =>
          LET pt == CHOOSE q \in puts : idOf(q) = id IN
          /\ pt \in puts /\ idOf(pt) = id /\ fits(pt) /\ named(pt[3])
          /\ pt[1] = id[1] /\ pt[2] = id[2] /\ pt[3] \in Storages /\ pt[4] \in Nat /\ pt[5] \in Nat
    BY <1>1
  <1>5. \A id \in Ids :
          /\ tens1[id].on = (ten[id].on \/ \E pt \in puts : idOf(pt) = id)
          /\ (~\E pt \in puts : idOf(pt) = id) => tens1[id] = ten[id]
    <2> SUFFICES ASSUME NEW id \in Ids
                 PROVE  /\ tens1[id].on = (ten[id].on \/ \E pt \in puts : idOf(pt) = id)
                        /\ (~\E pt \in puts : idOf(pt) = id) => tens1[id] = ten[id]
      OBVIOUS
    <2>1. ten[id] \in TenRec
      BY <1>0 DEF TypeInv, TenType
    <2>2. CASE \E pt \in puts : idOf(pt) = id
      <3> DEFINE pt == CHOOSE q \in puts : idOf(q) = id
      <3>1. pt \in puts /\ idOf(pt) = id
        BY <2>2
      <3>2. CASE creating(pt)
        BY <2>2, <3>1, <3>2
      <3>3. CASE ~creating(pt)
        <4>1. ten[id].on
          BY <3>1, <3>3 DEF Exists
        <4> QED
          BY <2>1, <2>2, <3>1, <3>3, <4>1 DEF TenRec
      <3> QED
        BY <3>2, <3>3
    <2>3. CASE ~\E pt \in puts : idOf(pt) = id
      <3>1. tens1[id] = ten[id]
        BY <2>3
      (* The equation between booleans needs the field to be one. *)
      <3>2. ten[id].on \in BOOLEAN
        BY <2>1 DEF TenRec
      <3> QED
        BY <2>3, <3>1, <3>2
    <2> QED
      BY <2>2, <2>3
  (* The storage records the step keeps and the ones it retains. *)
  <1>14. \A s \in Storages :
           /\ (~named(s) /\ sto[s].on /\ (sto[s].st # "retained" \/ lies(s))) => sto'[s] = sto[s]
           /\ (named(s) /\ lies(s) /\ sto[s].on) => sto'[s] = [sto[s] EXCEPT !.st = "retained", !.holder = None]
           /\ (named(s) /\ ~lies(s)) => sto'[s] = NoStorage
    BY <1>1
  (* A tensor no put names keeps its storage, which the put does not name. *)
  <1>6. \A id \in Ids : (ten[id].on /\ ~\E pt \in puts : idOf(pt) = id) =>
          /\ tens1[id] = ten[id] /\ ~named(ten[id].sto) /\ sto'[ten[id].sto] = sto[ten[id].sto]
    <2> SUFFICES ASSUME NEW id \in Ids, ten[id].on, ~\E pt \in puts : idOf(pt) = id
                 PROVE  tens1[id] = ten[id] /\ ~named(ten[id].sto) /\ sto'[ten[id].sto] = sto[ten[id].sto]
      OBVIOUS
    <2>1. tens1[id] = ten[id] /\ ten[id].sto \in Storages /\ sto[ten[id].sto].on
          /\ sto[ten[id].sto].st = "retained"
      BY <1>0, <1>5 DEF TensorInv
    <2>2. ~named(ten[id].sto)
      BY <1>3, <2>1
    <2>3. lies(ten[id].sto)
      BY <2>1
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3
  (* A copy a put names lies in the put's storage, or keeps its own when it reads its copy. *)
  <1>7. \A id \in Ids : (\E pt \in puts : idOf(pt) = id) =>
          LET pt == CHOOSE q \in puts : idOf(q) = id IN
          /\ tens1[id].on
          /\ tens1[id].sto = IF creating(pt) \/ replacing(pt) THEN pt[3] ELSE ten[id].sto
          /\ sto'[tens1[id].sto].on /\ sto'[tens1[id].sto].st = "retained"
          /\ sto'[tens1[id].sto].loc = id[2] /\ sto'[tens1[id].sto].dep = tens1[id].pub[1]
          /\ tens1[id].off + tens1[id].len <= sto'[tens1[id].sto].size
          /\ tens1[id].pub[1] = d
    <2> SUFFICES ASSUME NEW id \in Ids, NEW pt0 \in puts, idOf(pt0) = id
                 PROVE  LET pt == CHOOSE q \in puts : idOf(q) = id IN
                        /\ tens1[id].on
                        /\ tens1[id].sto = IF creating(pt) \/ replacing(pt) THEN pt[3] ELSE ten[id].sto
                        /\ sto'[tens1[id].sto].on /\ sto'[tens1[id].sto].st = "retained"
                        /\ sto'[tens1[id].sto].loc = id[2] /\ sto'[tens1[id].sto].dep = tens1[id].pub[1]
                        /\ tens1[id].off + tens1[id].len <= sto'[tens1[id].sto].size
                        /\ tens1[id].pub[1] = d
      OBVIOUS
    <2> DEFINE pt == CHOOSE q \in puts : idOf(q) = id
    <2>1. pt \in puts /\ idOf(pt) = id /\ fits(pt) /\ named(pt[3]) /\ pt[3] \in Storages
          /\ pt[4] \in Nat /\ pt[5] \in Nat /\ pt[2] = id[2]
      BY <1>4
    <2>2. ten[id] \in TenRec
      BY <1>0 DEF TypeInv, TenType
    <2>3. CASE creating(pt) \/ replacing(pt)
      <3>1. tens1[id].on /\ tens1[id].sto = pt[3] /\ tens1[id].off = pt[4] /\ tens1[id].len = pt[5]
            /\ tens1[id].pub = <<d, proc[p].e>>
        <4>0. \E q \in puts : idOf(q) = id
          BY <2>1
        <4>1. CASE creating(pt)
          BY <4>0, <4>1
        <4>2. CASE ~creating(pt) /\ replacing(pt)
          <5>1. tens1[id] = [ten[id] EXCEPT !.ret = @ \cup {r}, !.pub = <<d, proc[p].e>>, !.sto = pt[3],
                                            !.off = pt[4], !.len = pt[5]]
            BY <4>0, <4>2
          <5>2. ten[id].on
            BY <4>2 DEF Exists
          <5> QED
            BY <2>2, <5>1, <5>2 DEF TenRec
        <4> QED
          BY <2>3, <4>1, <4>2
      <3>2. lies(pt[3])
        BY <3>1
      <3>3. sto'[pt[3]] = [sto[pt[3]] EXCEPT !.st = "retained", !.holder = None]
        BY <1>14, <2>1, <3>2
      <3>4. sto[pt[3]] \in StoRec
        BY <1>0, <2>1 DEF TypeInv, StoType
      <3> QED
        BY <2>1, <2>3, <3>1, <3>3, <3>4 DEF StoRec
    <2>4. CASE ~(creating(pt) \/ replacing(pt))
      <3>1. ten[id].on /\ Sees(p, ten[id])
        BY <2>1, <2>4 DEF Exists
      <3>2. tens1[id] = [ten[id] EXCEPT !.ret = @ \cup {r}]
        BY <2>1, <2>4
      <3>3. tens1[id].on /\ tens1[id].sto = ten[id].sto /\ tens1[id].pub = ten[id].pub
            /\ tens1[id].off = ten[id].off /\ tens1[id].len = ten[id].len
        BY <2>2, <3>1, <3>2 DEF TenRec
      <3>4. ten[id].sto \in Storages /\ sto[ten[id].sto].on /\ sto[ten[id].sto].st = "retained"
            /\ sto[ten[id].sto].loc = id[2] /\ sto[ten[id].sto].dep = ten[id].pub[1]
            /\ ten[id].off + ten[id].len <= sto[ten[id].sto].size
        BY <1>0, <3>1 DEF TensorInv
      <3>5. ~named(ten[id].sto) /\ lies(ten[id].sto)
        BY <1>3, <3>3, <3>4
      <3>6. sto'[ten[id].sto] = sto[ten[id].sto]
        BY <1>14, <3>4, <3>5
      <3>7. ten[id].pub[1] = d
        <4>1. Exists(idOf(pt))
          BY <2>1, <3>1 DEF Exists
        <4> QED
          BY <1>1, <2>1, <4>1
      <3> QED
        BY <2>4, <3>3, <3>4, <3>6, <3>7
    <2> QED
      BY <2>3, <2>4
  <1>8. TenType'
    <2> SUFFICES ASSUME NEW id \in Ids PROVE tens1[id] \in TenRec
      BY <1>1 DEF TenType
    <2>1. ten[id] \in TenRec
      BY <1>0 DEF TypeInv, TenType
    <2>2. KeyAccess[id[1]] \in {"ro", "x"} /\ proc[p].e \in Epochs /\ p \in Procs
      BY <1>2, Assumptions DEF WellFormed, Ids
    <2> QED
      BY <1>2, <1>4, <2>1, <2>2 DEF TenRec
  <1>9. StoType'
    <2> SUFFICES ASSUME NEW s \in Storages PROVE sto'[s] \in StoRec
      BY <1>1 DEF StoType
    <2>1. sto[s] \in StoRec
      BY <1>0 DEF TypeInv, StoType
    <2>2. named(s) => sto[s].on
      BY <1>3
    <2> QED
      BY <1>1, <2>1, <2>2, NoStorageType DEF StoRec
  <1>10. TypeInv'
    BY <1>0, <1>1, <1>8, <1>9 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>11. TensorInv'
    <2>1. ASSUME NEW id \in Ids, tens1[id].on
          PROVE  /\ tens1[id].ret # {}
                 /\ tens1[id].pub[1] \in Deployments
                 /\ \A r0 \in tens1[id].ret : r0[1] = tens1[id].pub[1]
                 /\ tens1[id].sto \in Storages /\ sto'[tens1[id].sto].on
                 /\ sto'[tens1[id].sto].st = "retained" /\ sto'[tens1[id].sto].loc = id[2]
                 /\ sto'[tens1[id].sto].dep = tens1[id].pub[1]
                 /\ tens1[id].off + tens1[id].len <= sto'[tens1[id].sto].size
                 /\ tens1[id].acc = "x" => \A other \in Ids : (tens1[other].on /\ other # id) => tens1[other].sto # tens1[id].sto
                 /\ tens1[id].writer # None => proc'[tens1[id].writer].st # "idle"
                 /\ \A q \in tens1[id].standby : proc'[q].st # "idle"
                 /\ \A q \in tens1[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => tens1[id].writer = q)
      <3>1. CASE ~\E pt \in puts : idOf(pt) = id
        <4>0. tens1[id] = ten[id]
          BY <1>5, <3>1
        <4>1. ten[id].on /\ tens1[id] = ten[id] /\ sto'[ten[id].sto] = sto[ten[id].sto]
              /\ ~named(ten[id].sto)
          <5>1. ten[id].on
            BY <2>1, <4>0
          <5> QED
            BY <1>6, <3>1, <4>0, <5>1
        <4>2. tens1[id].acc = "x" => \A other \in Ids : (tens1[other].on /\ other # id) => tens1[other].sto # tens1[id].sto
          <5> SUFFICES ASSUME tens1[id].acc = "x", NEW other \in Ids, tens1[other].on, other # id
                       PROVE  tens1[other].sto # tens1[id].sto
            OBVIOUS
          <5>1. CASE ~\E pt \in puts : idOf(pt) = other
            BY <1>0, <1>5, <1>6, <4>1, <5>1 DEF TensorInv
          <5>2. CASE \E pt \in puts : idOf(pt) = other
            (* The other copy lies in its put's storage, or keeps its own live one. *)
            <6> DEFINE qt == CHOOSE q \in puts : idOf(q) = other
            <6>0. qt \in puts /\ idOf(qt) = other /\ named(qt[3])
              BY <1>4, <5>2
            <6>1. tens1[other].sto = IF creating(qt) \/ replacing(qt) THEN qt[3] ELSE ten[other].sto
              BY <1>7, <5>2
            <6>2. CASE creating(qt) \/ replacing(qt)
              <7>1. named(tens1[other].sto)
                BY <6>0, <6>1, <6>2
              <7> QED
                BY <4>1, <7>1
            <6>3. CASE ~(creating(qt) \/ replacing(qt))
              <7>1. ten[other].on /\ tens1[other].sto = ten[other].sto
                BY <6>0, <6>1, <6>3 DEF Exists
              <7> QED
                BY <1>0, <4>1, <7>1 DEF TensorInv
            <6> QED
              BY <6>2, <6>3
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <1>0, <1>1, <4>1, <4>2 DEF TensorInv
      <3>2. CASE \E pt \in puts : idOf(pt) = id
        <4> DEFINE pt == CHOOSE q \in puts : idOf(q) = id
        <4>1. pt \in puts /\ idOf(pt) = id /\ fits(pt) /\ pt[1] = id[1] /\ pt[3] \in Storages
          BY <1>4, <3>2
        <4>2. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4>3. /\ sto'[tens1[id].sto].on /\ sto'[tens1[id].sto].st = "retained"
              /\ sto'[tens1[id].sto].loc = id[2] /\ sto'[tens1[id].sto].dep = tens1[id].pub[1]
              /\ tens1[id].off + tens1[id].len <= sto'[tens1[id].sto].size
              /\ tens1[id].pub[1] = d
              /\ tens1[id].sto = IF creating(pt) \/ replacing(pt) THEN pt[3] ELSE ten[id].sto
          BY <1>7, <3>2
        <4>4. tens1[id].sto \in Storages
          BY <1>0, <4>1, <4>3 DEF TensorInv, Exists
        (* The references: a new tensor's are p's, an existing one's are its own. *)
        <4>5. /\ tens1[id].ret # {} /\ \A r0 \in tens1[id].ret : r0[1] = d
              /\ tens1[id].writer # None => proc[tens1[id].writer].st # "idle"
              /\ \A q \in tens1[id].standby : proc[q].st # "idle"
              /\ \A q \in tens1[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => tens1[id].writer = q)
              /\ tens1[id].acc = IF creating(pt) THEN KeyAccess[id[1]] ELSE "ro"
          <5>1. CASE creating(pt)
            BY <1>2, <4>1, <5>1
          <5>2. CASE ~creating(pt)
            <6>1. ten[id].on /\ ten[id].acc = "ro" /\ ten[id].pub[1] = d
              BY <1>1, <4>1, <5>2 DEF Exists
            <6>2. /\ tens1[id].ret = ten[id].ret \cup {r} /\ tens1[id].writer = ten[id].writer
                  /\ tens1[id].standby = ten[id].standby /\ tens1[id].wrote = ten[id].wrote
                  /\ tens1[id].acc = ten[id].acc
              BY <4>1, <4>2, <5>2 DEF TenRec
            <6>3. tens1[id].ret # {} /\ \A r0 \in tens1[id].ret : r0[1] = d
              <7>1. \A r0 \in ten[id].ret : r0[1] = d
                BY <1>0, <6>1 DEF TensorInv
              <7> QED
                BY <1>2, <6>2, <7>1
            <6>4. /\ tens1[id].writer # None => proc[tens1[id].writer].st # "idle"
                  /\ \A q \in tens1[id].standby : proc[q].st # "idle"
                  /\ \A q \in tens1[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => tens1[id].writer = q)
              BY <1>0, <6>1, <6>2 DEF TensorInv
            <6>5. tens1[id].acc = IF creating(pt) THEN KeyAccess[id[1]] ELSE "ro"
              BY <5>2, <6>1, <6>2
            <6> QED
              BY <6>3, <6>4, <6>5
          <5> QED
            BY <5>1, <5>2
        (* An exclusive tensor is a new one in a storage no other tensor takes. *)
        <4>6. tens1[id].acc = "x" => \A other \in Ids : (tens1[other].on /\ other # id) => tens1[other].sto # tens1[id].sto
          <5> SUFFICES ASSUME tens1[id].acc = "x", NEW other \in Ids, tens1[other].on, other # id
                       PROVE  tens1[other].sto # tens1[id].sto
            OBVIOUS
          <5>1. creating(pt) /\ KeyAccess[pt[1]] = "x" /\ tens1[id].sto = pt[3]
            BY <4>1, <4>5, <4>3
          <5>2. CASE ~\E q \in puts : idOf(q) = other
            BY <1>3, <1>5, <1>6, <4>1, <5>1, <5>2
          <5>3. CASE \E q \in puts : idOf(q) = other
            <6> DEFINE qt == CHOOSE q \in puts : idOf(q) = other
            <6>1. qt \in puts /\ idOf(qt) = other /\ qt # pt
              BY <1>4, <4>1, <5>3
            <6>2. qt[3] # pt[3]
              BY <1>1, <4>1, <5>1, <6>1
            <6>3. tens1[other].sto = qt[3] \/ (tens1[other].sto = ten[other].sto /\ ten[other].on)
              <7>0. tens1[other].sto = IF creating(qt) \/ replacing(qt) THEN qt[3] ELSE ten[other].sto
                BY <1>7, <5>3
              <7>1. CASE creating(qt) \/ replacing(qt)
                BY <7>0, <7>1
              <7>2. CASE ~(creating(qt) \/ replacing(qt))
                BY <6>1, <7>0, <7>2 DEF Exists
              <7> QED
                BY <7>1, <7>2
            <6> QED
              BY <1>3, <4>1, <5>1, <6>2, <6>3
          <5> QED
            BY <5>2, <5>3
        <4> QED
          BY <1>1, <1>2, <4>3, <4>4, <4>5, <4>6
      <3> QED
        BY <3>1, <3>2
    <2>2. ASSUME NEW s \in Storages, sto'[s].on
          PROVE  /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
                 /\ sto'[s].st = "retained" => \E id \in Ids : tens1[id].on /\ tens1[id].sto = s
      <3>1. CASE named(s) /\ lies(s)
        <4>1. sto[s].on /\ sto[s] \in StoRec /\ sto[s].dep \in Deployments /\ sto[s].loc \in Locs
          BY <1>0, <1>3, <3>1 DEF TypeInv, StoType, TensorInv
        <4> QED
          BY <1>1, <3>1, <4>1 DEF StoRec
      <3>2. CASE ~(named(s) /\ lies(s))
        <4>1. ~named(s) /\ sto[s].on /\ (sto[s].st # "retained" \/ lies(s)) /\ sto'[s] = sto[s]
          BY <1>1, <2>2, <3>2 DEF NoStorage
        <4> QED
          BY <1>0, <4>1 DEF TensorInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>1, <2>1, <2>2 DEF TensorInv
  <1>12. QuotaBound' /\ DeviceInv'
    <2>1. \A d0 \in Deployments, g \in Gpus :
            /\ StoragesOf(d0, g)' \subseteq StoragesOf(d0, g)
            /\ \A s \in StoragesOf(d0, g)' : sto'[s].size <= sto[s].size
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus, NEW s \in StoragesOf(d0, g)'
                   PROVE  s \in StoragesOf(d0, g) /\ sto'[s].size <= sto[s].size
        OBVIOUS
      <3>1. s \in Storages /\ sto'[s].on /\ sto'[s].loc = g /\ sto'[s].dep = d0
        BY DEF StoragesOf
      <3>2. sto[s].on /\ sto[s] \in StoRec /\ sto'[s].loc = sto[s].loc /\ sto'[s].dep = sto[s].dep
            /\ sto'[s].size = sto[s].size
        <4>1. CASE named(s) /\ lies(s)
          BY <1>0, <1>1, <1>3, <3>1, <4>1 DEF TypeInv, StoType, StoRec
        <4>2. CASE ~(named(s) /\ lies(s))
          BY <1>0, <1>1, <3>1, <4>2 DEF TypeInv, StoType, NoStorage
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2 DEF StoragesOf, StoRec
    <2>2. \A d0 \in Deployments, g \in Gpus :
            /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
            /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
                          /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
        OBVIOUS
      <3>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
        <4> SUFFICES ASSUME NEW s \in Scopes, NEW e0 \in Epochs, NEW i \in Items
                     PROVE  WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
          OBVIOUS
        <4>1. WorkerRes(d0, s, e0, <<g, i>>, res, lost)' = WorkerRes(d0, s, e0, <<g, i>>, res, lost)
          BY <1>1 DEF WorkerRes, Connected
        <4>2. WorkerRes(d0, s, e0, <<g, i>>, res, lost) \in Nat
          BY <1>0, WorkerResSetProps DEF TypeInv, ResType, LostType, Slots
        <4> QED
          BY <4>1, <4>2
      <3>2. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
      <3> QED
        BY <1>0, <1>10, <1>1, <2>1, <3>1, <3>2, UsageLe
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <1>0, <1>10, <2>2, <2>20, <1>1, BoundsMonotone DEF IndInv, CoreInv
  <1>13. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>1, <1>10, <1>11, <1>12, <1>13 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepPromoteWait ==
  ASSUME IndInv, NEW p \in Procs, NEW I \in SUBSET Ids, PromoteWait(p, I)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv
    BY DEF IndInv, CoreInv
  <1>1. /\ \A id \in I : Exists(id)
        /\ shot' = [q \in Procs |-> IF q \in PromoteVictims(p, I) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
        /\ UNCHANGED <<sess, dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF PromoteWait, Promotable
  <1>2. TypeInv'
    <2>1. ShotType'
      BY <1>0, <1>1 DEF TypeInv, ShotType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv'
    <2> SUFFICES ASSUME NEW q \in Procs
                 PROVE  /\ proc[q].st = "idle" => ~proc[q].alive /\ shot'[q] = "none"
                        /\ proc[q].st # "idle" => proc[q].e \in Epochs
                        /\ shot'[q] = "done" => proc[q].st # "idle" /\ ~proc[q].alive
      BY <1>1 DEF ProcInv
    <2>1. proc[q].st = "idle" => q \notin PromoteVictims(p, I)
      BY <1>0, <1>1 DEF PromoteVictims, TensorInv, Exists
    <2>2. shot'[q] = "done" => shot[q] = "done"
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF ProcInv
  <1>4. TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepPromote ==
  ASSUME IndInv, NEW p \in Procs, NEW I \in SUBSET Ids, Promote(p, I)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ Connected(p) /\ (\A id \in I : Exists(id)) /\ PromoteVictims(p, I) = {}
        /\ ten' = [id \in Ids |-> IF id \in I
                                  THEN [ten[id] EXCEPT !.writer = p, !.standby = @ \ {p}, !.wrote = @ \cup {p}]
                                  ELSE ten[id]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF Promote, Promotable
  <1>2. proc[p].st # "idle"
    BY <1>1 DEF Connected
  <1>7. \A id \in Ids :
          /\ ten'[id].on = ten[id].on
          /\ ten[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].pub = ten[id].pub
                           /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off
                           /\ ten'[id].len = ten[id].len /\ ten'[id].ret = ten[id].ret
    <2> SUFFICES ASSUME NEW id \in Ids
                 PROVE  /\ ten'[id].on = ten[id].on
                        /\ ten[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].pub = ten[id].pub
                                         /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off
                                         /\ ten'[id].len = ten[id].len /\ ten'[id].ret = ten[id].ret
      OBVIOUS
    <2>1. ten[id] \in TenRec
      BY <1>0 DEF TypeInv, TenType
    <2> QED
      BY <1>1, <2>1 DEF TenRec
  <1>3. TypeInv'
    <2>1. TenType'
      <3> SUFFICES ASSUME NEW id \in Ids PROVE ten'[id] \in TenRec
        BY <1>1 DEF TenType
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <1>1, <3>1 DEF TenRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>4. TensorInv'
    <2>0. /\ \A id \in Ids : ten'[id].on =>
               /\ ten'[id].pub[1] \in Deployments
               /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
               /\ sto'[ten'[id].sto].st = "retained" /\ sto'[ten'[id].sto].loc = id[2]
               /\ sto'[ten'[id].sto].dep = ten'[id].pub[1]
               /\ ten'[id].off + ten'[id].len <= sto'[ten'[id].sto].size
               /\ ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
          /\ \A s \in Storages : sto'[s].on =>
               /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
               /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
      BY <1>0, <1>1, <1>7, LayoutKept
    <2> SUFFICES ASSUME NEW id0 \in Ids, ten'[id0].on
                 PROVE  /\ ten'[id0].ret # {}
                        /\ \A r0 \in ten'[id0].ret : r0[1] = ten'[id0].pub[1]
                        /\ ten'[id0].writer # None => proc'[ten'[id0].writer].st # "idle"
                        /\ \A q \in ten'[id0].standby : proc'[q].st # "idle"
                        /\ \A q \in ten'[id0].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id0].writer = q)
      BY <2>0 DEF TensorInv
    <2>1. CASE id0 \notin I
      BY <1>0, <1>1, <2>1 DEF TensorInv
    <2>2. CASE id0 \in I
      <3>1. /\ ten'[id0].ret = ten[id0].ret /\ ten'[id0].pub = ten[id0].pub
            /\ ten'[id0].writer = p /\ ten'[id0].standby = ten[id0].standby \ {p}
            /\ ten'[id0].wrote = ten[id0].wrote \cup {p}
        <4>1. ten[id0] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4> QED
          BY <1>1, <2>2, <4>1 DEF TenRec
      <3>2. \A q \in ten'[id0].wrote : proc[q].alive => ten'[id0].writer = q
        <4> SUFFICES ASSUME NEW q \in ten'[id0].wrote, proc[q].alive PROVE ten'[id0].writer = q
          OBVIOUS
        <4>1. CASE q = p
          BY <3>1, <4>1
        <4>2. CASE q # p
          <5>1. q \in ten[id0].wrote /\ ten[id0].writer = q
            BY <1>0, <1>1, <2>2, <3>1, <4>2 DEF TensorInv, Exists
          <5>2. q \in Procs /\ q # None
            BY <1>0, <5>1 DEF TypeInv, TenType, TenRec
          <5>3. shot[q] = "done"
            BY <1>1, <2>2, <4>2, <5>1, <5>2 DEF PromoteVictims
          <5>4. ~proc[q].alive
            BY <1>0, <5>2, <5>3 DEF ProcInv
          <5> QED
            BY <5>4
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <1>1, <1>2, <2>2, <3>1, <3>2 DEF TensorInv, Exists
    <2> QED
      BY <2>1, <2>2
  <1>6. ProcInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>6 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepReleaseWrite ==
  ASSUME IndInv, NEW p \in Procs, NEW C, ReleaseWrite(p, C)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ ten' = [id \in Ids |-> IF id[1] \in C /\ Exists(id) /\ ten[id].writer = p
                                  THEN [ten[id] EXCEPT !.writer = None, !.wrote = @ \ {p}] ELSE ten[id]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF ReleaseWrite
  <1>5. \A id \in Ids :
          /\ ten'[id].on = ten[id].on
          /\ ten[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].pub = ten[id].pub
                           /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off
                           /\ ten'[id].len = ten[id].len /\ ten'[id].ret = ten[id].ret
                           /\ ten'[id].standby = ten[id].standby
    <2> SUFFICES ASSUME NEW id \in Ids
                 PROVE  /\ ten'[id].on = ten[id].on
                        /\ ten[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].pub = ten[id].pub
                                         /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off
                                         /\ ten'[id].len = ten[id].len /\ ten'[id].ret = ten[id].ret
                                         /\ ten'[id].standby = ten[id].standby
      OBVIOUS
    <2>1. ten[id] \in TenRec
      BY <1>0 DEF TypeInv, TenType
    <2> QED
      BY <1>1, <2>1 DEF TenRec
  <1>2. TypeInv'
    <2>1. TenType'
      <3> SUFFICES ASSUME NEW id \in Ids PROVE ten'[id] \in TenRec
        BY <1>1 DEF TenType
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <1>1, <3>1 DEF TenRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. TensorInv'
    <2>0. /\ \A id \in Ids : ten'[id].on =>
               /\ ten'[id].pub[1] \in Deployments
               /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
               /\ sto'[ten'[id].sto].st = "retained" /\ sto'[ten'[id].sto].loc = id[2]
               /\ sto'[ten'[id].sto].dep = ten'[id].pub[1]
               /\ ten'[id].off + ten'[id].len <= sto'[ten'[id].sto].size
               /\ ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
          /\ \A s \in Storages : sto'[s].on =>
               /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
               /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
      BY <1>0, <1>1, <1>5, LayoutKept
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                 PROVE  /\ ten'[id].ret # {}
                        /\ \A r0 \in ten'[id].ret : r0[1] = ten'[id].pub[1]
                        /\ ten'[id].writer # None => proc'[ten'[id].writer].st # "idle"
                        /\ \A q \in ten'[id].standby : proc'[q].st # "idle"
                        /\ \A q \in ten'[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id].writer = q)
      BY <2>0 DEF TensorInv
    <2>1. CASE id[1] \in C /\ Exists(id) /\ ten[id].writer = p
      <3>1. /\ ten'[id].writer = None
            /\ ten'[id].wrote = ten[id].wrote \ {p}
        <4>1. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4> QED
          BY <1>1, <2>1, <4>1 DEF TenRec
      <3>2. \A q \in ten'[id].wrote : ~proc[q].alive
        BY <1>0, <2>1, <3>1 DEF TensorInv, Exists
      <3> QED
        BY <1>0, <1>1, <1>5, <2>1, <3>1, <3>2 DEF TensorInv, Exists
    <2>2. CASE ~(id[1] \in C /\ Exists(id) /\ ten[id].writer = p)
      BY <1>0, <1>1, <2>2 DEF TensorInv
    <2> QED
      BY <2>1, <2>2
  <1>4. ProcInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepReserve ==
  ASSUME IndInv, NEW p \in Procs, NEW g \in Gpus, NEW lim \in Limits \cup {0},
         NEW i \in Items, NEW b \in Bytes \cup {0}, Reserve(p, g, lim, {<<i, b>>})
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE R == {<<i, b>>}
             d == Dep(p)
             key == Retainer(p)
             limits1 == IF lim = 0 THEN limits ELSE [limits EXCEPT ![<<d, g, proc[p].e>>] = lim]
             res1 == [res EXCEPT ![p] = Reserved(res[p], g, R)]
             lost1 == [lost EXCEPT ![key] = [x \in Slots |-> IF x[1] = g /\ \E y \in R : y[1] = x[2] THEN 0 ELSE lost[key][x]]]
             stated1 == Stated(d, g, limits1)
  <1>1. /\ Connected(p) /\ Current(p)
        /\ stated1 # {} => ~(UsageOf(d, g, res1, lost1, ts.res) > Min(stated1))
        /\ DeviceHolds(g, res1, lost1, ts.res)
        /\ OutsideHolds(d, g, res1, lost1)
        /\ limits' = limits1 /\ res' = res1 /\ lost' = lost1
        /\ wonly' = IF \E y \in R : y[2] > 0 THEN wonly \ {<<d, proc[p].e>>} ELSE wonly
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, outsideLimits, ts, task, rs, room>>
    BY AdmittedIff, OverrunIff, DesignOff DEF Reserve
  <1>2. d \in Deployments /\ proc[p].e \in Epochs /\ key \in Deployments \X Scopes \X Epochs
        /\ lim \in Nat /\ b \in Nat
    BY <1>0, <1>1, ProcOfTypes, RetainerType DEF Connected
  <1>3. TypeInv'
    <2>1. LimitsType'
      BY <1>0, <1>1, <1>2 DEF TypeInv, LimitsType
    <2>2. Reserved(res[p], g, R) \in [Slots -> Nat]
      <3> SUFFICES ASSUME NEW x \in Slots PROVE Reserved(res[p], g, R)[x] \in Nat
        BY DEF Reserved
      <3>1. CASE x[1] = g /\ \E y \in R : y[1] = x[2]
        <4>1. (CHOOSE y \in R : y[1] = x[2]) = <<i, b>>
          BY <3>1
        <4> QED
          BY <1>2, <3>1, <4>1 DEF Reserved
      <3>2. CASE ~(x[1] = g /\ \E y \in R : y[1] = x[2])
        BY <1>0, <3>2 DEF Reserved, TypeInv, ResType
      <3> QED
        BY <3>1, <3>2
    <2>3. ResType'
      BY <1>0, <1>1, <2>2 DEF TypeInv, ResType
    <2>4. LostType'
      BY <1>0, <1>1, <1>2 DEF TypeInv, LostType
    <2>5. WonlyType'
      BY <1>0, <1>1 DEF TypeInv, WonlyType
    <2> QED
      BY <1>0, <1>1, <2>1, <2>3, <2>4, <2>5 DEF TypeInv, DepType, HconnType, ProcType,
         ShotType, TenType, StoType, SessType, TsType, TaskType, RsType
  <1>4. ReservedLive'
    BY <1>0, <1>1 DEF ReservedLive, Connected, TypeInv, ResType
  (* Away from d's quota on g, every reservation stays.                     *)
  <1>7. \A d0 \in Deployments, g0 \in Gpus : (d0 # d \/ g0 # g) =>
          \A s \in Scopes, e0 \in Epochs, j \in Items :
             WorkerRes(d0, s, e0, <<g0, j>>, res, lost)' = WorkerRes(d0, s, e0, <<g0, j>>, res, lost)
    <2> SUFFICES ASSUME NEW d0 \in Deployments, NEW g0 \in Gpus, d0 # d \/ g0 # g,
                        NEW s \in Scopes, NEW e0 \in Epochs, NEW j \in Items
                 PROVE  WorkerRes(d0, s, e0, <<g0, j>>, res, lost)' = WorkerRes(d0, s, e0, <<g0, j>>, res, lost)
      OBVIOUS
    <2>1. \A q \in Procs : Dep(q) = d0 => res'[q][<<g0, j>>] = res[q][<<g0, j>>]
      BY <1>0, <1>1 DEF Reserved, Slots, TypeInv, ResType
    <2>2. lost'[<<d0, s, e0>>][<<g0, j>>] = lost[<<d0, s, e0>>][<<g0, j>>]
      BY <1>0, <1>1, <1>2 DEF Retainer, Slots, TypeInv, LostType
    <2> QED
      BY <1>1, <2>1, <2>2 DEF WorkerRes, Connected
  <1>5. QuotaBound'
    <2> SUFFICES ASSUME NEW d0 \in Deployments, NEW g0 \in Gpus, HasLimit(d0, g0)'
                 PROVE  Usage(d0, g0)' <= Limit(d0, g0)'
      BY DEF QuotaBound, Fits
    <2>1. CASE d0 = d /\ g0 = g
      <3>1. Usage(d, g)' = UsageOf(d, g, res1, lost1, ts.res)
            /\ Stated(d, g, limits') = stated1
            /\ Limit(d, g)' = Min(stated1)
        BY <1>1 DEF Usage, UsageOf, StoragesOf, WorkerRes, Connected, Limit
      <3>2. Usage(d, g)' \in Nat /\ Limit(d, g)' \in Nat
        BY <1>3, <2>1, UsageNatP, LimitNatP DEF TypeInv
      <3>3. ~(Usage(d, g)' > Limit(d, g)')
        BY <1>1, <2>1, <3>1 DEF HasLimit
      <3> QED
        BY <2>1, <3>2, <3>3
    <2>2. CASE d0 # d \/ g0 # g
      <3>1. Stated(d0, g0, limits') = Stated(d0, g0, limits)
        BY <1>0, <1>1, <1>2, <2>2 DEF Stated, TypeInv, LimitsType
      <3>2. \A s \in Scopes, e0 \in Epochs, j \in Items :
              WorkerRes(d0, s, e0, <<g0, j>>, res, lost)' = WorkerRes(d0, s, e0, <<g0, j>>, res, lost)
        BY <1>7, <2>2
      <3>3. Usage(d0, g0)' = Usage(d0, g0) /\ HasLimit(d0, g0) /\ Limit(d0, g0)' = Limit(d0, g0)
        <4>1. StoragesOf(d0, g0)' = StoragesOf(d0, g0) /\ \A s \in StoragesOf(d0, g0) : sto'[s].size = sto[s].size
          BY <1>1 DEF StoragesOf
        <4>2. \A j \in Items : ts'.res[<<g0, j>>] = ts.res[<<g0, j>>]
          BY <1>1
        <4>3. Usage(d0, g0)' = Usage(d0, g0)
          BY <1>0, <1>3, <3>2, <4>1, <4>2, UsageEq
        <4> QED
          BY <3>1, <4>3 DEF HasLimit, Limit
      <3> QED
        BY <1>0, <3>3 DEF QuotaBound, Fits
    <2> QED
      BY <2>1, <2>2
  (* g's room holds the reservations by the step's guard; every other GPU   *)
  (* counts what it counted.                                               *)
  <1>8. DeviceInv'
    <2> SUFFICES ASSUME NEW g0 \in Gpus, room[g0].on PROVE DeviceUsage(g0)' <= room[g0].bytes
      BY <1>1, DeviceEach DEF IndInv, CoreInv
    <2>1. CASE g0 = g
      <3>1. DeviceUsage(g)' = DeviceUsageOf(g, res1, lost1, ts.res)
        BY <1>1 DEF DeviceUsage, DeviceUsageOf, DeviceShare, StoragesOf, WorkerRes, Connected
      <3> QED
        BY <1>1, <2>1, <3>1 DEF DeviceHolds
    <2>2. CASE g0 # g
      <3>1. \A d0 \in Deployments : DeviceShare(d0, g0, res, lost)' = DeviceShare(d0, g0, res, lost)
        <4> SUFFICES ASSUME NEW d0 \in Deployments PROVE DeviceShare(d0, g0, res, lost)' = DeviceShare(d0, g0, res, lost)
          OBVIOUS
        <4>1. StoragesOf(d0, g0)' = StoragesOf(d0, g0) /\ \A s \in StoragesOf(d0, g0) : sto'[s].size = sto[s].size
          BY <1>1 DEF StoragesOf
        <4>2. \A j \in Items : ts'.res[<<g0, j>>] = ts.res[<<g0, j>>]
          BY <1>1
        <4> QED
          BY <1>0, <1>3, <1>7, <2>2, <4>1, <4>2, UsageEq
      <3>2. DeviceUsage(g0)' = DeviceUsage(g0)
        BY <1>0, <1>1, <1>3, <3>1, DeviceEq
      <3> QED
        BY <1>1, <3>2 DEF IndInv, CoreInv, DeviceInv, DeviceBound, DeviceFits
    <2> QED
      BY <2>1, <2>2
  <1>9. OutsideInv'
    <2>1. OutsideLimitsType'
      BY <1>1 DEF IndInv, CoreInv, OutsideInv, OutsideLimitsType
    <2>2. NoLostOutside'
      BY <1>0, <1>1, <1>2 DEF IndInv, CoreInv, OutsideInv, NoLostOutside, TypeInv, LostType, Slots
    <2>3. OutsideBound'
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g0 \in Gpus, outsideLimits'[<<d0, g0>>] > 0
                   PROVE  OutsideUsage(d0, g0)' <= outsideLimits'[<<d0, g0>>]
        BY DEF OutsideBound, OutsideFits
      <3>1. CASE d0 = d /\ g0 = g
        <4>1. OutsideUsage(d, g)' = OutsideUsageOf(d, g, res1, lost1)
          BY <1>1 DEF OutsideUsage, OutsideUsageOf, WorkerRes, Connected
        <4> QED
          BY <1>1, <3>1, <4>1 DEF OutsideHolds
      <3>2. CASE d0 # d \/ g0 # g
        <4>1. StoragesOf(d0, g0)' = StoragesOf(d0, g0) /\ \A s \in StoragesOf(d0, g0) : sto'[s].size = sto[s].size
          BY <1>1 DEF StoragesOf
        <4>2. \A j \in Items : ts'.res[<<g0, j>>] = ts.res[<<g0, j>>]
          BY <1>1
        <4>3. OutsideUsage(d0, g0)' = OutsideUsage(d0, g0)
          BY <1>0, <1>3, <1>7, <3>2, <4>1, <4>2, UsageEq
        <4> QED
          BY <1>1, <4>3 DEF IndInv, CoreInv, OutsideInv, OutsideBound, OutsideFits
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3 DEF OutsideInv
  <1>6. ProcInv' /\ TensorInv' /\ TaskInv'
    BY <1>1, ProcKept, TensorKept, TaskKept DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>8, <1>9 DEF IndInv, CoreInv
=============================================================================
