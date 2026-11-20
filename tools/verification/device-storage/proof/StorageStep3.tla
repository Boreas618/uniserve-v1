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
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv
  <1> DEFINE r == Retainer(p)
             listed == Visible(p, K)
             tens == [id \in Ids |->
                        IF ~Exists(id) THEN NoTensor
                        ELSE IF id \in listed THEN [ten[id] EXCEPT !.ret = @ \cup {r}]
                        ELSE IF ten[id].ret = {r} THEN NoTensor
                        ELSE [ten[id] EXCEPT !.ret = @ \ {r}]]
  <1>1. /\ Connected(p) /\ Held(p)
        /\ Settle(tens)
        /\ UNCHANGED <<dep, hconn, proc, shot, limits, res, lost, wonly, ts, task, rs>>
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
    <2>2. sto' = [s \in Storages |-> IF \E id \in Ids : ten'[id].on /\ ten'[id].sto = s THEN sto[s] ELSE NoStorage]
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
       LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
  <1>5. QuotaBound'
    <2>1. \A d0 \in Deployments, g \in Gpus :
            Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus
                   PROVE  Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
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
    <2> QED
      BY <1>0, <1>4, <2>1, QuotaMonotone
  <1>6. ProcInv' /\ TaskInv' /\ ReservedLive'
    BY <1>1, ProcKept, TaskKept, ReservedKept DEF IndInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepGetWait ==
  ASSUME IndInv, NEW p \in Procs, NEW K \in SUBSET Ids, GetWait(p, K)
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv
    BY DEF IndInv
  <1> DEFINE found == Visible(p, K)
  <1>1. /\ shot' = [q \in Procs |-> IF q \in WriteVictims(p, found) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
        /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, res, lost, wonly, ts, task, rs>>
    BY DEF GetWait
  <1>2. TypeInv'
    <2>1. ShotType'
      BY <1>0, <1>1 DEF TypeInv, ShotType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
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
  <1>4. TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound'
    BY <1>1, TensorKept, TaskKept, ReservedKept, QuotaKept DEF IndInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepGet ==
  ASSUME IndInv, NEW p \in Procs, NEW K \in SUBSET Ids, NEW mode \in {"read", "write", "standby"},
         Get(p, K, mode)
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv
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
                            !.standby = IF mode = "standby" /\ ten[id].acc = "x" THEN @ \cup {p} ELSE @]]
        /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, res, lost, wonly, ts, task, rs>>
    BY DesignOff, HeldIffHolds, TensorAdmittedIff DEF Get
  <1>2. proc[p].st # "idle" /\ r \in Deployments \X Scopes \X Epochs /\ r[1] = Dep(p)
    BY <1>0, <1>1, RetainerType DEF Connected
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
         LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
  <1>4. TensorInv'
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                 PROVE  /\ ten'[id].ret # {}
                        /\ ten'[id].pub[1] \in Deployments
                        /\ \A r0 \in ten'[id].ret : r0[1] = ten'[id].pub[1]
                        /\ ten'[id].sto \in Storages /\ sto[ten'[id].sto].on
                        /\ ten'[id].writer # None => proc[ten'[id].writer].st # "idle"
                        /\ \A q \in ten'[id].standby : proc[q].st # "idle"
                        /\ \A q \in ten'[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten'[id].writer = q)
      BY <1>1 DEF TensorInv
    <2>1. CASE id \notin found
      BY <1>0, <1>1, <2>1 DEF TensorInv
    <2>2. CASE id \in found
      <3>1. ten[id].on /\ Reads(p, ten[id]) /\ ten[id].pub[1] = Dep(p)
        BY <2>2, SeesIffReads DEF Visible, Exists, Reads
      <3>2. /\ ten'[id].ret = ten[id].ret \cup {r}
            /\ ten'[id].pub = ten[id].pub
            /\ ten'[id].sto = ten[id].sto
            /\ ten'[id].writer = IF mode = "write" /\ ten[id].acc = "x" THEN p ELSE ten[id].writer
            /\ ten'[id].wrote = IF mode = "write" /\ ten[id].acc = "x" THEN ten[id].wrote \cup {p} ELSE ten[id].wrote
            /\ ten'[id].standby = IF mode = "standby" /\ ten[id].acc = "x" THEN ten[id].standby \cup {p} ELSE ten[id].standby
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
        BY <1>0, <1>2, <3>1, <3>2, <3>3 DEF TensorInv
    <2> QED
      BY <2>1, <2>2
  <1>5. QuotaBound'
    <2>1. \A d \in Deployments, g \in Gpus : StoragesOf(d, g)' = StoragesOf(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus, NEW s \in Storages
                   PROVE  s \in StoragesOf(d, g)' <=> s \in StoragesOf(d, g)
        BY DEF StoragesOf
      <3>1. \A id \in Ids :
              (ten'[id].on /\ ten'[id].sto = s /\ \E r0 \in ten'[id].ret : r0[1] = d)
              <=> (ten[id].on /\ ten[id].sto = s /\ \E r0 \in ten[id].ret : r0[1] = d)
        <4> SUFFICES ASSUME NEW id \in Ids PROVE
              (ten'[id].on /\ ten'[id].sto = s /\ \E r0 \in ten'[id].ret : r0[1] = d)
              <=> (ten[id].on /\ ten[id].sto = s /\ \E r0 \in ten[id].ret : r0[1] = d)
          OBVIOUS
        <4>1. CASE id \notin found
          BY <1>1, <4>1
        <4>2. CASE id \in found
          <5>1. ten[id].on /\ ten'[id].on /\ ten'[id].sto = ten[id].sto
                /\ ten'[id].ret = ten[id].ret \cup {r}
            <6>1. ten[id] \in TenRec
              BY <1>0 DEF TypeInv, TenType
            <6> QED
              BY <1>1, <4>2, <6>1 DEF Visible, Exists, TenRec
          <5>2. r[1] = ten[id].pub[1]
            BY <1>2, <4>2, SeesIffReads DEF Visible, Reads
          <5>3. ten[id].ret # {} /\ \A r0 \in ten[id].ret : r0[1] = ten[id].pub[1]
            BY <1>0, <5>1 DEF TensorInv
          <5> QED
            BY <5>1, <5>2, <5>3
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>1, <3>1 DEF StoragesOf
    <2>2. \A d \in Deployments, g \in Gpus :
            Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
        OBVIOUS
      <3>1. \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1 DEF WorkerRes, Connected
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <1>1
      <3>4. Usage(d, g)' = Usage(d, g)
        BY <1>0, <1>3, <2>1, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2> QED
      BY <1>0, <2>2 DEF QuotaBound, Fits
  <1>6. ProcInv' /\ TaskInv' /\ ReservedLive'
    BY <1>1, ProcKept, TaskKept, ReservedKept DEF IndInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepPut ==
  ASSUME IndInv, NEW p \in Procs, NEW k \in Keys, NEW l \in Locs, NEW size \in Sizes,
         \E s \in Storages : ~sto[s].on,
         Put(p, {<<k, FreeStorage>>}, {<<FreeStorage, l, size>>})
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv
  <1> DEFINE s0 == FreeStorage
             d == Dep(p)
             r == Retainer(p)
             id0 == <<k, l>>
             puts == {<<k, s0>>}
             news == {<<s0, l, size>>}
             creating == ~Exists(id0)
             replacing == Exists(id0) /\ ~Sees(p, ten[id0])
             reusing == Exists(id0) /\ Sees(p, ten[id0])
             tens1 == [id \in Ids |->
                        IF id = id0 THEN
                          IF creating
                          THEN [on |-> TRUE, acc |-> KeyAccess[k], ret |-> {r}, pub |-> <<d, proc[p].e>>,
                                writer |-> IF KeyAccess[k] = "x" THEN p ELSE None, standby |-> {},
                                sto |-> s0, wrote |-> IF KeyAccess[k] = "x" THEN {p} ELSE {}]
                          ELSE IF replacing
                          THEN [ten[id] EXCEPT !.ret = @ \cup {r}, !.pub = <<d, proc[p].e>>, !.sto = s0]
                          ELSE [ten[id] EXCEPT !.ret = @ \cup {r}]
                        ELSE ten[id]]
             sto1 == [s \in Storages |-> IF s = s0 THEN [on |-> TRUE, size |-> size, loc |-> l] ELSE sto[s]]
  <1>1. s0 \in Storages /\ ~sto[s0].on /\ id0 \in Ids /\ size \in Nat /\ d \in Deployments
        /\ proc[p].st # "idle" /\ proc[p].e \in Epochs /\ r \in Deployments \X Scopes \X Epochs /\ r[1] = d
    <2>1. s0 \in Storages /\ ~sto[s0].on
      BY DEF FreeStorage
    <2>2. Connected(p)
      BY DEF Put
    <2>3. proc[p].st # "idle"
      BY <2>2 DEF Connected
    <2>4. id0 \in Ids /\ size \in Nat /\ d \in Deployments
      BY ProcOfTypes DEF Ids
    <2> QED
      BY <1>0, <2>1, <2>3, <2>4, RetainerType
  <1>2. /\ Connected(p) /\ Held(p)
        /\ Exists(id0) => (ten[id0].acc = "ro" /\ KeyAccess[k] = "ro" /\ ten[id0].pub[1] = d)
        /\ ten' = tens1
        /\ sto' = [s \in Storages |-> IF \E id \in Ids : tens1[id].on /\ tens1[id].sto = s THEN sto1[s] ELSE NoStorage]
        /\ (creating \/ replacing) =>
              \A g \in Gpus : (HasLimit(d, g) /\ g = l /\ size > 0) => Usage(d, g) + size <= Limit(d, g)
        /\ UNCHANGED <<dep, hconn, proc, shot, limits, res, lost, wonly, ts, task, rs>>
    <2> DEFINE new(s) == CHOOSE n \in news : n[1] = s
               idOf(pt) == <<pt[1], new(pt[2])[2]>>
               creatingP(pt) == ~Exists(idOf(pt))
               replacingP(pt) == Exists(idOf(pt)) /\ ~Sees(p, ten[idOf(pt)])
               counted == {pt[2] : pt \in {q \in puts : creatingP(q) \/ (replacingP(q) /\ ~UnadmittedReplace)}}
               added(g) == SumOf({s \in counted : new(s)[2] = g},
                                 [s \in Storages |-> IF s \in counted THEN new(s)[3] ELSE 0])
    <2>1. new(s0) = <<s0, l, size>> /\ idOf(<<k, s0>>) = id0
      OBVIOUS
    <2>2. creatingP(<<k, s0>>) = creating /\ replacingP(<<k, s0>>) = replacing
      BY <2>1
    <2>3. ten' = tens1 /\ sto' = [s \in Storages |-> IF \E id \in Ids : tens1[id].on /\ tens1[id].sto = s
                                                     THEN sto1[s] ELSE NoStorage]
      <3>1. \A id \in Ids : (\E pt \in puts : idOf(pt) = id) <=> id = id0
        BY <2>1
      <3>2. \A id \in Ids : (id = id0) => (CHOOSE q \in puts : idOf(q) = id) = <<k, s0>>
        BY <2>1
      <3>3. \A s \in Storages : (\E n \in news : n[1] = s) <=> s = s0
        OBVIOUS
      <3>4. [s \in Storages |-> IF \E n \in news : n[1] = s
                                THEN [on |-> TRUE, size |-> new(s)[3], loc |-> new(s)[2]] ELSE sto[s]] = sto1
        BY <2>1, <3>3
      <3> QED
        BY <2>1, <2>2, <3>1, <3>2, <3>4 DEF Put
    <2>4. ASSUME creating \/ replacing, NEW g \in Gpus, HasLimit(d, g), g = l, size > 0
          PROVE  Usage(d, g) + size <= Limit(d, g)
      <3>1. counted = {s0}
        BY <2>2, <2>4, DesignOff
      <3>2. {s \in counted : new(s)[2] = g} = {s0}
        BY <2>1, <2>4, <3>1
      <3>3. added(g) = size
        <4> DEFINE f == [s \in Storages |-> IF s \in counted THEN new(s)[3] ELSE 0]
        <4>1. {s0} = {} \cup {s0} /\ s0 \notin {} /\ f[s0] = size
          BY <1>1, <2>1, <3>1
        <4>2. SumOf({s0}, f) = f[s0] + SumOf({}, f)
          BY <1>1, <4>1, FS_EmptySet, SumOfAdd
        <4> QED
          BY <1>1, <3>2, <4>1, <4>2, SumOfEmpty
      <3>4. Usage(d, g) + added(g) <= Limit(d, g)
        BY <2>4, <3>3, DesignOff DEF Put
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>1, <2>3, <2>4, DesignOff DEF Put
  <1>3. TypeInv'
    <2>1. TenType'
      <3> SUFFICES ASSUME NEW id \in Ids PROVE ten'[id] \in TenRec
        BY <1>2 DEF TenType
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <1>1, <1>2, <3>1 DEF TenRec
    <2>2. sto1 \in [Storages -> StoRec]
      BY <1>0, <1>1 DEF TypeInv, StoType, StoRec
    <2>3. StoType'
      BY <1>2, <2>2, NoStorageType DEF StoType
    <2> QED
      BY <1>0, <1>2, <2>1, <2>3 DEF TypeInv, DepType, HconnType, ProcType, ShotType,
         LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
  <1>4. TensorInv'
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                 PROVE  /\ ten'[id].ret # {}
                        /\ ten'[id].pub[1] \in Deployments
                        /\ \A r0 \in ten'[id].ret : r0[1] = ten'[id].pub[1]
                        /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
                        /\ ten'[id].writer # None => proc[ten'[id].writer].st # "idle"
                        /\ \A q \in ten'[id].standby : proc[q].st # "idle"
                        /\ \A q \in ten'[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten'[id].writer = q)
      BY <1>2 DEF TensorInv
    <2>1. CASE id # id0
      <3>1. ten'[id] = ten[id] /\ ten[id].sto \in Storages /\ sto[ten[id].sto].on
        BY <1>0, <1>2, <2>1 DEF TensorInv
      <3>2. ten[id].sto # s0
        BY <1>1, <3>1
      <3>3. sto'[ten'[id].sto] = sto[ten[id].sto]
        BY <1>2, <3>1, <3>2
      <3> QED
        BY <1>0, <3>1, <3>3 DEF TensorInv
    <2>2. CASE id = id0 /\ creating
      <3>1. sto'[s0] = [on |-> TRUE, size |-> size, loc |-> l]
        BY <1>1, <1>2, <2>2
      <3> QED
        BY <1>1, <1>2, <2>2, <3>1
    <2>3. CASE id = id0 /\ replacing
      <3>1. ten[id0].on /\ ten[id0].pub[1] = d /\ ten[id0] \in TenRec
        BY <1>0, <1>2, <2>3 DEF Exists, TypeInv, TenType
      <3>2. /\ ten'[id0].ret = ten[id0].ret \cup {r}
            /\ ten'[id0].pub = <<d, proc[p].e>>
            /\ ten'[id0].sto = s0
            /\ ten'[id0].writer = ten[id0].writer
            /\ ten'[id0].standby = ten[id0].standby
            /\ ten'[id0].wrote = ten[id0].wrote
        BY <1>1, <1>2, <2>3, <3>1 DEF TenRec
      <3>3. sto'[s0] = [on |-> TRUE, size |-> size, loc |-> l]
        BY <1>1, <1>2, <2>3, <3>2
      <3> QED
        BY <1>0, <1>1, <2>3, <3>1, <3>2, <3>3 DEF TensorInv
    <2>4. CASE id = id0 /\ reusing
      <3>1. ten[id0].on /\ ten[id0].pub[1] = d /\ ten[id0] \in TenRec
        BY <1>0, <1>2, <2>4 DEF Exists, TypeInv, TenType
      <3>2. ten[id0].sto \in Storages /\ sto[ten[id0].sto].on /\ ten[id0].sto # s0
        BY <1>0, <1>1, <3>1 DEF TensorInv
      <3>3. /\ ten'[id0].ret = ten[id0].ret \cup {r}
            /\ ten'[id0].pub = ten[id0].pub
            /\ ten'[id0].sto = ten[id0].sto
            /\ ten'[id0].writer = ten[id0].writer
            /\ ten'[id0].standby = ten[id0].standby
            /\ ten'[id0].wrote = ten[id0].wrote
        BY <1>1, <1>2, <2>4, <3>1 DEF TenRec
      <3>4. sto'[ten'[id0].sto] = sto[ten[id0].sto]
        BY <1>1, <1>2, <2>4, <3>2, <3>3
      <3> QED
        BY <1>0, <1>1, <2>4, <3>1, <3>2, <3>3, <3>4 DEF TensorInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>5. QuotaBound'
    <2> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus, HasLimit(d0, g)'
                 PROVE  Usage(d0, g)' <= Limit(d0, g)'
      BY DEF QuotaBound, Fits
    <2>1. HasLimit(d0, g) /\ Limit(d0, g)' = Limit(d0, g) /\ Limit(d0, g) \in Nat
          /\ Usage(d0, g) \in Nat /\ Usage(d0, g) <= Limit(d0, g)
      BY <1>0, <1>2, LimitNat, UsageNat DEF TypeInv, HasLimit, Stated, Limit, QuotaBound, Fits
    <2>2. \A s \in Storages : s # s0 /\ sto'[s].on => sto'[s] = sto[s]
      BY <1>2 DEF NoStorage
    <2>3. \A s \in StoragesOf(d0, g)' : s # s0 => s \in StoragesOf(d0, g) /\ sto'[s].size = sto[s].size
      <3> SUFFICES ASSUME NEW s \in StoragesOf(d0, g)', s # s0
                   PROVE  s \in StoragesOf(d0, g) /\ sto'[s].size = sto[s].size
        OBVIOUS
      <3>1. s \in Storages /\ sto'[s].on /\ sto'[s].loc = g /\ sto'[s] = sto[s]
        BY <2>2 DEF StoragesOf
      <3>2. PICK id \in Ids : ten'[id].on /\ ten'[id].sto = s /\ \E r0 \in ten'[id].ret : r0[1] = d0
        BY DEF StoragesOf
      <3>3. ten[id].on /\ ten[id].sto = s /\ \E r0 \in ten[id].ret : r0[1] = d0
        <4>1. CASE id # id0
          BY <1>2, <3>2, <4>1
        <4>2. CASE id = id0
          <5>0. ten[id0] \in TenRec
            BY <1>0, <1>1 DEF TypeInv, TenType
          <5>1. reusing
            BY <1>1, <1>2, <3>2, <4>2, <5>0 DEF TenRec
          <5>2. ten[id0].on /\ ten[id0].sto = s /\ ten[id0].pub[1] = d
            BY <1>1, <1>2, <3>2, <4>2, <5>0, <5>1 DEF Exists, TenRec
          <5>3. ten[id0].ret # {} /\ \A r0 \in ten[id0].ret : r0[1] = d
            BY <1>0, <1>1, <5>2 DEF TensorInv
          <5>4. ten'[id0].ret = ten[id0].ret \cup {r}
            BY <1>1, <1>2, <5>0, <5>1 DEF TenRec
          <5>5. d0 = d
            BY <1>1, <3>2, <4>2, <5>3, <5>4
          <5> QED
            BY <4>2, <5>2, <5>3, <5>5
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>3 DEF StoragesOf
    <2>4. s0 \in StoragesOf(d0, g)' => (d0 = d /\ g = l /\ (creating \/ replacing) /\ sto'[s0].size = size)
      <3> SUFFICES ASSUME s0 \in StoragesOf(d0, g)'
                   PROVE  d0 = d /\ g = l /\ (creating \/ replacing) /\ sto'[s0].size = size
        OBVIOUS
      <3>1. sto'[s0].on /\ sto'[s0].loc = g
            /\ \E id \in Ids : ten'[id].on /\ ten'[id].sto = s0 /\ \E r0 \in ten'[id].ret : r0[1] = d0
        BY DEF StoragesOf
      <3>2. PICK id \in Ids : ten'[id].on /\ ten'[id].sto = s0 /\ \E r0 \in ten'[id].ret : r0[1] = d0
        BY <3>1
      <3>3. id = id0 /\ (creating \/ replacing)
        <4>1. \A id1 \in Ids : ten[id1].on => ten[id1].sto # s0
          BY <1>0, <1>1 DEF TensorInv
        <4>2. ten[id0] \in TenRec
          BY <1>0, <1>1 DEF TypeInv, TenType
        <4> QED
          BY <1>1, <1>2, <3>2, <4>1, <4>2 DEF Exists, TenRec
      <3>4. sto'[s0] = [on |-> TRUE, size |-> size, loc |-> l]
        BY <1>1, <1>2, <3>2
      <3>5. d0 = d
        <4>1. ten[id0] \in TenRec
          BY <1>0, <1>1 DEF TypeInv, TenType
        <4>2. \A r0 \in ten'[id0].ret : r0[1] = d
          BY <1>0, <1>1, <1>2, <3>3, <4>1 DEF TensorInv, Exists, TenRec
        <4> QED
          BY <3>2, <3>3, <4>2
      <3> QED
        BY <3>1, <3>3, <3>4, <3>5
    <2>5. CASE s0 \notin StoragesOf(d0, g)'
      <3>1. StoragesOf(d0, g)' \subseteq StoragesOf(d0, g)
            /\ \A s \in StoragesOf(d0, g)' : sto'[s].size <= sto[s].size
        BY <1>0, <2>3, <2>5 DEF TypeInv, StoType, StoRec, StoragesOf
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
        <4> SUFFICES ASSUME NEW s \in Scopes, NEW e0 \in Epochs, NEW i \in Items
                     PROVE  WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
          OBVIOUS
        <4>1. WorkerRes(d0, s, e0, <<g, i>>, res, lost)' = WorkerRes(d0, s, e0, <<g, i>>, res, lost)
          BY <1>2 DEF WorkerRes, Connected
        <4>2. WorkerRes(d0, s, e0, <<g, i>>, res, lost) \in Nat
          BY <1>0, WorkerResSetProps DEF TypeInv, ResType, LostType, Slots
        <4> QED
          BY <4>1, <4>2
      <3>3. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
        BY <1>0, <1>2 DEF TypeInv, TsType, TsRec, Slots
      <3>4. Usage(d0, g)' <= Usage(d0, g)
        BY <1>0, <1>3, <3>1, <3>2, <3>3, UsageLe
      <3>5. Usage(d0, g)' \in Nat
        BY <1>3, UsageNatP
      <3> QED
        BY <2>1, <3>4, <3>5
    <2>6. CASE s0 \in StoragesOf(d0, g)'
      <3>1. d0 = d /\ g = l /\ (creating \/ replacing) /\ sto'[s0].size = size
        BY <2>4, <2>6
      <3>2. s0 \notin StoragesOf(d0, g)
        BY <1>1 DEF StoragesOf
      <3> DEFINE fSto == [s \in Storages |-> sto[s].size]
                 fStoP == [s \in Storages |-> sto'[s].size]
                 fComb == [s \in Storages |-> IF s = s0 THEN size ELSE sto[s].size]
      <3>3. StoragesOf(d0, g)' \subseteq StoragesOf(d0, g) \cup {s0}
        BY <2>3
      <3>4. IsFiniteSet(StoragesOf(d0, g)) /\ IsFiniteSet(StoragesOf(d0, g)')
            /\ IsFiniteSet(StoragesOf(d0, g) \cup {s0})
        BY QuotaFiniteness, QuotaFinitenessP, FS_AddElement
      <3>5. SumOf(StoragesOf(d0, g)', fStoP) = SumOf(StoragesOf(d0, g)', fComb)
        <4>1. \A s \in StoragesOf(d0, g)' : fStoP[s] \in Nat /\ fStoP[s] = fComb[s]
          BY <1>1, <1>3, <2>3, <3>1 DEF TypeInv, StoType, StoRec, StoragesOf
        <4> QED
          BY <3>4, <4>1, SumOfEq
      <3>6. SumOf(StoragesOf(d0, g)', fComb) <= SumOf(StoragesOf(d0, g) \cup {s0}, fComb)
        <4>1. \A s \in StoragesOf(d0, g) \cup {s0} : fComb[s] \in Nat
          BY <1>0, <1>1 DEF TypeInv, StoType, StoRec, StoragesOf
        <4> QED
          BY <3>3, <3>4, <4>1, SumOfSubset
      <3>7. SumOf(StoragesOf(d0, g) \cup {s0}, fComb) = size + SumOf(StoragesOf(d0, g), fSto)
        <4>1. \A s \in StoragesOf(d0, g) \cup {s0} : fComb[s] \in Nat
          BY <1>0, <1>1 DEF TypeInv, StoType, StoRec, StoragesOf
        <4>2. SumOf(StoragesOf(d0, g) \cup {s0}, fComb) = fComb[s0] + SumOf(StoragesOf(d0, g), fComb)
          BY <3>2, <3>4, <4>1, SumOfAdd
        <4>3. SumOf(StoragesOf(d0, g), fComb) = SumOf(StoragesOf(d0, g), fSto)
          <5>1. \A s \in StoragesOf(d0, g) : fComb[s] \in Nat /\ fComb[s] = fSto[s]
            BY <1>0, <3>2 DEF TypeInv, StoType, StoRec, StoragesOf
          <5> QED
            BY <3>4, <5>1, SumOfEq
        <4>4. fComb[s0] = size
          BY <1>1
        <4> QED
          BY <4>2, <4>3, <4>4
      <3>8. Usage(d0, g)' <= Usage(d0, g) + size
        <4>1. SumOf(StoragesOf(d0, g)', fStoP) \in Nat /\ SumOf(StoragesOf(d0, g), fSto) \in Nat
              /\ SumOf(Scopes \X Epochs \X Items,
                       [y \in Scopes \X Epochs \X Items |-> WorkerRes(d0, y[1], y[2], <<g, y[3]>>, res, lost)]) \in Nat
              /\ SumOf(Items, [i \in Items |-> ts.res[<<g, i>>]]) \in Nat
          BY <1>0, <1>3, UsageOfNat, UsageNatP DEF TypeInv, ResType, LostType, TsType, TsRec
        <4>2. \A y \in Scopes \X Epochs \X Items :
                WorkerRes(d0, y[1], y[2], <<g, y[3]>>, res, lost)' = WorkerRes(d0, y[1], y[2], <<g, y[3]>>, res, lost)
          BY <1>2 DEF WorkerRes, Connected
        <4>3. SumOf(Scopes \X Epochs \X Items,
                    [y \in Scopes \X Epochs \X Items |-> WorkerRes(d0, y[1], y[2], <<g, y[3]>>, res, lost)'])
              = SumOf(Scopes \X Epochs \X Items,
                      [y \in Scopes \X Epochs \X Items |-> WorkerRes(d0, y[1], y[2], <<g, y[3]>>, res, lost)])
          BY <4>2
        <4>4. SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) = SumOf(Items, [i \in Items |-> ts.res[<<g, i>>]])
          BY <1>2
        <4> QED
          BY <1>1, <3>5, <3>6, <3>7, <4>1, <4>3, <4>4 DEF Usage, UsageOf
      <3>9. Usage(d0, g) + size <= Limit(d0, g)
        <4>1. CASE size = 0
          BY <2>1, <4>1
        <4>2. CASE size > 0
          BY <1>2, <2>1, <3>1, <4>2
        <4> QED
          BY <1>1, <4>1, <4>2
      <3>10. Usage(d0, g)' \in Nat
        BY <1>3, UsageNatP
      <3> QED
        BY <1>1, <2>1, <3>8, <3>9, <3>10
    <2> QED
      BY <2>5, <2>6
  <1>6. ProcInv' /\ TaskInv' /\ ReservedLive'
    BY <1>2, ProcKept, TaskKept, ReservedKept DEF IndInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepPromoteWait ==
  ASSUME IndInv, NEW p \in Procs, NEW id \in Ids, PromoteWait(p, id)
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv
    BY DEF IndInv
  <1>1. /\ Exists(id)
        /\ shot' = [q \in Procs |-> IF q \in PromoteVictims(p, id) /\ shot[q] = "none" THEN "killing" ELSE shot[q]]
        /\ UNCHANGED <<dep, hconn, proc, ten, sto, limits, res, lost, wonly, ts, task, rs>>
    BY DEF PromoteWait
  <1>2. TypeInv'
    <2>1. ShotType'
      BY <1>0, <1>1 DEF TypeInv, ShotType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
  <1>3. ProcInv'
    <2> SUFFICES ASSUME NEW q \in Procs
                 PROVE  /\ proc[q].st = "idle" => ~proc[q].alive /\ shot'[q] = "none"
                        /\ proc[q].st # "idle" => proc[q].e \in Epochs
                        /\ shot'[q] = "done" => proc[q].st # "idle" /\ ~proc[q].alive
      BY <1>1 DEF ProcInv
    <2>1. proc[q].st = "idle" => q \notin PromoteVictims(p, id)
      BY <1>0, <1>1 DEF PromoteVictims, TensorInv, Exists
    <2>2. shot'[q] = "done" => shot[q] = "done"
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF ProcInv
  <1>4. TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound'
    BY <1>1, TensorKept, TaskKept, ReservedKept, QuotaKept DEF IndInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepPromote ==
  ASSUME IndInv, NEW p \in Procs, NEW id \in Ids, Promote(p, id)
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv
  <1>1. /\ Connected(p) /\ Exists(id) /\ PromoteVictims(p, id) = {}
        /\ ten' = [ten EXCEPT ![id].writer = p, ![id].standby = @ \ {p}, ![id].wrote = @ \cup {p}]
        /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, res, lost, wonly, ts, task, rs>>
    BY DesignOff DEF Promote
  <1>2. proc[p].st # "idle"
    BY <1>1 DEF Connected
  <1>3. TypeInv'
    <2>1. TenType'
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3>2. [ten[id] EXCEPT !.writer = p, !.standby = @ \ {p}, !.wrote = @ \cup {p}] \in TenRec
        BY <3>1 DEF TenRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, TenType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, StoType,
         LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
  <1>4. TensorInv'
    <2> SUFFICES ASSUME NEW id0 \in Ids, ten'[id0].on
                 PROVE  /\ ten'[id0].ret # {}
                        /\ ten'[id0].pub[1] \in Deployments
                        /\ \A r0 \in ten'[id0].ret : r0[1] = ten'[id0].pub[1]
                        /\ ten'[id0].sto \in Storages /\ sto[ten'[id0].sto].on
                        /\ ten'[id0].writer # None => proc[ten'[id0].writer].st # "idle"
                        /\ \A q \in ten'[id0].standby : proc[q].st # "idle"
                        /\ \A q \in ten'[id0].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten'[id0].writer = q)
      BY <1>1 DEF TensorInv
    <2>1. CASE id0 # id
      BY <1>0, <1>1, <2>1 DEF TensorInv, TypeInv, TenType
    <2>2. CASE id0 = id
      <3>1. /\ ten'[id].ret = ten[id].ret /\ ten'[id].pub = ten[id].pub /\ ten'[id].sto = ten[id].sto
            /\ ten'[id].writer = p /\ ten'[id].standby = ten[id].standby \ {p}
            /\ ten'[id].wrote = ten[id].wrote \cup {p}
        <4>1. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4> QED
          BY <1>0, <1>1, <4>1 DEF TypeInv, TenType, TenRec
      <3>2. \A q \in ten'[id].wrote : proc[q].alive => ten'[id].writer = q
        <4> SUFFICES ASSUME NEW q \in ten'[id].wrote, proc[q].alive PROVE ten'[id].writer = q
          OBVIOUS
        <4>1. CASE q = p
          BY <3>1, <4>1
        <4>2. CASE q # p
          <5>1. q \in ten[id].wrote /\ ten[id].writer = q
            BY <1>0, <1>1, <3>1, <4>2 DEF TensorInv, Exists
          <5>2. q \in Procs /\ q # None
            BY <1>0, <5>1 DEF TypeInv, TenType, TenRec
          <5>3. shot[q] = "done"
            BY <1>1, <4>2, <5>1, <5>2 DEF PromoteVictims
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
  <1>5. QuotaBound'
    <2>1. \A id0 \in Ids : ten'[id0].on = ten[id0].on /\ ten'[id0].sto = ten[id0].sto /\ ten'[id0].ret = ten[id0].ret
      <3> SUFFICES ASSUME NEW id0 \in Ids PROVE
            ten'[id0].on = ten[id0].on /\ ten'[id0].sto = ten[id0].sto /\ ten'[id0].ret = ten[id0].ret
        OBVIOUS
      <3>1. ten[id0] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <1>0, <1>1, <3>1 DEF TypeInv, TenType, TenRec
    <2>2. \A d \in Deployments, g \in Gpus : StoragesOf(d, g)' = StoragesOf(d, g)
      BY <1>1, <2>1 DEF StoragesOf
    <2>3. \A d \in Deployments, g \in Gpus :
            Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
        OBVIOUS
      <3>1. \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1 DEF WorkerRes, Connected
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <1>1
      <3>4. Usage(d, g)' = Usage(d, g)
        BY <1>0, <1>3, <2>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2> QED
      BY <1>0, <2>3 DEF QuotaBound, Fits
  <1>6. ProcInv' /\ TaskInv' /\ ReservedLive'
    BY <1>1, ProcKept, TaskKept, ReservedKept DEF IndInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepReleaseWrite ==
  ASSUME IndInv, NEW p \in Procs, NEW C, ReleaseWrite(p, C)
  PROVE  IndInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv
  <1>1. /\ ten' = [id \in Ids |-> IF id[1] \in C /\ Exists(id) /\ ten[id].writer = p
                                  THEN [ten[id] EXCEPT !.writer = None, !.wrote = @ \ {p}] ELSE ten[id]]
        /\ UNCHANGED <<dep, hconn, proc, shot, sto, limits, res, lost, wonly, ts, task, rs>>
    BY DEF ReleaseWrite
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
         LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
  <1>3. TensorInv'
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                 PROVE  /\ ten'[id].ret # {}
                        /\ ten'[id].pub[1] \in Deployments
                        /\ \A r0 \in ten'[id].ret : r0[1] = ten'[id].pub[1]
                        /\ ten'[id].sto \in Storages /\ sto[ten'[id].sto].on
                        /\ ten'[id].writer # None => proc[ten'[id].writer].st # "idle"
                        /\ \A q \in ten'[id].standby : proc[q].st # "idle"
                        /\ \A q \in ten'[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten'[id].writer = q)
      BY <1>1 DEF TensorInv
    <2>1. CASE id[1] \in C /\ Exists(id) /\ ten[id].writer = p
      <3>1. /\ ten'[id].ret = ten[id].ret /\ ten'[id].pub = ten[id].pub /\ ten'[id].sto = ten[id].sto
            /\ ten'[id].standby = ten[id].standby /\ ten'[id].writer = None
            /\ ten'[id].wrote = ten[id].wrote \ {p}
        <4>1. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4> QED
          BY <1>1, <2>1, <4>1 DEF TenRec
      <3>2. \A q \in ten'[id].wrote : ~proc[q].alive
        BY <1>0, <2>1, <3>1 DEF TensorInv, Exists
      <3> QED
        BY <1>0, <2>1, <3>1, <3>2 DEF TensorInv, Exists
    <2>2. CASE ~(id[1] \in C /\ Exists(id) /\ ten[id].writer = p)
      BY <1>0, <1>1, <2>2 DEF TensorInv
    <2> QED
      BY <2>1, <2>2
  <1>4. QuotaBound'
    <2>1. \A id \in Ids : ten'[id].on = ten[id].on /\ ten'[id].sto = ten[id].sto /\ ten'[id].ret = ten[id].ret
      <3> SUFFICES ASSUME NEW id \in Ids PROVE
            ten'[id].on = ten[id].on /\ ten'[id].sto = ten[id].sto /\ ten'[id].ret = ten[id].ret
        OBVIOUS
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <1>1, <3>1 DEF TenRec
    <2>2. \A d \in Deployments, g \in Gpus : StoragesOf(d, g)' = StoragesOf(d, g)
      BY <1>1, <2>1 DEF StoragesOf
    <2>3. \A d \in Deployments, g \in Gpus :
            Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
        OBVIOUS
      <3>1. \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1 DEF WorkerRes, Connected
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <1>1
      <3>4. Usage(d, g)' = Usage(d, g)
        BY <1>0, <1>2, <2>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2> QED
      BY <1>0, <2>3 DEF QuotaBound, Fits
  <1>5. ProcInv' /\ TaskInv' /\ ReservedLive'
    BY <1>1, ProcKept, TaskKept, ReservedKept DEF IndInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepReserve ==
  ASSUME IndInv, NEW p \in Procs, NEW g \in Gpus, NEW lim \in Limits \cup {0},
         NEW i \in Items, NEW b \in Bytes \cup {0}, Reserve(p, g, lim, {<<i, b>>})
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv
  <1> DEFINE R == {<<i, b>>}
             d == Dep(p)
             key == Retainer(p)
             limits1 == IF lim = 0 THEN limits ELSE [limits EXCEPT ![<<d, g, proc[p].e>>] = lim]
             res1 == [res EXCEPT ![p] = Reserved(res[p], g, R)]
             lost1 == [lost EXCEPT ![key] = [x \in Slots |-> IF x[1] = g /\ \E y \in R : y[1] = x[2] THEN 0 ELSE lost[key][x]]]
             stated1 == Stated(d, g, limits1)
  <1>1. /\ Connected(p) /\ Current(p)
        /\ stated1 # {} => ~(UsageOf(d, g, res1, lost1, ts.res) > Min(stated1))
        /\ limits' = limits1 /\ res' = res1 /\ lost' = lost1
        /\ wonly' = IF \E y \in R : y[2] > 0 THEN wonly \ {<<d, proc[p].e>>} ELSE wonly
        /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, ts, task, rs>>
    BY AdmittedIff, OverrunIff DEF Reserve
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
         ShotType, TenType, StoType, TsType, TaskType, RsType
  <1>4. ReservedLive'
    BY <1>0, <1>1 DEF ReservedLive, Connected, TypeInv, ResType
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
        <4> SUFFICES ASSUME NEW s \in Scopes, NEW e0 \in Epochs, NEW j \in Items
                     PROVE  WorkerRes(d0, s, e0, <<g0, j>>, res, lost)' = WorkerRes(d0, s, e0, <<g0, j>>, res, lost)
          OBVIOUS
        <4>1. \A q \in Procs : Dep(q) = d0 => res'[q][<<g0, j>>] = res[q][<<g0, j>>]
          BY <1>0, <1>1, <2>2 DEF Reserved, Slots, TypeInv, ResType
        <4>2. lost'[<<d0, s, e0>>][<<g0, j>>] = lost[<<d0, s, e0>>][<<g0, j>>]
          BY <1>0, <1>1, <1>2, <2>2 DEF Retainer, Slots, TypeInv, LostType
        <4> QED
          BY <1>1, <4>1, <4>2 DEF WorkerRes, Connected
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
  <1>6. ProcInv' /\ TensorInv' /\ TaskInv'
    BY <1>1, ProcKept, TensorKept, TaskKept DEF IndInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv
=============================================================================
