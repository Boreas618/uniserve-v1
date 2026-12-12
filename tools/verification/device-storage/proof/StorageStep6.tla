---------------------------- MODULE StorageStep6 ----------------------------
(***************************************************************************)
(* The inductive step for the derived storages: Derive and DeriveEnd keep  *)
(* IndInv, and every step of Next keeps DeriveInv (DeriveStep), action by  *)
(* action: a step that keeps the tasks and the storages, one that changes  *)
(* only tasks' fields other than their derivation's, one that settles the  *)
(* storages, and the steps that create, free or fill storages.             *)
(***************************************************************************)
EXTENDS StorageStep5

USE Assumptions DEF Design, WellFormed

(* No derivation that copies ends in the step.                              *)
DstKept == \A t \in Tasks : task[t].dst = "copying" => task'[t].dst = "copying"

-----------------------------------------------------------------------------
THEOREM StepDerive ==
  ASSUME IndInv, NEW p \in Procs, NEW t \in Tasks, NEW k \in Keys, NEW l \in Locs, NEW s \in Storages,
         NEW b \in Sizes, NEW srcs \in SUBSET Ids, NEW prio \in Priorities,
         Derive(p, t, k, l, s, b, srcs, prio)
  PROVE  IndInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound /\ TaskInv /\ DeriveInv
    BY DEF IndInv, CoreInv
  <1> DEFINE d == Dep(p)
             rec == [on |-> TRUE, size |-> b, loc |-> l, dep |-> d, st |-> "allocating",
                     holder |-> "derive", origin |-> None]
             trec == [st |-> "run", owner |-> p, prio |-> prio, regions |-> srcs,
                      cancel |-> FALSE, deadline |-> FALSE, left |-> Chunks, inflight |-> FALSE,
                      reaped |-> FALSE, dkey |-> k, dsto |-> s, dst |-> "copying"]
  <1>1. /\ task[t].st = "free" /\ ~sto[s].on
        /\ Admits(d, l, b, 0)
        /\ DeviceAdmits(l, b, 0)
        /\ task' = [task EXCEPT ![t] = trec]
        /\ sto' = [sto EXCEPT ![s] = rec]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DesignOff DEF Derive
  <1>2. d \in Deployments /\ b \in Nat /\ prio \in Nat /\ Chunks \in Nat
    BY ProcOfTypes
  <1>3. /\ \A u \in Storages \ {s} : sto'[u] = sto[u]
        /\ sto'[s] = rec
        /\ \A u \in Tasks \ {t} : task'[u] = task[u]
        /\ task'[t] = trec
    BY <1>0, <1>1 DEF TypeInv, StoType, TaskType
  <1>4. TypeInv'
    <2>1. StoType'
      BY <1>0, <1>1, <1>2 DEF TypeInv, StoType, StoRec
    <2>2. TaskType'
      BY <1>0, <1>1, <1>2 DEF TypeInv, TaskType, TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>5. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto # s /\ ten[id].sto \in Storages
      BY <1>0, <1>1 DEF TensorInv
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>3, <2>1
    <2>3. \A u \in Storages : sto'[u].on =>
            /\ sto'[u].dep \in Deployments /\ sto'[u].loc \in Locs /\ sto'[u].st # "none"
            /\ sto'[u].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = u
      <3> SUFFICES ASSUME NEW u \in Storages, sto'[u].on
                   PROVE  /\ sto'[u].dep \in Deployments /\ sto'[u].loc \in Locs /\ sto'[u].st # "none"
                          /\ sto'[u].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = u
        OBVIOUS
      <3>1. CASE u = s
        BY <1>2, <1>3, <3>1
      <3>2. CASE u # s
        BY <1>0, <1>3, <3>2 DEF TensorInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <1>1, <2>2, <2>3, StoragesOnly
  <1>6. QuotaBound'
    <2>1. \A u \in Storages \ {s} : sto'[u] = sto[u] \/ ~sto'[u].on
      BY <1>3
    <2>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                        /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                        /\ (sto'[s].loc \in Gpus /\ HasLimit(sto'[s].dep, sto'[s].loc)) =>
                             Usage(sto'[s].dep, sto'[s].loc) + sto'[s].size
                               <= Limit(sto'[s].dep, sto'[s].loc) + (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>1, <1>2, <1>3 DEF Admits
    <2> QED
      BY <1>0, <1>1, <1>4, <2>1, <2>2, QuotaStorages
  <1>10. DeviceInv'
    <2>1. \A u \in Storages \ {s} : sto'[u] = sto[u] \/ ~sto'[u].on
      BY <1>3
    <2>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                        /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                        /\ (sto'[s].loc \in Gpus /\ room[sto'[s].loc].on) =>
                             DeviceUsage(sto'[s].loc) + sto'[s].size
                               <= room[sto'[s].loc].bytes + (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>1, <1>2, <1>3 DEF DeviceAdmits
    <2> QED
      BY <1>0, <1>1, <1>4, <2>1, <2>2, DeviceStorages DEF IndInv, CoreInv
  <1>7. TaskInv'
    <2>1. task'[t].st = "run" /\ ~task'[t].reaped /\ ~task'[t].inflight
      BY <1>3
    <2> QED
      BY <1>0, <1>1, <1>3, <2>1 DEF TaskInv
  <1>8. ProcInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1>9. DeriveInv'
    <2>1. task[t].dst # "copying"
      BY <1>0, <1>1 DEF DeriveInv
    <2>2. \A u \in Tasks : task[u].dst = "copying" => task[u].dsto # s /\ task[u].dsto \in Storages
      BY <1>0, <1>1 DEF DeriveInv
    <2>3. ASSUME NEW u \in Tasks, task'[u].dst = "copying"
          PROVE  /\ task'[u].dsto \in Storages /\ sto'[task'[u].dsto].on
                 /\ sto'[task'[u].dsto].holder = "derive" /\ sto'[task'[u].dsto].st = "allocating"
                 /\ task'[u].owner \in Procs /\ sto'[task'[u].dsto].dep = Dep(task'[u].owner)
                 /\ task'[u].dkey \in Keys
                 /\ task'[u].st # "free"
      <3>1. CASE u = t
        BY <1>3, <3>1
      <3>2. CASE u # t
        <4>1. task'[u] = task[u] /\ task[u].dst = "copying"
          BY <1>3, <2>3, <3>2
        <4>2. task[u].dsto # s /\ task[u].dsto \in Storages
          BY <2>2, <4>1
        <4>3. sto'[task[u].dsto] = sto[task[u].dsto]
          BY <1>3, <4>2
        <4> QED
          BY <1>0, <4>1, <4>2, <4>3 DEF DeriveInv
      <3> QED
        BY <3>1, <3>2
    <2>4. ASSUME NEW u \in Tasks, NEW v \in Tasks,
                 task'[u].dst = "copying", task'[v].dst = "copying", task'[u].dsto = task'[v].dsto
          PROVE  u = v
      <3>1. CASE u = t /\ v # t
        <4>1. task'[v] = task[v] /\ task[v].dst = "copying"
          BY <1>3, <2>4, <3>1
        <4> QED
          BY <1>3, <2>2, <2>4, <3>1, <4>1
      <3>2. CASE u # t /\ v = t
        <4>1. task'[u] = task[u] /\ task[u].dst = "copying"
          BY <1>3, <2>4, <3>2
        <4> QED
          BY <1>3, <2>2, <2>4, <3>2, <4>1
      <3>3. CASE u # t /\ v # t
        BY <1>0, <1>3, <2>4, <3>3 DEF DeriveInv
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>5. \A u \in Storages : (sto'[u].on /\ sto'[u].holder = "derive") => sto'[u].st = "allocating"
      BY <1>0, <1>3 DEF DeriveInv
    <2> QED
      BY <2>3, <2>4, <2>5 DEF DeriveInv
  <1> QED
    BY <1>1, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv, CoreInv, DepInv

(* A derivation's start ends none: its task was free, so not copying.       *)
LEMMA DeriveDst ==
  ASSUME IndInv, NEW p \in Procs, NEW t \in Tasks, NEW k \in Keys, NEW l \in Locs, NEW s \in Storages,
         NEW b \in Sizes, NEW srcs \in SUBSET Ids, NEW prio \in Priorities,
         Derive(p, t, k, l, s, b, srcs, prio)
  PROVE  DstKept
  <1>1. task[t].st = "free" /\ task' = [task EXCEPT ![t] = [st |-> "run", owner |-> p, prio |-> prio, regions |-> srcs,
                                       cancel |-> FALSE, deadline |-> FALSE, left |-> Chunks, inflight |-> FALSE,
                                       reaped |-> FALSE, dkey |-> k, dsto |-> s, dst |-> "copying"]]
    BY DEF Derive
  <1>2. task[t].dst # "copying" /\ \A u \in Tasks \ {t} : task'[u] = task[u]
    BY <1>1 DEF IndInv, CoreInv, DeriveInv, TypeInv, TaskType
  <1> QED
    BY <1>2 DEF DstKept

-----------------------------------------------------------------------------
THEOREM StepDeriveEnd ==
  ASSUME IndInv, NEW t \in Tasks, NEW b \in Sizes, DeriveEnd(t, b)
  PROVE  IndInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound /\ TaskInv /\ DeriveInv
    BY DEF IndInv, CoreInv
  <1> DEFINE p == task[t].owner
             s == task[t].dsto
             l == sto[s].loc
             id == <<task[t].dkey, l>>
             ok == DeriveOK(t, b)
             trec == [on |-> TRUE, acc |-> "ro", ret |-> {Retainer(p)},
                      pub |-> <<Dep(p), proc[p].e>>, writer |-> None, standby |-> {},
                      sto |-> s, wrote |-> {}, off |-> 0, len |-> sto[s].size]
             srec == [sto[s] EXCEPT !.size = b, !.st = "retained", !.holder = None]
  <1>1. /\ task[t].dst = "copying" /\ task[t].st \in {"done", "orphan"} /\ sto[s].size <= b
        /\ ten' = IF ok THEN [ten EXCEPT ![id] = trec] ELSE ten
        /\ sto' = IF ok THEN [sto EXCEPT ![s] = srec] ELSE [sto EXCEPT ![s] = NoStorage]
        /\ task' = [task EXCEPT ![t].dst = IF ok THEN "published" ELSE "failed", ![t].dsto = 0]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF DeriveEnd
  <1>2. /\ s \in Storages /\ sto[s].on /\ sto[s].holder = "derive" /\ sto[s].st = "allocating"
        /\ p \in Procs /\ sto[s].dep = Dep(p) /\ task[t].dkey \in Keys
    BY <1>0, <1>1 DEF DeriveInv
  <1>3. /\ l \in Locs /\ id \in Ids /\ sto[s] \in StoRec /\ sto[s].size \in Nat /\ b \in Nat
        /\ Dep(p) \in Deployments
    BY <1>0, <1>2, ProcOfTypes DEF TensorInv, TypeInv, StoType, StoRec, Ids
  (* No tensor lies in a storage that is still allocating. *)
  <1>4. \A x \in Ids : ten[x].on => ten[x].sto # s /\ ten[x].sto \in Storages
    BY <1>0, <1>2 DEF TensorInv
  <1>5. /\ \A u \in Tasks \ {t} : task'[u] = task[u]
        /\ task'[t].dst \in {"published", "failed"} /\ task'[t].dsto = 0
        /\ task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
        /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
        /\ TaskType'
    <2>1. task[t] \in TaskRec
      BY <1>0 DEF TypeInv, TaskType
    <2>2. task'[t] = [task[t] EXCEPT !.dst = IF ok THEN "published" ELSE "failed", !.dsto = 0]
      BY <1>0, <1>1 DEF TypeInv, TaskType
    <2>3. task'[t] \in TaskRec
      BY <2>1, <2>2 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3 DEF TypeInv, TaskType, TaskRec
  <1>6. TaskInv'
    BY <1>0, <1>1, <1>5 DEF TaskInv
  <1>7. ProcInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  (* The storages other than s keep their records. *)
  <1>8. \A u \in Storages \ {s} : sto'[u] = sto[u]
    BY <1>0, <1>1 DEF TypeInv, StoType
  <1>9. DeriveInv'
    <2>1. \A u \in Tasks : task'[u].dst = "copying" =>
            /\ u # t /\ task'[u] = task[u] /\ task[u].dst = "copying"
            /\ task[u].dsto \in Storages /\ task[u].dsto # s
      BY <1>0, <1>1, <1>5 DEF DeriveInv
    <2>2. \A u \in Tasks : task'[u].dst = "copying" => sto'[task'[u].dsto] = sto[task'[u].dsto]
      BY <1>8, <2>1
    <2>3. \A u \in Tasks : task'[u].dst = "copying" =>
            /\ task'[u].dsto \in Storages /\ sto'[task'[u].dsto].on
            /\ sto'[task'[u].dsto].holder = "derive" /\ sto'[task'[u].dsto].st = "allocating"
            /\ task'[u].owner \in Procs /\ sto'[task'[u].dsto].dep = Dep(task'[u].owner)
            /\ task'[u].dkey \in Keys
            /\ task'[u].st # "free"
      BY <1>0, <2>1, <2>2 DEF DeriveInv
    <2>4. \A u, v \in Tasks : (task'[u].dst = "copying" /\ task'[v].dst = "copying" /\ task'[u].dsto = task'[v].dsto)
                          => u = v
      BY <1>0, <2>1 DEF DeriveInv
    <2>5. sto'[s].on => sto'[s].holder # "derive"
      <3>1. CASE ok
        <4>1. sto'[s] = srec
          BY <1>0, <1>1, <1>2, <3>1 DEF TypeInv, StoType
        <4>2. srec.holder = None
          BY <1>3 DEF StoRec
        <4> QED
          BY <4>1, <4>2 DEF None
      <3>2. CASE ~ok
        <4>1. sto'[s] = NoStorage
          BY <1>0, <1>1, <1>2, <3>2 DEF TypeInv, StoType
        <4> QED
          BY <4>1 DEF NoStorage
      <3> QED
        BY <3>1, <3>2
    <2>6. \A u \in Storages : (sto'[u].on /\ sto'[u].holder = "derive") => sto'[u].st = "allocating"
      BY <1>0, <1>8, <2>5 DEF DeriveInv
    <2> QED
      BY <2>3, <2>4, <2>6 DEF DeriveInv
  (* The derivation publishes: its key lies, read-only, in its storage, now  *)
  (* retained at its observed size.                                          *)
  <1>10. CASE ok
    <2>1. /\ Connected(p) /\ ~ten[id].on
          /\ Admits(sto[s].dep, sto[s].loc, b, sto[s].size)
          /\ DeviceAdmits(sto[s].loc, b, sto[s].size)
      BY <1>10, DesignOff DEF DeriveOK, Exists
    <2>2. /\ sto' = [sto EXCEPT ![s] = srec] /\ ten' = [ten EXCEPT ![id] = trec]
      BY <1>1, <1>10
    <2>3. /\ sto'[s] = srec /\ ten'[id] = trec /\ \A x \in Ids \ {id} : ten'[x] = ten[x]
      <3>1. DOMAIN sto = Storages /\ DOMAIN ten = Ids
        BY <1>0 DEF TypeInv, StoType, TenType
      <3> QED
        BY <1>2, <1>3, <2>2, <3>1
    <2>4. /\ proc[p].st # "idle"
          /\ Retainer(p) \in Deployments \X Scopes \X Epochs /\ Retainer(p)[1] = Dep(p)
          /\ proc[p].e \in Epochs
      BY <1>0, <1>2, <2>1, RetainerType DEF Connected
    <2>5. /\ srec \in StoRec /\ srec.on /\ srec.size = b /\ srec.st = "retained" /\ srec.holder = None
          /\ srec.loc = l /\ srec.dep = Dep(p)
      BY <1>2, <1>3 DEF StoRec
    <2>6. trec \in TenRec
      BY <1>2, <1>3, <2>4 DEF TenRec
    <2>7. TypeInv'
      <3>1. StoType'
        BY <1>0, <2>2, <2>5 DEF TypeInv, StoType
      <3>2. TenType'
        BY <1>0, <2>2, <2>6 DEF TypeInv, TenType
      <3> QED
        BY <1>0, <1>1, <1>5, <3>1, <3>2 DEF TypeInv, DepType, HconnType, ProcType, ShotType,
           LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
    <2>8. TensorInv'
      <3>1. ASSUME NEW x \in Ids, ten'[x].on
            PROVE  /\ ten'[x].ret # {}
                   /\ ten'[x].pub[1] \in Deployments
                   /\ \A r \in ten'[x].ret : r[1] = ten'[x].pub[1]
                   /\ ten'[x].sto \in Storages /\ sto'[ten'[x].sto].on
                   /\ sto'[ten'[x].sto].st = "retained" /\ sto'[ten'[x].sto].loc = x[2]
                   /\ sto'[ten'[x].sto].dep = ten'[x].pub[1]
                   /\ ten'[x].off + ten'[x].len <= sto'[ten'[x].sto].size
                   /\ ten'[x].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # x) => ten'[other].sto # ten'[x].sto
                   /\ ten'[x].writer # None => proc'[ten'[x].writer].st # "idle"
                   /\ \A q \in ten'[x].standby : proc'[q].st # "idle"
                   /\ \A q \in ten'[x].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[x].writer = q)
        <4>1. CASE x = id
          <5>1. ten'[x] = trec
            BY <2>3, <4>1
          <5>2. trec.off + trec.len <= srec.size
            BY <1>1, <1>3, <2>5
          <5> QED
            BY <1>2, <1>3, <2>3, <2>4, <2>5, <4>1, <5>1, <5>2
        <4>2. CASE x # id
          <5>1. ten'[x] = ten[x] /\ ten[x].on /\ ten[x].sto # s /\ ten[x].sto \in Storages
            BY <1>4, <2>3, <3>1, <4>2
          <5>2. sto'[ten[x].sto] = sto[ten[x].sto]
            BY <1>8, <5>1
          <5>3. ten[x].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # x) => ten'[other].sto # ten'[x].sto
            <6> SUFFICES ASSUME ten[x].acc = "x", NEW other \in Ids, ten'[other].on, other # x
                         PROVE  ten'[other].sto # ten'[x].sto
              OBVIOUS
            <6>1. CASE other = id
              BY <2>3, <5>1, <6>1
            <6>2. CASE other # id
              BY <1>0, <2>3, <5>1, <6>2 DEF TensorInv
            <6> QED
              BY <6>1, <6>2
          <5> QED
            BY <1>0, <1>1, <5>1, <5>2, <5>3 DEF TensorInv
        <4> QED
          BY <4>1, <4>2
      <3>2. ASSUME NEW u \in Storages, sto'[u].on
            PROVE  /\ sto'[u].dep \in Deployments /\ sto'[u].loc \in Locs /\ sto'[u].st # "none"
                   /\ sto'[u].st = "retained" => \E x \in Ids : ten'[x].on /\ ten'[x].sto = u
        <4>1. CASE u = s
          BY <1>3, <2>3, <2>5, <4>1
        <4>2. CASE u # s
          <5>1. sto'[u] = sto[u] /\ sto[u].on
            BY <1>8, <3>2, <4>2
          <5>2. sto[u].st = "retained" => \E x \in Ids : ten[x].on /\ ten[x].sto = u /\ x # id
            BY <1>0, <2>1, <5>1 DEF TensorInv
          <5> QED
            BY <1>0, <2>3, <5>1, <5>2 DEF TensorInv
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2 DEF TensorInv
    <2>9. QuotaBound'
      <3>1. \A u \in Storages \ {s} : sto'[u] = sto[u] \/ ~sto'[u].on
        BY <1>8
      <3>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                          /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                          /\ (sto'[s].loc \in Gpus /\ HasLimit(sto'[s].dep, sto'[s].loc)) =>
                               Usage(sto'[s].dep, sto'[s].loc) + sto'[s].size
                                 <= Limit(sto'[s].dep, sto'[s].loc) + (IF sto[s].on THEN sto[s].size ELSE 0)
        BY <1>2, <1>3, <2>1, <2>3, <2>5 DEF Admits
      <3> QED
        BY <1>0, <1>1, <1>2, <2>7, <3>1, <3>2, QuotaStorages
    <2>10. DeviceInv'
      <3>1. \A u \in Storages \ {s} : sto'[u] = sto[u] \/ ~sto'[u].on
        BY <1>8
      <3>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                          /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                          /\ (sto'[s].loc \in Gpus /\ room[sto'[s].loc].on) =>
                               DeviceUsage(sto'[s].loc) + sto'[s].size
                                 <= room[sto'[s].loc].bytes + (IF sto[s].on THEN sto[s].size ELSE 0)
        BY <1>2, <1>3, <2>1, <2>3, <2>5 DEF DeviceAdmits
      <3> QED
        BY <1>0, <1>1, <1>2, <2>7, <3>1, <3>2, DeviceStorages DEF IndInv, CoreInv
    <2> QED
      BY <1>1, <1>6, <1>7, <1>9, <2>7, <2>8, <2>9, <2>10 DEF IndInv, CoreInv, DepInv
  (* The derivation fails: its storage is freed and nothing is published.   *)
  <1>11. CASE ~ok
    <2>1. sto' = [sto EXCEPT ![s] = NoStorage] /\ UNCHANGED ten
      BY <1>1, <1>11
    <2>2. sto'[s] = NoStorage /\ ~sto'[s].on
      BY <1>0, <1>2, <2>1 DEF TypeInv, StoType, NoStorage
    <2>3. TypeInv'
      <3>1. StoType'
        BY <1>0, <2>1, NoStorageType DEF TypeInv, StoType
      <3> QED
        BY <1>0, <1>1, <1>5, <2>1, <3>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
           LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
    <2>4. TensorInv'
      <3>1. \A x \in Ids : ten[x].on => sto'[ten[x].sto] = sto[ten[x].sto]
        BY <1>4, <1>8
      <3>2. \A u \in Storages : sto'[u].on =>
              /\ sto'[u].dep \in Deployments /\ sto'[u].loc \in Locs /\ sto'[u].st # "none"
              /\ sto'[u].st = "retained" => \E x \in Ids : ten[x].on /\ ten[x].sto = u
        BY <1>0, <1>8, <2>2 DEF TensorInv
      <3> QED
        BY <1>0, <1>1, <2>1, <3>1, <3>2, StoragesOnly
    <2>5. QuotaBound'
      <3>1. \A u \in Storages \ {s} : sto'[u] = sto[u] \/ ~sto'[u].on
        BY <1>8
      <3> QED
        BY <1>0, <1>1, <1>2, <2>2, <2>3, <3>1, QuotaStorages
    <2>6. DeviceInv'
      <3>1. \A u \in Storages \ {s} : sto'[u] = sto[u] \/ ~sto'[u].on
        BY <1>8
      <3> QED
        BY <1>0, <1>1, <1>2, <2>2, <2>3, <3>1, DeviceStorages DEF IndInv, CoreInv
    <2> QED
      BY <1>1, <1>6, <1>7, <1>9, <2>3, <2>4, <2>5, <2>6 DEF IndInv, CoreInv, DepInv
  <1> QED
    BY <1>10, <1>11

-----------------------------------------------------------------------------
(* DeriveInv across the steps that change neither tasks nor storages.       *)
LEMMA DeriveUnchanged ==
  ASSUME IndInv,
         \/ \E h \in Heads :
               \/ HeadConnect(h) \/ ClaimWait(h)
               \/ \E t \in Heads : HeadMove(h, t)
               \/ \E E \in SUBSET Epochs : E # {} /\ Publish(h, E)
               \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
               \/ \E k \in Sessions : CloseSession(h, k)
         \/ \E p \in Procs :
               \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
               \/ Connect(p) \/ Die(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ "fail" \in Env /\ ShootFail(p)
               \/ "prune" \in Env /\ Prune({p}, {})
               \/ \E K \in SUBSET Ids :
                     \/ GetWait(p, K)
                     \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
               \/ \E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I))
               \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
               \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>})
         \/ \E k \in Sessions : SessionEnd(k)
         \/ TsStart
         \/ \E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>})
         \/ BeginRestart \/ Agree \/ GiveUp
         \/ \E g \in Gpus, b \in DeviceRooms : Calibrate(g, b)
         \/ OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b)
         \/ UNCHANGED vars
  PROVE  DeriveInv' /\ DstKept
  <1>1. UNCHANGED <<task, sto>>
    BY DEF HeadConnect, ClaimWait, HeadMove, Publish, OpenSession, CloseSession, Launch, Connect, Die,
           ShootDone, Kill, Fenced, ShootFail, Prune, GetWait, Get, PromoteWait, Promote,
           ReleaseWrite, Reserve, SessionEnd, TsStart, TsReserve, BeginRestart, Agree, GiveUp,
           Calibrate, SetOutsideLimit, vars
  <1> QED
    BY <1>1, DeriveKept DEF IndInv, DstKept

(* DeriveInv across the steps that change tasks' fields other than their    *)
(* derivation's and keep the storages.                                      *)
LEMMA DeriveTaskSteps ==
  ASSUME IndInv,
         \/ \E h \in Heads : HeadDisconnect(h)
         \/ \E p \in Procs, t \in Tasks : Cancel(p, t)
         \/ TsDie \/ TsClose \/ TsReap \/ TsSettle \/ Handover
         \/ \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
  PROVE  DeriveInv' /\ DstKept
  <1>0. TypeInv /\ DeriveInv
    BY DEF IndInv, CoreInv
  <1>1. UNCHANGED sto
    BY DEF HeadDisconnect, Cancel, TsDie, TsClose, TsReap, TsSettle, Handover, carried,
           StartChunk, EndChunk, TsReport, Expire
  <1>2. \A t \in Tasks : /\ task'[t].dst = task[t].dst /\ task'[t].dsto = task[t].dsto
                         /\ task'[t].dkey = task[t].dkey /\ task'[t].owner = task[t].owner
                         /\ (task[t].st # "free" => task'[t].st # "free")
    <2> SUFFICES ASSUME NEW t \in Tasks
                 PROVE  /\ task'[t].dst = task[t].dst /\ task'[t].dsto = task[t].dsto
                        /\ task'[t].dkey = task[t].dkey /\ task'[t].owner = task[t].owner
                        /\ (task[t].st # "free" => task'[t].st # "free")
      OBVIOUS
    <2>1. task[t] \in TaskRec
      BY <1>0 DEF TypeInv, TaskType
    <2>2. CASE \E h \in Heads : HeadDisconnect(h)
      BY <1>0, <2>1, <2>2 DEF HeadDisconnect, TaskRec, TypeInv, TaskType
    <2>3. CASE \E p \in Procs, u \in Tasks : Cancel(p, u)
      BY <1>0, <2>1, <2>3 DEF Cancel, TaskRec, TypeInv, TaskType
    <2>4. CASE TsDie
      BY <1>0, <2>1, <2>4 DEF TsDie, TaskRec, TypeInv, TaskType
    <2>5. CASE TsClose
      BY <1>0, <2>1, <2>5 DEF TsClose, TaskRec, TypeInv, TaskType
    <2>6. CASE TsReap
      BY <1>0, <2>1, <2>6 DEF TsReap, TaskRec, TypeInv, TaskType
    <2>7. CASE TsSettle
      BY <1>0, <2>1, <2>7 DEF TsSettle, TaskRec, TypeInv, TaskType
    <2>8. CASE Handover
      BY <1>0, <2>1, <2>8 DEF Handover, TaskRec, TypeInv, TaskType
    <2>9. CASE \E u \in Tasks : StartChunk(u) \/ EndChunk(u) \/ TsReport(u) \/ Expire(u)
      BY <1>0, <2>1, <2>9 DEF StartChunk, EndChunk, TsReport, Expire, TaskRec, TypeInv, TaskType
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9
  <1> QED
    BY <1>0, <1>1, <1>2, DeriveTaskFields DEF DstKept

(* DeriveInv across the steps that settle the storages and keep the tasks:  *)
(* a settle frees retained storages alone.                                  *)
LEMMA DeriveSettleSteps ==
  ASSUME IndInv,
         \/ \E h \in Heads :
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {})
         \/ \E p \in Procs, K \in SUBSET Ids : Retain(p, K)
  PROVE  DeriveInv' /\ DstKept
  <1>0. DeriveInv
    BY DEF IndInv
  (* Each such step settles: a storage stays, or is freed when it is retained. *)
  <1>1. /\ UNCHANGED task
        /\ \A s \in Storages : sto'[s] = sto[s] \/ sto'[s] = NoStorage
        /\ \A s \in Storages : (sto[s].on /\ sto[s].st # "retained") => sto'[s] = sto[s]
    <2>1. CASE \E h \in Heads, cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                 e \notin R /\ Claim(h, cl, S, e, R)
      BY <2>1 DEF Claim, Settle
    <2>2. CASE \E h \in Heads, e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
      BY <2>2 DEF Unclaim, Settle
    <2>3. CASE \E h \in Heads, E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {})
      BY <2>3 DEF KeepWeights, Settle
    <2>4. CASE \E p \in Procs, K \in SUBSET Ids : Retain(p, K)
      BY <2>4 DEF Retain, Settle
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>2. \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s]
    BY <1>0, <1>1 DEF DeriveInv
  <1>3. \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
    BY <1>1 DEF NoStorage
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, DeriveStorages DEF DstKept

(* DeriveInv across the steps that create, free or fill storages other than *)
(* those held for derivations, and keep the tasks.                          *)
LEMMA DeriveStorageSteps ==
  ASSUME IndInv,
         \/ \E h \in Heads, src \in Storages, l \in Locs :
               (\E s \in Storages : ~sto[s].on)
               /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
         \/ \E p \in Procs, l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
         \/ \E p \in Procs : "batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
               s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
         \/ \E p \in Procs, s \in Storages, C \in SUBSET Keys :
               sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
         \/ \E s \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s)
               \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
         \/ "batch" \in Env /\ \E s1, s2 \in Storages :
               s1 < s2 /\
               ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                 \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
         \/ \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
  PROVE  DeriveInv' /\ DstKept
  <1>0. TypeInv /\ TensorInv /\ DeriveInv
    BY DEF IndInv, CoreInv
  <1> SUFFICES /\ UNCHANGED task
               /\ \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s]
               /\ \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
    BY <1>0, DeriveStorages DEF DstKept
  <1>1. CASE \E h \in Heads, src \in Storages, l \in Locs :
               (\E s \in Storages : ~sto[s].on)
               /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
    <2>1. PICK h \in Heads, src \in Storages, l \in Locs :
               (\E s \in Storages : ~sto[s].on)
               /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
      BY <1>1
    <2> DEFINE x == <<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>
    <2>2. /\ ~sto[FreeStorage].on
          /\ sto' = [s \in Storages |->
                      IF \E y \in {x} : y[1] = s
                      THEN LET y == CHOOSE z \in {x} : z[1] = s IN
                           [on |-> TRUE, size |-> sto[y[2]].size, loc |-> y[3], dep |-> HeadOf[h],
                            st |-> "allocating", holder |-> "move", origin |-> y[4]]
                      ELSE sto[s]]
          /\ UNCHANGED task
      BY <2>1 DEF MoveBegin
    <2>3. \A s \in Storages : (\E y \in {x} : y[1] = s) <=> s = FreeStorage
      OBVIOUS
    <2> QED
      BY <2>2, <2>3
  <1>2. CASE \E p \in Procs, l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
    <2>1. PICK p \in Procs, l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
      BY <1>2
    <2>2. FreeStorage \in Storages /\ ~sto[FreeStorage].on
      BY <2>1 DEF FreeStorage
    <2>3. /\ sto' = [sto EXCEPT ![FreeStorage] = [on |-> TRUE, size |-> b, loc |-> l, dep |-> Dep(p),
                                                 st |-> "allocating", holder |-> p, origin |-> None]]
          /\ UNCHANGED task
      BY <2>1 DEF Allocate
    <2>4. p # "derive"
      OBVIOUS
    <2> QED
      BY <1>0, <2>2, <2>3, <2>4 DEF TypeInv, StoType
  <1>3. CASE \E p \in Procs, s \in Storages, C \in SUBSET Keys :
               sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
    <2>1. PICK p \in Procs, s0 \in Storages, C \in SUBSET Keys :
               sto[s0].on /\ Put(p, {<<k, sto[s0].loc, s0, KeyOffset[k], 1>> : k \in C}, {s0})
      BY <1>3
    <2> DEFINE puts == {<<k, sto[s0].loc, s0, KeyOffset[k], 1>> : k \in C}
    (* The one storage the put names is an allocation p holds: s0. *)
    <2>3. /\ sto[s0].st = "allocated" /\ sto[s0].holder = p
          /\ UNCHANGED task
      BY <2>1, DesignOff DEF Put
    <2>4. \A s \in Storages : s # s0 =>
            /\ sto'[s] = NoStorage \/ sto'[s] = sto[s]
            /\ (sto[s].on /\ sto[s].st # "retained") => sto'[s] = sto[s]
      BY <2>1 DEF Put
    <2>5. sto'[s0] = [sto[s0] EXCEPT !.st = "retained", !.holder = None] \/ sto'[s0] = NoStorage
      BY <2>1, <2>3 DEF Put
    <2>6. sto[s0].holder # "derive"
      BY <2>3
    <2>7. sto[s0] \in StoRec
      BY <1>0 DEF TypeInv, StoType
    <2>8. \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s]
      <3> SUFFICES ASSUME NEW s \in Storages, sto[s].on, sto[s].holder = "derive" PROVE sto'[s] = sto[s]
        OBVIOUS
      <3>1. s # s0 /\ sto[s].st = "allocating"
        BY <1>0, <2>6 DEF DeriveInv
      <3> QED
        BY <2>4, <3>1
    <2>9. \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
      <3> SUFFICES ASSUME NEW s \in Storages, sto'[s].on, sto'[s].holder = "derive"
                   PROVE  sto[s].on /\ sto[s].holder = "derive"
        OBVIOUS
      <3>1. CASE s = s0
        BY <2>5, <2>7, <3>1 DEF NoStorage, StoRec, None
      <3>2. CASE s # s0
        BY <2>4, <3>2 DEF NoStorage
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>3, <2>8, <2>9
  <1>4. CASE \E s \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s)
               \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
    <2>1. PICK s0 \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s0)
               \/ \E b \in Sizes : b >= sto[s0].size /\ Allocated(s0, b)
      BY <1>4
    <2>2. sto[s0] \in StoRec
      BY <1>0 DEF TypeInv, StoType
    <2>3. CASE Unallocate(s0)
      <3>1. sto[s0].holder # "derive" /\ sto' = [sto EXCEPT ![s0] = NoStorage] /\ UNCHANGED task
        BY <2>3 DEF Unallocate
      <3> QED
        BY <1>0, <3>1 DEF TypeInv, StoType, NoStorage
    <2>4. CASE \E b \in Sizes : b >= sto[s0].size /\ Allocated(s0, b)
      <3>1. PICK b \in Sizes : Allocated(s0, b)
        BY <2>4
      <3>2. /\ sto[s0].holder \in Procs
            /\ sto' = [sto EXCEPT ![s0].st = "allocated", ![s0].size = b] /\ UNCHANGED task
        BY <3>1 DEF Allocated
      <3>3. sto[s0].holder # "derive"
        BY <3>2
      <3>4. sto'[s0].holder = sto[s0].holder
        BY <1>0, <2>2, <3>2 DEF TypeInv, StoType, StoRec
      <3> QED
        BY <1>0, <3>2, <3>3, <3>4 DEF TypeInv, StoType
    <2> QED
      BY <2>1, <2>3, <2>4
  <1>5. CASE \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
    <2>1. PICK src \in Storages, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
      BY <1>5
    <2>2. /\ sto[tgt].holder = "move" /\ sto[src].st = "retained"
          /\ \A s \in Storages : (s # src /\ s # tgt) => sto'[s] = sto[s]
          /\ (sto'[src] = NoStorage)
          /\ (sto'[tgt] = NoStorage \/ sto'[tgt] = [sto[tgt] EXCEPT !.size = b, !.st = "retained", !.holder = None])
          /\ UNCHANGED task
      BY <2>1 DEF Relocate, Movable
    <2>3. sto[tgt] \in StoRec
      BY <1>0 DEF TypeInv, StoType
    <2>4. \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s]
      <3> SUFFICES ASSUME NEW s \in Storages, sto[s].on, sto[s].holder = "derive" PROVE sto'[s] = sto[s]
        OBVIOUS
      <3>1. s # src /\ s # tgt
        BY <1>0, <2>2 DEF DeriveInv
      <3> QED
        BY <2>2, <3>1
    <2>5. \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
      <3> SUFFICES ASSUME NEW s \in Storages, sto'[s].on, sto'[s].holder = "derive"
                   PROVE  sto[s].on /\ sto[s].holder = "derive"
        OBVIOUS
      <3>1. CASE s = src
        BY <2>2, <3>1 DEF NoStorage
      <3>2. CASE s = tgt
        BY <2>2, <2>3, <3>2 DEF NoStorage, StoRec, None
      <3>3. CASE s # src /\ s # tgt
        BY <2>2, <3>3
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>2, <2>4, <2>5
  <1>6. CASE \E p \in Procs : "batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
               s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
    <2>1. PICK p \in Procs, l \in Locs, s1 \in Storages, s2 \in Storages, b1 \in Sizes, b2 \in Sizes :
            s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
      BY <1>6
    <2> DEFINE B == [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]
    <2>2. /\ \A s \in {s1, s2} : ~sto[s].on
          /\ sto' = [s \in Storages |->
                      IF s \in {s1, s2}
                      THEN [on |-> TRUE, size |-> B[s], loc |-> l, dep |-> Dep(p), st |-> "allocating",
                            holder |-> p, origin |-> None]
                      ELSE sto[s]]
          /\ UNCHANGED task
      BY <2>1 DEF AllocateBatch
    <2>3. p # "derive"
      OBVIOUS
    <2> QED
      BY <1>0, <2>2, <2>3 DEF TypeInv, StoType
  <1>7. CASE "batch" \in Env /\ \E s1, s2 \in Storages :
               s1 < s2 /\
               ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                 \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
    <2>1. PICK s1 \in Storages, s2 \in Storages :
            s1 < s2 /\
            ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
              \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
      BY <1>7
    <2>2. CASE UnallocateBatch({s1, s2})
      <3>1. /\ \A s \in {s1, s2} : sto[s].on /\ sto[s].holder \in Procs
            /\ sto' = [s \in Storages |-> IF s \in {s1, s2} THEN NoStorage ELSE sto[s]]
            /\ UNCHANGED task
        BY <2>2 DEF UnallocateBatch
      <3> QED
        BY <1>0, <3>1 DEF TypeInv, StoType, NoStorage
    <2>3. CASE \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
      <3>1. PICK b1 \in Sizes, b2 \in Sizes :
              AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
        BY <2>3
      <3> DEFINE B == [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]
      <3>2. /\ \A s \in {s1, s2} : sto[s].on /\ sto[s].holder \in Procs
            /\ sto' = [s \in Storages |->
                        IF s \in {s1, s2} THEN [sto[s] EXCEPT !.st = "allocated", !.size = B[s]] ELSE sto[s]]
            /\ UNCHANGED task
        BY <3>1, DesignOff DEF AllocatedBatch
      <3>3. \A s \in {s1, s2} : sto[s] \in StoRec /\ sto[s].holder # "derive" /\ sto'[s].holder = sto[s].holder
        BY <1>0, <3>2 DEF TypeInv, StoType, StoRec
      <3> QED
        BY <1>0, <3>2, <3>3 DEF TypeInv, StoType
    <2> QED
      BY <2>1, <2>2, <2>3
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7

(* DeriveInv across a process's connection closing: the allocations it was  *)
(* granted and did not put are freed (none held for a derivation), its      *)
(* tasks are cancelled.                                                     *)
LEMMA DeriveDisconnect ==
  ASSUME IndInv, NEW p \in Procs, Disconnect(p)
  PROVE  DeriveInv' /\ DstKept
  <1>0. TypeInv /\ DeriveInv
    BY DEF IndInv, CoreInv
  <1>1. /\ sto' = [s \in Storages |-> IF sto[s].on /\ sto[s].st = "allocated" /\ sto[s].holder = p
                                      THEN NoStorage ELSE sto[s]]
        /\ task' = [t \in Tasks |-> IF task[t].owner = p /\ task[t].st \in {"run", "lost"}
                                    THEN [task[t] EXCEPT !.cancel = TRUE] ELSE task[t]]
    BY DEF Disconnect
  <1>2. \A t \in Tasks : /\ task'[t].dst = task[t].dst /\ task'[t].dsto = task[t].dsto
                         /\ task'[t].dkey = task[t].dkey /\ task'[t].owner = task[t].owner
                         /\ task'[t].st = task[t].st
    BY <1>0, <1>1 DEF TypeInv, TaskType, TaskRec
  <1>3. \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s]
    BY <1>0, <1>1 DEF DeriveInv
  <1>4. \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
    BY <1>1 DEF NoStorage
  <1>5. \A t \in Tasks : task[t].dst = "copying" =>
          /\ task'[t].dst = "copying" /\ task'[t].dsto = task[t].dsto /\ task'[t].dkey = task[t].dkey
          /\ task'[t].owner = task[t].owner /\ task'[t].st # "free"
    BY <1>0, <1>2 DEF DeriveInv
  <1>6. \A t \in Tasks : task[t].dst # "copying" => task'[t].dst # "copying"
    BY <1>2
  <1>7. DeriveInv'
    BY <1>0, <1>3, <1>4, <1>5, <1>6, DeriveFrame
  <1> QED
    BY <1>5, <1>7 DEF DstKept

(* DeriveInv across a task's submission: the task was free, so not copying, *)
(* and starts with no derivation.                                           *)
LEMMA DeriveSubmit ==
  ASSUME IndInv, NEW c \in Procs, NEW t \in Tasks, NEW srcs \in SUBSET Ids, NEW dsts \in SUBSET Ids,
         NEW prio \in Priorities, NEW dl \in BOOLEAN, Submit(c, t, srcs, dsts, prio, dl)
  PROVE  DeriveInv' /\ DstKept
  <1>0. TypeInv /\ DeriveInv
    BY DEF IndInv, CoreInv
  <1>1. /\ task[t].st = "free"
        /\ task' = [task EXCEPT ![t] = [st |-> "run", owner |-> c, prio |-> prio, regions |-> srcs \cup dsts,
                                        cancel |-> FALSE, deadline |-> dl, left |-> Chunks, inflight |-> FALSE,
                                        reaped |-> FALSE, dkey |-> None, dsto |-> 0, dst |-> "none"]]
        /\ UNCHANGED sto
    BY DEF Submit
  <1>2. task[t].dst # "copying" /\ task'[t].dst = "none"
    BY <1>0, <1>1 DEF DeriveInv, TypeInv, TaskType
  <1>3. \A u \in Tasks \ {t} : task'[u] = task[u]
    BY <1>0, <1>1 DEF TypeInv, TaskType
  <1>4. \A u \in Tasks : task[u].dst = "copying" =>
          /\ task'[u].dst = "copying" /\ task'[u].dsto = task[u].dsto /\ task'[u].dkey = task[u].dkey
          /\ task'[u].owner = task[u].owner /\ task'[u].st # "free"
    <2> SUFFICES ASSUME NEW u \in Tasks, task[u].dst = "copying"
                 PROVE  /\ task'[u].dst = "copying" /\ task'[u].dsto = task[u].dsto
                        /\ task'[u].dkey = task[u].dkey /\ task'[u].owner = task[u].owner
                        /\ task'[u].st # "free"
      OBVIOUS
    <2>1. u # t /\ task[u].st # "free"
      BY <1>0, <1>2 DEF DeriveInv
    <2> QED
      BY <1>3, <2>1
  <1>5. \A u \in Tasks : task[u].dst # "copying" => task'[u].dst # "copying"
    BY <1>2, <1>3
  <1>6. /\ \A u \in Storages : (sto[u].on /\ sto[u].holder = "derive") => sto'[u] = sto[u]
        /\ \A u \in Storages : (sto'[u].on /\ sto'[u].holder = "derive") => (sto[u].on /\ sto[u].holder = "derive")
    BY <1>1
  <1>7. DeriveInv'
    BY <1>0, <1>4, <1>5, <1>6, DeriveFrame
  <1> QED
    BY <1>4, <1>7 DEF DstKept

-----------------------------------------------------------------------------
(* DeriveInv is kept by every step of Next, and only a derivation's end    *)
(* ends a derivation that copies.                                           *)
THEOREM DeriveInvStep ==
  IndInv /\ [Next]_vars => DeriveInv' /\ (DstKept \/ \E t \in Tasks, b \in Sizes : DeriveEnd(t, b))
  <1> SUFFICES ASSUME IndInv, [Next]_vars
               PROVE  DeriveInv' /\ (DstKept \/ \E t \in Tasks, b \in Sizes : DeriveEnd(t, b))
    OBVIOUS
  <1>1. CASE \E h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E t \in Heads : HeadMove(h, t)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
               \/ \E src \in Storages, l \in Locs :
                     (\E s \in Storages : ~sto[s].on)
                     /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
               \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
               \/ \E k \in Sessions : CloseSession(h, k)
    <2>1. PICK h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E t \in Heads : HeadMove(h, t)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
               \/ \E src \in Storages, l \in Locs :
                     (\E s \in Storages : ~sto[s].on)
                     /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
               \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
               \/ \E k \in Sessions : CloseSession(h, k)
      BY <1>1
    <2>2. CASE HeadConnect(h) \/ ClaimWait(h)
               \/ (\E t \in Heads : HeadMove(h, t))
               \/ (\E E \in SUBSET Epochs : E # {} /\ Publish(h, E))
               \/ (\E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c))
               \/ (\E k \in Sessions : CloseSession(h, k))
      BY <2>2, DeriveUnchanged
    <2>3. CASE HeadDisconnect(h)
      BY <2>3, DeriveTaskSteps
    <2>4. CASE \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {})
      BY <2>4, DeriveSettleSteps
    <2>5. CASE \E src \in Storages, l \in Locs :
                 (\E s \in Storages : ~sto[s].on)
                 /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
      BY <2>5, DeriveStorageSteps
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>2. CASE \E p \in Procs :
               \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
               \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ "fail" \in Env /\ ShootFail(p)
               \/ "prune" \in Env /\ Prune({p}, {})
               \/ \E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
               \/ "batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
               \/ \E K \in SUBSET Ids :
                     \/ Retain(p, K) \/ GetWait(p, K)
                     \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
               \/ \E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I))
               \/ \E s \in Storages, C \in SUBSET Keys :
                     sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
               \/ UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                     ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
               \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
               \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>})
               \/ \E t \in Tasks :
                     \/ Cancel(p, t)
                     \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
                     \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                           (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
    <2>1. PICK p \in Procs :
               \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
               \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ "fail" \in Env /\ ShootFail(p)
               \/ "prune" \in Env /\ Prune({p}, {})
               \/ \E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
               \/ "batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
               \/ \E K \in SUBSET Ids :
                     \/ Retain(p, K) \/ GetWait(p, K)
                     \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
               \/ \E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I))
               \/ \E s \in Storages, C \in SUBSET Keys :
                     sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
               \/ UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                     ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
               \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
               \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>})
               \/ \E t \in Tasks :
                     \/ Cancel(p, t)
                     \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
                     \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                           (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
      BY <1>2
    <2>2. CASE Disconnect(p)
      BY <2>2, DeriveDisconnect
    <2>3. CASE UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                 ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
      BY <2>3, DesignOff
    <2>4. CASE \E t \in Tasks, src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
      <3>1. PICK t \in Tasks, src \in Ids, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
              Submit(p, t, {src}, {dst}, prio, dl)
        BY <2>4
      <3>2. {src} \in SUBSET Ids /\ {dst} \in SUBSET Ids
        OBVIOUS
      <3> QED
        BY <3>1, <3>2, DeriveSubmit
    <2>5. CASE \E t \in Tasks : "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                 (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
      <3>1. PICK t \in Tasks, k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
              (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
        BY <2>5
      <3>2. FreeStorage \in Storages /\ R \in SUBSET Ids
        BY <3>1 DEF FreeStorage, SourceSets
      <3> QED
        BY <3>1, <3>2, StepDerive, DeriveDst DEF IndInv
    <2>6. CASE \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
               \/ Connect(p) \/ Die(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ "fail" \in Env /\ ShootFail(p)
               \/ "prune" \in Env /\ Prune({p}, {})
               \/ \E K \in SUBSET Ids :
                     \/ GetWait(p, K)
                     \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
               \/ \E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I))
               \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
               \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>})
      BY <2>6, DeriveUnchanged
    <2>7. CASE \E K \in SUBSET Ids : Retain(p, K)
      BY <2>7, DeriveSettleSteps
    <2>8. CASE \/ \E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
               \/ "batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
               \/ \E s \in Storages, C \in SUBSET Keys :
                     sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
      BY <2>8, DeriveStorageSteps
    <2>9. CASE \E t \in Tasks : Cancel(p, t)
      BY <2>9, DeriveTaskSteps
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9
  <1>3. CASE \E s \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s)
               \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
    BY <1>3, DeriveStorageSteps
  <1>3b. CASE "batch" \in Env /\ \E s1, s2 \in Storages :
               s1 < s2 /\
               ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                 \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
    BY <1>3b, DeriveStorageSteps
  <1>4. CASE \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
    BY <1>4, DeriveStorageSteps
  <1>5. CASE \E k \in Sessions : SessionEnd(k)
    BY <1>5, DeriveUnchanged
  <1>6. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
    BY <1>6, DeriveUnchanged, DeriveTaskSteps
  <1>7. CASE \E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>})
    BY <1>7, DeriveUnchanged
  <1>8. CASE \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
    BY <1>8, DeriveTaskSteps
  <1>9. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    BY <1>9, StepDeriveEnd DEF IndInv
  <1>10. CASE BeginRestart \/ Agree \/ GiveUp \/ Handover
    BY <1>10, DeriveUnchanged, DeriveTaskSteps
  <1>11. CASE UNCHANGED vars
    BY <1>11, DeriveUnchanged
  <1>12. CASE \E g \in Gpus, b \in DeviceRooms : Calibrate(g, b)
    BY <1>12, DeriveUnchanged
  <1>13. CASE OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b)
    BY <1>13, DeriveUnchanged
  <1> QED
    BY <1>1, <1>2, <1>3, <1>3b, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF Next
=============================================================================
