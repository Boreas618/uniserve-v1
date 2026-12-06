---------------------------- MODULE StorageStep2 ----------------------------
(***************************************************************************)
(* The inductive step of IndInv for worker process lifecycle actions:      *)
(* Launch, Connect, Die, Disconnect, ShootDone and Kill.                   *)
(***************************************************************************)
EXTENDS StorageProof

USE Assumptions DEF Design, WellFormed

-----------------------------------------------------------------------------
THEOREM StepLaunch ==
  ASSUME IndInv, NEW p \in Procs, NEW e \in Epochs, NEW c \in {0, dep[Dep(p)].claim}, Launch(p, e, c)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ proc[p].st = "idle"
        /\ proc' = [proc EXCEPT ![p] = [st |-> "launched", e |-> e, c |-> c, alive |-> TRUE]]
        /\ UNCHANGED <<sess, dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Launch
  <1>2. TypeInv'
    <2>1. c \in Nat
      BY <1>0, ProcOfTypes DEF TypeInv, DepType, DepRec
    <2>2. ProcType'
      BY <1>0, <1>1, <2>1 DEF TypeInv, ProcType, ProcRec
    <2> QED
      BY <1>0, <1>1, <2>2 DEF TypeInv, DepType, HconnType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv'
    <2> SUFFICES ASSUME NEW q \in Procs
                 PROVE  /\ proc'[q].st = "idle" => ~proc'[q].alive /\ shot[q] = "none"
                        /\ proc'[q].st # "idle" => proc'[q].e \in Epochs
                        /\ shot[q] = "done" => proc'[q].st # "idle" /\ ~proc'[q].alive
      BY <1>1 DEF ProcInv
    <2>1. CASE q = p
      <3>1. shot[p] = "none"
        BY <1>0, <1>1 DEF ProcInv
      <3>2. proc'[p] = [st |-> "launched", e |-> e, c |-> c, alive |-> TRUE]
        BY <1>0, <1>1 DEF TypeInv, ProcType
      <3> QED
        BY <2>1, <3>1, <3>2
    <2>2. CASE q # p
      <3>1. proc'[q] = proc[q]
        BY <1>0, <1>1, <2>2 DEF TypeInv, ProcType
      <3> QED
        BY <1>0, <3>1 DEF ProcInv
    <2> QED
      BY <2>1, <2>2
  <1>4. TensorInv'
    <2>0. \A s \in Storages : sto'[s].on =>
            /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
            /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
      BY <1>0, <1>1 DEF TensorInv
    <2> SUFFICES ASSUME NEW id \in Ids, ten[id].on
                 PROVE  /\ ten[id].ret # {}
                        /\ ten[id].pub[1] \in Deployments
                        /\ \A r \in ten[id].ret : r[1] = ten[id].pub[1]
                        /\ ten[id].sto \in Storages /\ sto[ten[id].sto].on
                        /\ sto[ten[id].sto].st = "retained" /\ sto[ten[id].sto].loc = id[2]
                        /\ sto[ten[id].sto].dep = ten[id].pub[1]
                        /\ ten[id].off + ten[id].len <= sto[ten[id].sto].size
                        /\ ten[id].acc = "x" => \A other \in Ids : (ten[other].on /\ other # id) => ten[other].sto # ten[id].sto
                        /\ ten[id].writer # None => proc'[ten[id].writer].st # "idle"
                        /\ \A q \in ten[id].standby : proc'[q].st # "idle"
                        /\ \A q \in ten[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten[id].writer = q)
      BY <1>1, <2>0 DEF TensorInv
    <2>1. ten[id].writer # p /\ p \notin ten[id].standby /\ p \notin ten[id].wrote
      BY <1>0, <1>1 DEF TensorInv
    <2>2. \A q \in Procs : q # p => proc'[q] = proc[q]
      BY <1>0, <1>1 DEF TypeInv, ProcType
    <2>3. ten[id].writer \in Procs \cup {None} /\ ten[id].standby \subseteq Procs /\ ten[id].wrote \subseteq Procs
      BY <1>0 DEF TypeInv, TenType, TenRec
    <2> QED
      BY <1>0, <2>1, <2>2, <2>3 DEF TensorInv
  <1>5. \A q \in Procs : Connected(q)' <=> Connected(q)
    <2> SUFFICES ASSUME NEW q \in Procs PROVE Connected(q)' <=> Connected(q)
      OBVIOUS
    <2>1. CASE q = p
      BY <1>0, <1>1, <2>1 DEF TypeInv, ProcType, Connected
    <2>2. CASE q # p
      BY <1>0, <1>1, <2>2 DEF TypeInv, ProcType, Connected
    <2> QED
      BY <2>1, <2>2
  <1>6. ReservedLive'
    BY <1>0, <1>1, <1>5 DEF ReservedLive
  <1>7. QuotaBound' /\ DeviceInv' /\ OutsideInv'
    <2>1. \A d \in Deployments, s \in Scopes, e0 \in Epochs, x \in Slots :
            WorkerRes(d, s, e0, x, res, lost)' = WorkerRes(d, s, e0, x, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW s \in Scopes, NEW e0 \in Epochs, NEW x \in Slots
                   PROVE  WorkerRes(d, s, e0, x, res, lost)' = WorkerRes(d, s, e0, x, res, lost)
        OBVIOUS
      <3>1. {y \in Procs : Connected(y)' /\ Dep(y) = d /\ Scope(y) = s /\ proc'[y].e = e0}
            = {y \in Procs : Connected(y) /\ Dep(y) = d /\ Scope(y) = s /\ proc[y].e = e0}
        <4>1. \A y \in Procs : Connected(y) => y # p /\ proc'[y] = proc[y]
          BY <1>0, <1>1 DEF TypeInv, ProcType, Connected
        <4> QED
          BY <1>5, <4>1
      <3> QED
        BY <1>1, <3>1 DEF WorkerRes
    <2>2. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
            /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
            /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
                          /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
                          /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1 DEF StoragesOf
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <2>1 DEF Slots
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <1>1
      <3>4. Usage(d, g)' = Usage(d, g) /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
            /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
        BY <1>0, <1>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>21. QuotaBound'
      BY <1>0, <2>2 DEF QuotaBound, Fits
    <2>22. DeviceInv'
      BY <1>0, <1>2, <1>1, <2>2, <2>20, DeviceSame DEF IndInv, CoreInv
    <2>23. OutsideInv'
      BY <1>0, <1>2, <1>1, <2>2, OutsideSame DEF IndInv, CoreInv
    <2> QED
      BY <2>21, <2>22, <2>23
  <1>8. TaskInv'
    BY <1>1, TaskKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>6, <1>7, <1>8 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepConnect ==
  ASSUME IndInv, NEW p \in Procs, Connect(p)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ proc[p].st = "launched" /\ proc[p].alive
        /\ proc' = [proc EXCEPT ![p].st = "connected"]
        /\ UNCHANGED <<sess, dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Connect
  <1>2. TypeInv'
    <2>1. ProcType'
      <3>1. proc[p] \in ProcRec
        BY <1>0 DEF TypeInv, ProcType
      <3>2. [proc[p] EXCEPT !.st = "connected"] \in ProcRec
        BY <3>1 DEF ProcRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, ProcType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv'
    <2>1. proc[p].e \in Epochs /\ proc'[p].e = proc[p].e /\ proc'[p].alive = proc[p].alive
          /\ proc'[p].st = "connected" /\ (\A q \in Procs : q # p => proc'[q] = proc[q])
      BY <1>0, <1>1 DEF ProcInv, TypeInv, ProcType, ProcRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF ProcInv
  <1>4. TensorInv'
    <2>1. \A q \in Procs : proc'[q].alive = proc[q].alive /\ (proc[q].st # "idle" => proc'[q].st # "idle")
      BY <1>0, <1>1 DEF TypeInv, ProcType, ProcRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TensorInv, TypeInv, TenType, TenRec
  <1>5. ReservedLive'
    <2>1. \A q \in Procs : Connected(q) => Connected(q)'
      BY <1>0, <1>1 DEF Connected, TypeInv, ProcType, ProcRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF ReservedLive
  <1>6. QuotaBound' /\ DeviceInv' /\ OutsideInv'
    <2>1. \A x \in Slots : res[p][x] = 0
      <3> SUFFICES ASSUME NEW x \in Slots PROVE res[p][x] = 0
        OBVIOUS
      <3>1. ~Connected(p) /\ res[p][x] \in Nat
        BY <1>0, <1>1 DEF Connected, TypeInv, ResType
      <3> QED
        BY <1>0, <3>1 DEF ReservedLive
    <2>2. \A d \in Deployments, s \in Scopes, e0 \in Epochs, x \in Slots :
            WorkerRes(d, s, e0, x, res, lost)' = WorkerRes(d, s, e0, x, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW s \in Scopes, NEW e0 \in Epochs, NEW x \in Slots
                   PROVE  WorkerRes(d, s, e0, x, res, lost)' = WorkerRes(d, s, e0, x, res, lost)
        OBVIOUS
      <3> DEFINE P0 == {y \in Procs : Connected(y) /\ Dep(y) = d /\ Scope(y) = s /\ proc[y].e = e0}
                 P1 == {y \in Procs : Connected(y)' /\ Dep(y) = d /\ Scope(y) = s /\ proc'[y].e = e0}
                 S0 == {res[q][x] : q \in P0} \cup {lost[<<d, s, e0>>][x]}
                 S1 == {res[q][x] : q \in P1} \cup {lost[<<d, s, e0>>][x]}
      <3>1. CASE Dep(p) = d /\ Scope(p) = s /\ proc[p].e = e0
        <4>1. P1 = P0 \cup {p}
          BY <1>0, <1>1, <3>1 DEF Connected, TypeInv, ProcType, ProcRec
        <4>2. S1 = S0 \cup {0}
          BY <4>1, <2>1
        <4>3. IsFiniteSet(S0) /\ S0 \in SUBSET Nat
          BY <1>0, WorkerResSetProps DEF TypeInv, ResType, LostType
        <4>4. Max(S1) = Max(S0)
          BY <4>2, <4>3, MaxAddZero
        <4> QED
          BY <1>1, <4>4 DEF WorkerRes
      <3>2. CASE ~(Dep(p) = d /\ Scope(p) = s /\ proc[p].e = e0)
        <4>1. P1 = P0
          BY <1>0, <1>1, <3>2 DEF Connected, TypeInv, ProcType, ProcRec
        <4> QED
          BY <1>1, <4>1 DEF WorkerRes
      <3> QED
        BY <3>1, <3>2
    <2>3. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
            /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
            /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
                          /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
                          /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1 DEF StoragesOf
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <2>2 DEF Slots
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <1>1
      <3>4. Usage(d, g)' = Usage(d, g) /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
            /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
        BY <1>0, <1>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>21. QuotaBound'
      BY <1>0, <2>3 DEF QuotaBound, Fits
    <2>22. DeviceInv'
      BY <1>0, <1>2, <1>1, <2>3, <2>20, DeviceSame DEF IndInv, CoreInv
    <2>23. OutsideInv'
      BY <1>0, <1>2, <1>1, <2>3, OutsideSame DEF IndInv, CoreInv
    <2> QED
      BY <2>21, <2>22, <2>23
  <1>7. TaskInv'
    BY <1>1, TaskKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepDie ==
  ASSUME IndInv, NEW p \in Procs, Die(p)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ proc[p].alive
        /\ proc' = [proc EXCEPT ![p].alive = FALSE]
        /\ UNCHANGED <<sess, dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Die
  <1>2. TypeInv'
    <2>1. ProcType'
      <3>1. proc[p] \in ProcRec
        BY <1>0 DEF TypeInv, ProcType
      <3>2. [proc[p] EXCEPT !.alive = FALSE] \in ProcRec
        BY <3>1 DEF ProcRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, ProcType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. \A q \in Procs : proc'[q].st = proc[q].st /\ proc'[q].e = proc[q].e
                         /\ (proc'[q].alive => proc[q].alive)
    BY <1>0, <1>1 DEF TypeInv, ProcType, ProcRec
  <1>4. ProcInv'
    BY <1>0, <1>1, <1>3 DEF ProcInv
  <1>5. TensorInv'
    BY <1>0, <1>1, <1>3 DEF TensorInv, TypeInv, TenType, TenRec
  <1>6. ReservedLive'
    BY <1>0, <1>1, <1>3 DEF ReservedLive, Connected
  <1>7. QuotaBound' /\ DeviceInv' /\ OutsideInv'
    <2>1. \A d \in Deployments, s \in Scopes, e0 \in Epochs, x \in Slots :
            WorkerRes(d, s, e0, x, res, lost)' = WorkerRes(d, s, e0, x, res, lost)
      BY <1>1, <1>3 DEF WorkerRes, Connected
    <2>2. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
            /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
            /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
                          /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
                          /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1 DEF StoragesOf
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <2>1 DEF Slots
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <1>1
      <3>4. Usage(d, g)' = Usage(d, g) /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
            /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
        BY <1>0, <1>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>21. QuotaBound'
      BY <1>0, <2>2 DEF QuotaBound, Fits
    <2>22. DeviceInv'
      BY <1>0, <1>2, <1>1, <2>2, <2>20, DeviceSame DEF IndInv, CoreInv
    <2>23. OutsideInv'
      BY <1>0, <1>2, <1>1, <2>2, OutsideSame DEF IndInv, CoreInv
    <2> QED
      BY <2>21, <2>22, <2>23
  <1>8. TaskInv'
    BY <1>1, TaskKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepDisconnect ==
  ASSUME IndInv, NEW p \in Procs, Disconnect(p)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ TaskInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == Dep(p)
             key == Retainer(p)
             others == {q \in Procs : q # p /\ Connected(q) /\ Retainer(q) = key}
             keep == proc[p].e \in dep[d].epochs /\ <<d, proc[p].e>> \notin wonly
  <1>1. /\ Connected(p)
        /\ proc' = [proc EXCEPT ![p].st = "closed"]
        /\ res' = [res EXCEPT ![p] = [x \in Slots |-> 0]]
        /\ lost' = IF keep
                   THEN [lost EXCEPT ![key] = [x \in Slots |->
                            IF x[2] \in OutsideItems \/ (\E q \in others : res[q][x] > 0)
                            THEN @[x] ELSE Max({@[x], res[p][x]})]]
                   ELSE lost
        /\ task' = [t \in Tasks |-> IF task[t].owner = p /\ task[t].st \in {"run", "lost"}
                                    THEN [task[t] EXCEPT !.cancel = TRUE] ELSE task[t]]
        /\ sto' = [s \in Storages |-> IF sto[s].on /\ sto[s].st = "allocated" /\ sto[s].holder = p
                                      THEN NoStorage ELSE sto[s]]
        /\ UNCHANGED <<sess, dep, hconn, shot, ten, limits, outsideLimits, wonly, ts, rs, room>>
    BY DesignOff DEF Disconnect
  (* The storages the step frees are pending allocations, which hold no tensor. *)
  <1>9. /\ \A s \in Storages : sto'[s] = sto[s] \/ (sto'[s] = NoStorage /\ sto[s].st = "allocated")
        /\ StoType'
    BY <1>0, <1>1, NoStorageType DEF TypeInv, StoType
  <1>2. proc[p].st # "idle" /\ proc[p].e \in Epochs /\ key \in Deployments \X Scopes \X Epochs
    BY <1>0, <1>1, RetainerType DEF Connected
  <1>3. TypeInv'
    <2>1. ProcType'
      <3>1. proc[p] \in ProcRec
        BY <1>0 DEF TypeInv, ProcType
      <3>2. [proc[p] EXCEPT !.st = "closed"] \in ProcRec
        BY <3>1 DEF ProcRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, ProcType
    <2>2. ResType'
      BY <1>0, <1>1 DEF TypeInv, ResType
    <2>3. LostType'
      <3> SUFFICES ASSUME keep, NEW x \in Slots
                   PROVE  Max({lost[key][x], res[p][x]}) \in Nat
        BY <1>0, <1>1, <1>2 DEF TypeInv, LostType
      <3>1. {lost[key][x], res[p][x]} \in SUBSET Nat /\ IsFiniteSet({lost[key][x], res[p][x]})
        <4>1. lost[key][x] \in Nat /\ res[p][x] \in Nat
          BY <1>0, <1>2 DEF TypeInv, LostType, ResType
        <4>2. IsFiniteSet({lost[key][x]})
          BY FS_Singleton
        <4>3. {lost[key][x], res[p][x]} = {lost[key][x]} \cup {res[p][x]}
          OBVIOUS
        <4> QED
          BY <4>1, <4>2, <4>3, FS_AddElement
      <3> QED
        BY <3>1, MaxProps
    <2>4. TaskType'
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t] \in TaskRec
        BY <1>1 DEF TaskType
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <1>9, <2>1, <2>2, <2>3, <2>4 DEF TypeInv, DepType, HconnType, ShotType,
         TenType, LimitsType, WonlyType, SessType, TsType, RsType
  <1>4. ProcInv'
    <2>1. \A q \in Procs : proc'[q].e = proc[q].e /\ proc'[q].alive = proc[q].alive
                           /\ (proc'[q].st = "idle" <=> proc[q].st = "idle")
      BY <1>0, <1>1, <1>2 DEF TypeInv, ProcType, ProcRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF ProcInv
  <1>5. TensorInv'
    <2>1. \A q \in Procs : proc'[q].alive = proc[q].alive /\ (proc[q].st # "idle" => proc'[q].st # "idle")
      BY <1>0, <1>1, <1>2 DEF TypeInv, ProcType, ProcRec
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>0, <1>9 DEF TensorInv
    <2>3. \A s \in Storages : sto'[s].on => sto'[s] = sto[s]
      BY <1>9 DEF NoStorage
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3 DEF TensorInv, TypeInv, TenType, TenRec
  <1>6. TaskInv'
    <2>1. \A t \in Tasks :
            /\ task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
            /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE
            /\ task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
            /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
        OBVIOUS
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TaskInv
  <1>7. ReservedLive'
    <2> SUFFICES ASSUME NEW q \in Procs, NEW x \in Slots, res'[q][x] > 0 PROVE Connected(q)'
      BY <1>0, <1>1 DEF ReservedLive
    <2>1. q # p
      BY <1>0, <1>1 DEF TypeInv, ResType
    <2>2. res'[q][x] = res[q][x] /\ Connected(q)' = Connected(q)
      BY <1>0, <1>1, <2>1 DEF Connected, TypeInv, ProcType, ResType
    <2> QED
      BY <1>0, <2>2 DEF ReservedLive
  <1>8. QuotaBound' /\ DeviceInv' /\ OutsideInv'
    <2>1. \A d0 \in Deployments, s \in Scopes, e0 \in Epochs, x \in Slots :
            WorkerRes(d0, s, e0, x, res, lost)' <= WorkerRes(d0, s, e0, x, res, lost)
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW s \in Scopes, NEW e0 \in Epochs, NEW x \in Slots
                   PROVE  WorkerRes(d0, s, e0, x, res, lost)' <= WorkerRes(d0, s, e0, x, res, lost)
        OBVIOUS
      <3> DEFINE P0 == {y \in Procs : Connected(y) /\ Dep(y) = d0 /\ Scope(y) = s /\ proc[y].e = e0}
                 P1 == {y \in Procs : Connected(y)' /\ Dep(y) = d0 /\ Scope(y) = s /\ proc'[y].e = e0}
                 S0 == {res[q][x] : q \in P0} \cup {lost[<<d0, s, e0>>][x]}
                 S1 == {res'[q][x] : q \in P1} \cup {lost'[<<d0, s, e0>>][x]}
      <3>1. IsFiniteSet(S0) /\ S0 \in SUBSET Nat /\ IsFiniteSet(S1) /\ S1 \in SUBSET Nat
        BY <1>0, <1>3, WorkerResSetProps, WorkerResSetPropsP DEF TypeInv, ResType, LostType
      <3>2. CASE <<d0, s, e0>> = key
        <4>1. p \in P0 /\ res[p][x] \in S0 /\ lost[key][x] \in S0
          BY <1>1, <3>2 DEF Retainer
        <4>2. P1 \subseteq P0 /\ \A q \in P1 : q # p /\ res'[q][x] = res[q][x]
          BY <1>0, <1>1 DEF Connected, TypeInv, ProcType, ProcRec, ResType
        <4>3. lost'[key][x] \in S0
          <5>1. CASE ~keep \/ x[2] \in OutsideItems \/ \E q \in others : res[q][x] > 0
            BY <1>0, <1>1, <1>2, <4>1, <5>1 DEF TypeInv, LostType
          <5>2. CASE keep /\ x[2] \notin OutsideItems /\ ~(\E q \in others : res[q][x] > 0)
            <6> DEFINE Pair == {lost[key][x], res[p][x]}
            <6>1. lost'[key][x] = Max(Pair)
              BY <1>0, <1>1, <1>2, <5>2 DEF TypeInv, LostType
            <6>2. Pair \in SUBSET Nat /\ IsFiniteSet(Pair) /\ Pair # {}
              <7>1. lost[key][x] \in Nat /\ res[p][x] \in Nat
                BY <1>0, <1>2 DEF TypeInv, LostType, ResType
              <7>2. Pair = {lost[key][x]} \cup {res[p][x]}
                OBVIOUS
              <7> QED
                BY <7>1, <7>2, FS_Singleton, FS_AddElement
            <6>3. Max(Pair) \in Pair
              BY <6>2, MaxProps
            <6> QED
              BY <4>1, <6>1, <6>3
          <5> QED
            BY <5>1, <5>2
        <4>4. \A v \in S1 : \E w \in S0 : v <= w
          <5> SUFFICES ASSUME NEW v \in S1 PROVE \E w \in S0 : v <= w
            OBVIOUS
          <5>1. v \in S0 /\ v \in Nat
            BY <3>1, <3>2, <4>2, <4>3
          <5> QED
            BY <5>1
        <4> QED
          BY <3>1, <4>4, MaxLe DEF WorkerRes
      <3>3. CASE <<d0, s, e0>> # key
        <4>1. P1 = P0 /\ \A q \in P1 : q # p /\ res'[q][x] = res[q][x]
          BY <1>0, <1>1, <3>3 DEF Connected, Retainer, TypeInv, ProcType, ProcRec, ResType
        <4>2. lost'[<<d0, s, e0>>][x] = lost[<<d0, s, e0>>][x]
          BY <1>0, <1>1, <1>2, <3>3 DEF TypeInv, LostType
        <4>3. S1 = S0
          BY <4>1, <4>2
        <4>4. Max(S0) \in Nat
          BY <3>1, MaxProps
        <4> QED
          BY <4>3, <4>4 DEF WorkerRes
      <3> QED
        BY <3>2, <3>3
    <2>2. \A d0 \in Deployments, g \in Gpus :
            /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
            /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
            /\ OutsideUsage(d0, g)' <= OutsideUsage(d0, g)
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
                          /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
                          /\ OutsideUsage(d0, g)' <= OutsideUsage(d0, g)
        OBVIOUS
      <3>1. StoragesOf(d0, g)' \subseteq StoragesOf(d0, g)
        BY <1>9 DEF StoragesOf, NoStorage
      <3>2. \A s \in StoragesOf(d0, g)' : sto'[s].size <= sto[s].size
        BY <1>0, <1>9 DEF TypeInv, StoType, StoRec, StoragesOf, NoStorage
      <3>3. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
        BY <2>1 DEF Slots
      <3>4. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
      <3> QED
        BY <1>0, <1>3, <1>1, <3>1, <3>2, <3>3, <3>4, UsageLe
    <2>19. NoLostOutside'
      BY <1>0, <1>1, <1>2 DEF IndInv, CoreInv, OutsideInv, NoLostOutside, TypeInv, LostType, Slots
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2>21. OutsideInv'
      BY <1>0, <1>3, <1>1, <2>19, <2>2, OutsideMonotone DEF IndInv, CoreInv
    <2> QED
      BY <1>0, <1>3, <2>2, <2>20, <2>21, <1>1, BoundsMonotone DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepShootDone ==
  ASSUME IndInv, NEW p \in Procs, ShootDone(p)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ shot[p] = "killing" /\ ~proc[p].alive
        /\ shot' = [shot EXCEPT ![p] = "done"]
        /\ ten' = Out(p)
        /\ UNCHANGED <<sess, dep, hconn, proc, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF ShootDone
  <1>2. TenType' /\ TensorInv'
    BY <1>0, <1>1, OutInv
  <1>3. TypeInv'
    <2>1. ShotType'
      BY <1>0, <1>1 DEF TypeInv, ShotType
    <2> QED
      BY <1>0, <1>1, <1>2, <2>1 DEF TypeInv, DepType, HconnType, ProcType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>4. ProcInv'
    <2>1. proc[p].st # "idle"
      BY <1>0, <1>1 DEF ProcInv
    <2> QED
      BY <1>0, <1>1, <2>1 DEF ProcInv, TypeInv, ShotType
  <1>5. QuotaBound' /\ DeviceInv' /\ OutsideInv' /\ TaskInv' /\ ReservedLive'
    BY <1>1, QuotaKept, DeviceKept, OutsideKept, TaskKept, ReservedKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepKill ==
  ASSUME IndInv, NEW p \in Procs, Kill(p)
  PROVE  CoreInv'
  BY StepDie DEF Kill
=============================================================================
