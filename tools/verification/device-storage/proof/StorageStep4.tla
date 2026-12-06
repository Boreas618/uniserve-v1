---------------------------- MODULE StorageStep4 ----------------------------
(***************************************************************************)
(* The inductive step of IndInv for Transfer Server and restart actions:   *)
(* TsStart, TsReserve, TsDie, TsClose, TsReap, TsSettle, Submit, Cancel,   *)
(* Expire, StartChunk, EndChunk, TsReport, BeginRestart, Agree, GiveUp,    *)
(* Handover.                                                               *)
(***************************************************************************)
EXTENDS StorageProof

USE Assumptions DEF Design, WellFormed

-----------------------------------------------------------------------------
THEOREM StepTsStart ==
  ASSUME IndInv, TsStart
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ ts.st = "down" /\ ~ts.conn
        /\ ts' = [st |-> "up", conn |-> TRUE, alive |-> TRUE, res |-> [x \in Slots |-> 0], starts |-> ts.starts + 1]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, task, rs, room>>
    BY DEF TsStart
  <1>2. TypeInv'
    <2>1. TsType'
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TaskType, RsType
  <1>3. TaskInv'
    BY <1>0, <1>1 DEF TaskInv
  <1>4. ReservedLive'
    BY <1>0, <1>1 DEF ReservedLive, Connected
  <1>5. QuotaBound' /\ DeviceInv'
    <2>1. \A x \in Slots : ts.res[x] = 0
      BY <1>0, <1>1 DEF ReservedLive, TypeInv, TsType, TsRec
    <2>2. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
            /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
                          /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1 DEF StoragesOf
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1 DEF WorkerRes, Connected
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <1>1, <2>1 DEF Slots
      <3>4. Usage(d, g)' = Usage(d, g) /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        BY <1>0, <1>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>0, <1>1, <2>1 DEF TypeInv, TsType, TsRec, Slots
    <2>21. QuotaBound'
      BY <1>0, <2>2 DEF QuotaBound, Fits
    <2>22. DeviceInv'
      BY <1>0, <1>2, <1>1, <2>2, <2>20, DeviceSame DEF IndInv, CoreInv
    <2> QED
      BY <2>21, <2>22
  <1>6. ProcInv' /\ TensorInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepTsReserve ==
  ASSUME IndInv, NEW g \in Gpus, NEW i \in Items, NEW b \in Bytes \cup {0}, TsReserve(g, {<<i, b>>})
  PROVE  CoreInv'
  <1>0. TypeInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE R == {<<i, b>>}
             res1 == Reserved(ts.res, g, R)
  <1>1. /\ ts.conn
        /\ \A d \in Deployments : HasLimit(d, g) => ~(UsageOf(d, g, res, lost, res1) > Limit(d, g))
        /\ DeviceHolds(g, res, lost, res1)
        /\ ts' = [ts EXCEPT !.res = res1]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, task, rs, room>>
    BY OverrunIff, DesignOff DEF TsReserve
  <1>2. res1 \in [Slots -> Nat]
    <2> SUFFICES ASSUME NEW x \in Slots PROVE res1[x] \in Nat
      BY DEF Reserved
    <2>1. CASE x[1] = g /\ \E y \in R : y[1] = x[2]
      <3>1. (CHOOSE y \in R : y[1] = x[2]) = <<i, b>> /\ b \in Nat
        BY <2>1
      <3> QED
        BY <2>1, <3>1 DEF Reserved
    <2>2. CASE ~(x[1] = g /\ \E y \in R : y[1] = x[2])
      BY <1>0, <2>2 DEF Reserved, TypeInv, TsType, TsRec
    <2> QED
      BY <2>1, <2>2
  <1>3. TypeInv'
    <2>1. TsType'
      BY <1>0, <1>1, <1>2 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TaskType, RsType
  <1>4. TaskInv'
    <2>1. ts'.st = ts.st /\ ts'.alive = ts.alive
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>1, <2>1 DEF IndInv, CoreInv, TaskInv
  <1>5. ReservedLive'
    <2>1. ts'.conn = ts.conn
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF ReservedLive, Connected
  <1>6. QuotaBound'
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g0 \in Gpus, HasLimit(d, g0)'
                 PROVE  Usage(d, g0)' <= Limit(d, g0)'
      BY DEF QuotaBound, Fits
    <2>1. HasLimit(d, g0) /\ Limit(d, g0)' = Limit(d, g0) /\ Limit(d, g0) \in Nat
      BY <1>0, <1>1, LimitNat DEF TypeInv, HasLimit, Stated, Limit
    <2>2. CASE g0 = g
      <3>1. ts'.res = res1
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
      <3>2. Usage(d, g)' = UsageOf(d, g, res, lost, res1)
        BY <1>1, <3>1 DEF Usage, UsageOf, StoragesOf, WorkerRes, Connected
      <3>3. Usage(d, g)' \in Nat
        BY <1>3, UsageNatP
      <3>4. ~(Usage(d, g)' > Limit(d, g))
        BY <1>1, <2>1, <2>2, <3>2
      <3> QED
        BY <2>1, <2>2, <3>3, <3>4
    <2>3. CASE g0 # g
      <3>1. \A j \in Items : ts'.res[<<g0, j>>] = ts.res[<<g0, j>>]
        BY <1>0, <1>1, <2>3 DEF Reserved, Slots, TypeInv, TsType, TsRec
      <3>2. Usage(d, g0)' = Usage(d, g0)
        <4>1. StoragesOf(d, g0)' = StoragesOf(d, g0) /\ \A s \in StoragesOf(d, g0) : sto'[s].size = sto[s].size
          BY <1>1 DEF StoragesOf
        <4>2. \A s \in Scopes, e0 \in Epochs, j \in Items :
                WorkerRes(d, s, e0, <<g0, j>>, res, lost)' = WorkerRes(d, s, e0, <<g0, j>>, res, lost)
          BY <1>1 DEF WorkerRes, Connected
        <4> QED
          BY <1>0, <1>3, <3>1, <4>1, <4>2, UsageEq
      <3> QED
        BY <1>0, <2>1, <3>2 DEF QuotaBound, Fits
    <2> QED
      BY <2>2, <2>3
  (* g's room holds the reservations by the step's guard; every other GPU   *)
  (* counts what it counted.                                               *)
  <1>8. DeviceInv'
    <2> SUFFICES ASSUME NEW g0 \in Gpus, room[g0].on PROVE DeviceUsage(g0)' <= room[g0].bytes
      BY <1>1, DeviceEach DEF IndInv, CoreInv
    <2>1. CASE g0 = g
      <3>1. ts'.res = res1
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
      <3>2. DeviceUsage(g)' = DeviceUsageOf(g, res, lost, res1)
        BY <1>1, <3>1 DEF DeviceUsage, DeviceUsageOf, DeviceShare, StoragesOf, WorkerRes, Connected
      <3> QED
        BY <1>1, <2>1, <3>2 DEF DeviceHolds
    <2>2. CASE g0 # g
      <3>1. \A j \in Items : ts'.res[<<g0, j>>] = ts.res[<<g0, j>>]
        BY <1>0, <1>1, <2>2 DEF Reserved, Slots, TypeInv, TsType, TsRec
      <3>2. \A d \in Deployments : DeviceShare(d, g0, res, lost)' = DeviceShare(d, g0, res, lost)
        <4> SUFFICES ASSUME NEW d \in Deployments PROVE DeviceShare(d, g0, res, lost)' = DeviceShare(d, g0, res, lost)
          OBVIOUS
        <4>1. StoragesOf(d, g0)' = StoragesOf(d, g0) /\ \A s \in StoragesOf(d, g0) : sto'[s].size = sto[s].size
          BY <1>1 DEF StoragesOf
        <4>2. \A s \in Scopes, e0 \in Epochs, j \in Items :
                WorkerRes(d, s, e0, <<g0, j>>, res, lost)' = WorkerRes(d, s, e0, <<g0, j>>, res, lost)
          BY <1>1 DEF WorkerRes, Connected
        <4> QED
          BY <1>0, <1>3, <3>1, <4>1, <4>2, UsageEq
      <3>3. DeviceUsage(g0)' = DeviceUsage(g0)
        BY <1>0, <1>3, <3>1, <3>2, DeviceEq
      <3> QED
        BY <1>1, <3>3 DEF IndInv, CoreInv, DeviceInv, DeviceBound, DeviceFits
    <2> QED
      BY <2>1, <2>2
  <1>7. ProcInv' /\ TensorInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepTsDie ==
  ASSUME IndInv, TsDie
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ ts' = [ts EXCEPT !.alive = FALSE]
        /\ task' = [t \in Tasks |-> [task[t] EXCEPT !.inflight = FALSE]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, rs, room>>
    BY DEF TsDie
  <1>2. TypeInv'
    <2>1. TsType'
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. TaskType'
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t] \in TaskRec
        BY <1>1 DEF TaskType
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, RsType
  <1>3. TaskInv'
    <2>1. ~ts'.alive
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. \A t \in Tasks : ~task'[t].inflight /\ task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
      <3> SUFFICES ASSUME NEW t \in Tasks
                   PROVE  ~task'[t].inflight /\ task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
        OBVIOUS
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <2>1, <2>2 DEF TaskInv
  <1>4. ReservedLive'
    <2>1. ts'.conn = ts.conn /\ ts'.res = ts.res
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>1, <2>1 DEF IndInv, CoreInv, ReservedLive, Connected
  <1>5. QuotaBound' /\ DeviceInv'
    <2>1. ts'.res = ts.res
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
            /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
                          /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1 DEF StoragesOf
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1 DEF WorkerRes, Connected
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <2>1
      <3>4. Usage(d, g)' = Usage(d, g) /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        BY <1>0, <1>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>21. QuotaBound'
      BY <1>0, <2>2 DEF IndInv, CoreInv, QuotaBound, Fits
    <2>22. DeviceInv'
      BY <1>0, <1>2, <1>1, <2>2, <2>20, DeviceSame DEF IndInv, CoreInv
    <2> QED
      BY <2>21, <2>22
  <1>6. ProcInv' /\ TensorInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepTsClose ==
  ASSUME IndInv, TsClose
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ ts' = [ts EXCEPT !.conn = FALSE, !.res = [x \in Slots |-> 0]]
        /\ task' = [t \in Tasks |-> IF task[t].st = "run"
                                    THEN [task[t] EXCEPT !.st = "lost", !.reaped = ts.st = "down"]
                                    ELSE task[t]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, rs, room>>
    BY DesignOff DEF TsClose
  <1>2. TypeInv'
    <2>1. TsType'
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. TaskType'
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t] \in TaskRec
        BY <1>1 DEF TaskType
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, RsType
  <1>3. TaskInv'
    <2>1. ts'.st = ts.st /\ ts'.alive = ts.alive
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. \A t \in Tasks :
            /\ task'[t].st = "run" => ~task'[t].reaped
            /\ (task'[t].st \in {"free", "done", "orphan"} \/ task'[t].reaped) => ~task'[t].inflight
            /\ task'[t].inflight => task'[t].left > 0
            /\ task'[t].inflight = task[t].inflight
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE
            /\ task'[t].st = "run" => ~task'[t].reaped
            /\ (task'[t].st \in {"free", "done", "orphan"} \/ task'[t].reaped) => ~task'[t].inflight
            /\ task'[t].inflight => task'[t].left > 0
            /\ task'[t].inflight = task[t].inflight
        OBVIOUS
      <3>1. CASE task[t].st = "run"
        <4>0. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4>1. task'[t].st = "lost" /\ task'[t].reaped = (ts.st = "down")
              /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
          BY <1>1, <3>1, <4>0 DEF TaskRec
        <4>2. ts.st = "down" => ~task[t].inflight
          BY <1>0 DEF TaskInv
        <4> QED
          BY <1>0, <4>1, <4>2 DEF TaskInv
      <3>2. CASE task[t].st # "run"
        BY <1>0, <1>1, <3>2 DEF TaskInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <2>1, <2>2 DEF TaskInv
  <1>4. ReservedLive'
    <2>1. \A x \in Slots : ts'.res[x] = 0
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF ReservedLive, Connected
  <1>5. QuotaBound' /\ DeviceInv'
    <2>1. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' <= Usage(d, g) /\ Stated(d, g, limits') \subseteq Stated(d, g, limits)
            /\ DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' <= Usage(d, g) /\ Stated(d, g, limits') \subseteq Stated(d, g, limits)
                          /\ DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g)' : sto'[s].size <= sto[s].size
        <4>1. StoragesOf(d, g)' = StoragesOf(d, g)
          BY <1>1 DEF StoragesOf
        <4>2. \A s \in StoragesOf(d, g)' : sto'[s].size <= sto[s].size
          <5> SUFFICES ASSUME NEW s \in StoragesOf(d, g)' PROVE sto'[s].size <= sto[s].size
            OBVIOUS
          <5>1. s \in Storages /\ sto[s].size \in Nat
            BY <1>0 DEF TypeInv, StoType, StoRec, StoragesOf
          <5> QED
            BY <1>1, <5>1
        <4> QED
          BY <4>1, <4>2
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d, s, e0, <<g, i>>, res, lost)
        <4> SUFFICES ASSUME NEW s \in Scopes, NEW e0 \in Epochs, NEW i \in Items
                     PROVE  WorkerRes(d, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d, s, e0, <<g, i>>, res, lost)
          OBVIOUS
        <4>1. WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
          BY <1>1 DEF WorkerRes, Connected
        <4>2. WorkerRes(d, s, e0, <<g, i>>, res, lost) \in Nat
          BY <1>0, WorkerResSetProps DEF TypeInv, ResType, LostType, Slots
        <4> QED
          BY <4>1, <4>2
      <3>3. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
      <3> QED
        BY <1>0, <1>2, <1>1, <3>1, <3>2, <3>3, UsageLe
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <1>0, <1>2, <2>1, <2>20, <1>1, BoundsMonotone DEF IndInv, CoreInv
  <1>6. ProcInv' /\ TensorInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepTsReap ==
  ASSUME IndInv, TsReap
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ ts.st = "up" /\ ~ts.alive
        /\ ts' = [ts EXCEPT !.st = "down"]
        /\ task' = [t \in Tasks |-> IF task[t].st = "lost" THEN [task[t] EXCEPT !.st = "done"] ELSE task[t]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, rs, room>>
    BY DEF TsReap
  <1>2. TypeInv'
    <2>1. TsType'
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. TaskType'
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t] \in TaskRec
        BY <1>1 DEF TaskType
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, RsType
  <1>3. TaskInv'
    <2>1. ~ts'.alive
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. \A t \in Tasks :
            /\ ~task[t].inflight /\ ~task'[t].inflight
            /\ (task'[t].st = "run" => task[t].st = "run" /\ task'[t].reaped = task[t].reaped)
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE
            /\ ~task[t].inflight /\ ~task'[t].inflight
            /\ (task'[t].st = "run" => task[t].st = "run" /\ task'[t].reaped = task[t].reaped)
        OBVIOUS
      <3>1. ~task[t].inflight /\ task[t] \in TaskRec
        BY <1>0, <1>1 DEF TaskInv, TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <2>1, <2>2 DEF TaskInv
  <1>4. ReservedLive'
    <2>1. ts'.conn = ts.conn /\ ts'.res = ts.res
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>1, <2>1 DEF IndInv, CoreInv, ReservedLive, Connected
  <1>5. QuotaBound' /\ DeviceInv'
    <2>1. ts'.res = ts.res
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
            /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' = Usage(d, g) /\ HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
                          /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size
        BY <1>1 DEF StoragesOf
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1 DEF WorkerRes, Connected
      <3>3. \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
        BY <2>1
      <3>4. Usage(d, g)' = Usage(d, g) /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        BY <1>0, <1>2, <3>1, <3>2, <3>3, UsageEq
      <3> QED
        BY <1>1, <3>4 DEF HasLimit, Stated, Limit
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>21. QuotaBound'
      BY <1>0, <2>2 DEF IndInv, CoreInv, QuotaBound, Fits
    <2>22. DeviceInv'
      BY <1>0, <1>2, <1>1, <2>2, <2>20, DeviceSame DEF IndInv, CoreInv
    <2> QED
      BY <2>21, <2>22
  <1>6. ProcInv' /\ TensorInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepTsSettle ==
  ASSUME IndInv, TsSettle
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ task' = [t \in Tasks |-> IF task[t].st = "lost" /\ task[t].reaped
                                    THEN [task[t] EXCEPT !.st = "done"] ELSE task[t]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF TsSettle
  <1>2. TypeInv'
    <2>1. TaskType'
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t] \in TaskRec
        BY <1>1 DEF TaskType
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>3. TaskInv'
    <2>1. \A t \in Tasks :
            /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
            /\ task'[t].reaped = task[t].reaped
            /\ (task'[t].st = "run" => task[t].st = "run")
            /\ (task'[t].st \in {"free", "done", "orphan"} => task[t].st \in {"free", "done", "orphan"} \/ task[t].reaped)
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE
            /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
            /\ task'[t].reaped = task[t].reaped
            /\ (task'[t].st = "run" => task[t].st = "run")
            /\ (task'[t].st \in {"free", "done", "orphan"} => task[t].st \in {"free", "done", "orphan"} \/ task[t].reaped)
        OBVIOUS
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TaskInv
  <1>4. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepSubmit ==
  ASSUME IndInv, NEW c \in Procs, NEW t \in Tasks, NEW srcs \in SUBSET Ids, NEW dsts \in SUBSET Ids,
         NEW prio \in Priorities, NEW dl \in BOOLEAN, Submit(c, t, srcs, dsts, prio, dl)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ task' = [task EXCEPT ![t] = [st |-> "run", owner |-> c, prio |-> prio, regions |-> srcs \cup dsts,
                                        cancel |-> FALSE, deadline |-> dl, left |-> Chunks, inflight |-> FALSE,
                                        reaped |-> FALSE, dkey |-> None, dsto |-> 0, dst |-> "none"]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF Submit
  <1>2. TypeInv'
    <2>1. TaskType'
      BY <1>0, <1>1 DEF TypeInv, TaskType, TaskRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>3. TaskInv'
    <2>1. task'[t].st = "run" /\ ~task'[t].reaped /\ ~task'[t].inflight
          /\ \A u \in Tasks : u # t => task'[u] = task[u]
      BY <1>0, <1>1 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TaskInv
  <1>4. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepCancel ==
  ASSUME IndInv, NEW c \in Procs, NEW t \in Tasks, Cancel(c, t)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ task' = [task EXCEPT ![t].cancel = TRUE]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF Cancel
  <1>2. TypeInv'
    <2>1. TaskType'
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. [task[t] EXCEPT !.cancel = TRUE] \in TaskRec
        BY <3>1 DEF TaskRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>3. TaskInv'
    <2>1. task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
          /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. task'[t] = [task[t] EXCEPT !.cancel = TRUE]
        BY <1>0, <1>1 DEF TypeInv, TaskType
      <3> QED
        BY <3>1, <3>2 DEF TaskRec
    <2>2. \A u \in Tasks : u # t => task'[u] = task[u]
      BY <1>0, <1>1 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TaskInv
  <1>4. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepExpire ==
  ASSUME IndInv, NEW t \in Tasks, Expire(t)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ task' = [task EXCEPT ![t].cancel = TRUE]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF Expire
  <1>2. TypeInv'
    <2>1. TaskType'
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. [task[t] EXCEPT !.cancel = TRUE] \in TaskRec
        BY <3>1 DEF TaskRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>3. TaskInv'
    <2>1. task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
          /\ task'[t].inflight = task[t].inflight /\ task'[t].left = task[t].left
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. task'[t] = [task[t] EXCEPT !.cancel = TRUE]
        BY <1>0, <1>1 DEF TypeInv, TaskType
      <3> QED
        BY <3>1, <3>2 DEF TaskRec
    <2>2. \A u \in Tasks : u # t => task'[u] = task[u]
      BY <1>0, <1>1 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TaskInv
  <1>4. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepStartChunk ==
  ASSUME IndInv, NEW t \in Tasks, StartChunk(t)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ ts.alive /\ Queued(t)
        /\ task' = [task EXCEPT ![t].inflight = TRUE]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF StartChunk
  <1>2. TypeInv'
    <2>1. TaskType'
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. [task[t] EXCEPT !.inflight = TRUE] \in TaskRec
        BY <3>1 DEF TaskRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>3. TaskInv'
    <2>1. (task[t].st = "run" \/ (task[t].st = "lost" /\ ~task[t].reaped)) /\ task[t].left > 0
      BY <1>1 DEF Queued, Copying
    <2>2. ~task[t].reaped /\ task[t].st \notin {"free", "done", "orphan"}
      BY <1>0, <2>1 DEF TaskInv
    <2>3. task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped /\ task'[t].left = task[t].left
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. task'[t] = [task[t] EXCEPT !.inflight = TRUE]
        BY <1>0, <1>1 DEF TypeInv, TaskType
      <3> QED
        BY <3>1, <3>2 DEF TaskRec
    <2>4. \A u \in Tasks : u # t => task'[u] = task[u]
      BY <1>0, <1>1 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4 DEF TaskInv
  <1>4. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepEndChunk ==
  ASSUME IndInv, NEW t \in Tasks, EndChunk(t)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ task[t].inflight
        /\ task' = [task EXCEPT ![t].inflight = FALSE, ![t].left = @ - 1]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF EndChunk
  <1>2. task[t].left \in Nat /\ task[t].left > 0 /\ task[t].left - 1 \in Nat
    BY <1>0, <1>1 DEF TypeInv, TaskType, TaskRec, TaskInv
  <1>3. TypeInv'
    <2>1. TaskType'
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. [task[t] EXCEPT !.inflight = FALSE, !.left = @ - 1] \in TaskRec
        BY <1>2, <3>1 DEF TaskRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>4. TaskInv'
    <2>1. ~task'[t].inflight /\ task'[t].st = task[t].st /\ task'[t].reaped = task[t].reaped
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. task'[t] = [task[t] EXCEPT !.inflight = FALSE, !.left = @ - 1]
        BY <1>0, <1>1 DEF TypeInv, TaskType
      <3> QED
        BY <3>1, <3>2 DEF TaskRec
    <2>2. \A u \in Tasks : u # t => task'[u] = task[u]
      BY <1>0, <1>1 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TaskInv
  <1>5. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>5 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepTsReport ==
  ASSUME IndInv, NEW t \in Tasks, TsReport(t)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv
    BY DEF IndInv, CoreInv
  <1>1. /\ ~task[t].inflight
        /\ task' = [task EXCEPT ![t].st = "done"]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF TsReport
  <1>2. TypeInv'
    <2>1. TaskType'
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. [task[t] EXCEPT !.st = "done"] \in TaskRec
        BY <3>1 DEF TaskRec
      <3> QED
        BY <1>0, <1>1, <3>2 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, RsType
  <1>3. TaskInv'
    <2>1. task'[t].st = "done" /\ ~task'[t].inflight
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3>2. task'[t] = [task[t] EXCEPT !.st = "done"]
        BY <1>0, <1>1 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1, <3>2 DEF TaskRec
    <2>2. \A u \in Tasks : u # t => task'[u] = task[u]
      BY <1>0, <1>1 DEF TypeInv, TaskType
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF TaskInv
  <1>4. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepRestartControl ==
  ASSUME IndInv, BeginRestart \/ Agree \/ GiveUp
  PROVE  CoreInv'
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. /\ RsType'
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, room>>
    BY <1>0 DEF BeginRestart, Agree, GiveUp, TypeInv, RsType, RsRec
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType
  <1>3. ProcInv' /\ TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepHandover ==
  ASSUME IndInv, Handover
  PROVE  CoreInv'
  <1>0. TypeInv /\ TaskInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ ts' = [ts EXCEPT !.st = "down", !.conn = FALSE, !.alive = FALSE, !.res = [x \in Slots |-> 0]]
        /\ task' = [t \in Tasks |-> [task[t] EXCEPT !.inflight = FALSE,
                                     !.st = IF @ \in {"run", "lost"} THEN "orphan" ELSE @]]
        /\ rs' = [st |-> "none", n |-> rs.n + 1, handed |-> rs.handed + 1]
        /\ UNCHANGED carried
    BY DesignOff DEF Handover
  <1>2. UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, room>>
    BY <1>1 DEF carried
  <1>3. TypeInv'
    <2>1. TsType'
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. TaskType'
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t] \in TaskRec
        BY <1>1 DEF TaskType
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2>3. RsType'
      BY <1>0, <1>1 DEF TypeInv, RsType, RsRec
    <2> QED
      BY <1>0, <1>2, <2>1, <2>2, <2>3 DEF TypeInv, DepType, HconnType, ProcType, ShotType,
         TenType, StoType, LimitsType, ResType, LostType, WonlyType, SessType
  <1>4. TaskInv'
    <2>1. ~ts'.alive
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2>2. \A t \in Tasks : ~task'[t].inflight /\ task'[t].st # "run"
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE ~task'[t].inflight /\ task'[t].st # "run"
        OBVIOUS
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2> QED
      BY <2>1, <2>2 DEF TaskInv
  <1>5. ReservedLive'
    <2>1. \A x \in Slots : ts'.res[x] = 0
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec
    <2> QED
      BY <1>0, <1>2, <2>1 DEF ReservedLive, Connected
  <1>6. QuotaBound' /\ DeviceInv'
    <2>1. \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' <= Usage(d, g) /\ Stated(d, g, limits') \subseteq Stated(d, g, limits)
            /\ DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d, g)' <= Usage(d, g) /\ Stated(d, g, limits') \subseteq Stated(d, g, limits)
                          /\ DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost)
        OBVIOUS
      <3>1. StoragesOf(d, g)' = StoragesOf(d, g) /\ \A s \in StoragesOf(d, g)' : sto'[s].size <= sto[s].size
        <4>1. StoragesOf(d, g)' = StoragesOf(d, g)
          BY <1>2 DEF StoragesOf
        <4>2. \A s \in StoragesOf(d, g)' : sto'[s].size <= sto[s].size
          <5> SUFFICES ASSUME NEW s \in StoragesOf(d, g)' PROVE sto'[s].size <= sto[s].size
            OBVIOUS
          <5>1. s \in Storages /\ sto[s].size \in Nat
            BY <1>0 DEF TypeInv, StoType, StoRec, StoragesOf
          <5> QED
            BY <1>2, <5>1
        <4> QED
          BY <4>1, <4>2
      <3>2. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d, s, e0, <<g, i>>, res, lost)
        <4> SUFFICES ASSUME NEW s \in Scopes, NEW e0 \in Epochs, NEW i \in Items
                     PROVE  WorkerRes(d, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d, s, e0, <<g, i>>, res, lost)
          OBVIOUS
        <4>1. WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
          BY <1>2 DEF WorkerRes, Connected
        <4>2. WorkerRes(d, s, e0, <<g, i>>, res, lost) \in Nat
          BY <1>0, WorkerResSetProps DEF TypeInv, ResType, LostType, Slots
        <4> QED
          BY <4>1, <4>2
      <3>3. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
      <3> QED
        BY <1>0, <1>3, <1>2, <3>1, <3>2, <3>3, UsageLe
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <1>0, <1>3, <2>1, <2>20, <1>2, BoundsMonotone DEF IndInv, CoreInv
  <1>7. ProcInv' /\ TensorInv' /\ OutsideInv'
    BY <1>2, ProcKept, TensorKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv, CoreInv
=============================================================================
