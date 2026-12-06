---------------------------- MODULE StorageStep5 ----------------------------
(***************************************************************************)
(* The inductive step of IndInv for the allocations, fences, weight moves, *)
(* sessions, pruning and calibrations: Allocate, Allocated, Unallocate,    *)
(* Fenced, ShootFail, MoveBegin, Relocate, OpenSession, CloseSession,      *)
(* SessionEnd, Prune and Calibrate; and the quota and room lemmas of a     *)
(* step that changes storages alone.                                       *)
(***************************************************************************)
EXTENDS StorageProof

USE Assumptions DEF Design, WellFormed

-----------------------------------------------------------------------------
(* The storages of a quota across a step that changes the storages alone,  *)
(* at most one of which (s) it creates or resizes; every other storage     *)
(* stays or is freed: the quota's storages grow by s's bytes after the     *)
(* step at most, beyond s's bytes before it.                               *)
LEMMA StoSumSplit ==
  ASSUME StoType, StoType', NEW s \in Storages,
         \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on,
         NEW d \in Deployments, NEW g \in Gpus
  PROVE  LET f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
             SP == StoragesOf(d, g)'
         IN  /\ SumOf(S, f) \in Nat /\ SumOf(SP, fP) \in Nat
             /\ (IF s \in S THEN f[s] ELSE 0) \in Nat /\ (IF s \in SP THEN fP[s] ELSE 0) \in Nat
             /\ SumOf(SP, fP) + (IF s \in S THEN f[s] ELSE 0) <= SumOf(S, f) + (IF s \in SP THEN fP[s] ELSE 0)
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
             SP == StoragesOf(d, g)'
  <1>2. IsFiniteSet(S) /\ IsFiniteSet(SP) /\ IsFiniteSet(S \ {s}) /\ IsFiniteSet(SP \ {s})
    <2>1. IsFiniteSet(S) /\ IsFiniteSet(SP)
      BY QuotaFiniteness, QuotaFinitenessP
    <2>2. (S \ {s}) \subseteq S /\ (SP \ {s}) \subseteq SP
      OBVIOUS
    <2> QED
      BY <2>1, <2>2, FS_Subset
  <1>3. \A t \in S : f[t] \in Nat
    BY DEF StoType, StoRec, StoragesOf
  <1>4. \A t \in SP : fP[t] \in Nat
    BY DEF StoType, StoRec, StoragesOf
  (* Away from s, the step only frees storages of the quota. *)
  <1>5. SP \ {s} \subseteq S \ {s} /\ \A t \in SP \ {s} : fP[t] = f[t]
    BY DEF StoragesOf
  <1>6. SumOf(SP \ {s}, fP) <= SumOf(S \ {s}, f)
    <2>1. SumOf(SP \ {s}, fP) = SumOf(SP \ {s}, f)
      BY <1>2, <1>4, <1>5, SumOfEq
    <2>2. SumOf(SP \ {s}, f) <= SumOf(S \ {s}, f)
      BY <1>2, <1>3, <1>5, SumOfSubset
    <2>3. SumOf(SP \ {s}, f) \in Nat /\ SumOf(S \ {s}, f) \in Nat
      BY <1>2, <1>3, <1>5, SumOfNat
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>7. /\ SumOf(S, f) = (IF s \in S THEN f[s] ELSE 0) + SumOf(S \ {s}, f)
        /\ SumOf(SP, fP) = (IF s \in SP THEN fP[s] ELSE 0) + SumOf(SP \ {s}, fP)
        /\ SumOf(S \ {s}, f) \in Nat /\ SumOf(SP \ {s}, fP) \in Nat
    <2> HIDE DEF f, fP, S, SP
    <2>1. SumOf(S \ {s}, f) \in Nat /\ SumOf(SP \ {s}, fP) \in Nat
      <3>1. \A t \in S \ {s} : f[t] \in Nat
        BY <1>3
      <3>2. \A t \in SP \ {s} : fP[t] \in Nat
        BY <1>4
      <3> QED
        BY <1>2, <3>1, <3>2, SumOfNat
    <2>2. SumOf(S, f) = (IF s \in S THEN f[s] ELSE 0) + SumOf(S \ {s}, f)
      <3>1. CASE s \in S
        BY <3>1, <1>2, <1>3, SumOfRemove
      <3>2. CASE s \notin S
        <4>1. S \ {s} = S
          BY <3>2
        <4> QED
          BY <3>2, <4>1, <2>1
      <3> QED
        BY <3>1, <3>2
    <2>3. SumOf(SP, fP) = (IF s \in SP THEN fP[s] ELSE 0) + SumOf(SP \ {s}, fP)
      <3>1. CASE s \in SP
        BY <3>1, <1>2, <1>4, SumOfRemove
      <3>2. CASE s \notin SP
        <4>1. SP \ {s} = SP
          BY <3>2
        <4> QED
          BY <3>2, <4>1, <2>1
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>8. (IF s \in S THEN f[s] ELSE 0) \in Nat /\ (IF s \in SP THEN fP[s] ELSE 0) \in Nat
    BY <1>3, <1>4
  <1> QED
    BY <1>6, <1>7, <1>8

(* The quotas across a step that changes the storages alone, at most one of *)
(* which (s) it creates or resizes, at its deployment and location, within *)
(* what the quota admits; every other storage stays or is freed.           *)
LEMMA QuotaStorages ==
  ASSUME TypeInv, TypeInv', QuotaBound, UNCHANGED <<proc, res, lost, ts, limits>>,
         NEW s \in Storages,
         \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on,
         sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                       /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                       /\ (sto'[s].loc \in Gpus /\ HasLimit(sto'[s].dep, sto'[s].loc)) =>
                            Usage(sto'[s].dep, sto'[s].loc) + sto'[s].size
                              <= Limit(sto'[s].dep, sto'[s].loc) + (IF sto[s].on THEN sto[s].size ELSE 0)
  PROVE  QuotaBound'
  <1> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus PROVE Fits(d, g)'
    BY DEF QuotaBound
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
             SP == StoragesOf(d, g)'
             old == IF s \in S THEN f[s] ELSE 0
             new == IF s \in SP THEN fP[s] ELSE 0
  <1>1. /\ SumOf(S, f) \in Nat /\ SumOf(SP, fP) \in Nat
        /\ Usage(d, g) \in Nat /\ Usage(d, g)' \in Nat
        /\ Usage(d, g)' + SumOf(S, f) = Usage(d, g) + SumOf(SP, fP)
    BY UsageStorages
  <1>2. old \in Nat /\ new \in Nat /\ SumOf(SP, fP) + old <= SumOf(S, f) + new
    BY StoSumSplit DEF TypeInv
  <1>3. Usage(d, g)' + old <= Usage(d, g) + new
    <2> HIDE DEF f, fP, S, SP, old, new
    <2> QED
      BY <1>1, <1>2
  <1>8. CASE s \in SP
    <2>1. sto'[s].on /\ sto'[s].dep = d /\ sto'[s].loc = g /\ new = fP[s] /\ fP[s] \in Nat
      BY <1>8 DEF StoragesOf, TypeInv, StoType, StoRec
    <2>2. (s \in S) <=> sto[s].on
      BY <1>8, <2>1 DEF StoragesOf
    <2>3. HasLimit(d, g) => Usage(d, g) + fP[s] <= Limit(d, g) + old
      BY <2>1, <2>2
    <2> QED
      BY <1>2, <1>3, <2>1, <2>3, FitsAdmitted
  <1>9. CASE s \notin SP
    <2>1. Usage(d, g)' <= Usage(d, g)
      BY <1>1, <1>2, <1>3, <1>9
    <2>2. HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
      BY DEF HasLimit, Limit, Stated
    <2>3. Fits(d, g)
      BY DEF QuotaBound
    <2>4. HasLimit(d, g) => Limit(d, g) \in Nat
      BY LimitNat DEF TypeInv
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, <2>4 DEF Fits
  <1> QED
    BY <1>8, <1>9

(* The rooms across a step that changes the storages alone, at most one of *)
(* which (s) it creates or resizes, within what its GPU's room admits;     *)
(* every other storage stays or is freed. Every deployment's share of a    *)
(* GPU but s's owner's does not grow; s's owner's grows by s's bytes after *)
(* the step at most, beyond s's bytes before it.                           *)
LEMMA DeviceStorages ==
  ASSUME TypeInv, TypeInv', DeviceInv, UNCHANGED <<proc, res, lost, ts, room>>,
         NEW s \in Storages,
         \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on,
         sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                       /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                       /\ (sto'[s].loc \in Gpus /\ room[sto'[s].loc].on) =>
                            DeviceUsage(sto'[s].loc) + sto'[s].size
                              <= room[sto'[s].loc].bytes + (IF sto[s].on THEN sto[s].size ELSE 0)
  PROVE  DeviceInv'
  <1> SUFFICES ASSUME NEW g \in Gpus, room[g].on PROVE DeviceUsage(g)' <= room[g].bytes
    BY DeviceEach
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             F == [d \in Deployments |-> DeviceShare(d, g, res, lost)]
             FP == [d \in Deployments |-> DeviceShare(d, g, res, lost)']
             T == SumOf(Items, [i \in Items |-> ts.res[<<g, i>>]])
             old(d) == IF s \in StoragesOf(d, g) THEN f[s] ELSE 0
             new(d) == IF s \in StoragesOf(d, g)' THEN fP[s] ELSE 0
  <1>1. \A d \in Deployments : /\ F[d] \in Nat /\ FP[d] \in Nat /\ old(d) \in Nat /\ new(d) \in Nat
                              /\ FP[d] + old(d) <= F[d] + new(d)
    <2> SUFFICES ASSUME NEW d \in Deployments
                 PROVE  /\ F[d] \in Nat /\ FP[d] \in Nat /\ old(d) \in Nat /\ new(d) \in Nat
                        /\ FP[d] + old(d) <= F[d] + new(d)
      OBVIOUS
    <2>1. /\ SumOf(StoragesOf(d, g), f) \in Nat /\ SumOf(StoragesOf(d, g)', fP) \in Nat
          /\ DeviceShare(d, g, res, lost) \in Nat /\ DeviceShare(d, g, res, lost)' \in Nat
          /\ DeviceShare(d, g, res, lost)' + SumOf(StoragesOf(d, g), f)
               = DeviceShare(d, g, res, lost) + SumOf(StoragesOf(d, g)', fP)
      BY UsageStorages
    <2>2. /\ old(d) \in Nat /\ new(d) \in Nat
          /\ SumOf(StoragesOf(d, g)', fP) + old(d) <= SumOf(StoragesOf(d, g), f) + new(d)
      BY StoSumSplit DEF TypeInv
    <2> HIDE DEF f, fP, old, new
    <2> QED
      BY <2>1, <2>2
  <1>2. /\ DeviceUsage(g) = SumOf(Deployments, F) + T /\ DeviceUsage(g)' = SumOf(Deployments, FP) + T
        /\ SumOf(Deployments, F) \in Nat /\ SumOf(Deployments, FP) \in Nat /\ T \in Nat
    <2>1. SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) = T
      OBVIOUS
    <2>2. SumOf(Deployments, F) \in Nat /\ SumOf(Deployments, FP) \in Nat /\ T \in Nat
      BY DeviceOfNat, DeviceNatP DEF TypeInv, ResType, LostType, TsType, TsRec
    <2> QED
      BY <2>1, <2>2 DEF DeviceUsage, DeviceUsageOf
  <1>3. DeviceUsage(g) <= room[g].bytes /\ room[g].bytes \in Nat
    BY DEF DeviceInv, DeviceBound, DeviceFits, RoomType
  <1>4. CASE sto'[s].on /\ sto'[s].loc = g
    <2>1. PICK d0 \in Deployments : d0 = sto'[s].dep /\ s \in StoragesOf(d0, g)'
      BY <1>4 DEF StoragesOf
    <2>2. new(d0) = sto'[s].size /\ old(d0) = (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>4, <2>1 DEF StoragesOf
    <2>3. \A d \in Deployments \ {d0} : FP[d] <= F[d]
      <3> SUFFICES ASSUME NEW d \in Deployments \ {d0} PROVE FP[d] <= F[d]
        OBVIOUS
      <3>1. new(d) = 0
        BY <2>1 DEF StoragesOf
      <3> QED
        BY <1>1, <3>1
    <2>4. IsFiniteSet(Deployments \ {d0})
      BY FS_Subset
    <2>5. /\ SumOf(Deployments, FP) = FP[d0] + SumOf(Deployments \ {d0}, FP)
          /\ SumOf(Deployments, F) = F[d0] + SumOf(Deployments \ {d0}, F)
          /\ SumOf(Deployments \ {d0}, FP) \in Nat /\ SumOf(Deployments \ {d0}, F) \in Nat
      <3>1. \A d \in Deployments : FP[d] \in Nat /\ F[d] \in Nat
        BY <1>1
      <3> HIDE DEF F, FP
      <3> QED
        BY <2>1, <2>4, <3>1, SumOfRemove, SumOfNat
    <2>6. SumOf(Deployments \ {d0}, FP) <= SumOf(Deployments \ {d0}, F)
      <3>1. \A d \in Deployments \ {d0} : FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
        BY <1>1, <2>3
      <3> HIDE DEF F, FP
      <3> QED
        BY <2>4, <3>1, SumOfLe
    <2>7. DeviceUsage(g) + sto'[s].size <= room[g].bytes + (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>4
    <2>8. FP[d0] + old(d0) <= F[d0] + new(d0) /\ F[d0] \in Nat /\ FP[d0] \in Nat
          /\ old(d0) \in Nat /\ new(d0) \in Nat
      BY <1>1, <2>1
    <2> HIDE DEF F, FP, T, old, new
    <2> QED
      BY <1>2, <1>3, <2>2, <2>5, <2>6, <2>7, <2>8
  <1>5. CASE ~(sto'[s].on /\ sto'[s].loc = g)
    <2>1. \A d \in Deployments : FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
      <3> SUFFICES ASSUME NEW d \in Deployments PROVE FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
        OBVIOUS
      <3>1. new(d) = 0
        BY <1>5 DEF StoragesOf
      <3> QED
        BY <1>1, <3>1
    <2>2. SumOf(Deployments, FP) <= SumOf(Deployments, F)
      <3> HIDE DEF F, FP
      <3> QED
        BY <2>1, SumOfLe
    <2> HIDE DEF F, FP, T
    <2> QED
      BY <1>2, <1>3, <2>2
  <1> QED
    BY <1>4, <1>5

-----------------------------------------------------------------------------
(* The tensors' clauses of TensorInv across a step that changes the storages *)
(* alone, keeping each storage a tensor lies in.                            *)
LEMMA StoragesOnly ==
  ASSUME TensorInv, UNCHANGED <<ten, proc>>,
         \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto],
         \A s \in Storages : sto'[s].on =>
            /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
            /\ sto'[s].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = s
  PROVE  TensorInv'
  BY DEF TensorInv

-----------------------------------------------------------------------------
THEOREM StepAllocate ==
  ASSUME IndInv, NEW p \in Procs, NEW s \in Storages, NEW l \in Locs, NEW b \in Sizes,
         Allocate(p, s, l, b)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == Dep(p)
  <1>1. /\ ~sto[s].on
        /\ Admits(d, l, b, 0)
        /\ DeviceAdmits(l, b, 0)
        /\ sto' = [sto EXCEPT ![s] = [on |-> TRUE, size |-> b, loc |-> l, dep |-> d, st |-> "allocating",
                                      holder |-> p, origin |-> None]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF Allocate
  <1>2. d \in Deployments /\ b \in Nat
    BY ProcOfTypes
  <1>3. /\ \A t \in Storages \ {s} : sto'[t] = sto[t]
        /\ sto'[s].on /\ sto'[s].dep = d /\ sto'[s].loc = l /\ sto'[s].size = b
        /\ sto'[s].st = "allocating"
    BY <1>0, <1>1 DEF TypeInv, StoType
  <1>4. StoType'
    BY <1>0, <1>1, <1>2 DEF TypeInv, StoType, StoRec
  <1>5. TypeInv'
    BY <1>0, <1>1, <1>4 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>6. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto # s /\ ten[id].sto \in Storages
      BY <1>0, <1>1 DEF TensorInv
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>3, <2>1
    <2>3. \A t \in Storages : sto'[t].on =>
            /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
            /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
      <3> SUFFICES ASSUME NEW t \in Storages, sto'[t].on
                   PROVE  /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
                          /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
        OBVIOUS
      <3>1. CASE t = s
        BY <1>2, <1>3, <3>1
      <3>2. CASE t # s
        BY <1>0, <1>3, <3>2 DEF TensorInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <1>1, <2>2, <2>3, StoragesOnly
  <1>7. QuotaBound'
    <2>1. \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                        /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                        /\ (sto'[s].loc \in Gpus /\ HasLimit(sto'[s].dep, sto'[s].loc)) =>
                             Usage(sto'[s].dep, sto'[s].loc) + sto'[s].size
                               <= Limit(sto'[s].dep, sto'[s].loc) + (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>1, <1>2, <1>3 DEF Admits
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1, <2>2, QuotaStorages
  <1>9. DeviceInv'
    <2>1. \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                        /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                        /\ (sto'[s].loc \in Gpus /\ room[sto'[s].loc].on) =>
                             DeviceUsage(sto'[s].loc) + sto'[s].size
                               <= room[sto'[s].loc].bytes + (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>1, <1>2, <1>3 DEF DeviceAdmits
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1, <2>2, DeviceStorages DEF IndInv, CoreInv
  <1>8. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepAllocated ==
  ASSUME IndInv, NEW s \in Storages, NEW b \in Sizes, Allocated(s, b)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ sto[s].on /\ sto[s].st = "allocating"
        /\ Admits(sto[s].dep, sto[s].loc, b, sto[s].size)
        /\ DeviceAdmits(sto[s].loc, b, sto[s].size)
        /\ sto' = [sto EXCEPT ![s].st = "allocated", ![s].size = b]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF Allocated
  <1>2. sto[s] \in StoRec /\ b \in Nat /\ sto[s].dep \in Deployments /\ sto[s].loc \in Locs
    BY <1>0, <1>1, Assumptions DEF TypeInv, StoType, TensorInv, WellFormed
  <1>3. /\ \A t \in Storages \ {s} : sto'[t] = sto[t]
        /\ sto'[s].on /\ sto'[s].dep = sto[s].dep /\ sto'[s].loc = sto[s].loc /\ sto'[s].size = b
        /\ sto'[s].st = "allocated" /\ sto'[s] \in StoRec
    BY <1>0, <1>1, <1>2 DEF TypeInv, StoType, StoRec
  <1>4. StoType'
    BY <1>0, <1>1, <1>3 DEF TypeInv, StoType
  <1>5. TypeInv'
    BY <1>0, <1>1, <1>4 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>6. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto # s /\ ten[id].sto \in Storages
      BY <1>0, <1>1 DEF TensorInv
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>3, <2>1
    <2>3. \A t \in Storages : sto'[t].on =>
            /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
            /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
      <3> SUFFICES ASSUME NEW t \in Storages, sto'[t].on
                   PROVE  /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
                          /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
        OBVIOUS
      <3>1. CASE t = s
        BY <1>2, <1>3, <3>1
      <3>2. CASE t # s
        BY <1>0, <1>3, <3>2 DEF TensorInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <1>1, <2>2, <2>3, StoragesOnly
  <1>7. QuotaBound'
    <2>1. \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                        /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                        /\ (sto'[s].loc \in Gpus /\ HasLimit(sto'[s].dep, sto'[s].loc)) =>
                             Usage(sto'[s].dep, sto'[s].loc) + sto'[s].size
                               <= Limit(sto'[s].dep, sto'[s].loc) + (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>1, <1>2, <1>3 DEF Admits
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1, <2>2, QuotaStorages
  <1>9. DeviceInv'
    <2>1. \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. sto'[s].on => /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs
                        /\ (sto[s].on => sto[s].dep = sto'[s].dep /\ sto[s].loc = sto'[s].loc)
                        /\ (sto'[s].loc \in Gpus /\ room[sto'[s].loc].on) =>
                             DeviceUsage(sto'[s].loc) + sto'[s].size
                               <= room[sto'[s].loc].bytes + (IF sto[s].on THEN sto[s].size ELSE 0)
      BY <1>1, <1>2, <1>3 DEF DeviceAdmits
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1, <2>2, DeviceStorages DEF IndInv, CoreInv
  <1>8. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepUnallocate ==
  ASSUME IndInv, NEW s \in Storages, Unallocate(s)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ sto[s].on /\ Pending(s)
        /\ sto' = [sto EXCEPT ![s] = NoStorage]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Unallocate
  <1>3. /\ \A t \in Storages \ {s} : sto'[t] = sto[t]
        /\ sto'[s] = NoStorage /\ ~sto'[s].on
    BY <1>0, <1>1 DEF TypeInv, StoType, NoStorage
  <1>4. StoType'
    BY <1>0, <1>1, NoStorageType DEF TypeInv, StoType
  <1>5. TypeInv'
    BY <1>0, <1>1, <1>4 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>6. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto # s /\ ten[id].sto \in Storages
      BY <1>0, <1>1 DEF TensorInv, Pending
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>3, <2>1
    <2>3. \A t \in Storages : sto'[t].on =>
            /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
            /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
      BY <1>0, <1>3 DEF TensorInv
    <2> QED
      BY <1>0, <1>1, <2>2, <2>3, StoragesOnly
  <1>7. QuotaBound'
    <2>1. \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2> QED
      BY <1>0, <1>1, <1>3, <1>5, <2>1, QuotaStorages
  <1>9. DeviceInv'
    <2>1. \A t \in Storages \ {s} : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2> QED
      BY <1>0, <1>1, <1>3, <1>5, <2>1, DeviceStorages DEF IndInv, CoreInv
  <1>8. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
(* Generalization of StoSumSplit to an arbitrary finite batch B of storages: *)
(* every storage outside B stays or is freed, so the quota's storages grow   *)
(* by the post-step sum over S' \cap B at most, beyond the pre-step sum over *)
(* S \cap B.                                                                 *)
LEMMA StoSumSplitBatch ==
  ASSUME StoType, StoType', NEW B \in SUBSET Storages,
         \A t \in Storages \ B : sto'[t] = sto[t] \/ ~sto'[t].on,
         NEW d \in Deployments, NEW g \in Gpus
  PROVE  LET f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
             SP == StoragesOf(d, g)'
         IN  /\ SumOf(S, f) \in Nat /\ SumOf(SP, fP) \in Nat
             /\ SumOf(S \cap B, f) \in Nat /\ SumOf(SP \cap B, fP) \in Nat
             /\ SumOf(SP, fP) + SumOf(S \cap B, f) <= SumOf(S, f) + SumOf(SP \cap B, fP)
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
             SP == StoragesOf(d, g)'
  <1>2. /\ IsFiniteSet(S) /\ IsFiniteSet(SP)
        /\ IsFiniteSet(S \ B) /\ IsFiniteSet(SP \ B)
        /\ IsFiniteSet(S \cap B) /\ IsFiniteSet(SP \cap B)
    <2>1. IsFiniteSet(S) /\ IsFiniteSet(SP)
      BY QuotaFiniteness, QuotaFinitenessP
    <2>2. (S \ B) \subseteq S /\ (SP \ B) \subseteq SP /\ (S \cap B) \subseteq S /\ (SP \cap B) \subseteq SP
      OBVIOUS
    <2> QED
      BY <2>1, <2>2, FS_Subset
  <1>3. \A t \in S : f[t] \in Nat
    BY DEF StoType, StoRec, StoragesOf
  <1>4. \A t \in SP : fP[t] \in Nat
    BY DEF StoType, StoRec, StoragesOf
  <1>5. SP \ B \subseteq S \ B /\ \A t \in SP \ B : fP[t] = f[t]
    BY DEF StoragesOf
  <1>6. SumOf(SP \ B, fP) <= SumOf(S \ B, f)
    <2>1. SumOf(SP \ B, fP) = SumOf(SP \ B, f)
      BY <1>2, <1>4, <1>5, SumOfEq
    <2>2. SumOf(SP \ B, f) <= SumOf(S \ B, f)
      BY <1>2, <1>3, <1>5, SumOfSubset
    <2>3. SumOf(SP \ B, f) \in Nat /\ SumOf(S \ B, f) \in Nat
      BY <1>2, <1>3, <1>5, SumOfNat
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>7. /\ SumOf(S, f) = SumOf(S \cap B, f) + SumOf(S \ B, f)
        /\ SumOf(SP, fP) = SumOf(SP \cap B, fP) + SumOf(SP \ B, fP)
        /\ SumOf(S \ B, f) \in Nat /\ SumOf(SP \ B, fP) \in Nat
        /\ SumOf(S \cap B, f) \in Nat /\ SumOf(SP \cap B, fP) \in Nat
    <2>1. (S \cap B) \cup (S \ B) = S /\ (S \cap B) \cap (S \ B) = {}
      OBVIOUS
    <2>2. (SP \cap B) \cup (SP \ B) = SP /\ (SP \cap B) \cap (SP \ B) = {}
      OBVIOUS
    <2>3. SumOf(S, f) = SumOf(S \cap B, f) + SumOf(S \ B, f)
      BY <1>2, <1>3, <2>1, SumOfDisjointUnion
    <2>4. SumOf(SP, fP) = SumOf(SP \cap B, fP) + SumOf(SP \ B, fP)
      BY <1>2, <1>4, <2>2, SumOfDisjointUnion
    <2>5. /\ SumOf(S \ B, f) \in Nat /\ SumOf(SP \ B, fP) \in Nat
          /\ SumOf(S \cap B, f) \in Nat /\ SumOf(SP \cap B, fP) \in Nat
      BY <1>2, <1>3, <1>4, SumOfNat
    <2> QED
      BY <2>3, <2>4, <2>5
  <1>8. SumOf(S, f) \in Nat /\ SumOf(SP, fP) \in Nat
    BY <1>2, <1>3, <1>4, SumOfNat
  <1> QED
    BY <1>6, <1>7, <1>8

(* Quotas across a batch storage step touching B alone at one (d0, l0).      *)
LEMMA QuotaStoragesBatch ==
  ASSUME TypeInv, TypeInv', QuotaBound, UNCHANGED <<proc, res, lost, ts, limits>>,
         NEW B \in SUBSET Storages, NEW d0 \in Deployments, NEW l0 \in Locs,
         \A t \in Storages \ B : sto'[t] = sto[t] \/ ~sto'[t].on,
         \A s \in B :
           /\ (sto'[s].on => sto'[s].dep = d0 /\ sto'[s].loc = l0)
           /\ (sto[s].on => sto[s].dep = d0 /\ sto[s].loc = l0),
         (l0 \in Gpus /\ HasLimit(d0, l0)) =>
           Usage(d0, l0) + SumOf({s \in B : sto'[s].on}, [t \in Storages |-> sto'[t].size])
             <= Limit(d0, l0) + SumOf({s \in B : sto[s].on}, [t \in Storages |-> sto[t].size])
  PROVE  QuotaBound'
  <1> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus PROVE Fits(d, g)'
    BY DEF QuotaBound
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
             SP == StoragesOf(d, g)'
             old == SumOf(S \cap B, f)
             new == SumOf(SP \cap B, fP)
  <1>1. /\ SumOf(S, f) \in Nat /\ SumOf(SP, fP) \in Nat
        /\ Usage(d, g) \in Nat /\ Usage(d, g)' \in Nat
        /\ Usage(d, g)' + SumOf(S, f) = Usage(d, g) + SumOf(SP, fP)
    BY UsageStorages
  <1>2. old \in Nat /\ new \in Nat /\ SumOf(SP, fP) + old <= SumOf(S, f) + new
    BY StoSumSplitBatch DEF TypeInv
  <1>3. Usage(d, g)' + old <= Usage(d, g) + new
    <2> HIDE DEF f, fP, S, SP, old, new
    <2> QED
      BY <1>1, <1>2
  <1>4. CASE d = d0 /\ g = l0
    <2>1. S \cap B = {s \in B : sto[s].on} /\ SP \cap B = {s \in B : sto'[s].on}
      BY <1>4 DEF StoragesOf
    <2>2. HasLimit(d, g) => Usage(d, g) + new <= Limit(d, g) + old
      BY <1>4, <2>1
    <2> QED
      BY <1>2, <1>3, <2>2, FitsAdmitted
  <1>5. CASE ~(d = d0 /\ g = l0)
    <2>1. SP \cap B = {}
      BY <1>5 DEF StoragesOf
    <2>2. new = 0
      BY <2>1, SumOfEmpty
    <2>3. Usage(d, g)' <= Usage(d, g)
      BY <1>1, <1>2, <1>3, <2>2
    <2>4. HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
      BY DEF HasLimit, Limit, Stated
    <2>5. Fits(d, g)
      BY DEF QuotaBound
    <2>6. HasLimit(d, g) => Limit(d, g) \in Nat
      BY LimitNat DEF TypeInv
    <2> QED
      BY <1>1, <2>3, <2>4, <2>5, <2>6 DEF Fits
  <1> QED
    BY <1>4, <1>5

(* GPU rooms across a batch storage step touching B alone at one (d0, l0).   *)
LEMMA DeviceStoragesBatch ==
  ASSUME TypeInv, TypeInv', DeviceInv, UNCHANGED <<proc, res, lost, ts, room>>,
         NEW B \in SUBSET Storages, NEW d0 \in Deployments, NEW l0 \in Locs,
         \A t \in Storages \ B : sto'[t] = sto[t] \/ ~sto'[t].on,
         \A s \in B :
           /\ (sto'[s].on => sto'[s].dep = d0 /\ sto'[s].loc = l0)
           /\ (sto[s].on => sto[s].dep = d0 /\ sto[s].loc = l0),
         (l0 \in Gpus /\ room[l0].on) =>
           DeviceUsage(l0) + SumOf({s \in B : sto'[s].on}, [t \in Storages |-> sto'[t].size])
             <= room[l0].bytes + SumOf({s \in B : sto[s].on}, [t \in Storages |-> sto[t].size])
  PROVE  DeviceInv'
  <1> SUFFICES ASSUME NEW g \in Gpus, room[g].on PROVE DeviceUsage(g)' <= room[g].bytes
    BY DeviceEach
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             F == [d \in Deployments |-> DeviceShare(d, g, res, lost)]
             FP == [d \in Deployments |-> DeviceShare(d, g, res, lost)']
             T == SumOf(Items, [i \in Items |-> ts.res[<<g, i>>]])
             old(d) == SumOf(StoragesOf(d, g) \cap B, f)
             new(d) == SumOf(StoragesOf(d, g)' \cap B, fP)
  <1>1. \A d \in Deployments : /\ F[d] \in Nat /\ FP[d] \in Nat /\ old(d) \in Nat /\ new(d) \in Nat
                              /\ FP[d] + old(d) <= F[d] + new(d)
    <2> SUFFICES ASSUME NEW d \in Deployments
                 PROVE  /\ F[d] \in Nat /\ FP[d] \in Nat /\ old(d) \in Nat /\ new(d) \in Nat
                        /\ FP[d] + old(d) <= F[d] + new(d)
      OBVIOUS
    <2>1. /\ SumOf(StoragesOf(d, g), f) \in Nat /\ SumOf(StoragesOf(d, g)', fP) \in Nat
          /\ DeviceShare(d, g, res, lost) \in Nat /\ DeviceShare(d, g, res, lost)' \in Nat
          /\ DeviceShare(d, g, res, lost)' + SumOf(StoragesOf(d, g), f)
               = DeviceShare(d, g, res, lost) + SumOf(StoragesOf(d, g)', fP)
      BY UsageStorages
    <2>2. /\ old(d) \in Nat /\ new(d) \in Nat
          /\ SumOf(StoragesOf(d, g)', fP) + old(d) <= SumOf(StoragesOf(d, g), f) + new(d)
      BY StoSumSplitBatch DEF TypeInv
    <2> HIDE DEF f, fP, old, new
    <2> QED
      BY <2>1, <2>2
  <1>2. /\ DeviceUsage(g) = SumOf(Deployments, F) + T /\ DeviceUsage(g)' = SumOf(Deployments, FP) + T
        /\ SumOf(Deployments, F) \in Nat /\ SumOf(Deployments, FP) \in Nat /\ T \in Nat
    <2>1. SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) = T
      OBVIOUS
    <2>2. SumOf(Deployments, F) \in Nat /\ SumOf(Deployments, FP) \in Nat /\ T \in Nat
      BY DeviceOfNat, DeviceNatP DEF TypeInv, ResType, LostType, TsType, TsRec
    <2> QED
      BY <2>1, <2>2 DEF DeviceUsage, DeviceUsageOf
  <1>3. DeviceUsage(g) <= room[g].bytes /\ room[g].bytes \in Nat
    BY DEF DeviceInv, DeviceBound, DeviceFits, RoomType
  <1>4. CASE g = l0
    <2>1. StoragesOf(d0, g) \cap B = {s \in B : sto[s].on} /\ StoragesOf(d0, g)' \cap B = {s \in B : sto'[s].on}
      BY <1>4 DEF StoragesOf
    <2>2. \A d \in Deployments \ {d0} : FP[d] <= F[d]
      <3> SUFFICES ASSUME NEW d \in Deployments \ {d0} PROVE FP[d] <= F[d]
        OBVIOUS
      <3>1. StoragesOf(d, g)' \cap B = {}
        BY <1>4 DEF StoragesOf
      <3>2. new(d) = 0
        BY <3>1, SumOfEmpty
      <3> QED
        BY <1>1, <3>2
    <2>3. IsFiniteSet(Deployments \ {d0})
      BY FS_Subset
    <2>4. /\ SumOf(Deployments, FP) = FP[d0] + SumOf(Deployments \ {d0}, FP)
          /\ SumOf(Deployments, F) = F[d0] + SumOf(Deployments \ {d0}, F)
          /\ SumOf(Deployments \ {d0}, FP) \in Nat /\ SumOf(Deployments \ {d0}, F) \in Nat
      <3>1. \A d \in Deployments : FP[d] \in Nat /\ F[d] \in Nat
        BY <1>1
      <3> HIDE DEF F, FP
      <3> QED
        BY <2>3, <3>1, SumOfRemove, SumOfNat
    <2>5. SumOf(Deployments \ {d0}, FP) <= SumOf(Deployments \ {d0}, F)
      <3>1. \A d \in Deployments \ {d0} : FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
        BY <1>1, <2>2
      <3> HIDE DEF F, FP
      <3> QED
        BY <2>3, <3>1, SumOfLe
    <2>6. DeviceUsage(g) + new(d0) <= room[g].bytes + old(d0)
      BY <1>4, <2>1
    <2>7. FP[d0] + old(d0) <= F[d0] + new(d0) /\ F[d0] \in Nat /\ FP[d0] \in Nat
          /\ old(d0) \in Nat /\ new(d0) \in Nat
      BY <1>1
    <2> HIDE DEF F, FP, T, old, new
    <2> QED
      BY <1>2, <1>3, <2>4, <2>5, <2>6, <2>7
  <1>5. CASE g # l0
    <2>1. \A d \in Deployments : FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
      <3> SUFFICES ASSUME NEW d \in Deployments PROVE FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
        OBVIOUS
      <3>1. StoragesOf(d, g)' \cap B = {}
        BY <1>5 DEF StoragesOf
      <3>2. new(d) = 0
        BY <3>1, SumOfEmpty
      <3> QED
        BY <1>1, <3>2
    <2>2. SumOf(Deployments, FP) <= SumOf(Deployments, F)
      <3> HIDE DEF F, FP
      <3> QED
        BY <2>1, SumOfLe
    <2> HIDE DEF F, FP, T
    <2> QED
      BY <1>2, <1>3, <2>2
  <1> QED
    BY <1>4, <1>5

-----------------------------------------------------------------------------
THEOREM StepAllocateBatch ==
  ASSUME IndInv, NEW p \in Procs, NEW l \in Locs, NEW B,
         DOMAIN B \in SUBSET Storages, \A s \in DOMAIN B : B[s] \in Nat,
         AllocateBatch(p, l, B)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound /\ DeviceInv
    BY DEF IndInv, CoreInv
  <1> DEFINE d == Dep(p)
             S == DOMAIN B
             total == SumOf(S, B)
  <1>1. /\ S \subseteq Storages /\ S # {}
        /\ \A s \in S : ~sto[s].on
        /\ Admits(d, l, total, 0)
        /\ DeviceAdmits(l, total, 0)
        /\ sto' = [s \in Storages |->
                    IF s \in S
                    THEN [on |-> TRUE, size |-> B[s], loc |-> l, dep |-> d, st |-> "allocating",
                          holder |-> p, origin |-> None]
                    ELSE sto[s]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF AllocateBatch
  <1>2. d \in Deployments /\ IsFiniteSet(S)
    BY ProcOfTypes, FS_Subset
  <1>3. /\ \A t \in Storages \ S : sto'[t] = sto[t]
        /\ \A s \in S : sto'[s].on /\ sto'[s].dep = d /\ sto'[s].loc = l /\ sto'[s].size = B[s]
                        /\ sto'[s].st = "allocating"
    BY <1>0, <1>1 DEF TypeInv, StoType
  <1>4. StoType'
    BY <1>0, <1>1, <1>2 DEF TypeInv, StoType, StoRec
  <1>5. TypeInv'
    BY <1>0, <1>1, <1>4 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>6. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto \notin S /\ ten[id].sto \in Storages
      BY <1>0, <1>1 DEF TensorInv
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>3, <2>1
    <2>3. \A t \in Storages : sto'[t].on =>
            /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
            /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
      <3> SUFFICES ASSUME NEW t \in Storages, sto'[t].on
                   PROVE  /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
                          /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
        OBVIOUS
      <3>1. CASE t \in S
        BY <1>2, <1>3, <3>1
      <3>2. CASE t \notin S
        BY <1>0, <1>3, <3>2 DEF TensorInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <1>1, <2>2, <2>3, StoragesOnly
  <1>7. /\ {s \in S : sto'[s].on} = S /\ {s \in S : sto[s].on} = {}
        /\ SumOf({s \in S : sto'[s].on}, [t \in Storages |-> sto'[t].size]) = total
        /\ SumOf({s \in S : sto[s].on}, [t \in Storages |-> sto[t].size]) = 0
    <2>1. {s \in S : sto'[s].on} = S /\ {s \in S : sto[s].on} = {}
      BY <1>1, <1>3
    <2>2. SumOf(S, [t \in Storages |-> sto'[t].size]) = SumOf(S, B)
      <3>1. \A s \in S : [t \in Storages |-> sto'[t].size][s] \in Nat
                         /\ [t \in Storages |-> sto'[t].size][s] = B[s]
        BY <1>3
      <3> QED
        BY <1>2, <3>1, SumOfEq
    <2>3. SumOf({}, [t \in Storages |-> sto[t].size]) = 0
      BY SumOfEmpty
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>8. QuotaBound'
    <2>1. \A t \in Storages \ S : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. \A s \in S : (sto'[s].on => sto'[s].dep = d /\ sto'[s].loc = l)
                       /\ (sto[s].on => sto[s].dep = d /\ sto[s].loc = l)
      BY <1>1, <1>3
    <2>3. (l \in Gpus /\ HasLimit(d, l)) =>
            Usage(d, l) + SumOf({s \in S : sto'[s].on}, [t \in Storages |-> sto'[t].size])
              <= Limit(d, l) + SumOf({s \in S : sto[s].on}, [t \in Storages |-> sto[t].size])
      BY <1>1, <1>7 DEF Admits
    <2> QED
      BY <1>0, <1>1, <1>2, <1>5, <2>1, <2>2, <2>3, QuotaStoragesBatch
  <1>9. DeviceInv'
    <2>1. \A t \in Storages \ S : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. \A s \in S : (sto'[s].on => sto'[s].dep = d /\ sto'[s].loc = l)
                       /\ (sto[s].on => sto[s].dep = d /\ sto[s].loc = l)
      BY <1>1, <1>3
    <2>3. (l \in Gpus /\ room[l].on) =>
            DeviceUsage(l) + SumOf({s \in S : sto'[s].on}, [t \in Storages |-> sto'[t].size])
              <= room[l].bytes + SumOf({s \in S : sto[s].on}, [t \in Storages |-> sto[t].size])
      BY <1>1, <1>7 DEF DeviceAdmits
    <2> QED
      BY <1>0, <1>1, <1>2, <1>5, <2>1, <2>2, <2>3, DeviceStoragesBatch
  <1>10. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>5, <1>6, <1>8, <1>9, <1>10 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepAllocatedBatch ==
  ASSUME IndInv, NEW B,
         DOMAIN B \in SUBSET Storages, \A s \in DOMAIN B : B[s] \in Nat,
         AllocatedBatch(B)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound /\ DeviceInv
    BY DEF IndInv, CoreInv
  <1> DEFINE S == DOMAIN B
             s0 == CHOOSE s \in S : TRUE
             p == sto[s0].holder
             d == sto[s0].dep
             l == sto[s0].loc
             asked == SumOf(S, [s \in Storages |-> sto[s].size])
             obs == SumOf(S, B)
  <1>1. /\ S \subseteq Storages /\ S # {}
        /\ \A s \in S :
              /\ sto[s].on /\ sto[s].st = "allocating" /\ sto[s].holder \in Procs
              /\ sto[s].holder = p /\ sto[s].dep = d /\ sto[s].loc = l
              /\ B[s] >= sto[s].size
        /\ Admits(d, l, obs, asked)
        /\ DeviceAdmits(l, obs, asked)
        /\ sto' = [s \in Storages |->
                    IF s \in S THEN [sto[s] EXCEPT !.st = "allocated", !.size = B[s]] ELSE sto[s]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF AllocatedBatch
  <1>2. s0 \in S /\ IsFiniteSet(S) /\ d \in Deployments /\ l \in Locs
    <2>1. s0 \in S
      BY <1>1
    <2>2. IsFiniteSet(S)
      BY FS_Subset
    <2>3. sto[s0].on
      BY <1>1, <2>1
    <2>4. d \in Deployments /\ l \in Locs
      BY <1>0, <2>1, <2>3 DEF TensorInv
    <2> QED
      BY <2>1, <2>2, <2>4
  <1>3. /\ \A t \in Storages \ S : sto'[t] = sto[t]
        /\ \A s \in S : sto[s] \in StoRec /\ sto'[s] \in StoRec
                        /\ sto'[s].on /\ sto'[s].dep = d /\ sto'[s].loc = l
                        /\ sto'[s].size = B[s] /\ sto'[s].st = "allocated"
    BY <1>0, <1>1, <1>2 DEF TypeInv, StoType, StoRec
  <1>4. StoType'
    BY <1>0, <1>1, <1>3 DEF TypeInv, StoType
  <1>5. TypeInv'
    BY <1>0, <1>1, <1>4 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>6. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto \notin S /\ ten[id].sto \in Storages
      BY <1>0, <1>1 DEF TensorInv
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>3, <2>1
    <2>3. \A t \in Storages : sto'[t].on =>
            /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
            /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
      <3> SUFFICES ASSUME NEW t \in Storages, sto'[t].on
                   PROVE  /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
                          /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
        OBVIOUS
      <3>1. CASE t \in S
        BY <1>2, <1>3, <3>1
      <3>2. CASE t \notin S
        BY <1>0, <1>3, <3>2 DEF TensorInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>0, <1>1, <2>2, <2>3, StoragesOnly
  <1>7. /\ {s \in S : sto'[s].on} = S /\ {s \in S : sto[s].on} = S
        /\ SumOf({s \in S : sto'[s].on}, [t \in Storages |-> sto'[t].size]) = obs
        /\ SumOf({s \in S : sto[s].on}, [t \in Storages |-> sto[t].size]) = asked
    <2>1. {s \in S : sto'[s].on} = S /\ {s \in S : sto[s].on} = S
      BY <1>1, <1>3
    <2>2. SumOf(S, [t \in Storages |-> sto'[t].size]) = SumOf(S, B)
      <3>1. \A s \in S : [t \in Storages |-> sto'[t].size][s] \in Nat
                         /\ [t \in Storages |-> sto'[t].size][s] = B[s]
        BY <1>3
      <3> QED
        BY <1>2, <3>1, SumOfEq
    <2> QED
      BY <2>1, <2>2
  <1>8. QuotaBound'
    <2>1. \A t \in Storages \ S : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. \A s \in S : (sto'[s].on => sto'[s].dep = d /\ sto'[s].loc = l)
                       /\ (sto[s].on => sto[s].dep = d /\ sto[s].loc = l)
      BY <1>1, <1>3
    <2>3. (l \in Gpus /\ HasLimit(d, l)) =>
            Usage(d, l) + SumOf({s \in S : sto'[s].on}, [t \in Storages |-> sto'[t].size])
              <= Limit(d, l) + SumOf({s \in S : sto[s].on}, [t \in Storages |-> sto[t].size])
      BY <1>1, <1>7 DEF Admits
    <2> QED
      BY <1>0, <1>1, <1>2, <1>5, <2>1, <2>2, <2>3, QuotaStoragesBatch
  <1>9. DeviceInv'
    <2>1. \A t \in Storages \ S : sto'[t] = sto[t] \/ ~sto'[t].on
      BY <1>3
    <2>2. \A s \in S : (sto'[s].on => sto'[s].dep = d /\ sto'[s].loc = l)
                       /\ (sto[s].on => sto[s].dep = d /\ sto[s].loc = l)
      BY <1>1, <1>3
    <2>3. (l \in Gpus /\ room[l].on) =>
            DeviceUsage(l) + SumOf({s \in S : sto'[s].on}, [t \in Storages |-> sto'[t].size])
              <= room[l].bytes + SumOf({s \in S : sto[s].on}, [t \in Storages |-> sto[t].size])
      BY <1>1, <1>7 DEF DeviceAdmits
    <2> QED
      BY <1>0, <1>1, <1>2, <1>5, <2>1, <2>2, <2>3, DeviceStoragesBatch
  <1>10. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>5, <1>6, <1>8, <1>9, <1>10 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepUnallocateBatch ==
  ASSUME IndInv, NEW S \in SUBSET Storages, UnallocateBatch(S)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound /\ DeviceInv
    BY DEF IndInv, CoreInv
  <1>1. /\ S # {}
        /\ \A s \in S : sto[s].on /\ sto[s].st = "allocating" /\ sto[s].holder \in Procs
        /\ sto' = [s \in Storages |-> IF s \in S THEN NoStorage ELSE sto[s]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF UnallocateBatch
  <1>2. /\ \A t \in Storages \ S : sto'[t] = sto[t]
        /\ \A s \in S : sto'[s] = NoStorage /\ ~sto'[s].on
    BY <1>1 DEF NoStorage
  <1>3. StoType'
    BY <1>0, <1>1, NoStorageType DEF TypeInv, StoType
  <1>4. TypeInv'
    BY <1>0, <1>1, <1>3 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>5. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto \notin S /\ ten[id].sto \in Storages
      BY <1>0, <1>1 DEF TensorInv
    <2>2. \A id \in Ids : ten[id].on => sto'[ten[id].sto] = sto[ten[id].sto]
      BY <1>2, <2>1
    <2>3. \A t \in Storages : sto'[t].on =>
            /\ sto'[t].dep \in Deployments /\ sto'[t].loc \in Locs /\ sto'[t].st # "none"
            /\ sto'[t].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = t
      BY <1>0, <1>2 DEF TensorInv
    <2> QED
      BY <1>0, <1>1, <2>2, <2>3, StoragesOnly
  <1>6. \A t \in Storages : sto'[t] = sto[t] \/ ~sto'[t].on
    BY <1>2
  <1>7. QuotaBound'
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus PROVE Fits(d, g)'
      BY DEF QuotaBound
    <2>1. /\ SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size]) \in Nat
          /\ SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size]) \in Nat
          /\ Usage(d, g) \in Nat /\ Usage(d, g)' \in Nat
          /\ Usage(d, g)' + SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size])
               = Usage(d, g) + SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size])
      BY <1>0, <1>1, <1>4, UsageStorages
    <2>2. StoragesOf(d, g)' \subseteq StoragesOf(d, g) /\ \A t \in StoragesOf(d, g)' : sto'[t].size = sto[t].size
      BY <1>6 DEF StoragesOf
    <2>3. SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size])
            <= SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size])
      <3>1. IsFiniteSet(StoragesOf(d, g)) /\ IsFiniteSet(StoragesOf(d, g)')
        BY QuotaFiniteness, QuotaFinitenessP
      <3>2. \A t \in StoragesOf(d, g) : [u \in Storages |-> sto[u].size][t] \in Nat
        BY <1>0 DEF TypeInv, StoType, StoRec, StoragesOf
      <3>3. \A t \in StoragesOf(d, g)' : [u \in Storages |-> sto'[u].size][t] \in Nat
                                         /\ [u \in Storages |-> sto'[u].size][t] = [u \in Storages |-> sto[u].size][t]
        BY <1>4, <2>2 DEF TypeInv, StoType, StoRec, StoragesOf
      <3>4. SumOf(StoragesOf(d, g)', [u \in Storages |-> sto'[u].size])
              = SumOf(StoragesOf(d, g)', [u \in Storages |-> sto[u].size])
        BY <3>1, <3>3, SumOfEq
      <3>5. SumOf(StoragesOf(d, g)', [u \in Storages |-> sto[u].size])
              <= SumOf(StoragesOf(d, g), [u \in Storages |-> sto[u].size])
        BY <3>1, <2>2, <3>2, SumOfSubset
      <3> QED
        BY <3>4, <3>5
    <2>4. Usage(d, g)' <= Usage(d, g)
      BY <2>1, <2>3
    <2>5. HasLimit(d, g)' = HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g)
      BY <1>1 DEF HasLimit, Limit, Stated
    <2>6. Fits(d, g) /\ (HasLimit(d, g) => Limit(d, g) \in Nat)
      BY <1>0, LimitNat DEF QuotaBound, TypeInv
    <2> QED
      BY <2>1, <2>4, <2>5, <2>6 DEF Fits
  <1>8. DeviceInv'
    <2> SUFFICES ASSUME NEW g \in Gpus, room[g].on PROVE DeviceUsage(g)' <= room[g].bytes
      BY <1>0, <1>1, <1>4, DeviceEach
    <2> DEFINE F == [d \in Deployments |-> DeviceShare(d, g, res, lost)]
               FP == [d \in Deployments |-> DeviceShare(d, g, res, lost)']
               T == SumOf(Items, [i \in Items |-> ts.res[<<g, i>>]])
    <2>1. \A d \in Deployments : FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
      <3> SUFFICES ASSUME NEW d \in Deployments PROVE FP[d] \in Nat /\ F[d] \in Nat /\ FP[d] <= F[d]
        OBVIOUS
      <3>1. /\ SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size]) \in Nat
            /\ SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size]) \in Nat
            /\ F[d] \in Nat /\ FP[d] \in Nat
            /\ FP[d] + SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size])
                 = F[d] + SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size])
        BY <1>0, <1>1, <1>4, UsageStorages
      <3>2. StoragesOf(d, g)' \subseteq StoragesOf(d, g) /\ \A t \in StoragesOf(d, g)' : sto'[t].size = sto[t].size
        BY <1>6 DEF StoragesOf
      <3>3. SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size])
              <= SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size])
        <4>1. IsFiniteSet(StoragesOf(d, g)) /\ IsFiniteSet(StoragesOf(d, g)')
          BY QuotaFiniteness, QuotaFinitenessP
        <4>2. \A t \in StoragesOf(d, g) : [u \in Storages |-> sto[u].size][t] \in Nat
          BY <1>0 DEF TypeInv, StoType, StoRec, StoragesOf
        <4>3. \A t \in StoragesOf(d, g)' : [u \in Storages |-> sto'[u].size][t] \in Nat
                                           /\ [u \in Storages |-> sto'[u].size][t] = [u \in Storages |-> sto[u].size][t]
          BY <1>4, <3>2 DEF TypeInv, StoType, StoRec, StoragesOf
        <4>4. SumOf(StoragesOf(d, g)', [u \in Storages |-> sto'[u].size])
                = SumOf(StoragesOf(d, g)', [u \in Storages |-> sto[u].size])
          BY <4>1, <4>3, SumOfEq
        <4>5. SumOf(StoragesOf(d, g)', [u \in Storages |-> sto[u].size])
                <= SumOf(StoragesOf(d, g), [u \in Storages |-> sto[u].size])
          BY <4>1, <3>2, <4>2, SumOfSubset
        <4> QED
          BY <4>4, <4>5
      <3> QED
        BY <3>1, <3>3
    <2>2. SumOf(Deployments, FP) <= SumOf(Deployments, F)
      <3> HIDE DEF F, FP
      <3> QED
        BY <2>1, SumOfLe
    <2>3. /\ DeviceUsage(g) = SumOf(Deployments, F) + T /\ DeviceUsage(g)' = SumOf(Deployments, FP) + T
          /\ SumOf(Deployments, F) \in Nat /\ SumOf(Deployments, FP) \in Nat /\ T \in Nat
      <3>1. SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) = T
        BY <1>1
      <3>2. SumOf(Deployments, F) \in Nat /\ SumOf(Deployments, FP) \in Nat /\ T \in Nat
        BY <1>0, <1>1, <1>4, DeviceOfNat, DeviceNatP DEF TypeInv, ResType, LostType, TsType, TsRec
      <3> QED
        BY <3>1, <3>2 DEF DeviceUsage, DeviceUsageOf
    <2>4. DeviceUsage(g) <= room[g].bytes /\ room[g].bytes \in Nat
      BY <1>0 DEF DeviceInv, DeviceBound, DeviceFits, RoomType
    <2> HIDE DEF F, FP, T
    <2> QED
      BY <2>2, <2>3, <2>4
  <1>9. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>4, <1>5, <1>7, <1>8, <1>9 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepFenced ==
  ASSUME IndInv, NEW p \in Procs, Fenced(p)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ shot[p] = "killing"
        /\ proc' = [proc EXCEPT ![p].alive = FALSE]
        /\ shot' = [shot EXCEPT ![p] = "done"]
        /\ ten' = Out(p)
        /\ UNCHANGED <<sess, dep, hconn, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Fenced
  <1>2. proc[p] \in ProcRec /\ proc[p].st # "idle"
    BY <1>0, <1>1 DEF TypeInv, ProcType, ProcInv
  <1>3. \A q \in Procs : proc'[q].st = proc[q].st /\ proc'[q].e = proc[q].e /\ proc'[q].c = proc[q].c
                         /\ (q # p => proc'[q].alive = proc[q].alive)
    BY <1>0, <1>1 DEF TypeInv, ProcType, ProcRec
  <1>4. TenType' /\ TensorInv'
    BY <1>0, <1>1, <1>3, OutInv
  <1>5. TypeInv'
    <2>1. ProcType' /\ ShotType'
      BY <1>0, <1>1, <1>2 DEF TypeInv, ProcType, ProcRec, ShotType
    <2> QED
      BY <1>0, <1>1, <1>4, <2>1 DEF TypeInv, DepType, HconnType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>6. ProcInv'
    BY <1>0, <1>1, <1>2, <1>3 DEF ProcInv, TypeInv, ShotType, ProcType, ProcRec
  <1>7. ReservedLive'
    BY <1>0, <1>1, <1>3 DEF ReservedLive, Connected
  <1>8. QuotaBound'
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus PROVE Fits(d, g)'
      BY DEF QuotaBound
    <2>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
            WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
      BY <1>1, <1>3 DEF WorkerRes, Connected
    <2>2. Usage(d, g)' = Usage(d, g)
      BY <1>0, <1>1, <1>5, <2>1, UsageEq DEF StoragesOf
    <2> QED
      BY <1>0, <1>1, <2>2 DEF QuotaBound, Fits, HasLimit, Stated, Limit
  <1>10. DeviceInv'
    <2>1. \A d \in Deployments, g \in Gpus : DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        OBVIOUS
      <3>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1, <1>3 DEF WorkerRes, Connected
      <3> QED
        BY <1>0, <1>1, <1>5, <3>1, UsageEq DEF StoragesOf
    <2>2. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1, <2>2, DeviceSame DEF IndInv, CoreInv
  <1>9. TaskInv' /\ OutsideInv'
    <2>1. \A d \in Deployments, g \in Gpus : OutsideUsage(d, g)' = OutsideUsage(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  OutsideUsage(d, g)' = OutsideUsage(d, g)
        OBVIOUS
      <3>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1, <1>3 DEF WorkerRes, Connected
      <3> QED
        BY <1>0, <1>1, <1>5, <3>1, UsageEq DEF StoragesOf
    <2> QED
      BY <1>0, <1>1, <1>5, <2>1, TaskKept, OutsideSame DEF IndInv, CoreInv
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepShootFail ==
  ASSUME IndInv, NEW p \in Procs, ShootFail(p)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv
    BY DEF IndInv, CoreInv
  <1>1. /\ shot[p] = "killing"
        /\ shot' = [shot EXCEPT ![p] = "failed"]
        /\ UNCHANGED <<sess, dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF ShootFail
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv'
    BY <1>0, <1>1 DEF ProcInv, TypeInv, ShotType
  <1>4. TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepMoveBegin ==
  ASSUME IndInv, NEW h \in Heads, NEW t \in Storages, NEW src \in Storages, NEW l \in Locs,
         NEW o \in Locs \cup {None}, MoveBegin(h, {<<t, src, l, o>>})
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == HeadOf[h]
             x == <<t, src, l, o>>
  <1>1. /\ ~sto[t].on /\ Movable(d, src) /\ sto[src].loc # l
        /\ \A g \in Gpus : Admits(d, g, SumOf({y \in {x} : y[3] = g}, [y \in {x} |-> sto[y[2]].size]), 0)
        /\ \A g \in Gpus : DeviceAdmits(g, SumOf({y \in {x} : y[3] = g}, [y \in {x} |-> sto[y[2]].size]), 0)
        /\ sto' = [s \in Storages |->
                    IF \E y \in {x} : y[1] = s
                    THEN LET y == CHOOSE z \in {x} : z[1] = s IN
                         [on |-> TRUE, size |-> sto[y[2]].size, loc |-> y[3], dep |-> d, st |-> "allocating",
                          holder |-> "move", origin |-> y[4]]
                    ELSE sto[s]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, ten, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF MoveBegin
  <1>2. d \in Deployments /\ sto[src] \in StoRec /\ sto[src].size \in Nat
    <2>1. d \in Deployments
      BY Assumptions DEF WellFormed
    <2>2. sto[src] \in StoRec
      BY <1>0 DEF TypeInv, StoType
    <2> QED
      BY <2>1, <2>2 DEF StoRec
  <1>3. sto' = [sto EXCEPT ![t] = [on |-> TRUE, size |-> sto[src].size, loc |-> l, dep |-> d,
                                   st |-> "allocating", holder |-> "move", origin |-> o]]
    <2>1. \A s \in Storages : (\E y \in {x} : y[1] = s) <=> s = t
      OBVIOUS
    <2>2. (CHOOSE z \in {x} : z[1] = t) = x
      OBVIOUS
    <2>3. DOMAIN sto = Storages
      BY <1>0 DEF TypeInv, StoType
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3
  <1>4. (l \in Gpus /\ HasLimit(d, l)) => Usage(d, l) + sto[src].size <= Limit(d, l) + 0
    <2> SUFFICES ASSUME l \in Gpus PROVE Admits(d, l, sto[src].size, 0)
      BY DEF Admits
    <2>1. {y \in {x} : y[3] = l} = {x}
      OBVIOUS
    <2>2. SumOf({x}, [y \in {x} |-> sto[y[2]].size]) = sto[src].size
      <3>1. IsFiniteSet({}) /\ x \notin {}
        BY FS_EmptySet
      <3>2. SumOf({} \cup {x}, [y \in {x} |-> sto[y[2]].size]) = sto[src].size + SumOf({}, [y \in {x} |-> sto[y[2]].size])
        BY <1>2, <3>1, SumOfAdd
      <3> QED
        BY <3>2, SumOfEmpty, <1>2
    <2> QED
      BY <1>1, <2>1, <2>2
  (* The target's GPU, if its room is calibrated, holds the target beside what it counts. *)
  <1>14. (l \in Gpus /\ room[l].on) => DeviceUsage(l) + sto[src].size <= room[l].bytes + 0
    <2> SUFFICES ASSUME l \in Gpus PROVE DeviceAdmits(l, sto[src].size, 0)
      BY DEF DeviceAdmits
    <2>1. {y \in {x} : y[3] = l} = {x}
      OBVIOUS
    <2>2. SumOf({x}, [y \in {x} |-> sto[y[2]].size]) = sto[src].size
      <3>1. IsFiniteSet({}) /\ x \notin {}
        BY FS_EmptySet
      <3>2. SumOf({} \cup {x}, [y \in {x} |-> sto[y[2]].size]) = sto[src].size + SumOf({}, [y \in {x} |-> sto[y[2]].size])
        BY <1>2, <3>1, SumOfAdd
      <3> QED
        BY <3>2, SumOfEmpty, <1>2
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>5. StoType'
    BY <1>0, <1>2, <1>3 DEF TypeInv, StoType, StoRec
  <1>6. TypeInv'
    BY <1>0, <1>1, <1>5 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>7. TensorInv'
    <2>1. \A id \in Ids : ten[id].on => ten[id].sto # t
      BY <1>0, <1>1 DEF TensorInv
    <2> QED
      BY <1>0, <1>1, <1>2, <1>3, <2>1, StoragesOnly DEF TensorInv
  <1>8. QuotaBound'
    BY <1>0, <1>1, <1>2, <1>3, <1>4, <1>6, QuotaStorages
  <1>10. DeviceInv'
    BY <1>0, <1>1, <1>2, <1>3, <1>14, <1>6, DeviceStorages DEF IndInv, CoreInv
  <1>9. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepRelocate ==
  ASSUME IndInv, NEW src \in Storages, NEW tgt \in Storages, NEW b \in Sizes, Relocate(src, tgt, b)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == sto[tgt].dep
             l == sto[tgt].loc
             from == sto[src].loc
             moved(id) == Exists(id) /\ ten[id].sto = src
             there(id) == <<id[1], l>>
             back(id) == <<id[1], from>>
             tens1 == [id \in Ids |->
                         IF moved(id) THEN NoTensor
                         ELSE IF id[2] = l /\ moved(<<id[1], from>>)
                              THEN IF Exists(id) THEN [ten[id] EXCEPT !.ret = @ \cup ten[<<id[1], from>>].ret]
                                   ELSE [ten[<<id[1], from>>] EXCEPT !.sto = tgt]
                         ELSE ten[id]]
             kept == \E id \in Ids : tens1[id].on /\ tens1[id].sto = tgt
  <1>1. /\ sto[tgt].on /\ sto[tgt].st = "allocating" /\ sto[tgt].holder = "move"
        /\ src # tgt /\ Movable(d, src) /\ from # l /\ sto[src].size <= b
        /\ \A id \in Ids : (moved(id) /\ Exists(there(id))) =>
              (ten[there(id)].pub[1] = d /\ ten[there(id)].acc = "ro")
        /\ Admits(d, l, IF kept THEN b ELSE 0, sto[tgt].size)
        /\ DeviceAdmits(l, IF kept THEN b ELSE 0, sto[tgt].size)
        /\ ten' = tens1
        /\ sto' = [s \in Storages |->
                    IF s = src THEN NoStorage
                    ELSE IF s = tgt
                         THEN IF kept THEN [sto[tgt] EXCEPT !.size = b, !.st = "retained", !.holder = None]
                              ELSE NoStorage
                    ELSE sto[s]]
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF Relocate
  <1>2. /\ sto[src] \in StoRec /\ sto[tgt] \in StoRec /\ b \in Nat
        /\ d \in Deployments /\ l \in Locs /\ from \in Locs /\ sto[src].dep = d
        /\ sto[src].on /\ sto[src].st = "retained"
    BY <1>0, <1>1 DEF TypeInv, StoType, TensorInv, Movable
  (* No tensor lies in the target, a pending allocation; a tensor in the source lies at its location. *)
  <1>3. /\ \A id \in Ids : ten[id].on => ten[id].sto # tgt
        /\ \A id \in Ids : moved(id) => /\ id[2] = from /\ ten[id].acc = "ro" /\ ten[id].pub[1] = d
                                         /\ ten[id].off + ten[id].len <= sto[src].size
                                         /\ ten[id].ret # {} /\ \A r \in ten[id].ret : r[1] = d
        /\ \A id \in Ids : (ten[id].on /\ ~moved(id)) => ten[id].sto # src
    BY <1>0, <1>1, <1>2 DEF TensorInv, Movable, Exists
  <1>4. \A id \in Ids : ten[id] \in TenRec
    BY <1>0 DEF TypeInv, TenType
  (* What each copy becomes. *)
  <1>5. \A id \in Ids :
          /\ moved(id) => ~tens1[id].on
          /\ (~moved(id) /\ ~(id[2] = l /\ moved(back(id)))) => tens1[id] = ten[id]
          /\ (id[2] = l /\ moved(back(id)) /\ Exists(id)) =>
                /\ ~moved(id)
                /\ tens1[id] = [ten[id] EXCEPT !.ret = @ \cup ten[back(id)].ret]
                /\ tens1[id].on /\ tens1[id].sto = ten[id].sto /\ tens1[id].pub = ten[id].pub
                /\ tens1[id].acc = "ro" /\ tens1[id].writer = ten[id].writer
                /\ tens1[id].standby = ten[id].standby /\ tens1[id].wrote = ten[id].wrote
                /\ tens1[id].off = ten[id].off /\ tens1[id].len = ten[id].len
                /\ tens1[id].ret = ten[id].ret \cup ten[back(id)].ret
          /\ (id[2] = l /\ moved(back(id)) /\ ~Exists(id)) =>
                /\ ~moved(id)
                /\ tens1[id] = [ten[back(id)] EXCEPT !.sto = tgt]
                /\ tens1[id].on /\ tens1[id].sto = tgt /\ tens1[id].pub = ten[back(id)].pub
                /\ tens1[id].acc = "ro" /\ tens1[id].writer = ten[back(id)].writer
                /\ tens1[id].standby = ten[back(id)].standby /\ tens1[id].wrote = ten[back(id)].wrote
                /\ tens1[id].off = ten[back(id)].off /\ tens1[id].len = ten[back(id)].len
                /\ tens1[id].ret = ten[back(id)].ret
    <2> SUFFICES ASSUME NEW id \in Ids
                 PROVE  /\ moved(id) => ~tens1[id].on
                        /\ (~moved(id) /\ ~(id[2] = l /\ moved(back(id)))) => tens1[id] = ten[id]
                        /\ (id[2] = l /\ moved(back(id)) /\ Exists(id)) =>
                              /\ ~moved(id)
                              /\ tens1[id] = [ten[id] EXCEPT !.ret = @ \cup ten[back(id)].ret]
                              /\ tens1[id].on /\ tens1[id].sto = ten[id].sto /\ tens1[id].pub = ten[id].pub
                              /\ tens1[id].acc = "ro" /\ tens1[id].writer = ten[id].writer
                              /\ tens1[id].standby = ten[id].standby /\ tens1[id].wrote = ten[id].wrote
                              /\ tens1[id].off = ten[id].off /\ tens1[id].len = ten[id].len
                              /\ tens1[id].ret = ten[id].ret \cup ten[back(id)].ret
                        /\ (id[2] = l /\ moved(back(id)) /\ ~Exists(id)) =>
                              /\ ~moved(id)
                              /\ tens1[id] = [ten[back(id)] EXCEPT !.sto = tgt]
                              /\ tens1[id].on /\ tens1[id].sto = tgt /\ tens1[id].pub = ten[back(id)].pub
                              /\ tens1[id].acc = "ro" /\ tens1[id].writer = ten[back(id)].writer
                              /\ tens1[id].standby = ten[back(id)].standby /\ tens1[id].wrote = ten[back(id)].wrote
                              /\ tens1[id].off = ten[back(id)].off /\ tens1[id].len = ten[back(id)].len
                              /\ tens1[id].ret = ten[back(id)].ret
      OBVIOUS
    <2>1. back(id) \in Ids /\ ten[back(id)] \in TenRec /\ ten[id] \in TenRec
      BY <1>2, <1>4 DEF Ids
    <2>2. (id[2] = l) => ~moved(id)
      BY <1>1, <1>3
    <2>3. moved(back(id)) => ten[back(id)].acc = "ro" /\ Exists(back(id))
      BY <1>3, <2>1 DEF Exists
    <2>4. (id[2] = l /\ moved(back(id)) /\ Exists(id)) => ten[id].acc = "ro"
      <3> SUFFICES ASSUME id[2] = l, moved(back(id)), Exists(id) PROVE ten[id].acc = "ro"
        OBVIOUS
      <3>1. there(back(id)) = id
        BY <2>1 DEF Ids
      <3> QED
        BY <1>1, <2>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF TenRec, NoTensor, Exists
  <1>6. kept <=> \E id \in Ids : id[2] = l /\ moved(back(id)) /\ ~Exists(id)
    <2>1. ASSUME NEW id \in Ids, tens1[id].on, tens1[id].sto = tgt
          PROVE  id[2] = l /\ moved(back(id)) /\ ~Exists(id)
      <3>1. CASE moved(id)
        BY <1>5, <2>1, <3>1
      <3>2. CASE ~moved(id) /\ ~(id[2] = l /\ moved(back(id)))
        BY <1>3, <1>5, <2>1, <3>2 DEF Exists
      <3>3. CASE id[2] = l /\ moved(back(id)) /\ Exists(id)
        BY <1>3, <1>5, <2>1, <3>3 DEF Exists
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <1>5, <2>1
  <1>7. TenType'
    <2> SUFFICES ASSUME NEW id \in Ids PROVE tens1[id] \in TenRec
      BY <1>1 DEF TenType
    <2>1. back(id) \in Ids
      BY <1>2 DEF Ids
    <2> QED
      BY <1>4, <1>5, <2>1, NoTensorType DEF TenRec
  <1>8. StoType'
    BY <1>0, <1>1, <1>2, NoStorageType DEF TypeInv, StoType, StoRec
  <1>9. TypeInv'
    BY <1>0, <1>1, <1>7, <1>8 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
       LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  (* A storage other than source and target keeps its record; a tensor that stays keeps its storage. *)
  <1>10. /\ \A s \in Storages : (s # src /\ s # tgt) => sto'[s] = sto[s]
         /\ \A id \in Ids : (ten[id].on /\ ~moved(id)) => sto'[ten[id].sto] = sto[ten[id].sto]
         /\ kept => /\ sto'[tgt].on /\ sto'[tgt].st = "retained" /\ sto'[tgt].loc = l
                    /\ sto'[tgt].dep = d /\ sto'[tgt].size = b
    <2>1. \A s \in Storages : (s # src /\ s # tgt) => sto'[s] = sto[s]
      BY <1>1
    <2>2. \A id \in Ids : (ten[id].on /\ ~moved(id)) => ten[id].sto \in Storages /\ ten[id].sto # src /\ ten[id].sto # tgt
      BY <1>0, <1>3 DEF TensorInv
    <2>3. kept => sto'[tgt] = [sto[tgt] EXCEPT !.size = b, !.st = "retained", !.holder = None]
      BY <1>1
    <2>4. kept => /\ sto'[tgt].on /\ sto'[tgt].st = "retained" /\ sto'[tgt].loc = l
                  /\ sto'[tgt].dep = d /\ sto'[tgt].size = b
      BY <1>1, <1>2, <2>3 DEF StoRec
    <2> QED
      BY <2>1, <2>2, <2>4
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
      <3>0. back(id) \in Ids
        BY <1>2 DEF Ids
      <3>1. CASE moved(id)
        BY <1>5, <2>1, <3>1
      <3>2. CASE ~moved(id) /\ ~(id[2] = l /\ moved(back(id)))
        <4>1. tens1[id] = ten[id] /\ ten[id].on /\ sto'[ten[id].sto] = sto[ten[id].sto]
          BY <1>5, <1>10, <2>1, <3>2
        <4>2. ten[id].acc = "x" => \A other \in Ids : (tens1[other].on /\ other # id) => tens1[other].sto # ten[id].sto
          <5> SUFFICES ASSUME ten[id].acc = "x", NEW other \in Ids, tens1[other].on, other # id
                       PROVE  tens1[other].sto # ten[id].sto
            OBVIOUS
          <5>1. back(other) \in Ids
            BY <1>2 DEF Ids
          <5>2. tens1[other].sto = tgt \/ (ten[other].on /\ tens1[other].sto = ten[other].sto)
            BY <1>5, <5>1 DEF Exists
          <5> QED
            BY <1>0, <1>3, <4>1, <5>2 DEF TensorInv
        <4> QED
          BY <1>0, <1>1, <4>1, <4>2 DEF TensorInv
      <3>3. CASE id[2] = l /\ moved(back(id)) /\ Exists(id)
        <4>1. tens1[id].sto = ten[id].sto /\ ten[id].on /\ ~moved(id) /\ sto'[ten[id].sto] = sto[ten[id].sto]
              /\ tens1[id].acc = "ro"
          BY <1>5, <1>10, <3>3 DEF Exists
        <4>2. ten[id].pub[1] = d /\ \A r0 \in ten[back(id)].ret : r0[1] = d
          <5>1. there(back(id)) = id
            BY <3>0, <3>3 DEF Ids
          <5> QED
            BY <1>1, <1>3, <3>0, <3>3, <5>1
        <4> QED
          BY <1>0, <1>1, <1>5, <3>3, <4>1, <4>2 DEF TensorInv
      <3>4. CASE id[2] = l /\ moved(back(id)) /\ ~Exists(id)
        <4>1. kept
          BY <1>6, <3>4
        <4>2. /\ ten[back(id)].on /\ ten[back(id)].pub[1] = d
              /\ ten[back(id)].off + ten[back(id)].len <= sto[src].size
              /\ ten[back(id)].ret # {} /\ \A r0 \in ten[back(id)].ret : r0[1] = d
          BY <1>3, <3>0, <3>4 DEF Exists
        <4>3. /\ ten[back(id)].writer # None => proc[ten[back(id)].writer].st # "idle"
              /\ \A q \in ten[back(id)].standby : proc[q].st # "idle"
              /\ \A q \in ten[back(id)].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten[back(id)].writer = q)
          BY <1>0, <3>0, <4>2 DEF TensorInv
        <4>4. /\ tens1[id].sto = tgt /\ tens1[id].pub = ten[back(id)].pub /\ tens1[id].acc = "ro"
              /\ tens1[id].writer = ten[back(id)].writer /\ tens1[id].standby = ten[back(id)].standby
              /\ tens1[id].wrote = ten[back(id)].wrote /\ tens1[id].off = ten[back(id)].off
              /\ tens1[id].len = ten[back(id)].len /\ tens1[id].ret = ten[back(id)].ret
          BY <1>5, <3>4
        <4>5. /\ sto'[tgt].on /\ sto'[tgt].st = "retained" /\ sto'[tgt].loc = l
              /\ sto'[tgt].dep = d /\ sto'[tgt].size = b /\ id[2] = l
              /\ sto[src].size <= b /\ d \in Deployments /\ tgt \in Storages
          BY <1>1, <1>2, <1>10, <3>4, <4>1
        <4>6. ten[back(id)].off + ten[back(id)].len <= b
          BY <4>2, <4>5, <1>2, <1>4, <3>0 DEF TenRec, StoRec
        <4> QED
          BY <1>1, <4>2, <4>3, <4>4, <4>5, <4>6
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4
    <2>2. ASSUME NEW s \in Storages, sto'[s].on
          PROVE  /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
                 /\ sto'[s].st = "retained" => \E id \in Ids : tens1[id].on /\ tens1[id].sto = s
      <3>1. CASE s = tgt
        BY <1>1, <1>2, <1>10, <2>2, <3>1 DEF NoStorage
      <3>2. CASE s = src
        BY <1>1, <2>2, <3>2 DEF NoStorage
      <3>3. CASE s # src /\ s # tgt
        <4>1. sto'[s] = sto[s] /\ sto[s].on
          BY <1>10, <2>2, <3>3
        <4>2. sto[s].st = "retained" => \E id \in Ids : tens1[id].on /\ tens1[id].sto = s
          <5> SUFFICES ASSUME sto[s].st = "retained" PROVE \E id \in Ids : tens1[id].on /\ tens1[id].sto = s
            OBVIOUS
          <5>1. PICK id \in Ids : ten[id].on /\ ten[id].sto = s
            BY <1>0, <4>1 DEF TensorInv
          <5>2. ~moved(id) /\ back(id) \in Ids
            BY <1>2, <3>3, <5>1 DEF Ids
          <5>3. tens1[id].on /\ tens1[id].sto = ten[id].sto
            BY <1>5, <5>1, <5>2 DEF Exists
          <5> QED
            BY <5>1, <5>3
        <4> QED
          BY <1>0, <4>1, <4>2 DEF TensorInv
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <1>1, <2>1, <2>2 DEF TensorInv
  <1>12. QuotaBound'
    <2>1. \A s \in Storages \ {tgt} : sto'[s] = sto[s] \/ ~sto'[s].on
      BY <1>1 DEF NoStorage
    <2>2. sto'[tgt].on => /\ sto'[tgt].dep \in Deployments /\ sto'[tgt].loc \in Locs
                          /\ sto[tgt].dep = sto'[tgt].dep /\ sto[tgt].loc = sto'[tgt].loc
                          /\ (sto'[tgt].loc \in Gpus /\ HasLimit(sto'[tgt].dep, sto'[tgt].loc)) =>
                               Usage(sto'[tgt].dep, sto'[tgt].loc) + sto'[tgt].size
                                 <= Limit(sto'[tgt].dep, sto'[tgt].loc) + sto[tgt].size
      <3> SUFFICES ASSUME sto'[tgt].on
                   PROVE  /\ sto'[tgt].dep \in Deployments /\ sto'[tgt].loc \in Locs
                          /\ sto[tgt].dep = sto'[tgt].dep /\ sto[tgt].loc = sto'[tgt].loc
                          /\ (sto'[tgt].loc \in Gpus /\ HasLimit(sto'[tgt].dep, sto'[tgt].loc)) =>
                               Usage(sto'[tgt].dep, sto'[tgt].loc) + sto'[tgt].size
                                 <= Limit(sto'[tgt].dep, sto'[tgt].loc) + sto[tgt].size
        OBVIOUS
      <3>1. kept
        BY <1>1 DEF NoStorage
      <3> QED
        BY <1>1, <1>2, <1>10, <3>1 DEF Admits
    <2> QED
      BY <1>0, <1>1, <1>2, <1>9, <2>1, <2>2, QuotaStorages
  (* The target's GPU holds the target at its observed size by the action's room guard; the *)
  (* source, freed, only shrinks what its GPU counts.                                        *)
  <1>14. DeviceInv'
    <2>1. \A s \in Storages \ {tgt} : sto'[s] = sto[s] \/ ~sto'[s].on
      BY <1>1 DEF NoStorage
    <2>2. sto'[tgt].on => /\ sto'[tgt].dep \in Deployments /\ sto'[tgt].loc \in Locs
                          /\ sto[tgt].dep = sto'[tgt].dep /\ sto[tgt].loc = sto'[tgt].loc
                          /\ (sto'[tgt].loc \in Gpus /\ room[sto'[tgt].loc].on) =>
                               DeviceUsage(sto'[tgt].loc) + sto'[tgt].size
                                 <= room[sto'[tgt].loc].bytes + sto[tgt].size
      <3> SUFFICES ASSUME sto'[tgt].on
                   PROVE  /\ sto'[tgt].dep \in Deployments /\ sto'[tgt].loc \in Locs
                          /\ sto[tgt].dep = sto'[tgt].dep /\ sto[tgt].loc = sto'[tgt].loc
                          /\ (sto'[tgt].loc \in Gpus /\ room[sto'[tgt].loc].on) =>
                               DeviceUsage(sto'[tgt].loc) + sto'[tgt].size
                                 <= room[sto'[tgt].loc].bytes + sto[tgt].size
        OBVIOUS
      <3>1. kept
        BY <1>1 DEF NoStorage
      <3> QED
        BY <1>1, <1>2, <1>10, <3>1 DEF DeviceAdmits
    <2> QED
      BY <1>0, <1>1, <1>2, <1>9, <2>1, <2>2, DeviceStorages DEF IndInv, CoreInv
  <1>13. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>1, <1>9, <1>11, <1>12, <1>13, <1>14 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepSessions ==
  ASSUME IndInv,
         \/ \E h \in Heads, e \in Epochs, g \in Gens, c \in Nat : OpenSession(h, e, g, c)
         \/ \E h \in Heads, k \in Sessions : CloseSession(h, k)
         \/ \E k \in Sessions : SessionEnd(k)
  PROVE  CoreInv'
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. /\ SessType'
        /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    <2>1. CASE \E h \in Heads, e \in Epochs, g \in Gens, c \in Nat : OpenSession(h, e, g, c)
      <3>1. PICK h \in Heads, e \in Epochs, g \in Gens, c \in Nat : OpenSession(h, e, g, c)
        BY <2>1
      <3>2. HeadOf[h] \in Deployments /\ <<HeadOf[h], e, g>> \in Sessions
        BY DEF Sessions
      <3> QED
        BY <1>0, <3>1, <3>2 DEF OpenSession, TypeInv, SessType, SessRec
    <2>2. CASE \E h \in Heads, k \in Sessions : CloseSession(h, k)
      <3>1. PICK h \in Heads, k \in Sessions : CloseSession(h, k)
        BY <2>2
      <3>2. sess[k] \in SessRec
        BY <1>0 DEF TypeInv, SessType
      <3> QED
        BY <1>0, <3>1, <3>2 DEF CloseSession, TypeInv, SessType, SessRec
    <2>3. CASE \E k \in Sessions : SessionEnd(k)
      BY <1>0, <2>3, NoSessionType DEF SessionEnd, TypeInv, SessType
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. TypeInv'
    BY <1>0, <1>1 DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
       LimitsType, ResType, LostType, WonlyType, TsType, TaskType, RsType
  <1>3. ProcInv' /\ TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepPrune ==
  ASSUME IndInv, NEW p \in Procs, Prune({p}, {})
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv /\ ReservedLive /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1>1. /\ ForgettableProc(p)
        /\ proc' = [q \in Procs |-> IF q \in {p} THEN [proc[q] EXCEPT !.st = "gone"] ELSE proc[q]]
        /\ UNCHANGED <<sess, dep, hconn, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Prune
  <1>2. proc[p] \in ProcRec /\ proc[p].st = "closed"
    BY <1>0, <1>1 DEF TypeInv, ProcType, ForgettableProc
  <1>3. \A q \in Procs : /\ proc'[q].e = proc[q].e /\ proc'[q].alive = proc[q].alive
                         /\ (proc'[q].st = "idle" <=> proc[q].st = "idle")
                         /\ (Connected(q)' <=> Connected(q))
    BY <1>0, <1>1, <1>2 DEF TypeInv, ProcType, ProcRec, Connected
  <1>4. TypeInv'
    <2>1. ProcType'
      BY <1>0, <1>1, <1>2 DEF TypeInv, ProcType, ProcRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>5. ProcInv'
    BY <1>0, <1>1, <1>3 DEF ProcInv
  <1>6. TensorInv'
    <2>1. \A q \in Procs : (proc'[q].st # "idle" <=> proc[q].st # "idle") /\ proc'[q].alive = proc[q].alive
      BY <1>3
    <2>2. \A id \in Ids : ten'[id].on =>
            /\ ten'[id].writer # None => proc'[ten'[id].writer].st # "idle"
            /\ \A q \in ten'[id].standby : proc'[q].st # "idle"
            /\ \A q \in ten'[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id].writer = q)
      <3> SUFFICES ASSUME NEW id \in Ids, ten[id].on
                   PROVE  /\ ten[id].writer # None => proc'[ten[id].writer].st # "idle"
                          /\ \A q \in ten[id].standby : proc'[q].st # "idle"
                          /\ \A q \in ten[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten[id].writer = q)
        BY <1>1
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3>2. /\ ten[id].writer # None => proc[ten[id].writer].st # "idle"
            /\ \A q \in ten[id].standby : proc[q].st # "idle"
            /\ \A q \in ten[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten[id].writer = q)
        BY <1>0 DEF TensorInv
      <3> QED
        BY <2>1, <3>1, <3>2 DEF TenRec
    <2>3. \A id \in Ids : ten'[id].on =>
            /\ ten'[id].ret # {}
            /\ ten'[id].pub[1] \in Deployments
            /\ \A r0 \in ten'[id].ret : r0[1] = ten'[id].pub[1]
            /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
            /\ sto'[ten'[id].sto].st = "retained" /\ sto'[ten'[id].sto].loc = id[2]
            /\ sto'[ten'[id].sto].dep = ten'[id].pub[1]
            /\ ten'[id].off + ten'[id].len <= sto'[ten'[id].sto].size
            /\ ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
      BY <1>0, <1>1 DEF TensorInv
    <2>4. \A s \in Storages : sto'[s].on =>
            /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
            /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
      BY <1>0, <1>1 DEF TensorInv
    <2> QED
      BY <2>2, <2>3, <2>4 DEF TensorInv
  <1>7. ReservedLive'
    BY <1>0, <1>1, <1>3 DEF ReservedLive
  <1>8. QuotaBound'
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus PROVE Fits(d, g)'
      BY DEF QuotaBound
    <2>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
            WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
      BY <1>1, <1>3 DEF WorkerRes
    <2>2. Usage(d, g)' = Usage(d, g)
      BY <1>0, <1>1, <1>4, <2>1, UsageEq DEF StoragesOf
    <2> QED
      BY <1>0, <1>1, <2>2 DEF QuotaBound, Fits, HasLimit, Stated, Limit
  <1>10. DeviceInv'
    <2>1. \A d \in Deployments, g \in Gpus : DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
        OBVIOUS
      <3>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1, <1>3 DEF WorkerRes
      <3> QED
        BY <1>0, <1>1, <1>4, <3>1, UsageEq DEF StoragesOf
    <2>2. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <1>4, <2>1, <2>2, DeviceSame DEF IndInv, CoreInv
  <1>9. TaskInv' /\ OutsideInv'
    <2>1. \A d \in Deployments, g \in Gpus : OutsideUsage(d, g)' = OutsideUsage(d, g)
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  OutsideUsage(d, g)' = OutsideUsage(d, g)
        OBVIOUS
      <3>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d, s, e0, <<g, i>>, res, lost)' = WorkerRes(d, s, e0, <<g, i>>, res, lost)
        BY <1>1, <1>3 DEF WorkerRes
      <3> QED
        BY <1>0, <1>1, <1>4, <3>1, UsageEq DEF StoragesOf
    <2> QED
      BY <1>0, <1>1, <1>4, <2>1, TaskKept, OutsideSame DEF IndInv, CoreInv
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv, CoreInv
-----------------------------------------------------------------------------
(* A calibration sets one GPU's room, at least what the server counts on   *)
(* the GPU, and changes nothing else.                                       *)
THEOREM StepCalibrate ==
  ASSUME IndInv, NEW g \in Gpus, NEW b \in DeviceRooms, Calibrate(g, b)
  PROVE  CoreInv'
  <1>0. TypeInv /\ DeviceInv
    BY DEF IndInv, CoreInv
  <1>1. /\ DeviceUsage(g) <= b
        /\ room' = [room EXCEPT ![g] = [on |-> TRUE, bytes |-> b]]
        /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs>>
    BY DEF Calibrate
  <1>2. TypeInv' /\ ProcInv' /\ TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ OutsideInv'
    BY <1>1, TypeKept, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, OutsideKept DEF IndInv, CoreInv
  <1>3. RoomType'
    BY <1>0, <1>1 DEF DeviceInv, RoomType
  <1>4. ASSUME NEW g0 \in Gpus, room'[g0].on PROVE DeviceUsage(g0)' <= room'[g0].bytes
    <2>1. DeviceUsage(g0)' = DeviceUsage(g0)
      BY <1>1 DEF DeviceUsage, DeviceUsageOf, DeviceShare, StoragesOf, WorkerRes, Connected
    <2>2. CASE g0 = g
      BY <1>0, <1>1, <2>1, <2>2 DEF DeviceInv, RoomType
    <2>3. CASE g0 # g
      <3>1. room'[g0] = room[g0]
        BY <1>0, <1>1, <2>3 DEF DeviceInv, RoomType
      <3> QED
        BY <1>0, <1>4, <2>1, <3>1 DEF DeviceInv, DeviceBound, DeviceFits
    <2> QED
      BY <2>2, <2>3
  <1> QED
    BY <1>2, <1>3, <1>4 DEF CoreInv, DeviceInv, DeviceBound, DeviceFits

-----------------------------------------------------------------------------
(* Setting a deployment's outside-quota cap on a GPU checks that the cap    *)
(* holds current worker outside-quota usage when positive, and changes      *)
(* nothing else.                                                            *)
THEOREM StepSetOutsideLimit ==
  ASSUME IndInv, NEW d \in Deployments, NEW g \in Gpus, NEW b \in Bytes \cup {0},
         SetOutsideLimit(d, g, b)
  PROVE  CoreInv'
  <1>0. TypeInv /\ OutsideInv
    BY DEF IndInv, CoreInv
  <1>1. /\ (b > 0 => OutsideUsage(d, g) <= b)
        /\ outsideLimits' = [outsideLimits EXCEPT ![<<d, g>>] = b]
        /\ UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, sess, ts, task, rs, room>>
    BY DEF SetOutsideLimit
  <1>2. TypeInv' /\ ProcInv' /\ TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv'
    BY <1>1, TypeKept, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept DEF IndInv, CoreInv
  <1>3. OutsideLimitsType' /\ NoLostOutside'
    <2>1. b \in Nat
      BY Assumptions DEF WellFormed
    <2> QED
      BY <1>0, <1>1, <2>1 DEF OutsideInv, OutsideLimitsType, NoLostOutside
  <1>4. ASSUME NEW d0 \in Deployments, NEW g0 \in Gpus, outsideLimits'[<<d0, g0>>] > 0
        PROVE  OutsideUsage(d0, g0)' <= outsideLimits'[<<d0, g0>>]
    <2>1. OutsideUsage(d0, g0)' = OutsideUsage(d0, g0)
      BY <1>1 DEF OutsideUsage, OutsideUsageOf, WorkerRes, Connected
    <2>2. CASE d0 = d /\ g0 = g
      BY <1>0, <1>1, <1>4, <2>1, <2>2 DEF OutsideInv, OutsideLimitsType
    <2>3. CASE d0 # d \/ g0 # g
      <3>1. outsideLimits'[<<d0, g0>>] = outsideLimits[<<d0, g0>>]
        BY <1>0, <1>1, <2>3 DEF OutsideInv, OutsideLimitsType
      <3> QED
        BY <1>0, <1>4, <2>1, <3>1 DEF OutsideInv, OutsideBound, OutsideFits
    <2> QED
      BY <2>2, <2>3
  <1> QED
    BY <1>2, <1>3, <1>4 DEF CoreInv, OutsideInv, OutsideBound, OutsideFits
=============================================================================
