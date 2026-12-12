---------------------------- MODULE StorageStep1 ----------------------------
(***************************************************************************)
(* The inductive step of IndInv for head actions: HeadConnect,             *)
(* HeadDisconnect, HeadMove, ClaimWait, Claim, Unclaim, Publish and        *)
(* KeepWeights.                                                            *)
(***************************************************************************)
EXTENDS StorageProof

USE Assumptions DEF Design, WellFormed

-----------------------------------------------------------------------------
THEOREM StepHeadConnect ==
  ASSUME IndInv, NEW h \in Heads, HeadConnect(h)
  PROVE  CoreInv'
  <1>1. /\ hconn' = [hconn EXCEPT ![h] = TRUE]
        /\ UNCHANGED <<sess, dep, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF HeadConnect
  <1>2. TypeInv'
    <2>1. HconnType'
      BY <1>1 DEF IndInv, CoreInv, TypeInv, HconnType
    <2> QED
      BY <1>1, <2>1 DEF IndInv, CoreInv, TypeInv, DepType, ProcType, ShotType, TenType, StoType,
                        LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv' /\ TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepHeadDisconnect ==
  ASSUME IndInv, NEW h \in Heads, HeadDisconnect(h)
  PROVE  CoreInv'
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. /\ hconn' = [hconn EXCEPT ![h] = FALSE]
        /\ dep' = [dep EXCEPT ![HeadOf[h]].head = IF @ = h THEN None ELSE @]
        /\ task' = [t \in Tasks |-> IF task[t].owner = h /\ task[t].st \in {"run", "lost"}
                                    THEN [task[t] EXCEPT !.cancel = TRUE] ELSE task[t]]
        /\ sess' = [k \in Sessions |-> IF sess[k].on /\ sess[k].opener = h THEN [sess[k] EXCEPT !.closing = TRUE] ELSE sess[k]]
        /\ UNCHANGED <<proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, rs, room>>
    BY DEF HeadDisconnect
  <1>2. TypeInv'
    <2>1. HconnType'
      BY <1>0, <1>1 DEF TypeInv, HconnType
    <2>2. DepType'
      <3> DEFINE d == HeadOf[h]
      <3>1. d \in Deployments /\ dep[d] \in DepRec
        BY <1>0 DEF TypeInv, DepType
      <3>2. [dep[d] EXCEPT !.head = IF @ = h THEN None ELSE @] \in DepRec
        BY <3>1 DEF DepRec
      <3> QED
        BY <1>0, <1>1, <3>1, <3>2 DEF TypeInv, DepType
    <2>3. TaskType'
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t] \in TaskRec
        BY <1>1 DEF TaskType
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>1, <3>1 DEF TaskRec
    <2>4. SessType'
      <3> SUFFICES ASSUME NEW k \in Sessions PROVE sess'[k] \in SessRec
        BY <1>1 DEF SessType
      <3>1. sess[k] \in SessRec
        BY <1>0 DEF TypeInv, SessType
      <3> QED
        BY <1>1, <3>1 DEF SessRec
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4 DEF TypeInv, ProcType, ShotType, TenType, StoType,
                                          LimitsType, ResType, LostType, WonlyType, TsType, RsType
  <1>3. TaskInv'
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
      BY <1>1, <2>1 DEF IndInv, CoreInv, TaskInv
  <1>4. ProcInv' /\ TensorInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepHeadMove ==
  ASSUME IndInv, NEW h \in Heads, NEW t \in Heads, HeadMove(h, t)
  PROVE  CoreInv'
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1> DEFINE d == HeadOf[h]
  <1>1. /\ dep' = [dep EXCEPT ![d].head = t]
        /\ UNCHANGED <<hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, sess, ts, task, rs, room>>
    BY DEF HeadMove
  <1>2. TypeInv'
    <2>1. DepType'
      <3>1. d \in Deployments /\ dep[d] \in DepRec
        BY <1>0 DEF TypeInv, DepType
      <3>2. [dep[d] EXCEPT !.head = t] \in DepRec
        BY <3>1 DEF DepRec
      <3> QED
        BY <1>0, <1>1, <3>1, <3>2 DEF TypeInv, DepType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, HconnType, ProcType, ShotType, TenType, StoType,
                              LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv' /\ TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepClaimWait ==
  ASSUME IndInv, NEW h \in Heads, ClaimWait(h)
  PROVE  CoreInv'
  <1>0. TypeInv /\ ProcInv /\ TensorInv
    BY DEF IndInv, CoreInv
  <1> DEFINE d == HeadOf[h]
  <1>1. /\ shot' = [p \in Procs |-> IF p \in ClaimVictims(d) /\ shot[p] = "none" THEN "killing" ELSE shot[p]]
        /\ UNCHANGED <<sess, dep, hconn, proc, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF ClaimWait
  <1>2. TypeInv'
    <2>1. ShotType'
      BY <1>0, <1>1 DEF TypeInv, ShotType
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, DepType, HconnType, ProcType, TenType, StoType,
                              LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv'
    <2> SUFFICES ASSUME NEW p \in Procs
                 PROVE  /\ proc[p].st = "idle" => ~proc[p].alive /\ shot'[p] = "none"
                        /\ proc[p].st # "idle" => proc[p].e \in Epochs
                        /\ shot'[p] = "done" => proc[p].st # "idle" /\ ~proc[p].alive
      BY <1>1 DEF ProcInv
    <2>1. proc[p].st = "idle" => p \notin ClaimVictims(d)
      <3> SUFFICES ASSUME proc[p].st = "idle" PROVE p \notin ClaimVictims(d)
        OBVIOUS
      <3>1. ~Connected(p)
        BY DEF Connected
      <3>2. p \notin Holders(d)
        <4> SUFFICES ASSUME NEW id \in Ids, Exists(id), Refers(ten[id], p) PROVE FALSE
          BY DEF Holders
        <4>1. /\ ten[id].writer # None => proc[ten[id].writer].st # "idle"
              /\ \A q \in ten[id].standby : proc[q].st # "idle"
              /\ \A q \in ten[id].wrote : proc[q].st # "idle"
          BY <1>0 DEF TensorInv, Exists
        <4> QED
          BY <4>1 DEF Refers
      <3> QED
        BY <3>1, <3>2 DEF ClaimVictims
    <2>2. shot'[p] = "done" => shot[p] = "done"
      BY <1>1
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2 DEF ProcInv
  <1>4. TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepClaim ==
  ASSUME IndInv, NEW h \in Heads, NEW cl \in Claimants, NEW S \in SUBSET Scopes,
         NEW e \in Epochs, NEW R \in SUBSET Epochs, Claim(h, cl, S, e, R)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == HeadOf[h]
             held == dep[d].head = h
             trial == dep[d].epochs \ dep[d].pub
             retired == R \cup (IF held THEN {} ELSE trial \ {e})
             epochs1 == ((IF held THEN dep[d].epochs ELSE {}) \cup {e}) \ retired
             named0 == IF held THEN dep[d].named ELSE [x \in Epochs |-> [c \in Claimants |-> {}]]
             named1 == [x \in Epochs |-> IF x = e THEN [named0[x] EXCEPT ![cl] = S]
                                         ELSE IF x \in epochs1 THEN named0[x]
                                         ELSE [c \in Claimants |-> {}]]
             named == Named(e, named1)
             claim1 == IF held THEN dep[d].claim ELSE dep[d].claim + 1
             tens == Drop(LAMBDA id, r : r[1] = d /\ (r[3] \in retired \/ (r[3] = e /\ r[2] \notin named)))
  <1>1. /\ ~held \/ e \notin dep[d].disc
        /\ dep' = [dep EXCEPT ![d] = [claim |-> claim1, head |-> h, epochs |-> epochs1,
                                      pub |-> (IF held THEN dep[d].pub ELSE {}) \cap epochs1,
                                      disc |-> IF held THEN dep[d].disc \cup (trial \cap retired) ELSE {},
                                      named |-> named1]]
        /\ Settle(tens)
        /\ limits' = [x \in DOMAIN limits |-> IF x[1] = d /\ x[3] \in retired THEN 0 ELSE limits[x]]
        /\ lost' = [x \in DOMAIN lost |-> IF x[1] = d /\ (~held \/ x[3] \in retired)
                                          THEN [y \in Slots |-> 0] ELSE lost[x]]
        /\ wonly' = {x \in wonly : x[1] # d \/ (held /\ x[2] \notin retired)}
        /\ UNCHANGED <<sess, hconn, proc, shot, outsideLimits, res, ts, task, rs, room>>
    BY DesignOff DEF Claim
  <1>2. /\ TenType' /\ StoType' /\ TensorInv'
        /\ \A d0 \in Deployments, g \in Gpus :
              /\ StoragesOf(d0, g)' \subseteq StoragesOf(d0, g)
              /\ \A s \in StoragesOf(d0, g)' : sto'[s].size = sto[s].size
    <2>1. ten' = [id \in Ids |-> ten'[id]]
      BY <1>1 DEF Settle, Drop
    <2>2. sto' = [s \in Storages |-> IF sto[s].on /\ (sto[s].st # "retained" \/ \E id \in Ids : ten'[id].on /\ ten'[id].sto = s) THEN sto[s] ELSE NoStorage]
      BY <1>1 DEF Settle
    <2>3. \A id \in Ids :
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r \in ret1 : r[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
      <3> SUFFICES ASSUME NEW id \in Ids PROVE
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r \in ret1 : r[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
        OBVIOUS
      <3> DEFINE kept == {r \in ten[id].ret : ~(r[1] = d /\ (r[3] \in retired \/ (r[3] = e /\ r[2] \notin named)))}
      <3>1. ten'[id] = IF ~Exists(id) THEN NoTensor
                       ELSE IF kept = {} THEN NoTensor ELSE [ten[id] EXCEPT !.ret = kept]
        BY <1>1 DEF Settle, Drop
      <3>2. CASE ~Exists(id) \/ kept = {}
        BY <3>1, <3>2
      <3>3. CASE Exists(id) /\ kept # {}
        <4>1. kept \in SUBSET (Deployments \X Scopes \X Epochs)
          BY <1>0 DEF TypeInv, TenType, TenRec
        <4>2. \A r \in kept : r[1] = ten[id].pub[1]
          BY <1>0, <3>3 DEF TensorInv, Exists
        <4> QED
          BY <3>1, <3>3, <4>1, <4>2 DEF Exists
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, SettleSameDep DEF TypeInv
  <1>3. TypeInv'
    <2>1. DepType'
      <3>1. d \in Deployments /\ dep[d] \in DepRec
        BY <1>0 DEF TypeInv, DepType
      <3>2. claim1 \in Nat /\ epochs1 \in SUBSET Epochs
            /\ ((IF held THEN dep[d].pub ELSE {}) \cap epochs1) \in SUBSET Epochs
            /\ (IF held THEN dep[d].disc \cup (trial \cap retired) ELSE {}) \in SUBSET Epochs
        BY <3>1 DEF DepRec
      <3>3. named0 \in [Epochs -> [Claimants -> SUBSET Scopes]]
        BY <3>1 DEF DepRec
      <3>4. named1 \in [Epochs -> [Claimants -> SUBSET Scopes]]
        BY <3>3
      <3> QED
        BY <1>0, <1>1, <3>1, <3>2, <3>4 DEF TypeInv, DepType, DepRec
    <2>2. LimitsType'
      BY <1>0, <1>1 DEF TypeInv, LimitsType
    <2>3. LostType'
      BY <1>0, <1>1 DEF TypeInv, LostType
    <2>4. WonlyType'
      BY <1>0, <1>1 DEF TypeInv, WonlyType
    <2> QED
      BY <1>0, <1>1, <1>2, <2>1, <2>2, <2>3, <2>4 DEF TypeInv, HconnType, ProcType, ShotType,
                                                     ResType, SessType, TsType, TaskType, RsType
  <1>4. QuotaBound' /\ DeviceInv' /\ OutsideInv'
    <2>1. \A k \in Deployments \X Scopes \X Epochs, x \in Slots : lost'[k][x] <= lost[k][x]
      <3> SUFFICES ASSUME NEW k \in Deployments \X Scopes \X Epochs, NEW x \in Slots
                   PROVE  lost'[k][x] <= lost[k][x]
        OBVIOUS
      <3>1. lost[k][x] \in Nat /\ (lost'[k][x] = 0 \/ lost'[k][x] = lost[k][x])
        BY <1>0, <1>1 DEF TypeInv, LostType
      <3> QED
        BY <3>1
    <2>2. \A d0 \in Deployments, s \in Scopes, e0 \in Epochs, x \in Slots :
            WorkerRes(d0, s, e0, x, res, lost)' <= WorkerRes(d0, s, e0, x, res, lost)
      BY <1>0, <1>3, <1>1, <2>1, WorkerResDrop
    <2>3. \A d0 \in Deployments, g \in Gpus :
            /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
            /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
            /\ OutsideUsage(d0, g)' <= OutsideUsage(d0, g)
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
                          /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
                          /\ OutsideUsage(d0, g)' <= OutsideUsage(d0, g)
        OBVIOUS
      <3>1. Usage(d0, g)' <= Usage(d0, g) /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
            /\ OutsideUsage(d0, g)' <= OutsideUsage(d0, g)
        <4>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
                WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
          BY <2>2 DEF Slots
        <4>2. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
          BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
        <4>3. \A s \in StoragesOf(d0, g)' : sto'[s].size <= sto[s].size
          <5> SUFFICES ASSUME NEW s \in StoragesOf(d0, g)' PROVE sto'[s].size <= sto[s].size
            OBVIOUS
          <5>1. s \in Storages /\ sto[s].size \in Nat
            BY <1>0 DEF TypeInv, StoType, StoRec, StoragesOf
          <5>2. sto'[s].size = sto[s].size
            BY <1>2
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <1>0, <1>3, <1>2, <4>1, <4>2, <4>3, UsageLe
      <3>2. Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
        <4> SUFFICES ASSUME NEW v \in Stated(d0, g, limits') PROVE v \in Stated(d0, g, limits)
          OBVIOUS
        <4>1. PICK e0 \in Epochs : v = limits'[<<d0, g, e0>>] /\ v # 0
          BY DEF Stated
        <4>2. limits'[<<d0, g, e0>>] = limits[<<d0, g, e0>>]
          BY <1>0, <1>1, <4>1 DEF TypeInv, LimitsType
        <4> QED
          BY <4>1, <4>2 DEF Stated
      <3> QED
        BY <3>1, <3>2
    <2>19. NoLostOutside'
      BY <1>0, <1>1 DEF IndInv, CoreInv, OutsideInv, NoLostOutside, TypeInv, LostType, Slots
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2>21. OutsideInv'
      BY <1>0, <1>3, <1>1, <2>19, <2>3, OutsideMonotone DEF IndInv, CoreInv
    <2> QED
      BY <1>0, <1>3, <2>3, <2>20, <2>21, <1>1, BoundsMonotone DEF IndInv, CoreInv
  <1>5. ProcInv' /\ TaskInv' /\ ReservedLive'
    BY <1>1, ProcKept, TaskKept, ReservedKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepUnclaim ==
  ASSUME IndInv, NEW h \in Heads, NEW e \in Epochs, NEW S \in SUBSET Scopes, Unclaim(h, e, S)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == HeadOf[h]
             tens == Drop(LAMBDA id, r : r[1] = d /\ r[3] = e /\ r[2] \in S)
  <1>1. /\ dep' = [dep EXCEPT ![d].named[e] = IF e \in dep[d].epochs THEN [c \in Claimants |-> @[c] \ S] ELSE @]
        /\ Settle(tens)
        /\ UNCHANGED <<sess, hconn, proc, shot, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF Unclaim
  <1>2. /\ TenType' /\ StoType' /\ TensorInv'
        /\ \A d0 \in Deployments, g \in Gpus :
              /\ StoragesOf(d0, g)' \subseteq StoragesOf(d0, g)
              /\ \A s \in StoragesOf(d0, g)' : sto'[s].size = sto[s].size
    <2>1. ten' = [id \in Ids |-> ten'[id]]
      BY <1>1 DEF Settle, Drop
    <2>2. sto' = [s \in Storages |-> IF sto[s].on /\ (sto[s].st # "retained" \/ \E id \in Ids : ten'[id].on /\ ten'[id].sto = s) THEN sto[s] ELSE NoStorage]
      BY <1>1 DEF Settle
    <2>3. \A id \in Ids :
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r \in ret1 : r[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
      <3> SUFFICES ASSUME NEW id \in Ids PROVE
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r \in ret1 : r[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
        OBVIOUS
      <3> DEFINE kept == {r \in ten[id].ret : ~(r[1] = d /\ r[3] = e /\ r[2] \in S)}
      <3>1. ten'[id] = IF ~Exists(id) THEN NoTensor
                       ELSE IF kept = {} THEN NoTensor ELSE [ten[id] EXCEPT !.ret = kept]
        BY <1>1 DEF Settle, Drop
      <3>2. CASE ~Exists(id) \/ kept = {}
        BY <3>1, <3>2
      <3>3. CASE Exists(id) /\ kept # {}
        <4>1. kept \in SUBSET (Deployments \X Scopes \X Epochs)
          BY <1>0 DEF TypeInv, TenType, TenRec
        <4>2. \A r \in kept : r[1] = ten[id].pub[1]
          BY <1>0, <3>3 DEF TensorInv, Exists
        <4> QED
          BY <3>1, <3>3, <4>1, <4>2 DEF Exists
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, SettleSameDep DEF TypeInv
  <1>3. TypeInv'
    <2>1. DepType'
      <3>1. d \in Deployments /\ dep[d] \in DepRec
        BY <1>0 DEF TypeInv, DepType
      <3>2. [dep[d].named EXCEPT ![e] = IF e \in dep[d].epochs THEN [c \in Claimants |-> @[c] \ S] ELSE @]
            \in [Epochs -> [Claimants -> SUBSET Scopes]]
        BY <3>1 DEF DepRec
      <3> QED
        BY <1>0, <1>1, <3>1, <3>2 DEF TypeInv, DepType, DepRec
    <2> QED
      BY <1>0, <1>1, <1>2, <2>1 DEF TypeInv, HconnType, ProcType, ShotType,
                                    LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>4. QuotaBound' /\ DeviceInv'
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
          BY <1>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <1>3, <1>1, <1>2, <3>1, <3>2, <3>3, UsageLe
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <1>0, <1>3, <2>1, <2>20, <1>1, BoundsMonotone DEF IndInv, CoreInv
  <1>5. ProcInv' /\ TaskInv' /\ ReservedLive' /\ OutsideInv'
    BY <1>1, ProcKept, TaskKept, ReservedKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepPublish ==
  ASSUME IndInv, NEW h \in Heads, NEW E \in SUBSET Epochs, Publish(h, E)
  PROVE  CoreInv'
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. /\ E \subseteq dep[HeadOf[h]].epochs
        /\ dep' = [dep EXCEPT ![HeadOf[h]].pub = @ \cup E, ![HeadOf[h]].disc = @ \ E]
        /\ UNCHANGED <<sess, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DesignOff DEF Publish
  <1>2. TypeInv'
    <2>1. DepType'
      <3> DEFINE d == HeadOf[h]
      <3>1. d \in Deployments /\ dep[d] \in DepRec
        BY <1>0 DEF TypeInv, DepType
      <3> QED
        BY <1>0, <1>1, <3>1 DEF TypeInv, DepType, DepRec
    <2> QED
      BY <1>0, <1>1, <2>1 DEF TypeInv, HconnType, ProcType, ShotType, TenType, StoType,
                              LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType
  <1>3. ProcInv' /\ TensorInv' /\ TaskInv' /\ ReservedLive' /\ QuotaBound' /\ DeviceInv' /\ OutsideInv'
    BY <1>1, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
THEOREM StepKeepWeights ==
  ASSUME IndInv, NEW h \in Heads, NEW E \in SUBSET Epochs, NEW C, KeepWeights(h, E, C)
  PROVE  CoreInv'
  <1>0. TypeInv /\ TensorInv /\ QuotaBound
    BY DEF IndInv, CoreInv
  <1> DEFINE d == HeadOf[h]
             tens == Drop(LAMBDA id, r : r[1] = d /\ r[3] \in E /\ ten[id].acc = "x" /\ id[1] \notin C)
  <1>1. /\ Settle(tens)
        /\ lost' = [x \in DOMAIN lost |-> IF x[1] = d /\ x[3] \in E THEN [y \in Slots |-> 0] ELSE lost[x]]
        /\ wonly' = wonly \cup ({d} \X E)
        /\ UNCHANGED <<sess, dep, hconn, proc, shot, limits, outsideLimits, res, ts, task, rs, room>>
    BY DEF KeepWeights
  <1>2. /\ TenType' /\ StoType' /\ TensorInv'
        /\ \A d0 \in Deployments, g \in Gpus :
              /\ StoragesOf(d0, g)' \subseteq StoragesOf(d0, g)
              /\ \A s \in StoragesOf(d0, g)' : sto'[s].size = sto[s].size
    <2>1. ten' = [id \in Ids |-> ten'[id]]
      BY <1>1 DEF Settle, Drop
    <2>2. sto' = [s \in Storages |-> IF sto[s].on /\ (sto[s].st # "retained" \/ \E id \in Ids : ten'[id].on /\ ten'[id].sto = s) THEN sto[s] ELSE NoStorage]
      BY <1>1 DEF Settle
    <2>3. \A id \in Ids :
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r \in ret1 : r[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
      <3> SUFFICES ASSUME NEW id \in Ids PROVE
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r \in ret1 : r[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
        OBVIOUS
      <3> DEFINE kept == {r \in ten[id].ret : ~(r[1] = d /\ r[3] \in E /\ ten[id].acc = "x" /\ id[1] \notin C)}
      <3>1. ten'[id] = IF ~Exists(id) THEN NoTensor
                       ELSE IF kept = {} THEN NoTensor ELSE [ten[id] EXCEPT !.ret = kept]
        BY <1>1 DEF Settle, Drop
      <3>2. CASE ~Exists(id) \/ kept = {}
        BY <3>1, <3>2
      <3>3. CASE Exists(id) /\ kept # {}
        <4>1. kept \in SUBSET (Deployments \X Scopes \X Epochs)
          BY <1>0 DEF TypeInv, TenType, TenRec
        <4>2. \A r \in kept : r[1] = ten[id].pub[1]
          BY <1>0, <3>3 DEF TensorInv, Exists
        <4> QED
          BY <3>1, <3>3, <4>1, <4>2 DEF Exists
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, SettleSameDep DEF TypeInv
  <1>3. TypeInv'
    <2>1. LostType'
      BY <1>0, <1>1 DEF TypeInv, LostType
    <2>2. WonlyType'
      BY <1>0, <1>1 DEF TypeInv, WonlyType
    <2> QED
      BY <1>0, <1>1, <1>2, <2>1, <2>2 DEF TypeInv, DepType, HconnType, ProcType, ShotType,
                                          LimitsType, ResType, SessType, TsType, TaskType, RsType
  <1>4. QuotaBound' /\ DeviceInv' /\ OutsideInv'
    <2>1. \A k \in Deployments \X Scopes \X Epochs, x \in Slots : lost'[k][x] <= lost[k][x]
      <3> SUFFICES ASSUME NEW k \in Deployments \X Scopes \X Epochs, NEW x \in Slots
                   PROVE  lost'[k][x] <= lost[k][x]
        OBVIOUS
      <3>1. lost[k][x] \in Nat /\ (lost'[k][x] = 0 \/ lost'[k][x] = lost[k][x])
        BY <1>0, <1>1 DEF TypeInv, LostType
      <3> QED
        BY <3>1
    <2>2. \A d0 \in Deployments, s \in Scopes, e0 \in Epochs, x \in Slots :
            WorkerRes(d0, s, e0, x, res, lost)' <= WorkerRes(d0, s, e0, x, res, lost)
      BY <1>0, <1>3, <1>1, <2>1, WorkerResDrop
    <2>3. \A d0 \in Deployments, g \in Gpus :
            /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
            /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
            /\ OutsideUsage(d0, g)' <= OutsideUsage(d0, g)
      <3> SUFFICES ASSUME NEW d0 \in Deployments, NEW g \in Gpus
                   PROVE  /\ Usage(d0, g)' <= Usage(d0, g) /\ Stated(d0, g, limits') \subseteq Stated(d0, g, limits)
                          /\ DeviceShare(d0, g, res, lost)' <= DeviceShare(d0, g, res, lost)
                          /\ OutsideUsage(d0, g)' <= OutsideUsage(d0, g)
        OBVIOUS
      <3>1. \A s \in Scopes, e0 \in Epochs, i \in Items :
              WorkerRes(d0, s, e0, <<g, i>>, res, lost)' <= WorkerRes(d0, s, e0, <<g, i>>, res, lost)
        BY <2>2 DEF Slots
      <3>2. \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
        BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
      <3>3. \A s \in StoragesOf(d0, g)' : sto'[s].size <= sto[s].size
        <4> SUFFICES ASSUME NEW s \in StoragesOf(d0, g)' PROVE sto'[s].size <= sto[s].size
          OBVIOUS
        <4>1. s \in Storages /\ sto[s].size \in Nat
          BY <1>0 DEF TypeInv, StoType, StoRec, StoragesOf
        <4>2. sto'[s].size = sto[s].size
          BY <1>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <1>3, <1>1, <1>2, <3>1, <3>2, <3>3, UsageLe
    <2>19. NoLostOutside'
      BY <1>0, <1>1 DEF IndInv, CoreInv, OutsideInv, NoLostOutside, TypeInv, LostType, Slots
    <2>20. \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
      BY <1>0, <1>1 DEF TypeInv, TsType, TsRec, Slots
    <2>21. OutsideInv'
      BY <1>0, <1>3, <1>1, <2>19, <2>3, OutsideMonotone DEF IndInv, CoreInv
    <2> QED
      BY <1>0, <1>3, <2>3, <2>20, <2>21, <1>1, BoundsMonotone DEF IndInv, CoreInv
  <1>5. ProcInv' /\ TaskInv' /\ ReservedLive'
    BY <1>1, ProcKept, TaskKept, ReservedKept DEF IndInv, CoreInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
(* DepInv preservation for the five head actions that modify `dep`.         *)
THEOREM DepHeadDisconnect ==
  ASSUME IndInv, NEW h \in Heads, HeadDisconnect(h)
  PROVE  DepInv'
  <1> DEFINE d == HeadOf[h]
  <1>1. d \in Deployments /\ dep \in [Deployments -> DepRec] /\ dep[d] \in DepRec
    BY DEF IndInv, CoreInv, TypeInv, DepType
  <1>2. dep' = [dep EXCEPT ![d].head = IF @ = h THEN None ELSE @]
    BY DEF HeadDisconnect
  <1> QED
    BY <1>1, <1>2 DEF IndInv, DepInv, DepRec

THEOREM DepHeadMove ==
  ASSUME IndInv, NEW h \in Heads, NEW t \in Heads, HeadMove(h, t)
  PROVE  DepInv'
  <1> DEFINE d == HeadOf[h]
  <1>1. d \in Deployments /\ dep \in [Deployments -> DepRec] /\ dep[d] \in DepRec
    BY DEF IndInv, CoreInv, TypeInv, DepType
  <1>2. dep' = [dep EXCEPT ![d].head = t]
    BY DEF HeadMove
  <1> QED
    BY <1>1, <1>2 DEF IndInv, DepInv, DepRec

THEOREM DepClaim ==
  ASSUME IndInv, NEW h \in Heads, NEW cl \in Claimants, NEW S \in SUBSET Scopes,
         NEW e \in Epochs, NEW R \in SUBSET Epochs, Claim(h, cl, S, e, R)
  PROVE  DepInv'
  <1> DEFINE d == HeadOf[h]
             held == dep[d].head = h
             trial == dep[d].epochs \ dep[d].pub
             retired == R \cup (IF held THEN {} ELSE trial \ {e})
             epochs1 == ((IF held THEN dep[d].epochs ELSE {}) \cup {e}) \ retired
             named0 == IF held THEN dep[d].named ELSE [x \in Epochs |-> [c \in Claimants |-> {}]]
             named1 == [x \in Epochs |-> IF x = e THEN [named0[x] EXCEPT ![cl] = S]
                                         ELSE IF x \in epochs1 THEN named0[x]
                                         ELSE [c \in Claimants |-> {}]]
             claim1 == IF held THEN dep[d].claim ELSE dep[d].claim + 1
  <1>1. d \in Deployments /\ dep \in [Deployments -> DepRec] /\ dep[d] \in DepRec
    BY DEF IndInv, CoreInv, TypeInv, DepType
  <1>2. /\ ~held \/ e \notin dep[d].disc
        /\ dep' = [dep EXCEPT ![d] = [claim |-> claim1, head |-> h, epochs |-> epochs1,
                                      pub |-> (IF held THEN dep[d].pub ELSE {}) \cap epochs1,
                                      disc |-> IF held THEN dep[d].disc \cup (trial \cap retired) ELSE {},
                                      named |-> named1]]
    BY DesignOff DEF Claim
  <1> SUFFICES ASSUME NEW d0 \in Deployments
               PROVE  dep'[d0].pub \subseteq dep'[d0].epochs /\ dep'[d0].epochs \cap dep'[d0].disc = {}
    BY DEF DepInv
  <1>3. CASE d0 # d
    BY <1>1, <1>2, <1>3 DEF IndInv, DepInv
  <1>4. CASE d0 = d
    <2>1. dep[d].epochs \cap dep[d].disc = {}
      BY <1>1 DEF IndInv, DepInv
    <2>2. dep'[d].epochs = epochs1
          /\ dep'[d].pub = (IF held THEN dep[d].pub ELSE {}) \cap epochs1
          /\ dep'[d].disc = IF held THEN dep[d].disc \cup (trial \cap retired) ELSE {}
      BY <1>1, <1>2
    <2> QED
      BY <1>2, <1>4, <2>1, <2>2
  <1> QED
    BY <1>3, <1>4

THEOREM DepUnclaim ==
  ASSUME IndInv, NEW h \in Heads, NEW e \in Epochs, NEW S \in SUBSET Scopes, Unclaim(h, e, S)
  PROVE  DepInv'
  <1> DEFINE d == HeadOf[h]
  <1>1. d \in Deployments /\ dep \in [Deployments -> DepRec] /\ dep[d] \in DepRec
    BY DEF IndInv, CoreInv, TypeInv, DepType
  <1>2. dep' = [dep EXCEPT ![d].named[e] = IF e \in dep[d].epochs THEN [c \in Claimants |-> @[c] \ S] ELSE @]
    BY DEF Unclaim
  <1> QED
    BY <1>1, <1>2 DEF IndInv, DepInv, DepRec

THEOREM DepPublish ==
  ASSUME IndInv, NEW h \in Heads, NEW E \in SUBSET Epochs, Publish(h, E)
  PROVE  DepInv'
  <1> DEFINE d == HeadOf[h]
  <1>1. d \in Deployments /\ dep \in [Deployments -> DepRec] /\ dep[d] \in DepRec
    BY DEF IndInv, CoreInv, TypeInv, DepType
  <1>2. /\ E \subseteq dep[d].epochs
        /\ dep' = [dep EXCEPT ![d].pub = @ \cup E, ![d].disc = @ \ E]
    BY DesignOff DEF Publish
  <1> SUFFICES ASSUME NEW d0 \in Deployments
               PROVE  dep'[d0].pub \subseteq dep'[d0].epochs /\ dep'[d0].epochs \cap dep'[d0].disc = {}
    BY DEF DepInv
  <1>3. CASE d0 # d
    BY <1>1, <1>2, <1>3 DEF IndInv, DepInv
  <1>4. CASE d0 = d
    BY <1>1, <1>2, <1>4 DEF IndInv, DepInv, DepRec
  <1> QED
    BY <1>3, <1>4
=============================================================================
