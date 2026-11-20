---------------------------- MODULE StorageStep ----------------------------
(***************************************************************************)
(* The assembly of the proof for DeviceStorage: the inductive step for     *)
(* every action of Next and for a stutter, then                            *)
(*     Spec => []IndInv                                                    *)
(*     Spec => [](TypeOK /\ Safety)   (S1 QuotaBound, S2 OneWriter,        *)
(*                                     S3 ReservedLive, S4 TaskEnd)        *)
(*     Spec => Scoped                 (S2)                                 *)
(*     Spec => HandsOver              (S3)                                 *)
(*     Spec => Retired                (S5)                                 *)
(*     Spec => PriorityOrder          (S6)                                 *)
(***************************************************************************)
EXTENDS StorageStep1, StorageStep2, StorageStep3, StorageStep4, StorageAction

USE Assumptions DEF Design, WellFormed

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  <1>1. UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, ts, task, rs>>
    BY DEF vars
  <1> QED
    BY <1>1, TypeKept, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept DEF IndInv

LOCAL LEMMA StepProc ==
  ASSUME IndInv, NEW p \in Procs,
         \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
         \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p)
         \/ \E K \in SUBSET Ids :
               \/ Retain(p, K) \/ GetWait(p, K)
               \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
         \/ \E k \in Keys, l \in Locs, size \in Sizes :
               (\E s \in Storages : ~sto[s].on) /\ Put(p, {<<k, FreeStorage>>}, {<<FreeStorage, l, size>>})
         \/ \E id \in Ids : PromoteWait(p, id) \/ Promote(p, id)
         \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
         \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
               Reserve(p, g, lim, {<<i, b>>})
         \/ \E t \in Tasks :
               \/ Cancel(p, t)
               \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
  PROVE  IndInv'
  <1>1. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
             \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p)
    BY <1>1, StepLaunch, StepConnect, StepDie, StepDisconnect, StepShootDone, StepKill
  <1>2. CASE (\E K \in SUBSET Ids :
                \/ Retain(p, K) \/ GetWait(p, K)
                \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode))
             \/ (\E k \in Keys, l \in Locs, size \in Sizes :
                   (\E s \in Storages : ~sto[s].on) /\ Put(p, {<<k, FreeStorage>>}, {<<FreeStorage, l, size>>}))
             \/ (\E id \in Ids : PromoteWait(p, id) \/ Promote(p, id))
             \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
             \/ (\E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                   Reserve(p, g, lim, {<<i, b>>}))
    BY <1>2, StepRetain, StepGetWait, StepGet, StepPut, StepPromoteWait, StepPromote,
       StepReleaseWrite, StepReserve
  <1>3. CASE \E t \in Tasks :
               \/ Cancel(p, t)
               \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
    <2>1. PICK t \in Tasks :
               \/ Cancel(p, t)
               \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
      BY <1>3
    <2>2. CASE Cancel(p, t)
      BY <2>2, StepCancel
    <2>3. CASE \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
      <3>1. PICK src \in Ids, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
              Submit(p, t, {src}, {dst}, prio, dl)
        BY <2>3
      <3>2. {src} \in SUBSET Ids /\ {dst} \in SUBSET Ids
        OBVIOUS
      <3> QED
        BY <3>1, <3>2, StepSubmit
    <2> QED
      BY <2>1, <2>2, <2>3
  <1> QED
    BY <1>1, <1>2, <1>3

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE \E h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
    BY <1>1, StepHeadConnect, StepHeadDisconnect, StepClaimWait, StepClaim,
       StepUnclaim, StepPublish, StepKeepWeights
  <1>2. CASE \E p \in Procs :
               \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
               \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p)
               \/ \E K \in SUBSET Ids :
                     \/ Retain(p, K) \/ GetWait(p, K)
                     \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
               \/ \E k \in Keys, l \in Locs, size \in Sizes :
                     (\E s \in Storages : ~sto[s].on) /\ Put(p, {<<k, FreeStorage>>}, {<<FreeStorage, l, size>>})
               \/ \E id \in Ids : PromoteWait(p, id) \/ Promote(p, id)
               \/ \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
               \/ \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>})
               \/ \E t \in Tasks :
                     \/ Cancel(p, t)
                     \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
    BY <1>2, StepProc
  <1>3. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
    BY <1>3, StepTsStart, StepTsDie, StepTsClose, StepTsReap, StepTsSettle
  <1>4. CASE \E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>})
    BY <1>4, StepTsReserve
  <1>5. CASE \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
    BY <1>5, StepStartChunk, StepEndChunk, StepTsReport, StepExpire
  <1>6. CASE BeginRestart \/ Agree \/ GiveUp \/ Handover
    BY <1>6, StepRestartControl, StepHandover
  <1>7. CASE UNCHANGED vars
    BY <1>7, Stutter
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

-----------------------------------------------------------------------------
THEOREM Invariant == Spec => []IndInv
  <1>1. Init => IndInv
    BY InitInv
  <1>2. IndInv /\ [Next]_vars => IndInv'
    BY Step
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

THEOREM Safe == Spec => [](TypeOK /\ Safety)
  <1>1. IndInv => TypeOK /\ Safety
    BY InvSafe
  <1> QED
    BY <1>1, Invariant, PTL

THEOREM SafeQuota == Spec => []QuotaBound
  <1>1. (TypeOK /\ Safety) => QuotaBound
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeOneWriter == Spec => []OneWriter
  <1>1. (TypeOK /\ Safety) => OneWriter
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeReservedLive == Spec => []ReservedLive
  <1>1. (TypeOK /\ Safety) => ReservedLive
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeTaskEnd == Spec => []TaskEnd
  <1>1. (TypeOK /\ Safety) => TaskEnd
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeScoped == Spec => Scoped
  <1>1. IndInv /\ [Next]_vars => [ScopedStep]_vars
    BY StepScoped
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, Scoped

THEOREM SafeHandsOver == Spec => HandsOver
  <1>1. [Next]_vars => [Handover => UNCHANGED carried]_vars
    BY StepHandsOver
  <1> QED
    BY <1>1, PTL DEF Spec, HandsOver

THEOREM SafeRetired == Spec => Retired
  <1>1. IndInv /\ [Next]_vars => [RetiredStep]_vars
    BY StepRetired
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, Retired

THEOREM SafePriority == Spec => PriorityOrder
  <1>1. IndInv /\ [Next]_vars => [PriorityStep]_vars
    BY StepPriority
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, PriorityOrder
=============================================================================
