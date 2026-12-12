---------------------------- MODULE StorageStep ----------------------------
(***************************************************************************)
(* The assembly of the proof for DeviceStorage: the inductive step for     *)
(* every action of Next and for a stutter (CoreInv by StorageStep1 to      *)
(* StorageStep5 and the derivations' own steps, DeriveInv by               *)
(* StorageStep6), then                                                     *)
(*     Spec => []IndInv                                                    *)
(*     Spec => [](TypeOK /\ Safety)   (S1 QuotaBound, S2 OneWriter,        *)
(*                                     S3 ReservedLive, S4 TaskEnd,        *)
(*                                     S8 Layout, S9 DeriveHidden,         *)
(*                                     S10 DeviceBound)                    *)
(* The step properties (Scoped, SessionScoped, HandsOver, Retired,         *)
(* PriorityOrder) are StorageAction's.                                     *)
(***************************************************************************)
EXTENDS StorageStep1, StorageStep2, StorageStep3, StorageStep4, StorageStep6

USE Assumptions DEF Design, WellFormed

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  <1>1. UNCHANGED <<sess, dep, hconn, proc, shot, ten, sto, limits, outsideLimits, res, lost, wonly, ts, task, rs, room>>
    BY DEF vars
  <1> QED
    BY <1>1, TypeKept, ProcKept, TensorKept, TaskKept, ReservedKept, QuotaKept, DeviceKept, OutsideKept, DeriveKept, DepKept
    DEF IndInv, CoreInv

(* FreeStorage is a storage number when one is free.                        *)
LEMMA FreeStorageIn ==
  ASSUME \E s \in Storages : ~sto[s].on
  PROVE  FreeStorage \in Storages /\ ~sto[FreeStorage].on
  BY DEF FreeStorage

LEMMA StepHead ==
  ASSUME IndInv, NEW h \in Heads,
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
  PROVE  CoreInv'
  <1>1. CASE \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
             \/ \E t \in Heads : HeadMove(h, t)
             \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                   e \notin R /\ Claim(h, cl, S, e, R)
             \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
             \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
    BY <1>1, StepHeadConnect, StepHeadDisconnect, StepHeadMove, StepClaimWait, StepClaim,
       StepUnclaim, StepPublish, StepKeepWeights
  <1>2. CASE \E src \in Storages, l \in Locs :
               (\E s \in Storages : ~sto[s].on)
               /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
    <2>1. PICK src \in Storages, l \in Locs :
               (\E s \in Storages : ~sto[s].on)
               /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
      BY <1>2
    <2>2. FreeStorage \in Storages
      BY <2>1, FreeStorageIn
    <2>3. (IF l \in Gpus THEN None ELSE sto[src].loc) \in Locs \cup {None}
      BY DEF IndInv, CoreInv, TypeInv, StoType, StoRec
    <2> QED
      BY <2>1, <2>2, <2>3, StepMoveBegin
  <1>3. CASE \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
             \/ \E k \in Sessions : CloseSession(h, k)
    <2>1. dep[HeadOf[h]].claim \in Nat
      BY DEF IndInv, CoreInv, TypeInv, DepType, DepRec
    <2> QED
      BY <1>3, <2>1, StepSessions
  <1> QED
    BY <1>1, <1>2, <1>3

LEMMA StepProc ==
  ASSUME IndInv, NEW p \in Procs,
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
  PROVE  CoreInv'
  <1>1. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
             \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
             \/ ("fail" \in Env /\ ShootFail(p)) \/ ("prune" \in Env /\ Prune({p}, {}))
    BY <1>1, StepLaunch, StepConnect, StepDie, StepDisconnect, StepShootDone, StepKill, StepFenced,
       StepShootFail, StepPrune
  <1>2. CASE \E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b)
    BY <1>2, FreeStorageIn, StepAllocate
  <1>2b. CASE "batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
    <2>1. PICK l \in Locs, s1 \in Storages, s2 \in Storages, b1 \in Sizes, b2 \in Sizes :
            s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
      BY <1>2b
    <2> DEFINE B == [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]
    <2>2. DOMAIN B \in SUBSET Storages /\ \A s \in DOMAIN B : B[s] \in Nat
      OBVIOUS
    <2> QED
      BY <2>1, <2>2, StepAllocateBatch
  <1>3. CASE (\E K \in SUBSET Ids :
                \/ Retain(p, K) \/ GetWait(p, K)
                \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode))
             \/ (\E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I)))
             \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
             \/ (\E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                   Reserve(p, g, lim, {<<i, b>>}))
    BY <1>3, StepRetain, StepGetWait, StepGet, StepPromoteWait, StepPromote,
       StepReleaseWrite, StepReserve
  <1>4. CASE \E s \in Storages, C \in SUBSET Keys :
               sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
    <2>1. PICK s \in Storages, C \in SUBSET Keys :
               sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
      BY <1>4
    <2>2. sto[s].loc \in Locs
      BY <2>1 DEF IndInv, CoreInv, TensorInv
    <2>3. /\ {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C} \in SUBSET (Keys \X Locs \X Storages \X Nat \X Nat)
          /\ {s} \in SUBSET Storages
      BY <2>2
    <2> QED
      BY <2>1, <2>3, StepPut
  <1>5. CASE UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
               ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
    BY <1>5, DesignOff
  <1>6. CASE \E t \in Tasks :
               \/ Cancel(p, t)
               \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
               \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                     (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
    <2>1. PICK t \in Tasks :
               \/ Cancel(p, t)
               \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
               \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                     (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
      BY <1>6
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
    <2>4. CASE "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                 (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
      <3>1. PICK k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
              (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
        BY <2>4
      <3>2. FreeStorage \in Storages /\ R \in SUBSET Ids
        BY <3>1, FreeStorageIn DEF SourceSets
      <3> QED
        BY <3>1, <3>2, StepDerive DEF IndInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1> QED
    BY <1>1, <1>2, <1>2b, <1>3, <1>4, <1>5, <1>6

LEMMA DepInvStep ==
  ASSUME IndInv, [Next]_vars
  PROVE  DepInv'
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
    <2>2. CASE HeadDisconnect(h)
      BY <2>2, DepHeadDisconnect
    <2>12. CASE \E t \in Heads : HeadMove(h, t)
      BY <2>12, DepHeadMove
    <2>3. CASE \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                 e \notin R /\ Claim(h, cl, S, e, R)
      BY <2>3, DepClaim
    <2>4. CASE \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
      BY <2>4, DepUnclaim
    <2>5. CASE \E E \in SUBSET Epochs : E # {} /\ Publish(h, E)
      BY <2>5, DepPublish
    <2>6. CASE HeadConnect(h)
      BY <2>6, DepKept DEF IndInv, HeadConnect
    <2>7. CASE ClaimWait(h)
      BY <2>7, DepKept DEF IndInv, ClaimWait
    <2>8. CASE \E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {})
      BY <2>8, DepKept DEF IndInv, KeepWeights
    <2>9. CASE \E src \in Storages, l \in Locs :
                 (\E s \in Storages : ~sto[s].on)
                 /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
      BY <2>9, DepKept DEF IndInv, MoveBegin
    <2>10. CASE \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
      BY <2>10, DepKept DEF IndInv, OpenSession
    <2>11. CASE \E k \in Sessions : CloseSession(h, k)
      BY <2>11, DepKept DEF IndInv, CloseSession
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11, <2>12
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
    <2>2. CASE \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
      BY <2>2, DepKept DEF IndInv, Launch
    <2>3. CASE Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
      BY <2>3, DepKept DEF IndInv, Connect, Die, Disconnect, ShootDone, Kill, Fenced
    <2>4. CASE ("fail" \in Env /\ ShootFail(p)) \/ ("prune" \in Env /\ Prune({p}, {}))
      BY <2>4, DepKept DEF IndInv, ShootFail, Prune
    <2>5. CASE (\E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b))
               \/ ("batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]))
      BY <2>5, DepKept DEF IndInv, Allocate, AllocateBatch
    <2>6. CASE \E K \in SUBSET Ids : Retain(p, K) \/ GetWait(p, K)
               \/ (\E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode))
      BY <2>6, DepKept DEF IndInv, Retain, GetWait, Get
    <2>7. CASE \E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I))
      BY <2>7, DepKept DEF IndInv, PromoteWait, Promote
    <2>8. CASE (\E s \in Storages, C \in SUBSET Keys :
                  sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s}))
               \/ (UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                  ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {}))
      BY <2>8, DepKept DEF IndInv, Put
    <2>9. CASE \E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k})
      BY <2>9, DepKept DEF IndInv, ReleaseWrite
    <2>10. CASE \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                  Reserve(p, g, lim, {<<i, b>>})
      BY <2>10, DepKept DEF IndInv, Reserve
    <2>11. CASE \E t \in Tasks : Cancel(p, t)
      BY <2>11, DepKept DEF IndInv, Cancel
    <2>12. CASE \E t \in Tasks, src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
                  Submit(p, t, {src}, {dst}, prio, dl)
      BY <2>12, DepKept DEF IndInv, Submit
    <2>13. CASE \E t \in Tasks : "derive" \in Env
                /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                     (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
      BY <2>13, DepKept DEF IndInv, Derive
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11, <2>12, <2>13
  <1>3. CASE \E s \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s)
               \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
    BY <1>3, DepKept DEF IndInv, Unallocate, Allocated
  <1>3b. CASE "batch" \in Env /\ \E s1, s2 \in Storages :
               s1 < s2 /\
               ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                 \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
    BY <1>3b, DepKept DEF IndInv, UnallocateBatch, AllocatedBatch
  <1>4. CASE \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
    BY <1>4, DepKept DEF IndInv, Relocate
  <1>5. CASE \E k \in Sessions : SessionEnd(k)
    BY <1>5, DepKept DEF IndInv, SessionEnd
  <1>6. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
    BY <1>6, DepKept DEF IndInv, TsStart, TsDie, TsClose, TsReap, TsSettle
  <1>7. CASE \E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>})
    BY <1>7, DepKept DEF IndInv, TsReserve
  <1>8. CASE \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
    BY <1>8, DepKept DEF IndInv, StartChunk, EndChunk, TsReport, Expire
  <1>9. CASE BeginRestart \/ Agree \/ GiveUp \/ Handover
    BY <1>9, DepKept DEF IndInv, BeginRestart, Agree, GiveUp, Handover, carried
  <1>10. CASE UNCHANGED vars
    BY <1>10, DepKept DEF IndInv, vars
  <1>11. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    BY <1>11, DepKept DEF IndInv, DeriveEnd
  <1>12. CASE \E g \in Gpus, b \in DeviceRooms : Calibrate(g, b)
    BY <1>12, DepKept DEF IndInv, Calibrate
  <1>13. CASE OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b)
    BY <1>13, DepKept DEF IndInv, SetOutsideLimit
  <1> QED
    BY <1>1, <1>2, <1>3, <1>3b, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF Next

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE CoreInv'
    BY DeriveInvStep, DepInvStep DEF IndInv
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
    BY <1>1, StepHead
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
    BY <1>2, StepProc
  <1>3. CASE \E s \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s)
               \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
    BY <1>3, StepUnallocate, StepAllocated
  <1>3b. CASE "batch" \in Env /\ \E s1, s2 \in Storages :
               s1 < s2 /\
               ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                 \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
    <2>1. PICK s1 \in Storages, s2 \in Storages :
            s1 < s2 /\
            ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
              \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
      BY <1>3b
    <2>2. CASE UnallocateBatch({s1, s2})
      <3>1. {s1, s2} \in SUBSET Storages
        OBVIOUS
      <3> QED
        BY <2>2, <3>1, StepUnallocateBatch
    <2>3. CASE \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
      <3>1. PICK b1 \in Sizes, b2 \in Sizes :
              AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
        BY <2>3
      <3> DEFINE B == [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]
      <3>2. DOMAIN B \in SUBSET Storages /\ \A s \in DOMAIN B : B[s] \in Nat
        OBVIOUS
      <3> QED
        BY <3>1, <3>2, StepAllocatedBatch
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>4. CASE \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
    BY <1>4, StepRelocate
  <1>5. CASE \E k \in Sessions : SessionEnd(k)
    BY <1>5, StepSessions
  <1>6. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
    BY <1>6, StepTsStart, StepTsDie, StepTsClose, StepTsReap, StepTsSettle
  <1>7. CASE \E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>})
    BY <1>7, StepTsReserve
  <1>8. CASE \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
    BY <1>8, StepStartChunk, StepEndChunk, StepTsReport, StepExpire
  <1>9. CASE BeginRestart \/ Agree \/ GiveUp \/ Handover
    BY <1>9, StepRestartControl, StepHandover
  <1>10. CASE UNCHANGED vars
    BY <1>10, Stutter DEF IndInv
  <1>11. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    BY <1>11, StepDeriveEnd DEF IndInv
  <1>12. CASE \E g \in Gpus, b \in DeviceRooms : Calibrate(g, b)
    BY <1>12, StepCalibrate
  <1>13. CASE OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b)
    BY <1>13, StepSetOutsideLimit
  <1> QED
    BY <1>1, <1>2, <1>3, <1>3b, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF Next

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

THEOREM SafeDevice == Spec => []DeviceBound
  <1>1. (TypeOK /\ Safety) => DeviceBound
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeOutsideBound == Spec => []OutsideBound
  <1>1. (TypeOK /\ Safety) => OutsideBound
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeNoLostOutside == Spec => []NoLostOutside
  <1>1. (TypeOK /\ Safety) => NoLostOutside
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeOneWriter == Spec => []OneWriter
  <1>1. (TypeOK /\ Safety) => OneWriter
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafePublishedReadable == Spec => []PublishedReadable
  <1>1. (TypeOK /\ Safety) => PublishedReadable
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

THEOREM SafeLayout == Spec => []Layout
  <1>1. (TypeOK /\ Safety) => Layout
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL

THEOREM SafeDeriveHidden == Spec => []DeriveHidden
  <1>1. (TypeOK /\ Safety) => DeriveHidden
    BY DEF Safety
  <1> QED
    BY <1>1, Safe, PTL
=============================================================================
