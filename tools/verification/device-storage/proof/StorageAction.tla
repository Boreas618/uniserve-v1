---------------------------- MODULE StorageAction ----------------------------
(***************************************************************************)
(* The properties of steps of DeviceStorage, proved for every step of      *)
(* [Next]_vars case by case: S2 Scoped and SessionScoped, S3 HandsOver,    *)
(* S5 Retired, S6 PriorityOrder and S9 DeriveComplete. Each rests on      *)
(* IndInv (StorageStep);                                                    *)
(* Scoped rests also on SharedInv, inductive beside IndInv: a read-only    *)
(* tensor has no writer and no standby, so a relocation that carries a     *)
(* copy to its target, with the copy's writer and standbys, grants no      *)
(* writer and no standby. Then                                             *)
(*     Spec => []SharedInv                                                 *)
(*     Spec => Scoped, SessionScoped, HandsOver, Retired, PriorityOrder,   *)
(*             DeriveComplete                                              *)
(***************************************************************************)
EXTENDS StorageStep

USE Assumptions DEF Design, WellFormed

(* A read-only tensor is held in shared mode alone: no process writes it or *)
(* stands by to write it (the shared and exclusive lock modes, Gray, Lorie, *)
(* Putzolu and Traiger 1976).                                               *)
SharedInv ==
    \A id \in Ids : (ten[id].on /\ ten[id].acc = "ro") => ten[id].writer = None /\ ten[id].standby = {}

-----------------------------------------------------------------------------
(* S3 HandsOver: Handover changes nothing in carried.                       *)
THEOREM StepHandsOver == [Next]_vars => [Handover => UNCHANGED carried]_vars
  BY DEF Handover, vars, carried

-----------------------------------------------------------------------------
(* S6 PriorityOrder: only StartChunk sets task[t].inflight to TRUE, and it  *)
(* requires a priority at least that of every queued task.                  *)
THEOREM StepPriority ==
  ASSUME IndInv, [Next]_vars
  PROVE  [PriorityStep]_vars
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  (* A step that puts no chunk in flight keeps the order. *)
  <1>1. (\A t \in Tasks : task'[t].inflight => task[t].inflight) => PriorityStep
    BY DEF PriorityStep
  <1>2. CASE UNCHANGED vars
    BY <1>2
  <1>3. CASE \E h \in Heads :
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
      BY <1>3
    <2>2. CASE HeadDisconnect(h)
      <3>1. \A t \in Tasks : task'[t].inflight = task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight = task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <2>2, <4>1 DEF HeadDisconnect, TaskRec
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE HeadConnect(h) \/ ClaimWait(h) \/ (\E t \in Heads : HeadMove(h, t))
               \/ (\E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R))
               \/ (\E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S))
               \/ (\E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {})))
      <3>1. UNCHANGED task
        BY <2>3 DEF HeadConnect, ClaimWait, HeadMove, Claim, Unclaim, Publish, KeepWeights
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE \/ \E src \in Storages, l \in Locs :
                     (\E s \in Storages : ~sto[s].on)
                     /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
               \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
               \/ \E k \in Sessions : CloseSession(h, k)
      <3>1. UNCHANGED task
        BY <2>4 DEF MoveBegin, OpenSession, CloseSession
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>4. CASE \E p \in Procs :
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
      BY <1>4
    <2>2. CASE Disconnect(p)
               \/ \E t \in Tasks :
                     \/ Cancel(p, t)
                     \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
                     \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                           (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
      <3>1. \A t \in Tasks : task'[t].inflight => task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight => task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <1>0, <2>2, <4>1 DEF Disconnect, Cancel, Submit, Derive, TypeInv, TaskType, TaskRec
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
               \/ Connect(p) \/ Die(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ ("fail" \in Env /\ ShootFail(p))
               \/ ("prune" \in Env /\ Prune({p}, {}))
               \/ (\E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b))
               \/ ("batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]))
      <3>1. UNCHANGED task
        BY <2>3 DEF Launch, Connect, Die, ShootDone, Kill, Fenced, ShootFail, Prune, Allocate, AllocateBatch
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE (\E K \in SUBSET Ids :
                  \/ Retain(p, K) \/ GetWait(p, K)
                  \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode))
               \/ (\E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I)))
               \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
               \/ (\E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>}))
      <3>1. UNCHANGED task
        BY <2>4 DEF Retain, GetWait, Get, PromoteWait, Promote, ReleaseWrite, Reserve
      <3> QED
        BY <1>1, <3>1
    <2>5. CASE \/ \E s \in Storages, C \in SUBSET Keys :
                     sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
               \/ UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                     ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
      <3>1. UNCHANGED task
        BY <2>5 DEF Put
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>5. CASE (\E s \in Storages :
                  \/ "unallocate" \in Env /\ Unallocate(s)
                  \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b))
             \/ ("batch" \in Env /\ \E s1, s2 \in Storages :
                  s1 < s2 /\
                  ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                    \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) ))
    <2>1. UNCHANGED task
      BY <1>5 DEF Unallocate, Allocated, UnallocateBatch, AllocatedBatch
    <2> QED
      BY <1>1, <2>1
  <1>6. CASE (\E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)) \/ (\E k \in Sessions : SessionEnd(k))
    <2>1. UNCHANGED task
      BY <1>6 DEF Relocate, SessionEnd
    <2> QED
      BY <1>1, <2>1
  <1>7. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
             \/ (\E g \in Gpus, b \in DeviceRooms : Calibrate(g, b))
             \/ (OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b))
    <2>1. CASE TsDie \/ TsClose \/ TsReap \/ TsSettle \/ Handover
      <3>1. \A t \in Tasks : task'[t].inflight => task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight => task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <2>1, <4>1 DEF TsDie, TsClose, TsReap, TsSettle, Handover, TaskRec
      <3> QED
        BY <1>1, <3>1
    <2>2. CASE ~(TsDie \/ TsClose \/ TsReap \/ TsSettle \/ Handover)
      <3>1. UNCHANGED task
        BY <1>7, <2>2 DEF TsStart, TsReserve, BeginRestart, Agree, GiveUp, Calibrate, SetOutsideLimit
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2
  <1>8. CASE \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
    <2>1. PICK t0 \in Tasks : StartChunk(t0) \/ EndChunk(t0) \/ TsReport(t0) \/ Expire(t0)
      BY <1>8
    <2>2. CASE StartChunk(t0)
      <3>1. /\ \A u \in Tasks : Queued(u) => task[u].prio <= task[t0].prio
            /\ \A t \in Tasks : t # t0 => task'[t].inflight = task[t].inflight
        BY <1>0, <2>2, DesignOff DEF StartChunk, TypeInv, TaskType
      <3> QED
        BY <3>1 DEF PriorityStep
    <2>3. CASE EndChunk(t0) \/ TsReport(t0) \/ Expire(t0)
      <3>1. \A t \in Tasks : task'[t].inflight => task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight => task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <1>0, <2>3, <4>1 DEF EndChunk, TsReport, Expire, TypeInv, TaskType, TaskRec
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>9. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    <2>1. \A t \in Tasks : task'[t].inflight => task[t].inflight
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight => task[t].inflight
        OBVIOUS
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>0, <1>9, <3>1 DEF DeriveEnd, TypeInv, TaskType, TaskRec
    <2> QED
      BY <1>1, <2>1
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF Next

-----------------------------------------------------------------------------
(* S5 Retired: only Claim takes an epoch out of dep[d].epochs, and it drops *)
(* every retainer of every epoch it retires.                                *)
THEOREM StepRetired ==
  ASSUME IndInv, [Next]_vars
  PROVE  [RetiredStep]_vars
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  (* A step that keeps every deployment's epochs retires none. *)
  <1>1. (\A d \in Deployments : dep'[d].epochs = dep[d].epochs) => RetiredStep
    BY DEF RetiredStep
  <1>2. CASE UNCHANGED vars
    BY <1>2
  <1>3. CASE \E h \in Heads :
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
      BY <1>3
    <2>2. CASE \E cl \in Claimants, S \in SUBSET Scopes, e0 \in Epochs, R \in SUBSET Epochs :
                 e0 \notin R /\ Claim(h, cl, S, e0, R)
      <3>1. PICK cl \in Claimants, S \in SUBSET Scopes, e0 \in Epochs, R \in SUBSET Epochs :
              e0 \notin R /\ Claim(h, cl, S, e0, R)
        BY <2>2
      <3> DEFINE d0 == HeadOf[h]
                 held == dep[d0].head = h
                 trial == dep[d0].epochs \ dep[d0].pub
                 retired == R \cup (IF held THEN {} ELSE trial \ {e0})
                 epochs1 == ((IF held THEN dep[d0].epochs ELSE {}) \cup {e0}) \ retired
                 named0 == IF held THEN dep[d0].named ELSE [x \in Epochs |-> [c \in Claimants |-> {}]]
                 named1 == [x \in Epochs |-> IF x = e0 THEN [named0[x] EXCEPT ![cl] = S]
                                             ELSE IF x \in epochs1 THEN named0[x]
                                             ELSE [c \in Claimants |-> {}]]
                 named == Named(e0, named1)
                 claim1 == IF held THEN dep[d0].claim ELSE dep[d0].claim + 1
      <3>2. /\ dep' = [dep EXCEPT ![d0] = [claim |-> claim1, head |-> h, epochs |-> epochs1,
                                           pub |-> (IF held THEN dep[d0].pub ELSE {}) \cap epochs1,
                                           disc |-> IF held THEN dep[d0].disc \cup (trial \cap retired) ELSE {},
                                           named |-> named1]]
            /\ ten' = Drop(LAMBDA id, r : r[1] = d0 /\ (r[3] \in retired \/ (r[3] = e0 /\ r[2] \notin named)))
        BY <3>1 DEF Claim, Settle
      <3>3. SUFFICES ASSUME NEW d \in Deployments, NEW e \in Epochs,
                            e \in dep[d].epochs, e \notin dep'[d].epochs,
                            dep'[d].claim = dep[d].claim \/ e \notin dep[d].pub,
                            NEW id \in Ids, ten'[id].on, NEW r \in ten'[id].ret
                     PROVE  ~(r[1] = d /\ r[3] = e)
        BY DEF RetiredStep
      <3>4. d = d0
        BY <1>0, <3>2, <3>3 DEF TypeInv, DepType
      <3>5. dep'[d0].epochs = epochs1 /\ dep'[d0].claim = claim1 /\ dep[d0].claim \in Nat
        BY <1>0, <3>2 DEF TypeInv, DepType, DepRec
      <3>6. e \in retired
        <4>1. CASE held
          BY <3>3, <3>4, <3>5, <4>1
        <4>2. CASE ~held
          <5>1. claim1 # dep[d0].claim
            BY <3>5, <4>2
          <5>2. e \notin dep[d0].pub /\ e \in trial
            BY <3>3, <3>4, <3>5, <5>1
          <5>3. CASE e = e0
            BY <3>3, <3>4, <3>5, <4>2, <5>3
          <5>4. CASE e # e0
            BY <4>2, <5>2, <5>4
          <5> QED
            BY <5>3, <5>4
        <4> QED
          BY <4>1, <4>2
      <3>7. ~(r[1] = d0 /\ r[3] \in retired)
        <4>1. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4> QED
          BY <3>2, <3>3, <4>1 DEF Drop, NoTensor, TenRec
      <3> QED
        BY <3>4, <3>6, <3>7
    <2>3. CASE HeadDisconnect(h) \/ (\E t \in Heads : HeadMove(h, t))
               \/ (\E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S))
               \/ (\E E \in SUBSET Epochs : E # {} /\ Publish(h, E))
      <3>1. \A d \in Deployments : dep'[d].epochs = dep[d].epochs
        <4> SUFFICES ASSUME NEW d \in Deployments PROVE dep'[d].epochs = dep[d].epochs
          OBVIOUS
        <4>1. dep[d] \in DepRec
          BY <1>0 DEF TypeInv, DepType
        <4> QED
          BY <1>0, <2>3, <4>1 DEF HeadDisconnect, HeadMove, Unclaim, Publish, TypeInv, DepType, DepRec
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE HeadConnect(h) \/ ClaimWait(h) \/ (\E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {}))
      <3>1. UNCHANGED dep
        BY <2>4 DEF HeadConnect, ClaimWait, KeepWeights
      <3> QED
        BY <1>1, <3>1
    <2>5. CASE \/ \E src \in Storages, l \in Locs :
                     (\E s \in Storages : ~sto[s].on)
                     /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
               \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
               \/ \E k \in Sessions : CloseSession(h, k)
      <3>1. UNCHANGED dep
        BY <2>5 DEF MoveBegin, OpenSession, CloseSession
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>4. CASE \E p \in Procs :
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
      BY <1>4
    <2>2. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
               \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ ("fail" \in Env /\ ShootFail(p))
               \/ ("prune" \in Env /\ Prune({p}, {}))
               \/ (\E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b))
               \/ ("batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]))
      <3>1. UNCHANGED dep
        BY <2>2 DEF Launch, Connect, Die, Disconnect, ShootDone, Kill, Fenced, ShootFail, Prune, Allocate, AllocateBatch
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE (\E K \in SUBSET Ids :
                  \/ Retain(p, K) \/ GetWait(p, K)
                  \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode))
               \/ (\E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I)))
               \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
               \/ (\E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>}))
               \/ (\E t \in Tasks :
                     \/ Cancel(p, t)
                     \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
                     \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                           (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio))
      <3>1. UNCHANGED dep
        BY <2>3 DEF Retain, GetWait, Get, PromoteWait, Promote, ReleaseWrite, Reserve, Cancel, Submit, Derive
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE \/ \E s \in Storages, C \in SUBSET Keys :
                     sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
               \/ UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                     ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
      <3>1. UNCHANGED dep
        BY <2>4 DEF Put
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>5. CASE \/ \E s \in Storages :
                  \/ "unallocate" \in Env /\ Unallocate(s)
                  \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
             \/ "batch" \in Env /\ \E s1, s2 \in Storages :
                  s1 < s2 /\
                  ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                    \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
             \/ \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
             \/ \E k \in Sessions : SessionEnd(k)
    <2>1. UNCHANGED dep
      BY <1>5 DEF Unallocate, Allocated, UnallocateBatch, AllocatedBatch, Relocate, SessionEnd
    <2> QED
      BY <1>1, <2>1
  <1>6. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
             \/ (\E g \in Gpus, b \in DeviceRooms : Calibrate(g, b))
             \/ (OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b))
    <2>1. UNCHANGED dep
      BY <1>6 DEF TsStart, TsDie, TsClose, TsReap, TsSettle, TsReserve,
                  StartChunk, EndChunk, TsReport, Expire, BeginRestart, Agree, GiveUp, Handover, Calibrate, SetOutsideLimit, carried
    <2> QED
      BY <1>1, <2>1
  <1>7. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    <2>1. UNCHANGED dep
      BY <1>7 DEF DeriveEnd
    <2> QED
      BY <1>1, <2>1
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

-----------------------------------------------------------------------------
(* S2 SessionScoped: only OpenSession opens a session, and the design's     *)
(* guard opens it for a connected head of its deployment stating the        *)
(* current claim, of an epoch the deployment holds.                         *)
THEOREM StepSessionScoped ==
  ASSUME IndInv, [Next]_vars
  PROVE  [SessionStep]_vars
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  (* A step that opens no session keeps the property. *)
  <1>1. (\A k \in Sessions : sess'[k].on => sess[k].on) => SessionStep
    BY DEF SessionStep
  <1>2. CASE UNCHANGED vars
    BY <1>2
  <1>3. CASE \E h \in Heads :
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
      BY <1>3
    <2>2. CASE \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
      <3>1. PICK e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
        BY <2>2
      <3> DEFINE k0 == <<HeadOf[h], e, g>>
      <3>2. k0 \in Sessions
        BY DEF Sessions
      <3>3. /\ hconn[h]
            /\ c > 0 /\ c = dep[HeadOf[h]].claim /\ e \in dep[HeadOf[h]].epochs
            /\ sess'[k0] = [on |-> TRUE, opener |-> h, closing |-> FALSE, c |-> c]
            /\ \A k \in Sessions : k # k0 => sess'[k] = sess[k]
        BY <1>0, <3>1, <3>2, DesignOff DEF OpenSession, TypeInv, SessType
      <3>4. SUFFICES ASSUME NEW k \in Sessions, ~sess[k].on, sess'[k].on
                     PROVE  LET o == sess'[k].opener IN
                            /\ hconn[o] /\ HeadOf[o] = k[1]
                            /\ sess'[k].c > 0 /\ sess'[k].c = dep[k[1]].claim
                            /\ k[2] \in dep[k[1]].epochs
        BY DEF SessionStep
      <3>5. k = k0
        BY <3>3, <3>4
      <3> QED
        BY <3>3, <3>5
    <2>3. CASE HeadDisconnect(h)
      <3>1. \A k \in Sessions : sess'[k].on => sess[k].on
        <4> SUFFICES ASSUME NEW k \in Sessions, sess'[k].on PROVE sess[k].on
          OBVIOUS
        <4>1. sess[k] \in SessRec
          BY <1>0 DEF TypeInv, SessType
        <4> QED
          BY <2>3, <4>1 DEF HeadDisconnect, SessRec
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE \E k \in Sessions : CloseSession(h, k)
      <3>1. PICK k0 \in Sessions : CloseSession(h, k0)
        BY <2>4
      <3>2. \A k \in Sessions : sess'[k].on => sess[k].on
        <4> SUFFICES ASSUME NEW k \in Sessions, sess'[k].on PROVE sess[k].on
          OBVIOUS
        <4>1. sess[k] \in SessRec
          BY <1>0 DEF TypeInv, SessType
        <4> QED
          BY <1>0, <3>1, <4>1 DEF CloseSession, TypeInv, SessType, SessRec
      <3> QED
        BY <1>1, <3>2
    <2>5. CASE HeadConnect(h) \/ ClaimWait(h) \/ (\E t \in Heads : HeadMove(h, t))
               \/ (\E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R))
               \/ (\E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S))
               \/ (\E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {})))
               \/ (\E src \in Storages, l \in Locs :
                     (\E s \in Storages : ~sto[s].on)
                     /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>}))
      <3>1. UNCHANGED sess
        BY <2>5 DEF HeadConnect, ClaimWait, HeadMove, Claim, Unclaim, Publish, KeepWeights, MoveBegin
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>4. CASE \E p \in Procs :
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
      BY <1>4
    <2>2. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
               \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ ("fail" \in Env /\ ShootFail(p))
               \/ ("prune" \in Env /\ Prune({p}, {}))
               \/ (\E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b))
               \/ ("batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]))
      <3>1. UNCHANGED sess
        BY <2>2 DEF Launch, Connect, Die, Disconnect, ShootDone, Kill, Fenced, ShootFail, Prune, Allocate, AllocateBatch
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE (\E K \in SUBSET Ids :
                  \/ Retain(p, K) \/ GetWait(p, K)
                  \/ \E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode))
               \/ (\E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I)))
               \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
               \/ (\E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                     Reserve(p, g, lim, {<<i, b>>}))
               \/ (\E t \in Tasks :
                     \/ Cancel(p, t)
                     \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
                     \/ "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                           (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio))
      <3>1. UNCHANGED sess
        BY <2>3 DEF Retain, GetWait, Get, PromoteWait, Promote, ReleaseWrite, Reserve, Cancel, Submit, Derive
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE \/ \E s \in Storages, C \in SUBSET Keys :
                     sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
               \/ UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                     ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
      <3>1. UNCHANGED sess
        BY <2>4 DEF Put
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>5. CASE \/ \E s \in Storages :
                  \/ "unallocate" \in Env /\ Unallocate(s)
                  \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
             \/ "batch" \in Env /\ \E s1, s2 \in Storages :
                  s1 < s2 /\
                  ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                    \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
             \/ \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
    <2>1. UNCHANGED sess
      BY <1>5 DEF Unallocate, Allocated, UnallocateBatch, AllocatedBatch, Relocate
    <2> QED
      BY <1>1, <2>1
  <1>6. CASE \E k \in Sessions : SessionEnd(k)
    <2>1. PICK k0 \in Sessions : SessionEnd(k0)
      BY <1>6
    <2>2. \A k \in Sessions : sess'[k].on => sess[k].on
      BY <1>0, <2>1 DEF SessionEnd, NoSession, TypeInv, SessType
    <2> QED
      BY <1>1, <2>2
  <1>7. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
             \/ (\E g \in Gpus, b \in DeviceRooms : Calibrate(g, b))
             \/ (OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b))
    <2>1. UNCHANGED sess
      BY <1>7 DEF TsStart, TsDie, TsClose, TsReap, TsSettle, TsReserve,
                  StartChunk, EndChunk, TsReport, Expire, BeginRestart, Agree, GiveUp, Handover, Calibrate, SetOutsideLimit, carried
    <2> QED
      BY <1>1, <2>1
  <1>8. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    <2>1. UNCHANGED sess
      BY <1>8 DEF DeriveEnd
    <2> QED
      BY <1>1, <2>1
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF Next

-----------------------------------------------------------------------------
(* S2 Scoped, with SharedInv: every retainer a tensor gains is borne by a   *)
(* process with GrantOK or carried from a copy a relocation took away;      *)
(* every new writer and standby has GrantOK; a reservation grows and a      *)
(* worker's task starts only under the current claim.                       *)

(* A step that grants nothing: every tensor it keeps keeps its mode and     *)
(* loses retainers, its writer and standbys at most; no reservation grows   *)
(* and no task starts.                                                      *)
LEMMA ScopedNoGrants ==
  ASSUME TypeInv, SharedInv,
         \A id \in Ids : ten'[id].on =>
            /\ ten[id].on /\ ten'[id].acc = ten[id].acc /\ ten'[id].ret \subseteq ten[id].ret
            /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
            /\ ten'[id].standby \subseteq ten[id].standby,
         \A p \in Procs, x \in Slots : res'[p][x] \in Nat /\ res'[p][x] <= res[p][x],
         \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
  PROVE  SharedInv' /\ ScopedStep
  <1>1. SharedInv'
    BY DEF SharedInv
  <1>2. \A id \in Ids : ten'[id].on =>
          LET t == ten'[id]
              before == IF ten[id].on THEN ten[id] ELSE NoTensor
          IN /\ \A r \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)) \/ Carried(id, r)
             /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
             /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
    OBVIOUS
  <1>3. \A p \in Procs : (\E x \in Slots : res'[p][x] > res[p][x]) => Current(p)
    <2> SUFFICES ASSUME NEW p \in Procs, NEW x \in Slots, res'[p][x] > res[p][x] PROVE Current(p)
      OBVIOUS
    <2>1. res[p][x] \in Nat /\ res'[p][x] \in Nat
      BY DEF TypeInv, ResType
    <2>2. res'[p][x] <= res[p][x]
      OBVIOUS
    <2> QED
      BY <2>1, <2>2
  <1>4. \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs)
                         => Current(task'[t].owner)
    OBVIOUS
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF ScopedStep

LEMMA ScopedHeadActions ==
  ASSUME IndInv, SharedInv, NEW h \in Heads,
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
  PROVE  SharedInv' /\ ScopedStep
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. CASE \/ HeadConnect(h) \/ ClaimWait(h)
             \/ \E t \in Heads : HeadMove(h, t)
             \/ \E E \in SUBSET Epochs : E # {} /\ Publish(h, E)
             \/ \E src \in Storages, l \in Locs :
                   (\E s \in Storages : ~sto[s].on)
                   /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
             \/ \E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c)
             \/ \E k \in Sessions : CloseSession(h, k)
    <2>1. UNCHANGED <<ten, res, task>>
      BY <1>1 DEF HeadConnect, ClaimWait, HeadMove, Publish, MoveBegin, OpenSession, CloseSession
    <2>2. \A p \in Procs, x \in Slots : res'[p][x] \in Nat /\ res'[p][x] <= res[p][x]
      BY <1>0, <2>1 DEF TypeInv, ResType
    <2> QED
      BY <1>0, <2>1, <2>2, ScopedNoGrants
  <1>2. CASE HeadDisconnect(h)
    <2>1. UNCHANGED <<ten, res>>
      BY <1>2 DEF HeadDisconnect
    <2>2. \A p \in Procs, x \in Slots : res'[p][x] \in Nat /\ res'[p][x] <= res[p][x]
      BY <1>0, <2>1 DEF TypeInv, ResType
    <2>3. \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE ~(task[t].st = "free" /\ task'[t].st = "run")
        OBVIOUS
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>2, <3>1 DEF HeadDisconnect, TaskRec
    <2> QED
      BY <1>0, <2>1, <2>2, <2>3, ScopedNoGrants
  (* Claim, Unclaim and KeepWeights only drop retainers (Drop through Settle). *)
  <1>3. CASE \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                   e \notin R /\ Claim(h, cl, S, e, R)
             \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
             \/ \E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {})
    <2>1. UNCHANGED <<res, task>>
      BY <1>3 DEF Claim, Unclaim, KeepWeights
    <2>2. \A p \in Procs, x \in Slots : res'[p][x] \in Nat /\ res'[p][x] <= res[p][x]
      BY <1>0, <2>1 DEF TypeInv, ResType
    <2>3. \A id \in Ids : ten'[id].on =>
            /\ ten[id].on /\ ten'[id].acc = ten[id].acc /\ ten'[id].ret \subseteq ten[id].ret
            /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
            /\ ten'[id].standby \subseteq ten[id].standby
      <3> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                   PROVE  /\ ten[id].on /\ ten'[id].acc = ten[id].acc /\ ten'[id].ret \subseteq ten[id].ret
                          /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
                          /\ ten'[id].standby \subseteq ten[id].standby
        OBVIOUS
      <3>0. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3>1. CASE \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                   e \notin R /\ Claim(h, cl, S, e, R)
        <4>1. PICK cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                e \notin R /\ Claim(h, cl, S, e, R)
          BY <3>1
        <4> QED
          BY <3>0, <4>1 DEF Claim, Settle, Drop, Exists, NoTensor, TenRec
      <3>2. CASE \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
        <4>1. PICK e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
          BY <3>2
        <4> QED
          BY <3>0, <4>1 DEF Unclaim, Settle, Drop, Exists, NoTensor, TenRec
      <3>3. CASE \E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {})
        <4>1. PICK E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {})
          BY <3>3
        <4> QED
          BY <3>0, <4>1 DEF KeepWeights, Settle, Drop, Exists, NoTensor, TenRec
      <3> QED
        BY <1>3, <3>1, <3>2, <3>3
    <2>4. \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
      BY <2>1
    <2> QED
      BY <1>0, <2>2, <2>3, <2>4, ScopedNoGrants
  <1> QED
    BY <1>1, <1>2, <1>3

LEMMA ScopedProcNoGrant ==
  ASSUME IndInv, SharedInv, NEW p \in Procs,
         \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
         \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
         \/ ShootFail(p) \/ Prune({p}, {})
         \/ \E l \in Locs, b \in Sizes : Allocate(p, FreeStorage, l, b)
         \/ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
               s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
         \/ \E K \in SUBSET Ids : GetWait(p, K)
         \/ \E I \in SUBSET Ids : PromoteWait(p, I)
         \/ \E k \in Keys : ReleaseWrite(p, {k})
         \/ \E t \in Tasks : Cancel(p, t)
  PROVE  SharedInv' /\ ScopedStep
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. \A id \in Ids : ten'[id].on =>
          /\ ten[id].on /\ ten'[id].acc = ten[id].acc /\ ten'[id].ret \subseteq ten[id].ret
          /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
          /\ ten'[id].standby \subseteq ten[id].standby
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                 PROVE  /\ ten[id].on /\ ten'[id].acc = ten[id].acc /\ ten'[id].ret \subseteq ten[id].ret
                        /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
                        /\ ten'[id].standby \subseteq ten[id].standby
      OBVIOUS
    <2>0. ten[id] \in TenRec
      BY <1>0 DEF TypeInv, TenType
    <2>1. CASE ShootDone(p) \/ Fenced(p)
      <3>1. ten' = Out(p)
        BY <2>1 DEF ShootDone, Fenced
      <3> QED
        BY <2>0, <3>1 DEF Out, Exists, NoTensor, TenRec
    <2>2. CASE \E k \in Keys : ReleaseWrite(p, {k})
      BY <2>0, <2>2 DEF ReleaseWrite, Exists, NoTensor, TenRec
    <2>3. CASE ~ShootDone(p) /\ ~Fenced(p) /\ ~(\E k \in Keys : ReleaseWrite(p, {k}))
      <3>1. UNCHANGED ten
        BY <2>3 DEF Launch, Connect, Die, Disconnect, Kill, ShootFail, Prune, Allocate, AllocateBatch, GetWait,
                    PromoteWait, Cancel
      <3> QED
        BY <3>1
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. \A q \in Procs, x \in Slots : res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
    <2> SUFFICES ASSUME NEW q \in Procs, NEW x \in Slots PROVE res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
      OBVIOUS
    <2>1. CASE Disconnect(p)
      BY <1>0, <2>1 DEF Disconnect, TypeInv, ResType
    <2>2. CASE ~Disconnect(p)
      <3>1. UNCHANGED res
        BY <2>2 DEF Launch, Connect, Die, ShootDone, Kill, Fenced, ShootFail, Prune, Allocate, AllocateBatch, GetWait,
                    PromoteWait, ReleaseWrite, Cancel
      <3> QED
        BY <1>0, <3>1 DEF TypeInv, ResType
    <2> QED
      BY <2>1, <2>2
  <1>3. \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
    <2> SUFFICES ASSUME NEW t \in Tasks PROVE ~(task[t].st = "free" /\ task'[t].st = "run")
      OBVIOUS
    <2>1. CASE Disconnect(p) \/ (\E u \in Tasks : Cancel(p, u))
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>0, <2>1, <3>1 DEF Disconnect, Cancel, TypeInv, TaskType, TaskRec
    <2>2. CASE ~Disconnect(p) /\ ~(\E u \in Tasks : Cancel(p, u))
      <3>1. UNCHANGED task
        BY <2>2 DEF Launch, Connect, Die, ShootDone, Kill, Fenced, ShootFail, Prune, Allocate, AllocateBatch, GetWait,
                    PromoteWait, ReleaseWrite
      <3> QED
        BY <3>1
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, ScopedNoGrants

LEMMA ScopedTsRestart ==
  ASSUME IndInv, SharedInv,
         \/ TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
         \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
         \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
         \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
         \/ (\E g \in Gpus, b \in DeviceRooms : Calibrate(g, b))
         \/ (OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b))
  PROVE  SharedInv' /\ ScopedStep
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. UNCHANGED <<ten, res>>
    BY DEF TsStart, TsDie, TsClose, TsReap, TsSettle, TsReserve,
           StartChunk, EndChunk, TsReport, Expire, BeginRestart, Agree, GiveUp, Handover, Calibrate, SetOutsideLimit, carried
  <1>2. \A q \in Procs, x \in Slots : res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
    BY <1>0, <1>1 DEF TypeInv, ResType
  <1>3. \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
    <2> SUFFICES ASSUME NEW t \in Tasks PROVE ~(task[t].st = "free" /\ task'[t].st = "run")
      OBVIOUS
    <2>1. CASE TsStart \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
               \/ BeginRestart \/ Agree \/ GiveUp \/ (\E g \in Gpus, b \in DeviceRooms : Calibrate(g, b))
               \/ (OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b))
      BY <2>1 DEF TsStart, TsReserve, BeginRestart, Agree, GiveUp, Calibrate, SetOutsideLimit
    <2>2. CASE TsDie \/ TsClose \/ TsReap \/ TsSettle \/ Handover
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <2>2, <3>1 DEF TsDie, TsClose, TsReap, TsSettle, Handover, TaskRec
    <2>3. CASE \E u \in Tasks : StartChunk(u) \/ EndChunk(u) \/ TsReport(u) \/ Expire(u)
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>0, <2>3, <3>1 DEF StartChunk, EndChunk, TsReport, Expire, TypeInv, TaskType, TaskRec
    <2> QED
      BY <2>1, <2>2, <2>3
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, ScopedNoGrants

THEOREM StepScoped ==
  ASSUME IndInv, SharedInv, [Next]_vars
  PROVE  SharedInv' /\ [ScopedStep]_vars
  <1>0. TypeInv /\ ProcInv /\ TensorInv
    BY DEF IndInv, CoreInv
  <1>1. CASE UNCHANGED vars
    <2>1. UNCHANGED ten
      BY <1>1 DEF vars
    <2> QED
      BY <1>1, <2>1 DEF SharedInv
  <1>2. CASE \E h \in Heads :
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
    BY <1>2, ScopedHeadActions
  <1>3. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
             \/ (\E g \in Gpus, b \in DeviceRooms : Calibrate(g, b))
             \/ (OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b))
    BY <1>3, ScopedTsRestart
  <1>4. CASE \/ \E s \in Storages :
                  \/ "unallocate" \in Env /\ Unallocate(s)
                  \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
             \/ "batch" \in Env /\ \E s1, s2 \in Storages :
                  s1 < s2 /\
                  ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                    \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
             \/ \E k \in Sessions : SessionEnd(k)
    <2>1. UNCHANGED <<ten, res, task>>
      BY <1>4 DEF Unallocate, Allocated, UnallocateBatch, AllocatedBatch, SessionEnd
    <2>2. \A q \in Procs, x \in Slots : res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
      BY <1>0, <2>1 DEF TypeInv, ResType
    <2> QED
      BY <1>0, <2>1, <2>2, ScopedNoGrants
  (* A relocation grants no process anything: each retainer a copy gains is *)
  (* carried from the copy it took away, and a copy it carries to a key      *)
  (* with no copy there is read-only, so it has no writer and no standby.   *)
  <1>5. CASE \E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
    <2>1. PICK src \in Storages, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b)
      BY <1>5
    <2> DEFINE d == sto[tgt].dep
               l == sto[tgt].loc
               from == sto[src].loc
               moved(id) == Exists(id) /\ ten[id].sto = src
    <2>2. /\ \A id \in Ids :
               ten'[id] = IF moved(id) THEN NoTensor
                          ELSE IF id[2] = l /\ moved(<<id[1], from>>)
                               THEN IF Exists(id) THEN [ten[id] EXCEPT !.ret = @ \cup ten[<<id[1], from>>].ret]
                                    ELSE [ten[<<id[1], from>>] EXCEPT !.sto = tgt]
                          ELSE ten[id]
          /\ from # l /\ Movable(d, src)
          /\ UNCHANGED <<res, task>>
      BY <2>1 DEF Relocate
    <2>3. from \in Locs /\ \A id \in Ids : moved(id) => ten[id].acc = "ro"
      BY <1>0, <2>2 DEF Movable, TensorInv
    <2>4. \A id \in Ids : <<id[1], from>> \in Ids
      BY <2>3 DEF Ids
    <2>5. \A id \in Ids : ten'[id].on =>
            LET t == ten'[id]
                before == IF ten[id].on THEN ten[id] ELSE NoTensor
            IN /\ \A r \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)) \/ Carried(id, r)
               /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
               /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
      <3> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                   PROVE  LET t == ten'[id]
                              before == IF ten[id].on THEN ten[id] ELSE NoTensor
                          IN /\ \A r \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)) \/ Carried(id, r)
                             /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                             /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        OBVIOUS
      <3> DEFINE fr == <<id[1], from>>
      <3>0. fr \in Ids /\ ten[id] \in TenRec /\ ten[fr] \in TenRec
        BY <1>0, <2>4 DEF TypeInv, TenType
      <3>1. CASE moved(id)
        BY <2>2, <3>1 DEF NoTensor
      <3>2. CASE ~moved(id) /\ ~(id[2] = l /\ moved(fr))
        BY <2>2, <3>2
      (* The copy taken away, whose retainers the step carries. *)
      <3>3. ASSUME ~moved(id), id[2] = l, moved(fr)
            PROVE  /\ ten[fr].on /\ fr[1] = id[1] /\ fr # id /\ ~ten'[fr].on
                   /\ \A r \in ten[fr].ret : Carried(id, r)
        <4>1. ten[fr].on /\ fr[1] = id[1] /\ fr # id
          BY <2>2, <3>3 DEF Exists
        <4>2. ~ten'[fr].on
          BY <2>2, <3>0, <3>3 DEF NoTensor
        <4> QED
          BY <3>0, <4>1, <4>2 DEF Carried
      <3>4. CASE ~moved(id) /\ id[2] = l /\ moved(fr) /\ Exists(id)
        <4>1. ten'[id] = [ten[id] EXCEPT !.ret = @ \cup ten[fr].ret] /\ ten[id].on
          BY <2>2, <3>4 DEF Exists
        <4>2. /\ ten'[id].ret = ten[id].ret \cup ten[fr].ret
              /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
          BY <3>0, <4>1 DEF TenRec
        <4> QED
          BY <3>3, <3>4, <4>1, <4>2
      <3>5. CASE ~moved(id) /\ id[2] = l /\ moved(fr) /\ ~Exists(id)
        <4>1. ten'[id] = [ten[fr] EXCEPT !.sto = tgt] /\ ~ten[id].on
          BY <2>2, <3>5 DEF Exists
        <4>2. ten[fr].on /\ ten[fr].acc = "ro"
          BY <2>3, <3>0, <3>5 DEF Exists
        <4>3. ten[fr].writer = None /\ ten[fr].standby = {}
          BY <3>0, <4>2 DEF SharedInv
        <4>4. /\ ten'[id].ret = ten[fr].ret
              /\ ten'[id].writer = None /\ ten'[id].standby = {}
          BY <3>0, <4>1, <4>3 DEF TenRec
        <4> QED
          BY <3>3, <3>5, <4>1, <4>4 DEF NoTensor
      <3> QED
        BY <3>1, <3>2, <3>4, <3>5
    <2>6. SharedInv'
      <3> SUFFICES ASSUME NEW id \in Ids, ten'[id].on, ten'[id].acc = "ro"
                   PROVE  ten'[id].writer = None /\ ten'[id].standby = {}
        BY DEF SharedInv
      <3> DEFINE fr == <<id[1], from>>
      <3>0. fr \in Ids /\ ten[id] \in TenRec /\ ten[fr] \in TenRec
        BY <1>0, <2>4 DEF TypeInv, TenType
      <3>1. CASE moved(id)
        BY <2>2, <3>1 DEF NoTensor
      <3>2. CASE ~moved(id) /\ ~(id[2] = l /\ moved(fr))
        BY <2>2, <3>2 DEF SharedInv
      <3>3. CASE ~moved(id) /\ id[2] = l /\ moved(fr) /\ Exists(id)
        <4>1. ten'[id] = [ten[id] EXCEPT !.ret = @ \cup ten[fr].ret] /\ ten[id].on
          BY <2>2, <3>3 DEF Exists
        <4> QED
          BY <3>0, <4>1 DEF SharedInv, TenRec
      <3>4. CASE ~moved(id) /\ id[2] = l /\ moved(fr) /\ ~Exists(id)
        <4>1. ten'[id] = [ten[fr] EXCEPT !.sto = tgt]
          BY <2>2, <3>4
        <4>2. ten[fr].on /\ ten[fr].acc = "ro"
          BY <2>3, <3>0, <3>4 DEF Exists
        <4> QED
          BY <3>0, <4>1, <4>2 DEF SharedInv, TenRec
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4
    <2>7. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
      BY <1>0, <2>2 DEF TypeInv, ResType
    <2>8. \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs)
                           => Current(task'[t].owner)
      BY <2>2
    <2> QED
      BY <2>5, <2>6, <2>7, <2>8 DEF ScopedStep
  <1>6. CASE \E p \in Procs :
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
      BY <1>6
    <2> DEFINE r == Retainer(p)
    <2>2. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
               \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ ("fail" \in Env /\ ShootFail(p))
               \/ ("prune" \in Env /\ Prune({p}, {}))
               \/ (\E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b))
               \/ ("batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]))
               \/ (\E K \in SUBSET Ids : GetWait(p, K))
               \/ (\E I \in SUBSET Ids : I # {} /\ PromoteWait(p, I))
               \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
               \/ (\E t \in Tasks : Cancel(p, t))
      BY <2>2, ScopedProcNoGrant
    <2>3. CASE \E K \in SUBSET Ids : Retain(p, K)
      <3>1. PICK K \in SUBSET Ids : Retain(p, K)
        BY <2>3
      <3>2. Holds(p) /\ UNCHANGED <<res, task>>
        BY <3>1, HeldIffHolds DEF Retain
      (* Each tensor keeps its fields but its retainers; one p's epoch sees gains r. *)
      <3>3. \A id \in Ids : ten'[id].on =>
              /\ ten[id].on /\ ten'[id].acc = ten[id].acc /\ ten'[id].pub = ten[id].pub
              /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
              /\ \A r0 \in ten'[id].ret \ ten[id].ret : id \in Visible(p, K) /\ r0 = r
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                     PROVE  /\ ten[id].on /\ ten'[id].acc = ten[id].acc /\ ten'[id].pub = ten[id].pub
                            /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
                            /\ \A r0 \in ten'[id].ret \ ten[id].ret : id \in Visible(p, K) /\ r0 = r
          OBVIOUS
        <4>0. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4> QED
          BY <3>1, <4>0 DEF Retain, Settle, Exists, NoTensor, TenRec
      <3>4. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                     PROVE  LET t == ten'[id]
                                before == IF ten[id].on THEN ten[id] ELSE NoTensor
                            IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                               /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                               /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>1. ten[id].on /\ ten'[id].pub = ten[id].pub
              /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
          BY <3>3
        <4>2. \A r0 \in ten'[id].ret \ ten[id].ret : r0 = r /\ GrantOK(p, ten'[id])
          BY <3>2, <3>3, <4>1, SeesIffReads DEF Visible, GrantOK, Reads
        <4> QED
          BY <4>1, <4>2
      <3>5. SharedInv'
        BY <3>3 DEF SharedInv
      <3> QED
        BY <1>0, <3>2, <3>4, <3>5 DEF ScopedStep, TypeInv, ResType
    <2>4. CASE \E K \in SUBSET Ids, mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
      <3>1. PICK K \in SUBSET Ids, mode \in {"read", "write", "standby"} : Get(p, K, mode)
        BY <2>4
      <3>2. Holds(p) /\ UNCHANGED <<res, task>>
        BY <3>1, HeldIffHolds, TensorAdmittedIff DEF Get
      <3>3. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                     PROVE  LET t == ten'[id]
                                before == IF ten[id].on THEN ten[id] ELSE NoTensor
                            IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                               /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                               /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>1. CASE id \notin Visible(p, K)
          BY <3>1, <4>1 DEF Get
        <4>2. CASE id \in Visible(p, K)
          <5>0. ten[id] \in TenRec
            BY <1>0 DEF TypeInv, TenType
          <5>1. ten[id].on /\ ten'[id].pub = ten[id].pub /\ Reads(p, ten'[id]) /\ GrantOK(p, ten'[id])
            BY <3>1, <3>2, <4>2, <5>0, SeesIffReads DEF Get, Visible, Exists, GrantOK, Reads, TenRec
          <5>2. /\ ten'[id].ret \ ten[id].ret \subseteq {r}
                /\ (ten'[id].writer # ten[id].writer => ten'[id].writer = p)
                /\ ten'[id].standby \ ten[id].standby \subseteq {p}
            BY <3>1, <4>2, <5>0 DEF Get, TenRec
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <4>2
      (* A get changes a read-only tensor's retainers alone. *)
      <3>4. SharedInv'
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on, ten'[id].acc = "ro"
                     PROVE  ten'[id].writer = None /\ ten'[id].standby = {}
          BY DEF SharedInv
        <4>1. CASE id \notin Visible(p, K)
          BY <3>1, <4>1 DEF Get, SharedInv
        <4>2. CASE id \in Visible(p, K)
          <5>0. ten[id] \in TenRec
            BY <1>0 DEF TypeInv, TenType
          <5>1. ten[id].on /\ ten[id].acc = "ro"
                /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
            BY <3>1, <4>2, <5>0 DEF Get, Visible, Exists, TenRec
          <5> QED
            BY <5>1 DEF SharedInv
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <3>2, <3>3, <3>4 DEF ScopedStep, TypeInv, ResType
    <2>5. CASE \E s \in Storages, C \in SUBSET Keys :
                 sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
      <3>1. PICK s \in Storages, C \in SUBSET Keys :
              sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s})
        BY <2>5
      <3> DEFINE puts == {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}
                 idOf(pt) == <<pt[1], pt[2]>>
      <3>2. Put(p, puts, {s})
        BY <3>1
      <3>3. Holds(p) /\ UNCHANGED <<res, task>>
        BY <3>2, HeldIffHolds DEF Put
      <3>4. \A id \in Ids : (~\E pt \in puts : idOf(pt) = id) => ten'[id] = ten[id]
        BY <3>2 DEF Put
      (* A copy a put names: a new tensor of p's epoch, retained by r alone, or *)
      (* the copy there with r added, which p reads or which takes p's epoch.  *)
      <3>5. ASSUME NEW id \in Ids, \E pt \in puts : idOf(pt) = id
            PROVE  /\ ~ten[id].on =>
                        /\ ten'[id].on /\ ten'[id].ret = {r} /\ ten'[id].standby = {}
                        /\ ten'[id].pub = <<Dep(p), proc[p].e>>
                        /\ (ten'[id].writer = p \/ ten'[id].writer = None)
                        /\ (ten'[id].acc = "ro" => ten'[id].writer = None)
                   /\ ten[id].on =>
                        /\ ten'[id].on /\ ten'[id].ret = ten[id].ret \cup {r}
                        /\ ten'[id].acc = ten[id].acc /\ ten'[id].writer = ten[id].writer
                        /\ ten'[id].standby = ten[id].standby
                        /\ \/ ten'[id].pub = ten[id].pub /\ Sees(p, ten[id])
                           \/ ten'[id].pub = <<Dep(p), proc[p].e>>
        <4> DEFINE pt == CHOOSE q \in puts : idOf(q) = id
        <4>1. pt \in puts /\ idOf(pt) = id
          BY <3>5
        <4>2. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4>3. CASE ~ten[id].on
          <5>1. ten'[id] = [on |-> TRUE, acc |-> KeyAccess[pt[1]], ret |-> {r}, pub |-> <<Dep(p), proc[p].e>>,
                            writer |-> IF KeyAccess[pt[1]] = "x" THEN p ELSE None, standby |-> {},
                            sto |-> pt[3], wrote |-> IF KeyAccess[pt[1]] = "x" THEN {p} ELSE {},
                            off |-> pt[4], len |-> pt[5]]
            BY <3>2, <4>1, <4>3 DEF Put, Exists
          <5> QED
            BY <4>3, <5>1
        <4>4. CASE ten[id].on /\ ~Sees(p, ten[id])
          <5>1. ten'[id] = [ten[id] EXCEPT !.ret = @ \cup {r}, !.pub = <<Dep(p), proc[p].e>>, !.sto = pt[3],
                                           !.off = pt[4], !.len = pt[5]]
            BY <3>2, <4>1, <4>4 DEF Put, Exists
          <5> QED
            BY <4>2, <4>4, <5>1 DEF TenRec
        <4>5. CASE ten[id].on /\ Sees(p, ten[id])
          <5>1. ten'[id] = [ten[id] EXCEPT !.ret = @ \cup {r}]
            BY <3>2, <4>1, <4>5 DEF Put, Exists
          <5> QED
            BY <4>2, <4>5, <5>1 DEF TenRec
        <4> QED
          BY <4>3, <4>4, <4>5
      <3>6. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                     PROVE  LET t == ten'[id]
                                before == IF ten[id].on THEN ten[id] ELSE NoTensor
                            IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                               /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                               /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>1. CASE ~\E pt \in puts : idOf(pt) = id
          BY <3>4, <4>1
        <4>2. CASE (\E pt \in puts : idOf(pt) = id) /\ ~ten[id].on
          <5>1. /\ ten'[id].ret = {r} /\ ten'[id].standby = {}
                /\ ten'[id].pub = <<Dep(p), proc[p].e>>
                /\ (ten'[id].writer = p \/ ten'[id].writer = None)
            BY <3>5, <4>2
          <5>2. GrantOK(p, ten'[id])
            BY <3>3, <5>1 DEF GrantOK, Reads
          <5> QED
            BY <4>2, <5>1, <5>2 DEF NoTensor
        <4>3. CASE (\E pt \in puts : idOf(pt) = id) /\ ten[id].on
          <5>1. /\ ten'[id].ret = ten[id].ret \cup {r}
                /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
                /\ \/ ten'[id].pub = ten[id].pub /\ Sees(p, ten[id])
                   \/ ten'[id].pub = <<Dep(p), proc[p].e>>
            BY <3>5, <4>3
          <5>2. Reads(p, ten'[id])
            <6>1. CASE ten'[id].pub = ten[id].pub /\ Sees(p, ten[id])
              <7>1. Reads(p, ten[id])
                BY <6>1, SeesIffReads
              <7> QED
                BY <6>1, <7>1 DEF Reads
            <6>2. CASE ten'[id].pub = <<Dep(p), proc[p].e>>
              BY <6>2 DEF Reads
            <6> QED
              BY <5>1, <6>1, <6>2
          <5>3. GrantOK(p, ten'[id])
            BY <3>3, <5>2 DEF GrantOK
          <5> QED
            BY <4>3, <5>1, <5>3
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>7. SharedInv'
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on, ten'[id].acc = "ro"
                     PROVE  ten'[id].writer = None /\ ten'[id].standby = {}
          BY DEF SharedInv
        <4>1. CASE ~\E pt \in puts : idOf(pt) = id
          BY <3>4, <4>1 DEF SharedInv
        <4>2. CASE (\E pt \in puts : idOf(pt) = id) /\ ~ten[id].on
          BY <3>5, <4>2
        <4>3. CASE (\E pt \in puts : idOf(pt) = id) /\ ten[id].on
          BY <3>5, <4>3 DEF SharedInv
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <1>0, <3>3, <3>6, <3>7 DEF ScopedStep, TypeInv, ResType
    <2>6. CASE UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                 ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {})
      BY <2>6, DesignOff
    (* A promotion makes p the writer of exclusive tensors it reads. *)
    <2>7. CASE \E I \in SUBSET Ids : I # {} /\ Promote(p, I)
      <3>1. PICK I \in SUBSET Ids : I # {} /\ Promote(p, I)
        BY <2>7
      <3>2. /\ Holds(p) /\ UNCHANGED <<res, task>>
            /\ \A id \in I : Exists(id) /\ p \in ten[id].standby /\ Reads(p, ten[id])
        BY <3>1, DesignOff, HeldIffHolds, SeesIffReads DEF Promote, Promotable
      <3>3. ten' = [id \in Ids |-> IF id \in I
                                   THEN [ten[id] EXCEPT !.writer = p, !.standby = @ \ {p}, !.wrote = @ \cup {p}]
                                   ELSE ten[id]]
        BY <3>1 DEF Promote
      <3>4. ASSUME NEW id \in I
            PROVE  /\ ten[id].on /\ ten'[id].on /\ ten'[id].pub = ten[id].pub /\ ten'[id].ret = ten[id].ret
                   /\ ten'[id].acc = ten[id].acc /\ ten[id].acc = "x"
                   /\ ten'[id].standby \subseteq ten[id].standby /\ ten'[id].writer = p
                   /\ GrantOK(p, ten'[id])
        <4>0. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4>1. ten[id].on /\ p \in ten[id].standby /\ Reads(p, ten[id])
          BY <3>2 DEF Exists
        <4>2. ten[id].acc = "x"
          BY <4>0, <4>1 DEF SharedInv, TenRec
        <4>3. /\ ten'[id].on /\ ten'[id].pub = ten[id].pub /\ ten'[id].ret = ten[id].ret
              /\ ten'[id].acc = ten[id].acc
              /\ ten'[id].standby \subseteq ten[id].standby /\ ten'[id].writer = p
          BY <3>3, <4>0, <4>1 DEF TenRec
        <4>4. GrantOK(p, ten'[id])
          BY <3>2, <4>1, <4>3 DEF GrantOK, Reads
        <4> QED
          BY <4>1, <4>2, <4>3, <4>4
      <3>5. \A id \in Ids : id \notin I => ten'[id] = ten[id]
        BY <3>3
      <3>6. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on
                     PROVE  LET t == ten'[id]
                                before == IF ten[id].on THEN ten[id] ELSE NoTensor
                            IN /\ \A r0 \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)) \/ Carried(id, r0)
                               /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                               /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>1. CASE id \notin I
          BY <3>5, <4>1
        <4>2. CASE id \in I
          BY <3>4, <4>2
        <4> QED
          BY <4>1, <4>2
      <3>7. SharedInv'
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on, ten'[id].acc = "ro"
                     PROVE  ten'[id].writer = None /\ ten'[id].standby = {}
          BY DEF SharedInv
        <4>1. CASE id \notin I
          BY <3>5, <4>1 DEF SharedInv
        <4>2. CASE id \in I
          BY <3>4, <4>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <3>2, <3>6, <3>7 DEF ScopedStep, TypeInv, ResType
    <2>8. CASE \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                 Reserve(p, g, lim, {<<i, b>>})
      <3>1. PICK g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
              Reserve(p, g, lim, {<<i, b>>})
        BY <2>8
      <3>2. Current(p) /\ UNCHANGED <<ten, task>> /\ \A q \in Procs : q # p => res'[q] = res[q]
        BY <1>0, <3>1, AdmittedIff DEF Reserve, TypeInv, ResType
      <3>3. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
        BY <1>0, <3>2 DEF TypeInv, ResType
      <3> QED
        BY <3>2, <3>3 DEF ScopedStep, SharedInv
    <2>9. CASE \E t \in Tasks, src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
                 Submit(p, t, {src}, {dst}, prio, dl)
      <3>1. PICK t0 \in Tasks, src \in Ids, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
              Submit(p, t0, {src}, {dst}, prio, dl)
        BY <2>9
      <3>2. Current(p) /\ UNCHANGED <<ten, res>>
            /\ task'[t0].owner = p
            /\ (\A t \in Tasks : t # t0 => task'[t] = task[t])
        BY <1>0, <3>1, AdmittedIff DEF Submit, TypeInv, TaskType
      <3>3. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
        BY <1>0, <3>2 DEF TypeInv, ResType
      <3>4. \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs) => Current(task'[t].owner)
        <4> SUFFICES ASSUME NEW t \in Tasks, task[t].st = "free", task'[t].st = "run", task'[t].owner \in Procs
                     PROVE  Current(task'[t].owner)
          OBVIOUS
        <4>1. CASE t = t0
          BY <3>2, <4>1
        <4>2. CASE t # t0
          BY <3>2, <4>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>2, <3>3, <3>4 DEF ScopedStep, SharedInv
    (* A derivation's start grants no tensor: it starts its worker's task,   *)
    (* under the current claim.                                              *)
    <2>10. CASE \E t \in Tasks : "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                  (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio)
      <3>1. PICK t0 \in Tasks, k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
              Derive(p, t0, k, l, FreeStorage, b, R, prio)
        BY <2>10
      <3>2. Current(p) /\ UNCHANGED <<ten, res>>
            /\ task'[t0].owner = p
            /\ (\A t \in Tasks : t # t0 => task'[t] = task[t])
        BY <1>0, <3>1, DesignOff DEF Derive, Held, TypeInv, TaskType
      <3>3. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
        BY <1>0, <3>2 DEF TypeInv, ResType
      <3>4. \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs) => Current(task'[t].owner)
        <4> SUFFICES ASSUME NEW t \in Tasks, task[t].st = "free", task'[t].st = "run", task'[t].owner \in Procs
                     PROVE  Current(task'[t].owner)
          OBVIOUS
        <4>1. CASE t = t0
          BY <3>2, <4>1
        <4>2. CASE t # t0
          BY <3>2, <4>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>2, <3>3, <3>4 DEF ScopedStep, SharedInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10
  (* A derivation's end grants its key, read-only, to its worker alone,     *)
  (* which still reaches its deployment's tensors and reads what its own    *)
  (* epoch published.                                                       *)
  <1>7. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    <2>1. PICK t0 \in Tasks, b \in Sizes : DeriveEnd(t0, b)
      BY <1>7
    <2> DEFINE p == task[t0].owner
               s == task[t0].dsto
               id == <<task[t0].dkey, sto[s].loc>>
               ok == DeriveOK(t0, b)
               trec == [on |-> TRUE, acc |-> "ro", ret |-> {Retainer(p)},
                        pub |-> <<Dep(p), proc[p].e>>, writer |-> None, standby |-> {},
                        sto |-> s, wrote |-> {}, off |-> 0, len |-> sto[s].size]
    <2>2. /\ task[t0].dst = "copying"
          /\ ten' = IF ok THEN [ten EXCEPT ![id] = trec] ELSE ten
          /\ task' = [task EXCEPT ![t0].dst = IF ok THEN "published" ELSE "failed", ![t0].dsto = 0]
          /\ UNCHANGED res
      BY <2>1 DEF DeriveEnd
    <2>3. /\ p \in Procs /\ s \in Storages /\ sto[s].on /\ task[t0].dkey \in Keys
          /\ sto[s].loc \in Locs /\ id \in Ids
      BY <1>0, <2>2 DEF IndInv, CoreInv, DeriveInv, TensorInv, Ids
    <2>4. \A q \in Procs, x \in Slots : res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
      BY <1>0, <2>2 DEF TypeInv, ResType
    <2>5. \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
      <3> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].st = task[t].st
        OBVIOUS
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <1>0, <2>2, <3>1 DEF TypeInv, TaskType, TaskRec
    <2>6. CASE ~ok
      <3>1. UNCHANGED ten
        BY <2>2, <2>6
      <3> QED
        BY <1>0, <2>4, <2>5, <3>1, ScopedNoGrants
    <2>7. CASE ok
      <3>1. /\ Connected(p) /\ Held(p) /\ ~ten[id].on
        BY <2>7 DEF DeriveOK, Exists
      <3>2. /\ ten'[id] = trec /\ \A x \in Ids \ {id} : ten'[x] = ten[x]
        BY <1>0, <2>2, <2>3, <2>7 DEF TypeInv, TenType
      <3>3. GrantOK(p, trec)
        BY <2>3, <3>1, HeldIffHolds DEF GrantOK, Reads
      <3>4. SharedInv'
        BY <3>2 DEF SharedInv
      <3>5. \A x \in Ids : ten'[x].on =>
              LET t == ten'[x]
                  before == IF ten[x].on THEN ten[x] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)) \/ Carried(x, r)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW x \in Ids, ten'[x].on
                     PROVE  LET t == ten'[x]
                                before == IF ten[x].on THEN ten[x] ELSE NoTensor
                            IN /\ \A r \in t.ret \ before.ret : (\E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)) \/ Carried(x, r)
                               /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                               /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>1. CASE x = id
          BY <2>3, <3>1, <3>2, <3>3, <4>1 DEF NoTensor
        <4>2. CASE x # id
          BY <3>2, <4>2
        <4> QED
          BY <4>1, <4>2
      <3>6. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
        BY <1>0, <2>4 DEF TypeInv, ResType
      <3> QED
        BY <2>5, <3>4, <3>5, <3>6 DEF ScopedStep
    <2> QED
      BY <2>6, <2>7
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

-----------------------------------------------------------------------------
(* The step properties of every behaviour of Spec.                          *)
THEOREM SafeShared == Spec => []SharedInv
  <1>1. Init => SharedInv
    BY DEF Init, SharedInv, NoTensor
  <1>2. IndInv /\ SharedInv /\ [Next]_vars => SharedInv'
    BY StepScoped
  <1> QED
    BY <1>1, <1>2, Invariant, PTL DEF Spec

THEOREM SafeScoped == Spec => Scoped
  <1>1. IndInv /\ SharedInv /\ [Next]_vars => [ScopedStep]_vars
    BY StepScoped
  <1> QED
    BY <1>1, Invariant, SafeShared, PTL DEF Spec, Scoped

THEOREM SafeSessionScoped == Spec => SessionScoped
  <1>1. IndInv /\ [Next]_vars => [SessionStep]_vars
    BY StepSessionScoped
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, SessionScoped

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

-----------------------------------------------------------------------------
(* S9 DeriveComplete: only a derivation's end publishes it, and only when   *)
(* its task copied every chunk, was not cancelled, and its worker's epoch   *)
(* still retains every source (`DeriveOK`).                                 *)
THEOREM StepDeriveComplete ==
  ASSUME IndInv, [Next]_vars
  PROVE  [DeriveStep]_vars
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  <1>1. CASE DstKept
    BY <1>1 DEF DstKept, DeriveStep
  <1>2. CASE \E t \in Tasks, b \in Sizes : DeriveEnd(t, b)
    <2>1. PICK t0 \in Tasks, b \in Sizes : DeriveEnd(t0, b)
      BY <1>2
    <2>2. /\ task' = [task EXCEPT ![t0].dst = IF DeriveOK(t0, b) THEN "published" ELSE "failed", ![t0].dsto = 0]
      BY <2>1 DEF DeriveEnd
    <2>3. /\ \A t \in Tasks \ {t0} : task'[t] = task[t]
          /\ task'[t0].dst = "published" => DeriveOK(t0, b)
      BY <1>0, <2>2 DEF TypeInv, TaskType, TaskRec
    <2> QED
      BY <2>3 DEF DeriveOK, DeriveStep, Exists
  <1> QED
    BY <1>1, <1>2, DeriveInvStep

THEOREM SafeDeriveComplete == Spec => DeriveComplete
  <1>1. IndInv /\ [Next]_vars => [DeriveStep]_vars
    BY StepDeriveComplete
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, DeriveComplete

-----------------------------------------------------------------------------
(* S11 BatchAtomicity: only Allocated and AllocatedBatch transition an      *)
(* allocating storage to allocated, and under Design neither drops any      *)
(* other allocating storage.                                                *)
THEOREM StepBatchAtomicity ==
  ASSUME IndInv, [Next]_vars
  PROVE  [BatchAtomicityStep]_vars
  <1>0. TypeInv
    BY DEF IndInv, CoreInv
  (* Any step that never turns an allocating worker storage into allocated  *)
  (* satisfies BatchAtomicityStep vacuously.                                *)
  <1>1. (\A s \in Storages : (sto[s].on /\ sto[s].st = "allocating" /\ sto[s].holder \in Procs)
                             => ~(sto'[s].on /\ sto'[s].st = "allocated"))
        => BatchAtomicityStep
    BY DEF BatchAtomicityStep
  <1>2. CASE UNCHANGED vars
    BY <1>2
  <1>3. CASE \E h \in Heads :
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
      BY <1>3
    <2>2. CASE HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ (\E t \in Heads : HeadMove(h, t))
               \/ (\E E \in SUBSET Epochs : E # {} /\ Publish(h, E))
               \/ (\E e \in Epochs, g \in Gens, c \in {0, dep[HeadOf[h]].claim} : OpenSession(h, e, g, c))
               \/ (\E k \in Sessions : CloseSession(h, k))
      <3>1. UNCHANGED sto
        BY <2>2 DEF HeadConnect, HeadDisconnect, ClaimWait, HeadMove, Publish, OpenSession, CloseSession
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE (\E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R))
               \/ (\E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S))
               \/ (\E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {}))
      <3>1. \A s \in Storages : (sto[s].on /\ sto[s].st = "allocating") => sto'[s] = sto[s]
        BY <2>3 DEF Claim, Unclaim, KeepWeights, Settle
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE \E src \in Storages, l \in Locs :
                 (\E s \in Storages : ~sto[s].on)
                 /\ MoveBegin(h, {<<FreeStorage, src, l, IF l \in Gpus THEN None ELSE sto[src].loc>>})
      <3>1. \A s \in Storages : sto[s].on => sto'[s] = sto[s]
        BY <2>4 DEF MoveBegin
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>4. CASE \E p \in Procs :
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
      BY <1>4
    <2>2. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
               \/ Connect(p) \/ Die(p) \/ ShootDone(p) \/ Kill(p) \/ Fenced(p)
               \/ ("fail" \in Env /\ ShootFail(p)) \/ ("prune" \in Env /\ Prune({p}, {}))
               \/ (\E K \in SUBSET Ids : GetWait(p, K) \/ (\E mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)))
               \/ (\E I \in SUBSET Ids : I # {} /\ (PromoteWait(p, I) \/ Promote(p, I)))
               \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
               \/ (\E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} : Reserve(p, g, lim, {<<i, b>>}))
               \/ (\E t \in Tasks : Cancel(p, t) \/ (\E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)))
      <3>1. UNCHANGED sto
        BY <2>2 DEF Launch, Connect, Die, ShootDone, Kill, Fenced, ShootFail, Prune,
                    GetWait, Get, PromoteWait, Promote, ReleaseWrite, Reserve, Cancel, Submit
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE Disconnect(p) \/ (\E K \in SUBSET Ids : Retain(p, K))
      <3>1. \A s \in Storages : (sto[s].on /\ sto[s].st = "allocating") => sto'[s] = sto[s]
        BY <2>3 DEF Disconnect, Retain, Settle
      <3> QED
        BY <1>1, <3>1
    <2>4. CASE (\E l \in Locs, b \in Sizes : (\E s \in Storages : ~sto[s].on) /\ Allocate(p, FreeStorage, l, b))
               \/ ("batch" \in Env /\ \E l \in Locs, s1, s2 \in Storages, b1, b2 \in Sizes :
                     s1 < s2 /\ AllocateBatch(p, l, [s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]))
               \/ (\E t \in Tasks : "derive" \in Env /\ \E k \in Keys, l \in Locs, b \in Sizes, R \in SourceSets, prio \in Priorities :
                     (\E s \in Storages : ~sto[s].on) /\ Derive(p, t, k, l, FreeStorage, b, R, prio))
      <3>1. \A s \in Storages : sto[s].on => sto'[s] = sto[s]
        BY <1>0, <2>4, DesignOff DEF Allocate, AllocateBatch, Derive, TypeInv, StoType
      <3> QED
        BY <1>1, <3>1
    <2>5. CASE (\E s \in Storages, C \in SUBSET Keys :
                     sto[s].on /\ Put(p, {<<k, sto[s].loc, s, KeyOffset[k], 1>> : k \in C}, {s}))
               \/ (UnadmittedReplace /\ \E s \in Storages, k \in Keys, l \in Locs, b \in Sizes :
                     ~sto[s].on /\ Put(p, {<<k, l, s, 0, b>>}, {}))
      <3>1. \A s \in Storages : (sto[s].on /\ sto[s].st = "allocating") => sto'[s] = sto[s]
        BY <2>5, DesignOff DEF Put
      <3> QED
        BY <1>1, <3>1
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>5. CASE \E s \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s)
               \/ \E b \in Sizes : b >= sto[s].size /\ Allocated(s, b)
    <2>1. PICK s0 \in Storages :
               \/ "unallocate" \in Env /\ Unallocate(s0)
               \/ \E b \in Sizes : b >= sto[s0].size /\ Allocated(s0, b)
      BY <1>5
    <2>2. CASE Unallocate(s0)
      <3>1. \A s \in Storages : (sto[s].on /\ sto[s].st = "allocating") => ~(sto'[s].on /\ sto'[s].st = "allocated")
        BY <1>0, <2>2 DEF Unallocate, NoStorage, TypeInv, StoType
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE \E b \in Sizes : b >= sto[s0].size /\ Allocated(s0, b)
      <3>1. \A s \in Storages : sto[s].on => sto'[s].on
        BY <1>0, <2>3 DEF Allocated, TypeInv, StoType, StoRec
      <3> QED
        BY <3>1 DEF BatchAtomicityStep
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>6. CASE "batch" \in Env /\ \E s1, s2 \in Storages :
               s1 < s2 /\
               ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
                 \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
    <2>1. PICK s1 \in Storages, s2 \in Storages :
            s1 < s2 /\
            ( \/ "unallocate" \in Env /\ UnallocateBatch({s1, s2})
              \/ \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2]) )
      BY <1>6
    <2>2. CASE UnallocateBatch({s1, s2})
      <3>1. \A s \in Storages : (sto[s].on /\ sto[s].st = "allocating") => ~(sto'[s].on /\ sto'[s].st = "allocated")
        BY <1>0, <2>2 DEF UnallocateBatch, NoStorage, TypeInv, StoType
      <3> QED
        BY <1>1, <3>1
    <2>3. CASE \E b1, b2 \in Sizes : AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
      <3>1. PICK b1 \in Sizes, b2 \in Sizes :
              AllocatedBatch([s \in {s1, s2} |-> IF s = s1 THEN b1 ELSE b2])
        BY <2>3
      <3>2. \A s \in Storages : sto[s].on => sto'[s].on
        BY <1>0, <3>1, DesignOff DEF AllocatedBatch, TypeInv, StoType, StoRec
      <3> QED
        BY <3>2 DEF BatchAtomicityStep
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>7. CASE (\E src, tgt \in Storages, b \in Sizes : Relocate(src, tgt, b))
             \/ (\E t \in Tasks, b \in Sizes : DeriveEnd(t, b))
    <2>1. \A s \in Storages : (sto[s].on /\ sto[s].st = "allocating" /\ sto[s].holder \in Procs)
                              => ~(sto'[s].on /\ sto'[s].st = "allocated")
      BY <1>0, <1>7 DEF Relocate, Movable, DeriveEnd, NoStorage, TypeInv, StoType, StoRec
    <2> QED
      BY <1>1, <2>1
  <1>8. CASE (\E k \in Sessions : SessionEnd(k))
             \/ TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
             \/ (\E g \in Gpus, b \in DeviceRooms : Calibrate(g, b))
             \/ (OutsideItems # {} /\ \E d \in Deployments, g \in Gpus, b \in Bytes \cup {0} : SetOutsideLimit(d, g, b))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
    <2>1. UNCHANGED sto
      BY <1>8 DEF SessionEnd, TsStart, TsDie, TsClose, TsReap, TsSettle, TsReserve,
                  StartChunk, EndChunk, TsReport, Expire, Calibrate, SetOutsideLimit, BeginRestart, Agree, GiveUp, Handover, carried
    <2> QED
      BY <1>1, <2>1
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF Next

THEOREM SafeBatchAtomicity == Spec => BatchAtomicity
  <1>1. IndInv /\ [Next]_vars => [BatchAtomicityStep]_vars
    BY StepBatchAtomicity
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, BatchAtomicity
=============================================================================
