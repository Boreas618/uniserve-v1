---------------------------- MODULE StorageAction ----------------------------
(***************************************************************************)
(* The action properties S2 (Scoped), S3 (HandsOver), S5 (Retired) and S6  *)
(* (PriorityOrder) proved for every step of [Next]_vars from IndInv.       *)
(***************************************************************************)
EXTENDS StorageProof

USE Assumptions DEF Design, WellFormed

-----------------------------------------------------------------------------
(* S3 HandsOver: Handover changes nothing in carried.                       *)
THEOREM StepHandsOver == [Next]_vars => [Handover => UNCHANGED carried]_vars
  BY DEF Handover, vars, carried

-----------------------------------------------------------------------------
(* S6 PriorityOrder: only StartChunk sets task[t].inflight to TRUE, and it  *)
(* requires priority at least that of every queued task.                    *)
THEOREM StepPriority ==
  ASSUME IndInv, [Next]_vars
  PROVE  [PriorityStep]_vars
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. CASE UNCHANGED vars
    BY <1>1
  <1>2. CASE \E h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
    <2>1. PICK h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
      BY <1>2
    <2>2. CASE HeadDisconnect(h)
      <3>1. \A t \in Tasks : task'[t].inflight = task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight = task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <2>2, <4>1 DEF HeadDisconnect, TaskRec
      <3> QED
        BY <3>1 DEF PriorityStep
    <2>3. CASE ~HeadDisconnect(h)
      <3>1. UNCHANGED task
        BY <2>1, <2>3 DEF HeadConnect, ClaimWait, Claim, Unclaim, Publish, KeepWeights
      <3> QED
        BY <3>1 DEF PriorityStep
    <2> QED
      BY <2>2, <2>3
  <1>3. CASE \E p \in Procs :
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
    <2>1. PICK p \in Procs :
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
      BY <1>3
    <2>2. CASE Disconnect(p)
      <3>1. \A t \in Tasks : task'[t].inflight = task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight = task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <2>2, <4>1 DEF Disconnect, TaskRec
      <3> QED
        BY <3>1 DEF PriorityStep
    <2>3. CASE \E t \in Tasks :
                 \/ Cancel(p, t)
                 \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl)
      <3>1. PICK t0 \in Tasks :
                 \/ Cancel(p, t0)
                 \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t0, {src}, {dst}, prio, dl)
        BY <2>3
      <3>2. \A t \in Tasks : task'[t].inflight => task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight => task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <1>0, <3>1, <4>1 DEF Cancel, Submit, TypeInv, TaskType, TaskRec
      <3> QED
        BY <3>2 DEF PriorityStep
    <2>4. CASE ~Disconnect(p) /\ ~(\E t \in Tasks :
                 \/ Cancel(p, t)
                 \/ \E src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN : Submit(p, t, {src}, {dst}, prio, dl))
      <3>1. UNCHANGED task
        BY <2>1, <2>4 DEF Launch, Connect, Die, ShootDone, Kill, Retain, GetWait, Get, Put,
                          PromoteWait, Promote, ReleaseWrite, Reserve
      <3> QED
        BY <3>1 DEF PriorityStep
    <2> QED
      BY <2>2, <2>3, <2>4
  <1>4. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
    <2>1. CASE TsDie \/ TsClose \/ TsReap \/ TsSettle \/ Handover
      <3>1. \A t \in Tasks : task'[t].inflight => task[t].inflight
        <4> SUFFICES ASSUME NEW t \in Tasks PROVE task'[t].inflight => task[t].inflight
          OBVIOUS
        <4>1. task[t] \in TaskRec
          BY <1>0 DEF TypeInv, TaskType
        <4> QED
          BY <2>1, <4>1 DEF TsDie, TsClose, TsReap, TsSettle, Handover, TaskRec
      <3> QED
        BY <3>1 DEF PriorityStep
    <2>2. CASE ~(TsDie \/ TsClose \/ TsReap \/ TsSettle \/ Handover)
      <3>1. UNCHANGED task
        BY <1>4, <2>2 DEF TsStart, TsReserve, BeginRestart, Agree, GiveUp
      <3> QED
        BY <3>1 DEF PriorityStep
    <2> QED
      BY <2>1, <2>2
  <1>5. CASE \E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t)
    <2>1. PICK t0 \in Tasks : StartChunk(t0) \/ EndChunk(t0) \/ TsReport(t0) \/ Expire(t0)
      BY <1>5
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
        BY <3>1 DEF PriorityStep
    <2> QED
      BY <2>1, <2>2, <2>3
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF Next

-----------------------------------------------------------------------------
(* S5 Retired: only Claim removes an epoch from dep[d].epochs, and it drops *)
(* every retainer of every retired epoch.                                   *)
THEOREM StepRetired ==
  ASSUME IndInv, [Next]_vars
  PROVE  [RetiredStep]_vars
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. CASE UNCHANGED vars
    BY <1>1
  <1>2. CASE \E h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
    <2>1. PICK h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
      BY <1>2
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
    <2>3. CASE HeadDisconnect(h) \/ (\E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S))
               \/ (\E E \in SUBSET Epochs : E # {} /\ Publish(h, E))
      <3>1. \A d \in Deployments : dep'[d].epochs = dep[d].epochs
        <4> SUFFICES ASSUME NEW d \in Deployments PROVE dep'[d].epochs = dep[d].epochs
          OBVIOUS
        <4>1. dep[d] \in DepRec
          BY <1>0 DEF TypeInv, DepType
        <4> QED
          BY <1>0, <2>3, <4>1 DEF HeadDisconnect, Unclaim, Publish, TypeInv, DepType, DepRec
      <3> QED
        BY <3>1 DEF RetiredStep
    <2>4. CASE HeadConnect(h) \/ ClaimWait(h) \/ (\E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {}))
      <3>1. UNCHANGED dep
        BY <2>4 DEF HeadConnect, ClaimWait, KeepWeights
      <3> QED
        BY <3>1 DEF RetiredStep
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>3. CASE \E p \in Procs :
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
    <2>1. UNCHANGED dep
      BY <1>3 DEF Launch, Connect, Die, Disconnect, ShootDone, Kill, Retain, GetWait, Get, Put,
                  PromoteWait, Promote, ReleaseWrite, Reserve, Cancel, Submit
    <2> QED
      BY <2>1 DEF RetiredStep
  <1>4. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
    <2>1. UNCHANGED dep
      BY <1>4 DEF TsStart, TsDie, TsClose, TsReap, TsSettle, TsReserve,
                  StartChunk, EndChunk, TsReport, Expire, BeginRestart, Agree, GiveUp, Handover, carried
    <2> QED
      BY <2>1 DEF RetiredStep
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Next

-----------------------------------------------------------------------------
(* S2 Scoped: every tensor grant goes to a process with GrantOK, every      *)
(* reservation growth and worker task start goes to a process with Current. *)
LOCAL LEMMA ScopedNoGrants ==
  ASSUME TypeInv,
         \A id \in Ids : ten'[id].on =>
            ten[id].on /\ ten'[id].ret \subseteq ten[id].ret
            /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
            /\ ten'[id].standby \subseteq ten[id].standby,
         \A p \in Procs, x \in Slots : res'[p][x] \in Nat /\ res'[p][x] <= res[p][x],
         \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
  PROVE  ScopedStep
  <1>1. \A id \in Ids : ten'[id].on =>
          LET t == ten'[id]
              before == IF ten[id].on THEN ten[id] ELSE NoTensor
          IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
             /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
             /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
    OBVIOUS
  <1>2. \A p \in Procs : (\E x \in Slots : res'[p][x] > res[p][x]) => Current(p)
    <2> SUFFICES ASSUME NEW p \in Procs, NEW x \in Slots, res'[p][x] > res[p][x] PROVE Current(p)
      OBVIOUS
    <2>1. res[p][x] \in Nat /\ res'[p][x] \in Nat
      BY DEF TypeInv, ResType
    <2>2. res'[p][x] <= res[p][x]
      OBVIOUS
    <2> QED
      BY <2>1, <2>2
  <1>3. \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs)
                         => Current(task'[t].owner)
    OBVIOUS
  <1> QED
    BY <1>1, <1>2, <1>3 DEF ScopedStep

LOCAL LEMMA ScopedHeadActions ==
  ASSUME IndInv, NEW h \in Heads,
         \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
         \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
               e \notin R /\ Claim(h, cl, S, e, R)
         \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
         \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
  PROVE  ScopedStep
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. \A id \in Ids : ten'[id].on =>
          ten[id].on /\ ten'[id].ret \subseteq ten[id].ret
          /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
          /\ ten'[id].standby \subseteq ten[id].standby
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on PROVE
          ten[id].on /\ ten'[id].ret \subseteq ten[id].ret
          /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
          /\ ten'[id].standby \subseteq ten[id].standby
      OBVIOUS
    <2>1. CASE HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h) \/ (\E E \in SUBSET Epochs : E # {} /\ Publish(h, E))
      BY <2>1 DEF HeadConnect, HeadDisconnect, ClaimWait, Publish
    <2>2. CASE (\E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                  e \notin R /\ Claim(h, cl, S, e, R))
               \/ (\E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S))
               \/ (\E E \in SUBSET Epochs : E # {} /\ KeepWeights(h, E, {}))
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <2>2, <3>1 DEF Claim, Unclaim, KeepWeights, Settle, Drop, Exists, NoTensor, TenRec
    <2> QED
      BY <2>1, <2>2
  <1>2. \A p \in Procs, x \in Slots : res'[p][x] \in Nat /\ res'[p][x] <= res[p][x]
    <2>1. UNCHANGED res
      BY DEF HeadConnect, HeadDisconnect, ClaimWait, Claim, Unclaim, Publish, KeepWeights
    <2> QED
      BY <1>0, <2>1 DEF TypeInv, ResType
  <1>3. \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
    <2> SUFFICES ASSUME NEW t \in Tasks PROVE ~(task[t].st = "free" /\ task'[t].st = "run")
      OBVIOUS
    <2>1. CASE HeadDisconnect(h)
      <3>1. task[t] \in TaskRec
        BY <1>0 DEF TypeInv, TaskType
      <3> QED
        BY <2>1, <3>1 DEF HeadDisconnect, TaskRec
    <2>2. CASE ~HeadDisconnect(h)
      BY <2>2 DEF HeadConnect, ClaimWait, Claim, Unclaim, Publish, KeepWeights
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, ScopedNoGrants

LOCAL LEMMA ScopedProcNoGrant ==
  ASSUME IndInv, NEW p \in Procs,
         \/ \E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c)
         \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p)
         \/ (\E K \in SUBSET Ids : GetWait(p, K))
         \/ (\E id \in Ids : PromoteWait(p, id))
         \/ (\E k \in Keys : ReleaseWrite(p, {k}))
         \/ (\E t \in Tasks : Cancel(p, t))
  PROVE  ScopedStep
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. \A id \in Ids : ten'[id].on =>
          ten[id].on /\ ten'[id].ret \subseteq ten[id].ret
          /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
          /\ ten'[id].standby \subseteq ten[id].standby
    <2> SUFFICES ASSUME NEW id \in Ids, ten'[id].on PROVE
          ten[id].on /\ ten'[id].ret \subseteq ten[id].ret
          /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
          /\ ten'[id].standby \subseteq ten[id].standby
      OBVIOUS
    <2>1. CASE ShootDone(p) \/ (\E k \in Keys : ReleaseWrite(p, {k}))
      <3>1. ten[id] \in TenRec
        BY <1>0 DEF TypeInv, TenType
      <3> QED
        BY <2>1, <3>1 DEF ShootDone, ReleaseWrite, Exists, NoTensor, TenRec
    <2>2. CASE ~ShootDone(p) /\ ~(\E k \in Keys : ReleaseWrite(p, {k}))
      BY <2>2 DEF Launch, Connect, Die, Disconnect, Kill, GetWait, PromoteWait, Cancel
    <2> QED
      BY <2>1, <2>2
  <1>2. \A q \in Procs, x \in Slots : res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
    <2> SUFFICES ASSUME NEW q \in Procs, NEW x \in Slots PROVE res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
      OBVIOUS
    <2>1. CASE Disconnect(p)
      BY <1>0, <2>1 DEF Disconnect, TypeInv, ResType
    <2>2. CASE ~Disconnect(p)
      <3>1. UNCHANGED res
        BY <2>2 DEF Launch, Connect, Die, ShootDone, Kill, GetWait, PromoteWait, ReleaseWrite, Cancel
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
      BY <2>2 DEF Launch, Connect, Die, ShootDone, Kill, GetWait, PromoteWait, ReleaseWrite
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, ScopedNoGrants

LOCAL LEMMA ScopedTsRestart ==
  ASSUME IndInv,
         \/ TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
         \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
         \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
         \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
  PROVE  ScopedStep
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. UNCHANGED <<sess, ten, res>>
    BY DEF TsStart, TsDie, TsClose, TsReap, TsSettle, TsReserve,
           StartChunk, EndChunk, TsReport, Expire, BeginRestart, Agree, GiveUp, Handover, carried
  <1>2. \A id \in Ids : ten'[id].on =>
          ten[id].on /\ ten'[id].ret \subseteq ten[id].ret
          /\ (ten'[id].writer = ten[id].writer \/ ten'[id].writer = None)
          /\ ten'[id].standby \subseteq ten[id].standby
    BY <1>1
  <1>3. \A q \in Procs, x \in Slots : res'[q][x] \in Nat /\ res'[q][x] <= res[q][x]
    BY <1>0, <1>1 DEF TypeInv, ResType
  <1>4. \A t \in Tasks : ~(task[t].st = "free" /\ task'[t].st = "run")
    <2> SUFFICES ASSUME NEW t \in Tasks PROVE ~(task[t].st = "free" /\ task'[t].st = "run")
      OBVIOUS
    <2>1. CASE TsStart \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
               \/ BeginRestart \/ Agree \/ GiveUp
      BY <2>1 DEF TsStart, TsReserve, BeginRestart, Agree, GiveUp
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
    BY <1>0, <1>2, <1>3, <1>4, ScopedNoGrants

THEOREM StepScoped ==
  ASSUME IndInv, [Next]_vars
  PROVE  [ScopedStep]_vars
  <1>0. TypeInv
    BY DEF IndInv
  <1>1. CASE UNCHANGED vars
    BY <1>1
  <1>2. CASE \E h \in Heads :
               \/ HeadConnect(h) \/ HeadDisconnect(h) \/ ClaimWait(h)
               \/ \E cl \in Claimants, S \in SUBSET Scopes, e \in Epochs, R \in SUBSET Epochs :
                     e \notin R /\ Claim(h, cl, S, e, R)
               \/ \E e \in Epochs, S \in SUBSET Scopes : S # {} /\ Unclaim(h, e, S)
               \/ \E E \in SUBSET Epochs : E # {} /\ (Publish(h, E) \/ KeepWeights(h, E, {}))
    BY <1>2, ScopedHeadActions
  <1>3. CASE TsStart \/ TsDie \/ TsClose \/ TsReap \/ TsSettle
             \/ (\E g \in Gpus, i \in Items, b \in Bytes \cup {0} : TsReserve(g, {<<i, b>>}))
             \/ (\E t \in Tasks : StartChunk(t) \/ EndChunk(t) \/ TsReport(t) \/ Expire(t))
             \/ BeginRestart \/ Agree \/ GiveUp \/ Handover
    BY <1>3, ScopedTsRestart
  <1>4. CASE \E p \in Procs :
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
    <2>1. PICK p \in Procs :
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
      BY <1>4
    <2>2. CASE (\E e \in Epochs, c \in {0, dep[Dep(p)].claim} : Launch(p, e, c))
               \/ Connect(p) \/ Die(p) \/ Disconnect(p) \/ ShootDone(p) \/ Kill(p)
               \/ (\E K \in SUBSET Ids : GetWait(p, K))
               \/ (\E id \in Ids : PromoteWait(p, id))
               \/ (\E k \in Keys : (\E id \in Ids : id[1] = k /\ Exists(id) /\ ten[id].writer = p) /\ ReleaseWrite(p, {k}))
               \/ (\E t \in Tasks : Cancel(p, t))
      BY <2>2, ScopedProcNoGrant
    <2>3. CASE \E K \in SUBSET Ids : Retain(p, K)
      <3>1. PICK K \in SUBSET Ids : Retain(p, K)
        BY <2>3
      <3>2. Holds(p) /\ UNCHANGED <<sess, res, task>>
        BY <3>1, HeldIffHolds DEF Retain
      <3>3. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on PROVE
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>0. ten[id] \in TenRec
          BY <1>0 DEF TypeInv, TenType
        <4>1. ten[id].on /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
              /\ ten'[id].pub = ten[id].pub
          BY <3>1, <4>0 DEF Retain, Settle, Exists, NoTensor, TenRec
        <4>2. \A r \in ten'[id].ret \ ten[id].ret : id \in Visible(p, K) /\ r = Retainer(p)
          BY <3>1, <4>0, <4>1 DEF Retain, Settle, Exists, NoTensor, TenRec
        <4>3. \A r \in ten'[id].ret \ ten[id].ret : GrantOK(p, ten'[id])
          BY <3>2, <4>1, <4>2, SeesIffReads DEF Visible, GrantOK, Reads
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <1>0, <3>2, <3>3 DEF ScopedStep, TypeInv, ResType
    <2>4. CASE \E K \in SUBSET Ids, mode \in {"read", "write", "standby"} : K # {} /\ Get(p, K, mode)
      <3>1. PICK K \in SUBSET Ids, mode \in {"read", "write", "standby"} : Get(p, K, mode)
        BY <2>4
      <3>2. Holds(p) /\ UNCHANGED <<sess, res, task>>
        BY <3>1, HeldIffHolds, TensorAdmittedIff DEF Get
      <3>3. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on PROVE
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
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
          <5>2. /\ ten'[id].ret \ ten[id].ret \subseteq {Retainer(p)}
                /\ (ten'[id].writer # ten[id].writer => ten'[id].writer = p)
                /\ ten'[id].standby \ ten[id].standby \subseteq {p}
            BY <3>1, <4>2, <5>0 DEF Get, TenRec
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <3>2, <3>3 DEF ScopedStep, TypeInv, ResType
    <2>5. CASE \E k \in Keys, l \in Locs, size \in Sizes :
                 (\E s \in Storages : ~sto[s].on) /\ Put(p, {<<k, FreeStorage>>}, {<<FreeStorage, l, size>>})
      <3>1. PICK k \in Keys, l \in Locs, size \in Sizes :
              (\E s \in Storages : ~sto[s].on) /\ Put(p, {<<k, FreeStorage>>}, {<<FreeStorage, l, size>>})
        BY <2>5
      <3> DEFINE s0 == FreeStorage
                 id0 == <<k, l>>
                 r == Retainer(p)
                 creating == ~Exists(id0)
                 replacing == Exists(id0) /\ ~Sees(p, ten[id0])
      <3>2. Holds(p) /\ UNCHANGED <<sess, res, task>>
        BY <3>1, HeldIffHolds DEF Put
      <3>3. \A id \in Ids :
              ten'[id] = IF id = id0 THEN
                           IF creating
                           THEN [on |-> TRUE, acc |-> KeyAccess[k], ret |-> {r}, pub |-> <<Dep(p), proc[p].e>>,
                                 writer |-> IF KeyAccess[k] = "x" THEN p ELSE None, standby |-> {},
                                 sto |-> s0, wrote |-> IF KeyAccess[k] = "x" THEN {p} ELSE {}]
                           ELSE IF replacing
                           THEN [ten[id] EXCEPT !.ret = @ \cup {r}, !.pub = <<Dep(p), proc[p].e>>, !.sto = s0]
                           ELSE [ten[id] EXCEPT !.ret = @ \cup {r}]
                         ELSE ten[id]
        <4> DEFINE puts == {<<k, s0>>}
                   news == {<<s0, l, size>>}
                   new(s) == CHOOSE n \in news : n[1] = s
                   idOf(pt) == <<pt[1], new(pt[2])[2]>>
        <4>1. new(s0) = <<s0, l, size>> /\ idOf(<<k, s0>>) = id0
          OBVIOUS
        <4>2. \A id \in Ids : (\E pt \in puts : idOf(pt) = id) <=> id = id0
          BY <4>1
        <4>3. \A id \in Ids : (id = id0) => (CHOOSE q \in puts : idOf(q) = id) = <<k, s0>>
          BY <4>1
        <4> QED
          BY <3>1, <4>1, <4>2, <4>3 DEF Put
      <3>4. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r0 \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on PROVE
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r0 \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r0 /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>1. CASE id # id0
          BY <3>3, <4>1
        <4>2. CASE id = id0 /\ creating
          <5>1. Reads(p, ten'[id0]) /\ GrantOK(p, ten'[id0])
            BY <3>2, <3>3, <4>2 DEF Reads, GrantOK
          <5>2. ten'[id0].ret = {r} /\ ten'[id0].standby = {}
                /\ (ten'[id0].writer \in Procs => ten'[id0].writer = p)
            BY <3>3, <4>2
          <5> QED
            BY <4>2, <5>1, <5>2 DEF Exists, NoTensor
        <4>3. CASE id = id0 /\ replacing
          <5>0. ten[id0] \in TenRec
            BY <1>0, <4>3 DEF TypeInv, TenType
          <5>1. ten[id0].on /\ ten'[id0].pub = <<Dep(p), proc[p].e>> /\ Reads(p, ten'[id0]) /\ GrantOK(p, ten'[id0])
            BY <3>2, <3>3, <4>3, <5>0 DEF Exists, Reads, GrantOK, TenRec
          <5>2. ten'[id0].ret \ ten[id0].ret \subseteq {r}
                /\ ten'[id0].writer = ten[id0].writer /\ ten'[id0].standby = ten[id0].standby
            BY <3>3, <4>3, <5>0 DEF TenRec
          <5> QED
            BY <4>3, <5>1, <5>2
        <4>4. CASE id = id0 /\ Exists(id0) /\ Sees(p, ten[id0])
          <5>0. ten[id0] \in TenRec
            BY <1>0, <4>4 DEF TypeInv, TenType
          <5>1. ten[id0].on /\ ten'[id0].pub = ten[id0].pub /\ Reads(p, ten'[id0]) /\ GrantOK(p, ten'[id0])
            BY <3>2, <3>3, <4>4, <5>0, SeesIffReads DEF Exists, GrantOK, Reads, TenRec
          <5>2. ten'[id0].ret \ ten[id0].ret \subseteq {r}
                /\ ten'[id0].writer = ten[id0].writer /\ ten'[id0].standby = ten[id0].standby
            BY <3>3, <4>4, <5>0 DEF TenRec
          <5> QED
            BY <4>4, <5>1, <5>2
        <4> QED
          BY <4>1, <4>2, <4>3, <4>4
      <3>5. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
        BY <1>0, <3>2 DEF TypeInv, ResType
      <3>6. \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs) => Current(task'[t].owner)
        BY <3>2
      <3> QED
        BY <3>4, <3>5, <3>6 DEF ScopedStep
    <2>6. CASE \E id \in Ids : Promote(p, id)
      <3>1. PICK id0 \in Ids : Promote(p, id0)
        BY <2>6
      <3>2. Holds(p) /\ Exists(id0) /\ Reads(p, ten[id0]) /\ UNCHANGED <<sess, res, task>>
        BY <3>1, DesignOff, HeldIffHolds, SeesIffReads DEF Promote
      <3>3. ten' = [ten EXCEPT ![id0].writer = p, ![id0].standby = @ \ {p}, ![id0].wrote = @ \cup {p}]
        BY <3>1 DEF Promote
      <3>4. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        <4> SUFFICES ASSUME NEW id \in Ids, ten'[id].on PROVE
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
          OBVIOUS
        <4>1. CASE id # id0
          BY <1>0, <3>3, <4>1 DEF TypeInv, TenType
        <4>2. CASE id = id0
          <5>0. ten[id0] \in TenRec
            BY <1>0 DEF TypeInv, TenType
          <5>1. ten[id0].on /\ ten'[id0].pub = ten[id0].pub /\ ten'[id0].ret = ten[id0].ret
                /\ ten'[id0].standby \subseteq ten[id0].standby /\ ten'[id0].writer = p
            BY <1>0, <3>2, <3>3, <5>0 DEF Exists, TypeInv, TenType, TenRec
          <5>2. GrantOK(p, ten'[id0])
            BY <3>2, <5>1 DEF GrantOK, Reads
          <5> QED
            BY <4>2, <5>1, <5>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>0, <3>2, <3>4 DEF ScopedStep, TypeInv, ResType
    <2>7. CASE \E g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
                 Reserve(p, g, lim, {<<i, b>>})
      <3>1. PICK g \in Gpus, lim \in Limits \cup {0}, i \in Items, b \in Bytes \cup {0} :
              Reserve(p, g, lim, {<<i, b>>})
        BY <2>7
      <3>2. Current(p) /\ UNCHANGED <<sess, ten, task>> /\ \A q \in Procs : q # p => res'[q] = res[q]
        BY <1>0, <3>1, AdmittedIff DEF Reserve, TypeInv, ResType
      <3>3. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
        BY <1>0, <3>2 DEF TypeInv, ResType
      <3> QED
        BY <3>2, <3>3 DEF ScopedStep
    <2>8. CASE \E t \in Tasks, src, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
                 Submit(p, t, {src}, {dst}, prio, dl)
      <3>1. PICK t0 \in Tasks, src \in Ids, dst \in Ids, prio \in Priorities, dl \in BOOLEAN :
              Submit(p, t0, {src}, {dst}, prio, dl)
        BY <2>8
      <3>2. Current(p) /\ UNCHANGED <<sess, ten, res>>
            /\ task'[t0].owner = p
            /\ (\A t \in Tasks : t # t0 => task'[t] = task[t])
        BY <1>0, <3>1, AdmittedIff DEF Submit, TypeInv, TaskType
      <3>3. \A id \in Ids : ten'[id].on =>
              LET t == ten'[id]
                  before == IF ten[id].on THEN ten[id] ELSE NoTensor
              IN /\ \A r \in t.ret \ before.ret : \E q \in Procs : Retainer(q) = r /\ GrantOK(q, t)
                 /\ (t.writer # before.writer /\ t.writer \in Procs) => GrantOK(t.writer, t)
                 /\ \A q \in t.standby \ before.standby : GrantOK(q, t)
        BY <3>2
      <3>4. \A q \in Procs : (\E x \in Slots : res'[q][x] > res[q][x]) => Current(q)
        BY <1>0, <3>2 DEF TypeInv, ResType
      <3>5. \A t \in Tasks : (task[t].st = "free" /\ task'[t].st = "run" /\ task'[t].owner \in Procs) => Current(task'[t].owner)
        <4> SUFFICES ASSUME NEW t \in Tasks, task[t].st = "free", task'[t].st = "run", task'[t].owner \in Procs
                     PROVE  Current(task'[t].owner)
          OBVIOUS
        <4>1. CASE t = t0
          BY <3>2, <4>1 DEF Current
        <4>2. CASE t # t0
          BY <3>2, <4>2
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>3, <3>4, <3>5 DEF ScopedStep
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Next
=============================================================================
