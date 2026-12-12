------------------------------- MODULE KvStep6 -------------------------------
(***************************************************************************)
(* The inductive step of IndInv for the buffer pool's taking of a stamped  *)
(* request: TakeRelease, TakeDetach, TakeCommit, TakeFinish and TakeLend.  *)
(***************************************************************************)
EXTENDS KvInductive, KvProof, KvFrame, TLAPS

USE Sizes, Design
(* A reader's row, the readers of an owner's class and the host blocks a  *)
(* lend holds are read through.                                           *)
USE DEF ReaderRow, ReadersOf, HostHeld

(* Taking a request keeps CrossingsOk when it adds no crossing, leaves the *)
(* crossings' tasks, the copies, groups, caches and validity alone,        *)
(* attaches no owner, lends no owner whose crossing waits or runs, and     *)
(* keeps the allocation of what a crossing holds.                          *)
LEMMA CrossingsTake ==
  ASSUME CrossingsOk,
         \A d \in deferred' : d.kind = "replicate" => d \in deferred,
         Crossings' = Crossings,
         UNCHANGED <<copies, ogroup, lost, cache, vis, valid, trial>>,
         \A o \in Owners : ostate[o] # "new" => ostate'[o] # "new",
         \A o \in Owners :
           (\/ \E d \in deferred : d.kind = "replicate" /\ d.o = o
            \/ \E t \in tasks : t.kind = "replicate" /\ t.o = o) => (Lending(o)' => Lending(o)),
         \A d \in deferred : d.kind = "replicate" => \A u \in d.units : alloc'[u] = alloc[u],
         \A t \in tasks : t.kind = "replicate" => \A u \in t.writes : alloc'[u] = alloc[u]
  PROVE  CrossingsOk'
  <1>1. \A d \in deferred' : CrossWaitOk(d)'
    <2> SUFFICES ASSUME NEW d \in deferred', d.kind = "replicate" PROVE CrossWaitOk(d)'
      BY DEF CrossWaitOk
    <2>1. d \in deferred /\ CrossWaitOk(d)
      BY CrossingsOkEach
    <2>2. ~Lending(d.o)'
      BY <2>1 DEF CrossWaitOk
    <2> QED
      BY <2>1, <2>2 DEF CrossWaitOk, MadeBy
  <1>2. \A t \in tasks' : CrossTaskOk(t)'
    <2>0. \A x : (x \in tasks' /\ x.kind = "replicate") <=> (x \in tasks /\ x.kind = "replicate")
      BY DEF Crossings
    <2> SUFFICES ASSUME NEW t \in tasks, t.kind = "replicate" PROVE CrossTaskOk(t)'
      BY <2>0 DEF CrossTaskOk
    <2>1. CrossTaskOk(t)
      BY CrossingsOkEach
    <2>2. ~Lending(t.o)'
      BY <2>1 DEF CrossTaskOk
    <2> QED
      BY <2>0, <2>1, <2>2 DEF CrossTaskOk, Mem
  <1> QED
    BY <1>1, <1>2, CrossingsOkEach

(* The tasks stay as IndInv describes them across a step that adds none,   *)
(* lends no owner that imports, keeps the allocation of what they hold and *)
(* where their blocks are valid, attaches no owner, keeps a lent live       *)
(* owner's lend, leaves an import's new blocks to it alone and its         *)
(* positions free, and leaves the host blocks of a lend or a transfer's    *)
(* borrow to it, at positions its owner's table leaves empty.              *)
LEMMA TasksStay ==
  ASSUME TasksOk,
         \A x \in tasks' : x \in tasks,
         UNCHANGED <<valid, lost>>,
         \A x \in tasks' : \A u \in x.units : alloc'[u] = alloc[u],
         \A x \in tasks : x.kind = "prefetch" => alloc'[x.h] = alloc[x.h],
         \A x \in tasks : x.kind = "put" => hcache'[x.k] = hcache[x.k] /\ vis'[x.k].h = vis[x.k].h,
         \A q \in Owners : ostate[q] # "new" => ostate'[q] # "new",
         \A q \in Owners : ostate'[q] = "live" => ostate[q] = "live",
         \A q \in Owners :
           (ostate'[q] = "live" /\ \E x \in tasks : x.kind = "lend" /\ x.o = q) =>
               \E x \in tasks' : x.kind = "lend" /\ x.o = q,
         \A x \in tasks : x.kind = "import" =>
           /\ \A u \in x.writes :
                /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                /\ \A k \in Keys : cache'[k] # u
                /\ \A d \in deferred' : u \notin d.units
                /\ \A c \in copies' : c.read # u /\ c.write # u
           /\ ~Lending(x.o)'
           /\ ostate'[x.o] = "live" =>
                \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])',
         \A x \in tasks : x.kind = "lost" =>
           \A u \in x.writes :
             /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
             /\ \A k \in Keys : cache'[k] # u
             /\ \A d \in deferred' : u \notin d.units
             /\ \A c \in copies' : c.read # u /\ c.write # u,
         \A x \in tasks' : x.kind = "lend" =>
           /\ ostate'[x.o] = "live" /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = x.o
           /\ \A y \in x.places : table'[x.o][y[1]] = Empty,
         \A x \in tasks' : (x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE)) =>
           \A u \in x.units :
             /\ \A d \in deferred' : u \notin d.units
             /\ \A c \in copies' : c.read # u /\ c.write # u
  PROVE  TasksOk'
  <1> SUFFICES ASSUME NEW t \in tasks' PROVE TaskOk(t)'
    BY TasksOkEach
  <1>1. t \in tasks /\ TaskOk(t)
    BY TasksOkEach
  <1>2. Reads(t) \subseteq t.units /\ (t.kind = "import" => t.writes \subseteq t.units)
    BY <1>1 DEF Reads, TaskOk
  <1>3. \A q \in Owners : Importing(q)' => Importing(q)
    BY DEF Importing
  <1>4. t.kind = "lend" =>
          /\ ostate'[t.o] = "live"
          /\ \A x \in tasks' : (x.kind = "lend" /\ x.o = t.o) => x = t
          /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = t.o
          /\ ~Importing(t.o)'
          /\ \A x \in t.places : table'[t.o][x[1]] = Empty
    BY <1>1, <1>3 DEF TaskOk
  <1>5. /\ (t.kind = "borrow" /\ t.to = NONE /\ ostate'[t.o] = "live") =>
             \E x \in tasks' : x.kind = "lend" /\ x.o = t.o
        /\ (t.kind = "borrow" /\ t.to # NONE) =>
             /\ ostate'[t.o] # "live"
             /\ \A x \in tasks' : (x.kind = "borrow" /\ x.to # NONE /\ x.o = t.o) => x = t
    BY <1>1 DEF TaskOk, Live
  <1>11. (t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)) => HostHeld(t)'
    BY <1>1 DEF TaskOk
  <1>6. t.kind = "import" =>
          /\ \A u \in t.writes :
               /\ alloc'[u] = t.o
               /\ \A o \in Owners, p \in Positions : table'[o][p].u # u
               /\ \A k \in Keys : cache'[k] # u
               /\ \A d \in deferred' : u \notin d.units
               /\ \A c \in copies' : c.read # u /\ c.write # u
               /\ \A x \in tasks' : x # t => u \notin x.units
          /\ \A x \in tasks' : (x.kind = "import" /\ x.o = t.o) => x = t
          /\ ~Lending(t.o)'
          /\ ostate'[t.o] = "live" =>
               \A x \in t.places : table'[t.o][x[1]] = Empty /\ ~CopyFor(t.o, x[1])'
    BY <1>1, <1>2 DEF TaskOk
  <1>7. \A u \in Reads(t) :
          /\ alloc'[u] \in Owners \cup {"shared"}
          /\ valid'[u] # {}
          /\ u \in HostUnits => alloc'[u] \in Owners
    BY <1>1, <1>2 DEF TaskOk
  <1>8. t.kind = "prefetch" =>
          /\ t.h \in HostUnits /\ alloc'[t.h] = "task"
          /\ \A x \in tasks' : (x.kind = "prefetch" /\ x.h = t.h) => x = t
    BY <1>1 DEF TaskOk
  <1>9. t.kind = "put" => t.h \in HostUnits /\ hcache'[t.k] = t.h /\ vis'[t.k].h = NONE
    BY <1>1 DEF TaskOk
  <1>10. t.kind = "lost" => OrphanOk(t)'
    <2> SUFFICES ASSUME t.kind = "lost" PROVE OrphanOk(t)'
      OBVIOUS
    <2>1. OrphanOk(t)
      BY <1>1 DEF TaskOk
    <2> QED
      BY <2>1 DEF OrphanOk
  <1> QED
    BY <1>1, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF TaskOk, Live

(* A step that only adds deferred work keeps every copy as CopiesOk       *)
(* states it, given that no copy's owner starts or stops lending and that  *)
(* a swap's block is held by no other owner's commit.                      *)
LEMMA CopiesDeferred ==
  ASSUME CopiesOk,
         UNCHANGED <<copies, ncopy, lost, launched, alloc, cache, hcache, valid, table, ostate,
                     ogroup, tasks>>,
         \A c \in copies : c.o \in Owners => Lending(c.o)' = Lending(c.o),
         \A c \in copies : c.kind = "swap" =>
           \A d \in deferred' : (d.kind = "commit" /\ c.read \in d.units) => d.o = c.o
  PROVE  CopiesOk'
  <1> SUFFICES ASSUME NEW c \in copies PROVE CopyOk(c)'
    BY CopiesOkEach
  <1>1. CopyOk(c)
    BY CopiesOkEach
  <1> QED
    BY <1>1 DEF CopyOk, Live

(* The host blocks a lend or a transfer holds are its own: no deferred     *)
(* work holds them and no copy reads or writes them; a lend's positions     *)
(* are empty in its owner's table.                                         *)
LEMMA LentHeld ==
  ASSUME TasksOk, NEW t \in tasks, t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)
  PROVE  /\ t.units \subseteq HostUnits /\ t.o \in Owners
         /\ t.places \subseteq Positions \X HostUnits
         /\ \A u \in t.units : /\ \A d \in deferred : u \notin d.units
                              /\ \A c \in copies : c.read # u /\ c.write # u
         /\ t.kind = "lend" => \A y \in t.places : table[t.o][y[1]] = Empty
  <1>1. TaskOk(t)
    BY TasksOkEach
  <1>2. HostHeld(t) /\ (t.kind = "lend" => \A y \in t.places : table[t.o][y[1]] = Empty)
    BY <1>1 DEF TaskOk
  <1>3. t.units \subseteq HostUnits
    BY <1>2 DEF HostHeld
  <1>4. t.o \in Owners
    BY <1>1 DEF TaskOk
  <1> QED
    BY <1>2, <1>3, <1>4 DEF HostHeld

-----------------------------------------------------------------------------
(* TakeFinish                                                              *)

(* The end of a copy that waits for its stamps.                            *)
FinishWait(r) ==
    [kind |-> "finish", units |-> {}, after |-> r.after,
     o |-> NONE, p |-> NONE, k |-> NONE, c |-> r.c, ok |-> r.ok,
     g |-> NONE, to |-> NONE]

LEMMA TakeFinish_Inv ==
  ASSUME IndInv, NEW r \in requests, TakeFinish(r), UNCHANGED rare
  PROVE  IndInv'
  <1>1. /\ r.kind = "finish" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ \/ UNCHANGED deferred
           \/ /\ \E c \in copies : c.id = r.c /\ GroupEpoch[c.g] = r.e
              /\ ~\E d \in deferred : d.kind = "finish" /\ d.c = r.c
              /\ deferred' = deferred \cup {FinishWait(r)}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks,
                       trial, member, valid, vis, dbt, launched, inflight, handoff, alloc,
                       sharedKey, remote, lost, bad>>
    BY DEF TakeFinish, Submittable, StampGroups, FinishWait, On, AllRules, rare
  <1>2. \A h \in handoff : ~Names(r, h)
    BY <1>1 DEF Names
  <1>3. CASE UNCHANGED deferred
    BY <1>1, <1>2, <1>3, TakeIdle DEF pool, rare
  <1>4. CASE /\ \E c \in copies : c.id = r.c /\ GroupEpoch[c.g] = r.e
             /\ ~\E d \in deferred : d.kind = "finish" /\ d.c = r.c
             /\ deferred' = deferred \cup {FinishWait(r)}
    <2> DEFINE nd == FinishWait(r)
    <2>1. /\ nd.kind = "finish" /\ nd.units = {} /\ nd.after = r.after /\ nd.c = r.c
          /\ nd.o = NONE /\ nd.p = NONE /\ nd.k = NONE /\ nd.g = NONE /\ nd.to = NONE
      BY DEF FinishWait
    <2>2. \A u : Held(u)' = Held(u)
      <3>1. \A u : (\E d \in deferred' : u \in d.units) = (\E d \in deferred : u \in d.units)
        BY <1>4, <2>1
      <3> QED
        BY <1>1, <3>1 DEF Held, HeldIn
    <2>3. \A o \in Owners : Lending(o)' = Lending(o) /\ Importing(o)' = Importing(o)
      BY <1>1, <1>4, <2>1 DEF Lending, Importing
    <2>4. TypeInv'
      <3>1. WorkTyped'
        <4>1. r.after \in Stamps /\ r.c \in 0 .. MaxCopies
          BY RequestTypes DEF RequestTyped
        <4> QED
          BY <1>1, <1>4, <2>1, <4>1, WorkTypes DEF WorkTyped, NONE
      <3>2. RequestTyped'
        BY <1>1, RequestTypes DEF RequestTyped
      <3> QED
        BY <1>1, <3>1, <3>2, UnitTypes, OwnerTypes, PlaneTypes, UnitTypedFrame, OwnerTypedFrame,
           PlaneTypedFrame, TypeInvNext
    <2>5. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
          /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ TrialVisibility' /\ NoBad'
      BY <1>1, <2>2, OutsideFrame, RegionsFrame, AllocOwnerFrame, SharedIffFrame,
         SharedCachedFrame, CacheSharedFrame, TablesFrame, OwnersOkFrame, TrialVisibilityFrame,
         NoBadFrame DEF IndInv, FreeClean, NoLeak, InRegion
    <2>6. RequestsOk' /\ LostOk'
      BY <1>1, <1>2, TakeCommon
    <2>7. DeferredOk'
      <3>1. SUFFICES ASSUME NEW d \in deferred' PROVE DeferOk(d)'
        BY DeferredOkEach
      <3>2. CASE d = nd
        <4>1. PICK c \in copies : c.id = r.c /\ GroupEpoch[c.g] = r.e
          BY <1>4
        <4>2. /\ c.seq > 0 => r.after[c.g] >= c.seq
              /\ c.seq = 0 => c.stopped
          BY <1>1, <4>1 DEF IndInv, RequestsOk
        <4> QED
          BY <1>1, <1>4, <2>1, <3>2, <4>1, <4>2 DEF DeferOk
      <3>3. CASE d # nd
        <4>1. d \in deferred /\ DeferOk(d)
          BY <1>4, <3>3, DeferredOkEach DEF IndInv
        <4>2. d.kind = "finish" => d.c # r.c
          BY <1>4, <4>1
        <4> QED
          BY <1>1, <1>4, <2>1, <2>3, <4>1, <4>2 DEF DeferOk
      <3> QED
        BY <3>2, <3>3
    <2>8. CopiesOk' /\ TasksOk'
      <3>1. CopiesOk'
        <4>1. \A c \in copies : c.kind = "swap" =>
                \A d \in deferred' : (d.kind = "commit" /\ c.read \in d.units) => d.o = c.o
          <5> SUFFICES ASSUME NEW c \in copies, c.kind = "swap", NEW d \in deferred',
                              d.kind = "commit", c.read \in d.units
                       PROVE  d.o = c.o
            OBVIOUS
          <5>1. d \in deferred
            BY <1>4, <2>1
          <5> QED
            BY <5>1, CopiesOkEach DEF IndInv, CopyOk
        <4> QED
          BY <1>1, <2>3, <4>1, CopiesDeferred DEF IndInv
      <3>2. TasksOk'
        <4>1. SUFFICES ASSUME NEW t \in tasks PROVE TaskOk(t)'
          BY <1>1, TasksOkEach
        <4>2. TaskOk(t)
          BY TasksOkEach DEF IndInv
        <4>3. t.kind = "lost" => OrphanOk(t)'
          <5>1. t.kind = "lost" => OrphanOk(t)
            BY <4>2 DEF TaskOk
          <5> QED
            BY <1>1, <1>4, <2>1, <5>1 DEF OrphanOk
        <4> QED
          BY <1>1, <1>4, <2>1, <2>3, <4>2, <4>3 DEF TaskOk, Live, TableUnits, Mem, CopyFor
      <3> QED
        BY <3>1, <3>2
    <2>11. CrossingsOk' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
      <3>0. Crossings' = Crossings /\ HandoffTasks' = HandoffTasks
        BY <1>1, HandoffTasksFrame
      <3>1. CrossingsOk'
        BY <1>1, <1>4, <2>1, <2>3, <3>0, CrossingsTake DEF IndInv
      <3>2. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
        BY <1>1, <3>0, CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame DEF IndInv
      <3> QED
        BY <3>1, <3>2
    <2>9. LendingUnmapped' /\ TablesMapped' /\ HandoffOk'
      <3>1. \A h \in handoff : (\E x \in requests' : Names(x, h)) = (\E x \in requests : Names(x, h))
        BY <1>1, <1>2
      <3>2. LendingUnmapped' /\ TablesMapped'
        BY <1>1, <1>4, <2>1, <2>3 DEF IndInv, LendingUnmapped, TablesMapped, Live, HoldsAt
      <3>3. HandoffOk'
        BY <1>1, <1>4, <2>1, <3>1 DEF IndInv, HandoffOk, Live, HoldsAt
      <3> QED
        BY <3>2, <3>3
    <2>10. BatchesOk'
      <3>1. SUFFICES ASSUME NEW b \in inflight PROVE BatchOk(b)'
        BY <1>1, BatchesOkEach
      <3>2. BatchOk(b)
        BY BatchesOkEach DEF IndInv
      <3>3. \A o \in Owners : \A u : Covered(b, o, u) => Covered(b, o, u)'
        BY <1>1, <1>4, <2>1 DEF Covered, Live, HoldsAt
      <3>4. \A o \in Owners, p \in Positions :
              (\A x \in requests :
                 FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
              => \A x \in requests' :
                   FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
        BY <1>1, <1>2, TakeCommon
      <3> QED
        BY <1>1, <1>4, <2>1, <2>2, <3>2, <3>3, <3>4 DEF BatchOk, Mem, IndInv, FreeClean
    <2> QED
      BY <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11 DEF IndInv
  <1> QED
    BY <1>1, <1>3, <1>4

-----------------------------------------------------------------------------
(* TakeLend                                                                *)

(* A lend that waits for its stamps.                                       *)
LendWait(r) ==
    [kind |-> "lend", units |-> {}, after |-> r.after,
     o |-> r.o, p |-> NONE, k |-> NONE, c |-> 0, ok |-> FALSE,
     g |-> NONE, to |-> NONE]

LEMMA TakeLend_Inv ==
  ASSUME IndInv, NEW r \in requests, TakeLend(r), UNCHANGED rare
  PROVE  IndInv'
  <1>1. /\ r.kind = "lend" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ handoff' = Kept(r)
        /\ \/ UNCHANGED deferred
           \/ /\ Live(r.o) /\ OwnerEpoch[r.o] = r.e
              /\ ~Moving(r.o) /\ ~Replicating(r.o) /\ ~\E c \in copies : c.o = r.o
              /\ deferred' = deferred \cup {LendWait(r)}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks,
                       trial, member, valid, vis, dbt, launched, inflight, alloc, sharedKey,
                       remote, lost, bad>>
    BY DEF TakeLend, Submittable, StampGroups, LendWait, OwnSession, Live, On, AllRules,
           rare
  <1>2. handoff' \subseteq handoff /\ \A h \in handoff' : ~Names(r, h)
    BY <1>1 DEF Kept
  <1>3. CASE UNCHANGED deferred
    BY <1>1, <1>2, <1>3, TakeIdle DEF pool, rare
  <1>4. CASE /\ Live(r.o) /\ OwnerEpoch[r.o] = r.e
             /\ ~Moving(r.o) /\ ~Replicating(r.o) /\ ~\E c \in copies : c.o = r.o
             /\ deferred' = deferred \cup {LendWait(r)}
    <2> DEFINE nd == LendWait(r)
    <2>0. r.o \in Owners /\ r.after \in Stamps
      BY <1>1, RequestTypes DEF RequestTyped
    <2>1. /\ nd.kind = "lend" /\ nd.units = {} /\ nd.after = r.after /\ nd.o = r.o
          /\ nd.to = NONE /\ nd.p = NONE /\ nd.k = NONE /\ nd.c = 0 /\ nd.g = NONE
      BY DEF LendWait
    <2>2. \A u : Held(u)' = Held(u)
      <3>1. \A u : (\E d \in deferred' : u \in d.units) = (\E d \in deferred : u \in d.units)
        BY <1>4, <2>1
      <3> QED
        BY <1>1, <3>1 DEF Held, HeldIn
    <2>3. /\ \A o \in Owners : Lending(o)' = (Lending(o) \/ o = r.o)
          /\ \A o \in Owners : Importing(o)' = Importing(o)
          /\ ~Lending(r.o) /\ ~Importing(r.o)
      BY <1>1, <1>4, <2>1 DEF Lending, Importing, Moving
    <2>4. /\ \A g \in Groups, p \in Rows : dbt[g][r.o][p].u = NONE
          /\ \A b \in inflight : b.g \in r.sg => b.g \in r.by
      BY <1>1, <1>4, <2>0, Submitted DEF TakesRow
    <2>5. \A h \in handoff' : h.o # r.o
      BY <1>1, <1>4 DEF Kept, Names
    <2>6. \A t \in tasks : t.kind \in {"lend", "import"} => t.o # r.o
      BY <2>3 DEF Lending, Importing
    <2>7. \A h \in handoff' : (\E x \in requests' : Names(x, h)) = (\E x \in requests : Names(x, h))
      BY <1>1, <1>2
    <2>8. TypeInv'
      <3>1. WorkTyped'
        BY <1>1, <1>4, <2>0, <2>1, WorkTypes DEF WorkTyped, NONE, Stamps
      <3>2. RequestTyped'
        BY <1>1, <1>2, RequestTypes DEF RequestTyped
      <3> QED
        BY <1>1, <3>1, <3>2, UnitTypes, OwnerTypes, PlaneTypes, UnitTypedFrame, OwnerTypedFrame,
           PlaneTypedFrame, TypeInvNext
    <2>9. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
          /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ TrialVisibility' /\ NoBad'
      BY <1>1, <2>2, OutsideFrame, RegionsFrame, AllocOwnerFrame, SharedIffFrame,
         SharedCachedFrame, CacheSharedFrame, TablesFrame, OwnersOkFrame, TrialVisibilityFrame,
         NoBadFrame DEF IndInv, FreeClean, NoLeak, InRegion
    <2>10. RequestsOk' /\ LostOk'
      BY <1>1, <1>2, TakeCommon
    <2>11. DeferredOk'
      <3>1. SUFFICES ASSUME NEW d \in deferred' PROVE DeferOk(d)'
        BY DeferredOkEach
      <3>2. CASE d = nd
        BY <1>1, <1>4, <2>0, <2>1, <2>3, <3>2 DEF DeferOk, Live
      <3>3. CASE d # nd
        <4>1. d \in deferred /\ DeferOk(d)
          BY <1>4, <3>3, DeferredOkEach DEF IndInv
        <4> QED
          BY <1>1, <1>4, <2>1, <2>3, <4>1 DEF DeferOk
      <3> QED
        BY <3>2, <3>3
    <2>12. CopiesOk' /\ TasksOk'
      <3>1. CopiesOk'
        <4>2. \A x \in copies : x.o # r.o
          BY <1>4
        <4>3. \A x \in copies : x.kind = "swap" =>
                \A d \in deferred' : (d.kind = "commit" /\ x.read \in d.units) => d.o = x.o
          <5> SUFFICES ASSUME NEW x \in copies, x.kind = "swap", NEW d \in deferred',
                              d.kind = "commit", x.read \in d.units
                       PROVE  d.o = x.o
            OBVIOUS
          <5>1. d \in deferred
            BY <1>4, <2>1
          <5> QED
            BY <5>1, CopiesOkEach DEF IndInv, CopyOk
        <4>4. \A x \in copies : x.o \in Owners => Lending(x.o)' = Lending(x.o)
          <5> SUFFICES ASSUME NEW x \in copies, x.o \in Owners
                       PROVE  Lending(x.o)' = Lending(x.o)
            OBVIOUS
          <5>1. x.o # r.o
            BY <4>2
          <5> QED
            BY <2>3, <5>1 DEF Lending
        <4> QED
          BY <1>1, <4>3, <4>4, CopiesDeferred DEF IndInv
      <3>2. TasksOk'
        <4>0. TasksOk
          BY DEF IndInv
        <4>1. /\ \A x \in tasks' : x \in tasks
              /\ \A x \in tasks : \A u \in x.units : alloc'[u] = alloc[u]
              /\ \A x \in tasks : x.kind = "prefetch" => alloc'[x.h] = alloc[x.h]
              /\ \A x \in tasks : x.kind = "put" =>
                   hcache'[x.k] = hcache[x.k] /\ vis'[x.k].h = vis[x.k].h
              /\ \A q \in Owners : ostate[q] # "new" => ostate'[q] # "new"
              /\ \A q \in Owners : ostate'[q] = "live" => ostate[q] = "live"
          BY <1>1
        <4>2. \A q \in Owners :
                (ostate'[q] = "live" /\ \E x \in tasks : x.kind = "lend" /\ x.o = q) =>
                    /\ \E x \in tasks' : x.kind = "lend" /\ x.o = q
                    /\ TableUnits(q)' = TableUnits(q)
          BY <1>1 DEF TableUnits
        <4>3. \A x \in tasks : x.kind = "import" =>
                /\ \A u \in x.writes :
                     /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                     /\ \A k \in Keys : cache'[k] # u
                     /\ \A d \in deferred' : u \notin d.units
                     /\ \A c \in copies' : c.read # u /\ c.write # u
                /\ ~Lending(x.o)'
                /\ ostate'[x.o] = "live" =>
                     \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
          <5> SUFFICES ASSUME NEW x \in tasks, x.kind = "import"
                       PROVE  /\ \A u \in x.writes :
                                   /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                                   /\ \A k \in Keys : cache'[k] # u
                                   /\ \A d \in deferred' : u \notin d.units
                                   /\ \A c \in copies' : c.read # u /\ c.write # u
                              /\ ~Lending(x.o)'
                              /\ ostate'[x.o] = "live" =>
                                   \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
            OBVIOUS
          <5>1. TaskOk(x) /\ x.o \in Owners /\ x.o # r.o
            BY <2>6, TasksOkEach DEF IndInv, TaskOk
          <5>2. ~Lending(x.o)'
            BY <2>3, <5>1 DEF TaskOk
          <5> QED
            BY <1>1, <1>4, <2>1, <5>1, <5>2 DEF TaskOk, Live, CopyFor
        <4>4. \A x \in tasks' : x.kind = "lend" =>
                ostate'[x.o] = "live" /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = x.o
          <5> SUFFICES ASSUME NEW x \in tasks', x.kind = "lend"
                       PROVE  ostate'[x.o] = "live" /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = x.o
            OBVIOUS
          <5>1. x \in tasks /\ x.o # r.o /\ Live(x.o) /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = x.o
            BY <1>1, <2>6 DEF IndInv, TasksOk
          <5> QED
            BY <1>1, <1>4, <2>1, <5>1 DEF Live
        (* The lend that waits holds nothing, so no block a lost import wrote. *)
        <4>5. \A x \in tasks : x.kind = "lost" =>
                \A u \in x.writes :
                  /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                  /\ \A k \in Keys : cache'[k] # u
                  /\ \A d \in deferred' : u \notin d.units
                  /\ \A c \in copies' : c.read # u /\ c.write # u
          BY <1>1, <1>4, <2>1 DEF IndInv, TasksOk
        (* The lend that waits holds nothing, and no table changes.         *)
        <4>6. /\ UNCHANGED <<valid, lost>>
              /\ \A x \in tasks' : x.kind = "lend" => \A y \in x.places : table'[x.o][y[1]] = Empty
              /\ \A x \in tasks' : (x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE)) =>
                   \A u \in x.units :
                     /\ \A d \in deferred' : u \notin d.units
                     /\ \A c \in copies' : c.read # u /\ c.write # u
          <5>1. \A d \in deferred' : d \in deferred \/ d.units = {}
            BY <1>4, <2>1
          <5> QED
            BY <1>1, <5>1, LentHeld DEF IndInv
        <4> QED
          BY <4>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, TasksStay
      <3> QED
        BY <3>1, <3>2
    <2>16. CrossingsOk' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
      <3>0. Crossings' = Crossings /\ HandoffTasks' = HandoffTasks
        BY <1>1, HandoffTasksFrame
      <3>1. \A o \in Owners :
              (\/ \E d \in deferred : d.kind = "replicate" /\ d.o = o
               \/ \E t \in tasks : t.kind = "replicate" /\ t.o = o) => o # r.o
        BY <1>4 DEF Replicating
      <3>2. CrossingsOk'
        BY <1>1, <1>4, <2>1, <2>3, <3>0, <3>1, CrossingsTake DEF IndInv
      <3>3. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
        BY <1>1, <3>0, CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame DEF IndInv
      <3> QED
        BY <3>2, <3>3
    <2>13. LendingUnmapped'
      <3>1. \A x \in deferred : x.kind = "lend" => x.o # r.o
        BY <2>3 DEF Lending
      <3>2. \A o \in Owners : Lending(o)' =>
              /\ \A g \in Groups, p \in Rows : dbt'[g][o][p].u = NONE
              /\ \A h \in handoff' : h.o # o
              /\ \A x, y \in deferred' :
                   (x.kind = "lend" /\ y.kind = "lend" /\ x.o = o /\ y.o = o) => x = y
        <4> SUFFICES ASSUME NEW o \in Owners, Lending(o)'
                     PROVE  /\ \A g \in Groups, p \in Rows : dbt'[g][o][p].u = NONE
                            /\ \A h \in handoff' : h.o # o
                            /\ \A x, y \in deferred' :
                                 (x.kind = "lend" /\ y.kind = "lend" /\ x.o = o /\ y.o = o) => x = y
          OBVIOUS
        <4>1. CASE o = r.o
          BY <1>1, <1>4, <2>1, <2>4, <2>5, <3>1, <4>1
        <4>2. CASE o # r.o
          <5>1. Lending(o)
            BY <2>3, <4>2
          <5> QED
            BY <1>1, <1>2, <1>4, <2>1, <4>2, <5>1 DEF IndInv, LendingUnmapped
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>2 DEF LendingUnmapped
    <2>14. TablesMapped' /\ HandoffOk'
      BY <1>1, <1>2, <1>4, <2>1, <2>7 DEF IndInv, TablesMapped, HandoffOk, Live, HoldsAt
    <2>15. BatchesOk'
      <3>1. SUFFICES ASSUME NEW b \in inflight PROVE BatchOk(b)'
        BY <1>1, BatchesOkEach
      <3>2. BatchOk(b)
        BY BatchesOkEach DEF IndInv
      <3>3. \A o \in Owners : \A u : Covered(b, o, u) => Covered(b, o, u)'
        <4> SUFFICES ASSUME NEW o \in Owners, NEW u, Covered(b, o, u) PROVE Covered(b, o, u)'
          OBVIOUS
        <4>1. CASE /\ Live(o) /\ (ogroup[o] = b.g \/ b.g \in ReadersOf(o))
                   /\ \E p \in Rows :
                        /\ HoldsAt(o, p, u)
                        /\ \A x \in requests :
                             TakesRow(x, o, p) =>
                                 b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
                   /\ \A d \in deferred : (d.kind = "lend" /\ d.o = o) => d.after[b.g] >= b.seq
                   /\ ~\E t \in tasks : t.kind = "lend" /\ t.o = o
          <5>1. o = r.o => r.after[b.g] >= b.seq
            BY <1>1, <1>4, <4>1 DEF TakesRow
          <5> QED
            BY <1>1, <1>4, <2>1, <4>1, <5>1 DEF Covered, Live, HoldsAt
        <4>2. CASE \E d \in deferred : d.kind = "release" /\ u \in d.units /\ d.after[b.g] >= b.seq
          BY <1>4, <4>2 DEF Covered
        <4> QED
          BY <4>1, <4>2 DEF Covered
      <3>4. \A o \in Owners, p \in Positions :
              (\A x \in requests :
                 FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
              => \A x \in requests' :
                   FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
        BY <1>1, <1>2, TakeCommon
      <3> QED
        BY <1>1, <1>4, <2>1, <2>2, <3>2, <3>3, <3>4 DEF BatchOk, Mem, IndInv, FreeClean
    <2> QED
      BY <2>8, <2>9, <2>10, <2>11, <2>12, <2>13, <2>14, <2>15, <2>16 DEF IndInv
  <1> QED
    BY <1>1, <1>3, <1>4

-----------------------------------------------------------------------------
(* TakeCommit                                                              *)

(* A commit that waits for its stamps holding the block it was taken for.  *)
CommitWait(r) ==
    [kind |-> "commit", units |-> {table[r.o][r.p].u}, after |-> r.after,
     o |-> r.o, p |-> r.p, k |-> r.k, c |-> 0, ok |-> FALSE,
     g |-> ogroup[r.o], to |-> NONE]

LEMMA TakeCommit_Inv ==
  ASSUME IndInv, NEW r \in requests, TakeCommit(r), UNCHANGED rare
  PROVE  IndInv'
  <1>1. /\ r.kind = "commit" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ handoff' = Kept(r)
        /\ \/ UNCHANGED deferred
           \/ /\ Live(r.o) /\ table[r.o][r.p].k = "private" /\ OwnerEpoch[r.o] = r.e
              /\ ~Moving(r.o)
              /\ ~\E d \in deferred : d.kind = "commit" /\ d.o = r.o /\ d.p = r.p
              /\ deferred' = deferred \cup {CommitWait(r)}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks,
                       trial, member, valid, vis, dbt, launched, inflight, alloc, sharedKey,
                       remote, lost, bad>>
    BY DEF TakeCommit, Submittable, StampGroups, CommitWait, OwnSession, Live, On, AllRules,
           rare
  <1>2. handoff' \subseteq handoff /\ \A h \in handoff' : ~Names(r, h)
    BY <1>1 DEF Kept
  <1>3. CASE UNCHANGED deferred
    BY <1>1, <1>2, <1>3, TakeIdle DEF pool, rare
  <1>4. CASE /\ Live(r.o) /\ table[r.o][r.p].k = "private" /\ OwnerEpoch[r.o] = r.e
             /\ ~Moving(r.o)
             /\ ~\E d \in deferred : d.kind = "commit" /\ d.o = r.o /\ d.p = r.p
             /\ deferred' = deferred \cup {CommitWait(r)}
    <2>1. PICK nd : nd = CommitWait(r)
      OBVIOUS
    <2> DEFINE u == table[r.o][r.p].u
    <2>2. /\ r.o \in Owners /\ r.p \in Positions /\ r.k \in Keys /\ r.after \in Stamps
          /\ ogroup[r.o] \in Groups /\ OwnerEpoch[r.o] \notin lost
      BY <1>1, <1>4, RequestTypes DEF RequestTyped, IndInv, OwnersOk
    <2>3. /\ nd.kind = "commit" /\ nd.units = {u} /\ nd.after = r.after /\ nd.o = r.o
          /\ nd.p = r.p /\ nd.k = r.k /\ nd.c = 0 /\ nd.g = ogroup[r.o] /\ nd.to = NONE
      BY <2>1 DEF CommitWait
    (* The block is private to the owner, at this position alone.          *)
    <2>4. /\ u \in Units /\ alloc[u] = r.o /\ Held(u)
          /\ \A o \in Owners, p \in Positions :
               table[o][p].u = u => o = r.o /\ p = r.p /\ table[o][p].k = "private"
          /\ \A c \in copies : c.write # u
          /\ \A e \in deferred : e.kind = "commit" => u \notin e.units
      <3>1. u \in Units /\ alloc[u] = r.o
        BY <1>4, <2>2 DEF IndInv, Tables
      <3>2. \A o \in Owners, p \in Positions :
              table[o][p].u = u => o = r.o /\ p = r.p /\ table[o][p].k = "private"
        <4> SUFFICES ASSUME NEW o \in Owners, NEW p \in Positions, table[o][p].u = u
                     PROVE  o = r.o /\ p = r.p /\ table[o][p].k = "private"
          OBVIOUS
        <4>1. table[o][p].k = "private"
          BY <2>2, <3>1, OwnerTypes DEF IndInv, Tables, OwnerTyped, Empty, Private, Shared, NONE
        <4>2. o = r.o
          BY <3>1, <4>1 DEF IndInv, Tables
        <4> QED
          BY <1>4, <2>2, <4>1, <4>2 DEF IndInv, Tables
      <3>3. \A c \in copies : c.write # u
        <4> SUFFICES ASSUME NEW c \in copies, c.write = u PROVE FALSE
          OBVIOUS
        <4>1. CopyOk(c)
          BY CopiesOkEach DEF IndInv
        <4>2. ~c.fill
          <5>1. c.fill /\ c.kind = "load" => alloc[cache[c.k]] = "shared"
            BY <4>1, UnitTypes, WorkTypes DEF CopyOk, IndInv, CacheShared, SharedIff, UnitTyped,
                                              WorkTyped, AllUnits
          <5> QED
            BY <2>2, <3>1, <4>1, <5>1 DEF CopyOk
        <4> QED
          BY <2>2, <4>1, <4>2 DEF CopyOk
      <3>4. \A e \in deferred : e.kind = "commit" => u \notin e.units
        BY <1>4, <2>2, <3>2 DEF IndInv, DeferredOk
      <3>5. Held(u)
        BY <2>2 DEF Held, HeldIn
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5
    <2>5. \A x : Held(x)' = Held(x)
      <3>1. \A x : (\E d \in deferred' : x \in d.units) = ((\E d \in deferred : x \in d.units) \/ x = u)
        BY <1>4, <2>1, <2>3
      <3>2. \A x : HeldIn(x, table, oslot, cache, hcache, deferred', copies, tasks)
                     = (HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks) \/ x = u)
        BY <3>1 DEF HeldIn
      <3>3. HeldIn(u, table, oslot, cache, hcache, deferred, copies, tasks)
        BY <2>2 DEF HeldIn
      <3>4. \A x : Held(x)' = HeldIn(x, table, oslot, cache, hcache, deferred', copies, tasks)
        BY <1>1 DEF Held
      <3>5. \A x : Held(x) = HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
        BY DEF Held
      <3> SUFFICES ASSUME NEW x PROVE Held(x)' = Held(x)
        OBVIOUS
      <3>6. CASE x = u
        BY <3>1, <3>3, <3>4, <3>5, <3>6 DEF HeldIn
      <3>7. CASE x # u
        <4>1. HeldIn(x, table, oslot, cache, hcache, deferred', copies, tasks)
                = HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
          BY <3>1, <3>7 DEF HeldIn
        <4> QED
          BY <3>4, <3>5, <4>1
      <3> QED
        BY <3>6, <3>7
    <2>6. \A o \in Owners : Lending(o)' = Lending(o) /\ Importing(o)' = Importing(o)
      BY <1>1, <1>4, <2>1, <2>3 DEF Lending, Importing
    <2>7. \A h \in handoff' : (\E x \in requests' : Names(x, h)) = (\E x \in requests : Names(x, h))
      BY <1>1, <1>2
    <2>8. TypeInv'
      <3>1. WorkTyped'
        BY <1>1, <1>4, <2>1, <2>2, <2>3, <2>4, WorkTypes DEF WorkTyped, NONE, AllUnits
      <3>2. RequestTyped'
        BY <1>1, <1>2, RequestTypes DEF RequestTyped
      <3> QED
        BY <1>1, <3>1, <3>2, UnitTypes, OwnerTypes, PlaneTypes, UnitTypedFrame, OwnerTypedFrame,
           PlaneTypedFrame, TypeInvNext
    <2>9. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
          /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ TrialVisibility' /\ NoBad'
      BY <1>1, <2>5, OutsideFrame, RegionsFrame, AllocOwnerFrame, SharedIffFrame,
         SharedCachedFrame, CacheSharedFrame, TablesFrame, OwnersOkFrame, TrialVisibilityFrame,
         NoBadFrame DEF IndInv, FreeClean, NoLeak, InRegion
    <2>10. RequestsOk' /\ LostOk'
      BY <1>1, <1>2, TakeCommon
    <2>11. DeferredOk'
      <3>1. SUFFICES ASSUME NEW d \in deferred' PROVE DeferOk(d)'
        BY DeferredOkEach
      <3>2. CASE d = nd
        <4>1. \A e \in deferred' : (e.kind = "commit" /\ e.units = {u}) => e = nd
          BY <1>4, <2>1, <2>4
        <4> QED
          BY <1>1, <1>4, <2>1, <2>2, <2>3, <2>4, <3>2, <4>1 DEF DeferOk
      <3>3. CASE d # nd
        <4>1. d \in deferred /\ DeferOk(d)
          BY <1>4, <2>1, <3>3, DeferredOkEach DEF IndInv
        <4>2. d.kind = "commit" => d.units # nd.units
          BY <2>3, <2>4, <4>1
        <4>3. /\ \A e \in deferred' : e \in deferred \/ e = nd
              /\ nd.kind = "commit"
          BY <1>4, <2>1, <2>3
        <4> QED
          BY <1>1, <2>6, <4>1, <4>2, <4>3 DEF DeferOk
      <3> QED
        BY <3>2, <3>3
    <2>12. CopiesOk' /\ TasksOk'
      <3>1. CopiesOk'
        (* A swap that reads the committed block is of the block's owner,   *)
        (* the owner whose commit waits.                                    *)
        <4>1. \A c \in copies : c.kind = "swap" =>
                \A d \in deferred' : (d.kind = "commit" /\ c.read \in d.units) => d.o = c.o
          <5> SUFFICES ASSUME NEW c \in copies, c.kind = "swap", NEW d \in deferred',
                              d.kind = "commit", c.read \in d.units
                       PROVE  d.o = c.o
            OBVIOUS
          <5>1. CopyOk(c)
            BY CopiesOkEach DEF IndInv
          <5>2. CASE d \in deferred
            BY <5>1, <5>2 DEF CopyOk
          <5>3. CASE d = nd
            <6>1. c.read = u /\ d.o = r.o
              BY <5>3, <2>3
            <6>2. alloc[c.read] \in {c.o, "shared"} /\ c.o \in Owners
              BY <5>1 DEF CopyOk
            <6> QED
              BY <6>1, <6>2, <2>2, <2>4
          <5> QED
            BY <1>4, <2>1, <5>2, <5>3
        <4> QED
          BY <1>1, <2>6, <4>1, CopiesDeferred DEF IndInv
      <3>2. TasksOk'
        <4>0. TasksOk
          BY DEF IndInv
        <4>1. /\ \A x \in tasks' : x \in tasks
              /\ \A x \in tasks : \A v \in x.units : alloc'[v] = alloc[v]
              /\ \A x \in tasks : x.kind = "prefetch" => alloc'[x.h] = alloc[x.h]
              /\ \A x \in tasks : x.kind = "put" =>
                   hcache'[x.k] = hcache[x.k] /\ vis'[x.k].h = vis[x.k].h
              /\ \A q \in Owners : ostate[q] # "new" => ostate'[q] # "new"
              /\ \A q \in Owners : ostate'[q] = "live" => ostate[q] = "live"
          BY <1>1
        <4>2. \A q \in Owners :
                (ostate'[q] = "live" /\ \E x \in tasks : x.kind = "lend" /\ x.o = q) =>
                    /\ \E x \in tasks' : x.kind = "lend" /\ x.o = q
                    /\ TableUnits(q)' = TableUnits(q)
          BY <1>1 DEF TableUnits
        (* The block the commit holds is a table's: no import writes it.   *)
        <4>3. \A x \in tasks : x.kind = "import" =>
                /\ \A v \in x.writes :
                     /\ \A q \in Owners, p \in Positions : table'[q][p].u # v
                     /\ \A k \in Keys : cache'[k] # v
                     /\ \A e \in deferred' : v \notin e.units
                     /\ \A c \in copies' : c.read # v /\ c.write # v
                /\ ~Lending(x.o)'
                /\ ostate'[x.o] = "live" =>
                     \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
          <5> SUFFICES ASSUME NEW x \in tasks, x.kind = "import"
                       PROVE  /\ \A v \in x.writes :
                                   /\ \A q \in Owners, p \in Positions : table'[q][p].u # v
                                   /\ \A k \in Keys : cache'[k] # v
                                   /\ \A e \in deferred' : v \notin e.units
                                   /\ \A c \in copies' : c.read # v /\ c.write # v
                              /\ ~Lending(x.o)'
                              /\ ostate'[x.o] = "live" =>
                                   \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
            OBVIOUS
          <5>1. TaskOk(x)
            BY TasksOkEach DEF IndInv
          <5>2. \A v \in x.writes : v # u
            BY <2>2, <5>1 DEF TaskOk
          <5>3. ~Lending(x.o)'
            BY <2>6, <5>1 DEF TaskOk
          <5> QED
            BY <1>1, <1>4, <2>1, <2>3, <5>1, <5>2, <5>3 DEF TaskOk, Live, CopyFor
        <4>4. \A x \in tasks' : x.kind = "lend" =>
                ostate'[x.o] = "live" /\ ~\E e \in deferred' : e.kind = "lend" /\ e.o = x.o
          <5> SUFFICES ASSUME NEW x \in tasks', x.kind = "lend"
                       PROVE  ostate'[x.o] = "live" /\ ~\E e \in deferred' : e.kind = "lend" /\ e.o = x.o
            OBVIOUS
          <5>1. x \in tasks /\ Live(x.o) /\ ~\E e \in deferred : e.kind = "lend" /\ e.o = x.o
            BY <1>1 DEF IndInv, TasksOk
          <5> QED
            BY <1>1, <1>4, <2>1, <2>3, <5>1 DEF Live
        (* Nor does a lost import write it, which is in no table.          *)
        <4>5. \A x \in tasks : x.kind = "lost" =>
                \A v \in x.writes :
                  /\ \A q \in Owners, p \in Positions : table'[q][p].u # v
                  /\ \A k \in Keys : cache'[k] # v
                  /\ \A e \in deferred' : v \notin e.units
                  /\ \A c \in copies' : c.read # v /\ c.write # v
          <5> SUFFICES ASSUME NEW x \in tasks, x.kind = "lost", NEW v \in x.writes
                       PROVE  /\ \A q \in Owners, p \in Positions : table'[q][p].u # v
                              /\ \A k \in Keys : cache'[k] # v
                              /\ \A e \in deferred' : v \notin e.units
                              /\ \A c \in copies' : c.read # v /\ c.write # v
            OBVIOUS
          <5>1. /\ \A q \in Owners, p \in Positions : table[q][p].u # v
                /\ \A k \in Keys : cache[k] # v
                /\ \A e \in deferred : v \notin e.units
                /\ \A c \in copies : c.read # v /\ c.write # v
            BY DEF IndInv, TasksOk
          <5>2. v # u
            BY <2>2, <5>1
          <5> QED
            BY <1>1, <1>4, <2>1, <2>3, <5>1, <5>2
        (* The commit holds a device block, and no table changes.           *)
        <4>6. /\ UNCHANGED <<valid, lost>>
              /\ \A x \in tasks' : x.kind = "lend" => \A y \in x.places : table'[x.o][y[1]] = Empty
              /\ \A x \in tasks' : (x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE)) =>
                   \A v \in x.units :
                     /\ \A e \in deferred' : v \notin e.units
                     /\ \A c \in copies' : c.read # v /\ c.write # v
          <5>1. u \in Units
            BY <2>4
          <5>2. \A d \in deferred' : d \in deferred \/ d.units = {u}
            BY <1>4, <2>1, <2>3
          <5> QED
            BY <1>1, <5>1, <5>2, LentHeld DEF IndInv
        <4> QED
          BY <4>0, <4>1, <4>2, <4>3, <4>4, <4>5, <4>6, TasksStay
      <3> QED
        BY <3>1, <3>2
    <2>13. LendingUnmapped'
      BY <1>1, <1>2, <1>4, <2>1, <2>3, <2>6 DEF IndInv, LendingUnmapped
    <2>17. CrossingsOk' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
      <3>0. Crossings' = Crossings /\ HandoffTasks' = HandoffTasks
        BY <1>1, HandoffTasksFrame
      <3>1. CrossingsOk'
        BY <1>1, <1>4, <2>1, <2>3, <2>6, <3>0, CrossingsTake DEF IndInv
      <3>2. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
        BY <1>1, <3>0, CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame DEF IndInv
      <3> QED
        BY <3>1, <3>2
    (* No executor may write the block and no completion kept gives the    *)
    (* right to: the request named every such row.                         *)
    <2>14. TablesMapped'
      <3>1. \A g \in Groups, p \in Rows :
              (dbt[g][r.o][p].u = u /\ p \in Positions /\ dbt[g][r.o][p].w) => FALSE
        <4> SUFFICES ASSUME NEW g \in Groups, NEW p \in Rows, dbt[g][r.o][p].u = u,
                            p \in Positions, dbt[g][r.o][p].w
                     PROVE  FALSE
          OBVIOUS
        <4>1. table[r.o][p].u = u
          BY <2>2, <2>4 DEF IndInv, TablesMapped, HoldsAt
        <4>2. p = r.p
          BY <2>2, <2>4, <4>1
        <4> QED
          BY <1>1, <1>4, <2>2, <2>4, <4>2, Submitted DEF FreezesRow
      <3>2. \A g \in Groups, o \in Owners, p \in Rows :
              (dbt[g][o][p].u = u /\ dbt[g][o][p].u # NONE) => o = r.o
        BY <2>4, OwnerTypes DEF IndInv, TablesMapped, HoldsAt, Rows, OwnerTyped
      <3> QED
        BY <1>1, <1>4, <2>1, <2>3, <3>1, <3>2 DEF IndInv, TablesMapped, Live, HoldsAt
    <2>15. HandoffOk'
      <3>1. \A h \in handoff' :
              ((~\E x \in requests : Names(x, h)) /\ h.p \in Positions /\ h.w) => h.u # u
        <4> SUFFICES ASSUME NEW h \in handoff', ~\E x \in requests : Names(x, h),
                            h.p \in Positions, h.w, h.u = u
                     PROVE  FALSE
          OBVIOUS
        <4>1. h \in handoff /\ h.o \in Owners /\ HoldsAt(h.o, h.p, u)
          BY <1>2, <2>4, RequestTypes DEF IndInv, HandoffOk, RequestTyped
        <4>2. h.o = r.o /\ h.p = r.p
          BY <2>4, <4>1 DEF HoldsAt
        <4> QED
          BY <1>1, <1>2, <1>4, <4>2 DEF Names
      <3> QED
        BY <1>1, <1>2, <1>4, <2>1, <2>3, <2>7, <3>1 DEF IndInv, HandoffOk, Live, HoldsAt
    <2>16. BatchesOk'
      <3>1. SUFFICES ASSUME NEW b \in inflight PROVE BatchOk(b)'
        BY <1>1, BatchesOkEach
      <3>2. BatchOk(b)
        BY BatchesOkEach DEF IndInv
      <3>3. \A o \in Owners : \A x : Covered(b, o, x) => Covered(b, o, x)'
        BY <1>1, <1>4, <2>1, <2>3 DEF Covered, Live, HoldsAt
      <3>4. \A o \in Owners, p \in Positions :
              (\A x \in requests :
                 FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
              => \A x \in requests' :
                   FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
        BY <1>1, <1>2, TakeCommon
      (* A batch that writes the block was covered by the request.         *)
      <3>5. \A y \in b.writes : y[2] = u => r.after[b.g] >= b.seq
        <4> SUFFICES ASSUME NEW y \in b.writes, y[2] = u PROVE r.after[b.g] >= b.seq
          OBVIOUS
        <4>1. y[1] = r.o
          BY <2>4, <3>2 DEF BatchOk
        <4>2. FreezesRow(r, y[1], r.p) /\ table[y[1]][r.p].u = y[2]
          BY <1>1, <1>4, <4>1 DEF FreezesRow
        <4> QED
          BY <1>1, <2>2, <3>2, <4>2 DEF BatchOk
      <3> QED
        BY <1>1, <1>4, <2>1, <2>3, <2>5, <3>2, <3>3, <3>4, <3>5 DEF BatchOk, Mem, IndInv,
                                                                      FreeClean
    <2> QED
      BY <2>8, <2>9, <2>10, <2>11, <2>12, <2>13, <2>14, <2>15, <2>16, <2>17 DEF IndInv
  <1> QED
    BY <1>1, <1>3, <1>4

-----------------------------------------------------------------------------
(* TakeRelease                                                             *)

(* A release that waits for its stamps, holding what it takes away.        *)
ReleaseWait(units, after) ==
    [kind |-> "release", units |-> units, after |-> after,
     o |-> NONE, p |-> NONE, k |-> NONE, c |-> 0, ok |-> FALSE,
     g |-> NONE, to |-> NONE]

(* The blocks a release takes away and the owner's table without them.     *)
RelUnits(r) == {table[r.o][p].u : p \in r.ps} \ {NONE}
RelTable(r) ==
    [table EXCEPT ![r.o] = [p \in Positions |-> IF p \in r.ps THEN Empty ELSE table[r.o][p]]]

LEMMA TakeRelease_Effect ==
  ASSUME NEW r \in requests, TakeRelease(r)
  PROVE  /\ r.kind = "release" /\ r.sg \subseteq r.by
         /\ requests' = requests \ {r}
         /\ handoff' = Kept(r)
         /\ UNCHANGED <<dbt, launched, inflight>>
         /\ \/ UNCHANGED <<pool, alloc, sharedKey>>
            \/ /\ Live(r.o) /\ OwnerEpoch[r.o] = r.e /\ ~Moving(r.o)
               /\ \A p \in r.ps : table[r.o][p] # Empty
               /\ table' = RelTable(r) /\ oslot' = oslot
               /\ \/ /\ ~Reached(r.after) /\ RelUnits(r) # {}
                     /\ deferred' = deferred \cup {ReleaseWait(RelUnits(r), r.after)}
                     /\ UNCHANGED <<free, alloc, sharedKey>>
                  \/ /\ ~(~Reached(r.after) /\ RelUnits(r) # {})
                     /\ DropWith(RelUnits(r), RelTable(r), oslot, cache, hcache, deferred, copies,
                                 tasks)
                     /\ UNCHANGED deferred
               /\ UNCHANGED <<ostate, ogroup, cache, hcache, copies, ncopy, tasks, trial, member,
                              valid, vis>>
  BY DEF TakeRelease, Submittable, StampGroups, ReleaseUnits, ReleaseWait, RelUnits, RelTable,
         OwnSession, Live, On, AllRules

(* What a release taken with effect says of its owner's table, the        *)
(* executors' tables and the completions it keeps.                         *)
LEMMA TakeRelease_Facts ==
  ASSUME IndInv, NEW r \in requests, r.kind = "release", r.sg \subseteq r.by,
         Live(r.o), OwnerEpoch[r.o] = r.e, ~Moving(r.o), \A p \in r.ps : table[r.o][p] # Empty
  PROVE  /\ r.o \in Owners /\ r.ps \subseteq Positions /\ r.after \in Stamps
         /\ \A x \in Owners, p \in Positions :
              RelTable(r)[x][p] = IF x = r.o /\ p \in r.ps THEN Empty ELSE table[x][p]
         /\ RelUnits(r) = {table[r.o][p].u : p \in r.ps}
         /\ RelUnits(r) \subseteq Units
         /\ \A u \in RelUnits(r) : alloc[u] = r.o \/ alloc[u] = "shared"
         (* A private block taken away is held by no other table entry.    *)
         /\ \A x \in Owners, p \in Positions :
              (table[x][p].k = "private" /\ table[x][p].u \in RelUnits(r)) =>
                  x = r.o /\ p \in r.ps
         /\ \A g \in Groups, p \in r.ps : dbt[g][r.o][p].u = NONE
         /\ \A h \in Kept(r) : ~(h.o = r.o /\ h.p \in r.ps)
         /\ \A t \in tasks : t.kind \in {"import", "lend", "borrow"} => t.o # r.o
         /\ \A d \in deferred : d.kind = "lend" => d.o # r.o
         /\ \A b \in inflight, p \in r.ps :
              (\A x \in requests :
                 TakesRow(x, r.o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
              => r.after[b.g] >= b.seq
  <1>0. OwnerTyped /\ RequestTyped
    BY OwnerTypes, RequestTypes
  <1>1. r.o \in Owners /\ r.ps \subseteq Positions /\ r.after \in Stamps
    BY <1>0 DEF RequestTyped
  <1>2. \A x \in Owners, p \in Positions :
          RelTable(r)[x][p] = IF x = r.o /\ p \in r.ps THEN Empty ELSE table[x][p]
    BY <1>0, <1>1 DEF RelTable, OwnerTyped
  <1>3. \A p \in r.ps : table[r.o][p].u \in Units /\ table[r.o][p].k # "none"
    BY <1>0, <1>1 DEF OwnerTyped, Empty, Private, Shared
  <1>4. RelUnits(r) = {table[r.o][p].u : p \in r.ps} /\ RelUnits(r) \subseteq Units
    BY <1>3 DEF RelUnits
  <1>5. \A p \in r.ps : alloc[table[r.o][p].u] = r.o \/ alloc[table[r.o][p].u] = "shared"
    BY <1>0, <1>1, <1>3 DEF IndInv, Tables, OwnerTyped, Empty, Private, Shared
  <1>6. \A x \in Owners, p \in Positions :
          (table[x][p].k = "private" /\ table[x][p].u \in RelUnits(r)) => x = r.o /\ p \in r.ps
    <2> SUFFICES ASSUME NEW x \in Owners, NEW p \in Positions, table[x][p].k = "private",
                        NEW q \in r.ps, table[x][p].u = table[r.o][q].u
                 PROVE  x = r.o /\ p \in r.ps
      BY <1>4
    <2>1. alloc[table[x][p].u] = x
      BY DEF IndInv, Tables
    <2>2. x = r.o
      BY <1>1, <1>5, <2>1 DEF IndInv, Tables
    <2>3. table[r.o][q].k # "shared"
      BY <1>1, <2>1, <2>2 DEF IndInv, Tables
    <2>4. table[r.o][q].k = "private"
      BY <1>0, <1>1, <1>3, <2>3 DEF OwnerTyped, Empty, Private, Shared
    <2> QED
      BY <1>1, <2>2, <2>4 DEF IndInv, Tables
  <1>7. \A g \in Groups, p \in r.ps : dbt[g][r.o][p].u = NONE
    BY <1>1, Submitted DEF TakesRow, Rows
  <1>8. \A h \in Kept(r) : ~(h.o = r.o /\ h.p \in r.ps)
    BY DEF Kept, Names
  <1>9. /\ \A t \in tasks : t.kind \in {"import", "lend", "borrow"} => t.o # r.o
        /\ \A d \in deferred : d.kind = "lend" => d.o # r.o
    <2>1. /\ \A t \in tasks : t.kind \in {"import", "lend"} => t.o # r.o
          /\ \A d \in deferred : d.kind = "lend" => d.o # r.o
      BY DEF Moving, Lending, Importing
    <2>2. \A t \in tasks : t.kind = "borrow" => t.o # r.o
      BY <2>1 DEF IndInv, TasksOk, Live
    <2> QED
      BY <2>1, <2>2
  <1>10. \A b \in inflight, p \in r.ps :
           (\A x \in requests :
              TakesRow(x, r.o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
           => r.after[b.g] >= b.seq
    BY DEF TakesRow
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10

(* The release is taken with effect: what it takes away waits for its      *)
(* stamps, or is let go now when they are reached.                         *)
LEMMA TakeRelease_Taken ==
  ASSUME IndInv, NEW r \in requests, TakeRelease(r), UNCHANGED rare,
         Live(r.o), OwnerEpoch[r.o] = r.e, ~Moving(r.o), \A p \in r.ps : table[r.o][p] # Empty,
         table' = RelTable(r), oslot' = oslot,
         UNCHANGED <<ostate, ogroup, cache, hcache, copies, ncopy, tasks, trial, member, valid, vis>>,
         \/ /\ ~Reached(r.after) /\ RelUnits(r) # {}
            /\ deferred' = deferred \cup {ReleaseWait(RelUnits(r), r.after)}
            /\ UNCHANGED <<free, alloc, sharedKey>>
         \/ /\ ~(~Reached(r.after) /\ RelUnits(r) # {})
            /\ DropWith(RelUnits(r), RelTable(r), oslot, cache, hcache, deferred, copies, tasks)
            /\ UNCHANGED deferred
  PROVE  IndInv'
  <1>0. UnitTyped /\ OwnerTyped /\ PlaneTyped /\ WorkTyped /\ RequestTyped
    BY UnitTypes, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes
  <1>1. /\ r.kind = "release" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ handoff' = Kept(r)
        /\ UNCHANGED <<dbt, launched, inflight, remote, lost, bad>>
    BY TakeRelease_Effect DEF rare
  <1>2. PICK U : U = RelUnits(r)
    OBVIOUS
  <1>3. PICK NR : NR = ReleaseWait(U, r.after)
    OBVIOUS
  <1>4. /\ r.o \in Owners /\ r.ps \subseteq Positions /\ r.after \in Stamps
        /\ \A x \in Owners, p \in Positions :
             table'[x][p] = IF x = r.o /\ p \in r.ps THEN Empty ELSE table[x][p]
        /\ U = {table[r.o][p].u : p \in r.ps} /\ U \subseteq Units
        /\ \A u \in U : alloc[u] = r.o \/ alloc[u] = "shared"
        /\ \A x \in Owners, p \in Positions :
             (table[x][p].k = "private" /\ table[x][p].u \in U) => x = r.o /\ p \in r.ps
        /\ \A g \in Groups, p \in r.ps : dbt[g][r.o][p].u = NONE
        /\ \A h \in handoff' : ~(h.o = r.o /\ h.p \in r.ps)
        /\ \A t \in tasks : t.kind \in {"import", "lend", "borrow"} => t.o # r.o
        /\ \A b \in inflight, p \in r.ps :
             (\A x \in requests :
                TakesRow(x, r.o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
             => r.after[b.g] >= b.seq
    BY <1>1, <1>2, TakeRelease_Facts
  <1>5. /\ NR.kind = "release" /\ NR.units = U /\ NR.after = r.after
        /\ NR.o = NONE /\ NR.p = NONE /\ NR.k = NONE /\ NR.c = 0 /\ NR.g = NONE /\ NR.to = NONE
    BY <1>3 DEF ReleaseWait
  (* The owners' tables after the step hold what they held before, but the *)
  (* blocks taken away.                                                    *)
  <1>6. /\ \A x \in AllUnits :
             (\E o \in Owners, p \in Positions : table'[o][p].u = x) =>
                 \E o \in Owners, p \in Positions : table[o][p].u = x
        /\ \A x \in AllUnits :
             (\E o \in Owners, p \in Positions : table[o][p].u = x) =>
                 (\E o \in Owners, p \in Positions : table'[o][p].u = x) \/ x \in U
        /\ \A x \in U : \E p \in Positions : table[r.o][p].u = x
        /\ \A o \in Owners, p \in Positions : table'[o][p].u # NONE => table'[o][p] = table[o][p]
    BY <1>4 DEF Empty, AllUnits
  (* What the two ways of letting go have in common.                       *)
  <1>7. /\ \A x \in AllUnits : Held(x)' => Held(x)
        /\ \A x \in AllUnits : Held(x)' => alloc'[x] = alloc[x] /\ sharedKey'[x] = sharedKey[x]
        /\ \A x \in AllUnits : (Held(x)' /\ x \notin free) => x \notin free'
        /\ \A d \in deferred' : d \in deferred \/ d = NR
        /\ \A d \in deferred : d \in deferred'
        /\ (~Reached(r.after) /\ U # {}) => NR \in deferred'
        /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
        /\ AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
        /\ UnitTyped' /\ WorkTyped'
    <2>1. \A x : Held(x)' = HeldIn(x, table', oslot, cache, hcache, deferred', copies, tasks)
      BY DEF Held
    <2>2. CASE /\ ~Reached(r.after) /\ RelUnits(r) # {}
               /\ deferred' = deferred \cup {ReleaseWait(RelUnits(r), r.after)}
               /\ UNCHANGED <<free, alloc, sharedKey>>
      <3>1. deferred' = deferred \cup {NR}
        BY <1>2, <1>3, <2>2
      <3>2. \A x \in AllUnits : Held(x)' = Held(x)
        <4>1. \A x : (\E d \in deferred' : x \in d.units)
                       = ((\E d \in deferred : x \in d.units) \/ x \in U)
          BY <1>5, <3>1
        <4>2. \A x \in U : \E o \in Owners, p \in Positions : table[o][p].u = x
          BY <1>4, <1>6
        <4>3. \A x \in AllUnits :
                HeldIn(x, table', oslot, cache, hcache, deferred', copies, tasks)
                  = HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
          <5> SUFFICES ASSUME NEW x \in AllUnits
                       PROVE  HeldIn(x, table', oslot, cache, hcache, deferred', copies, tasks)
                                = HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
            OBVIOUS
          <5>1. CASE x \in U
            BY <4>1, <4>2, <5>1 DEF HeldIn
          <5>2. CASE x \notin U
            BY <1>6, <4>1, <5>2 DEF HeldIn
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <2>1, <4>3 DEF Held
      <3>3. UnitTyped'
        BY <1>0, <2>2 DEF UnitTyped
      <3>4. WorkTyped'
        BY <1>0, <1>4, <1>5, <3>1 DEF WorkTyped, NONE, AllUnits
      <3>5. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
            /\ AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
        BY <1>0, <2>2, <3>2 DEF IndInv, FreeClean, NoLeak, InRegion, Outside, Regions, OneRegion,
                                AllocOwner, SharedIff, SharedCached, CacheShared, UnitTyped
      <3> QED
        BY <1>2, <2>2, <3>1, <3>2, <3>3, <3>4, <3>5
    <2>3. CASE /\ ~(~Reached(r.after) /\ RelUnits(r) # {})
               /\ DropWith(RelUnits(r), RelTable(r), oslot, cache, hcache, deferred, copies, tasks)
               /\ UNCHANGED deferred
      <3> DEFINE G == ReclaimedWith(U, RelTable(r), oslot, cache, hcache, deferred, copies, tasks)
      <3>1. /\ free' = free \cup G /\ alloc' = Reset(alloc, G) /\ sharedKey' = Reset(sharedKey, G)
            /\ G = {x \in U : ~Held(x)'}
        BY <1>2, <2>1, <2>3, ReclaimedHeld DEF DropWith, On, AllRules
      <3>2. /\ \A x \in AllUnits : Held(x)' => Held(x)
            /\ \A x \in AllUnits : Held(x) => Held(x)' \/ x \in G
            /\ \A x \in G : Held(x) /\ ~Held(x)'
            /\ G \subseteq AllUnits
        <4>1. \A x \in U : Held(x)
          BY <1>4, <1>6 DEF Held, HeldIn
        <4>2. \A x \in AllUnits :
                HeldIn(x, table', oslot, cache, hcache, deferred, copies, tasks)
                  => HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
          BY <1>6 DEF HeldIn
        <4>3. \A x \in AllUnits :
                HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
                  => HeldIn(x, table', oslot, cache, hcache, deferred, copies, tasks) \/ x \in U
          BY <1>6 DEF HeldIn
        <4>4. U \subseteq AllUnits
          BY <1>4 DEF AllUnits
        <4> QED
          BY <2>1, <2>3, <3>1, <4>1, <4>2, <4>3, <4>4 DEF Held
      <3>3. /\ \A v \in AllUnits : alloc'[v] = IF v \in G THEN NONE ELSE alloc[v]
            /\ \A v \in AllUnits : sharedKey'[v] = IF v \in G THEN NONE ELSE sharedKey[v]
        BY <3>1 DEF Reset
      <3>4. FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
        BY <1>0, <2>3, <3>1, <3>2, <3>3, FreeReclaim DEF IndInv
      <3>5. \A k \in Keys : \A x \in AllUnits : (cache[k] = x \/ hcache[k] = x) => Held(x)'
        BY <2>1, <2>3 DEF HeldIn
      <3>6. AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
        BY <1>0, <2>3, <3>1, <3>3, <3>5 DEF IndInv, AllocOwner, SharedIff, SharedCached,
                                            CacheShared, UnitTyped, AllUnits, NONE
      <3>7. UnitTyped' /\ WorkTyped'
        BY <1>0, <2>3, <3>1, <3>2 DEF UnitTyped, WorkTyped, Reset
      <3>8. (~Reached(r.after) /\ U # {}) => FALSE
        BY <1>2, <2>3
      <3> QED
        BY <2>3, <3>1, <3>2, <3>3, <3>4, <3>6, <3>7, <3>8
    <2> QED
      BY <2>2, <2>3
  <1>8. \A x \in U : NR \in deferred' => Held(x)'
    BY <1>5 DEF Held, HeldIn
  <1>9. TypeInv'
    <2>1. OwnerTyped'
      BY <1>0, <1>4, <1>6 DEF OwnerTyped, RelTable, Empty, Private, Shared
    <2>2. RequestTyped'
      BY <1>0, <1>1 DEF RequestTyped, Kept
    <2>3. PlaneTyped'
      BY <1>0, <1>1, PlaneTypedFrame
    <2> QED
      BY <1>7, <2>1, <2>2, <2>3, TypeInvNext
  <1>10. Tables' /\ OwnersOk'
    <2>1. \A o \in Owners, p \in Positions :
            table'[o][p].u # NONE =>
                /\ table'[o][p].u \in AllUnits
                /\ \A x \in AllUnits : x = table'[o][p].u => Held(x)'
      BY <1>0, <1>6 DEF Held, HeldIn, OwnerTyped, Empty, Private, Shared, AllUnits
    <2>2. \A o \in Owners : oslot[o] # NONE =>
            oslot[o] \in AllUnits /\ \A x \in AllUnits : x = oslot[o] => Held(x)'
      BY <1>0 DEF Held, HeldIn, OwnerTyped, AllUnits
    <2>3. Tables'
      BY <1>4, <1>6, <1>7, <2>1 DEF IndInv, Tables, Live, Mem, Empty
    <2>4. OwnersOk'
      BY <1>1, <1>4, <1>7, <2>2 DEF IndInv, OwnersOk, Live, Empty
    <2> QED
      BY <2>3, <2>4
  <1>11. RequestsOk' /\ LostOk'
    BY <1>1, TakeCommon DEF Kept
  <1>12. DeferredOk'
    <2>1. SUFFICES ASSUME NEW d \in deferred' PROVE DeferOk(d)'
      BY DeferredOkEach
    <2>2. \A o \in Owners, p \in Positions :
            table'[o][p].k = "private" => table'[o][p] = table[o][p]
      BY <1>4 DEF Empty
    <2>3. CASE d \in deferred
      <3>1. DeferOk(d)
        BY <2>3, DeferredOkEach DEF IndInv
      <3>2. d.kind = "commit" => \A u \in d.units : u \in AllUnits /\ Held(u)'
        BY <1>0, <1>7, <2>3, <3>1 DEF DeferOk, Held, HeldIn, AllUnits
      (* What the deferred work holds stays held, so keeps its allocation.   *)
      <3>3. d.kind = "release" => \A u \in d.units : alloc'[u] = alloc[u]
        <4> SUFFICES ASSUME d.kind = "release", NEW u \in d.units PROVE alloc'[u] = alloc[u]
          OBVIOUS
        <4>1. u \in AllUnits
          BY <3>1 DEF DeferOk
        <4>2. d \in deferred'
          BY <1>7, <2>3
        <4>3. Held(u)'
          BY <4>2 DEF Held, HeldIn
        <4> QED
          BY <1>7, <4>1, <4>3
      <3> QED
        BY <1>1, <1>4, <1>5, <1>6, <1>7, <2>2, <3>1, <3>2, <3>3 DEF DeferOk, Importing
    <2>4. CASE d = NR
      <3>1. /\ \A o \in Owners : oslot[o] \notin U
            /\ \A o \in Owners, p \in Positions : table'[o][p].k = "private" => table'[o][p].u \notin U
            /\ \A c \in copies : ~c.fill => c.write \notin U
            /\ U \subseteq AllUnits /\ \A u \in U : u \notin HostUnits
        <4>1. \A o \in Owners : oslot[o] \notin U
          BY <1>0, <1>4 DEF OwnerTyped
        <4>2. \A o \in Owners, p \in Positions : table'[o][p].k = "private" => table'[o][p].u \notin U
          BY <1>4, <2>2 DEF Empty
        <4>3. \A c \in copies : ~c.fill => c.write \notin U
          BY <1>4, <1>6 DEF IndInv, CopiesOk
        (* The release holds device blocks of the owner's table.              *)
        <4>4. U \subseteq AllUnits /\ \A u \in U : u \notin HostUnits
          BY <1>4 DEF AllUnits
        <4> QED
          BY <4>1, <4>2, <4>3, <4>4
      <3> QED
        BY <1>4, <1>5, <2>4, <3>1 DEF DeferOk
    <2> QED
      BY <1>7, <2>3, <2>4
  <1>13. CopiesOk' /\ TasksOk'
    <2>1. \A o \in Owners : Lending(o)' = Lending(o) /\ Importing(o)' = Importing(o)
      BY <1>5, <1>7 DEF Lending, Importing
    <2>2. CopiesOk'
      <3>1. SUFFICES ASSUME NEW c \in copies PROVE CopyOk(c)'
        BY CopiesOkEach
      <3>2. CopyOk(c) /\ c.read \in AllUnits /\ c.write \in AllUnits
        BY <1>0, CopiesOkEach DEF IndInv, WorkTyped
      <3>3. Held(c.read)' /\ Held(c.write)'
        BY DEF Held, HeldIn
      <3>4. \A o \in Owners, p \in Positions : table'[o][p].u = c.write => table[o][p].u = c.write
        BY <1>4, <3>2 DEF Empty, AllUnits
      <3>5. c.kind \in {"clone", "load"} => table'[c.o][c.p] = Empty
        BY <1>4, <3>2 DEF CopyOk
      (* A swap's owner lends, so the release, refused to a lent owner, is   *)
      (* of another owner.                                                   *)
      <3>6. (c.kind = "swap" /\ Live(c.o)) => table'[c.o][c.p] = table[c.o][c.p]
        <4> SUFFICES ASSUME c.kind = "swap", Live(c.o) PROVE table'[c.o][c.p] = table[c.o][c.p]
          OBVIOUS
        <4>1. c.o \in Owners /\ c.p \in Positions /\ \E t \in tasks : t.kind = "lend" /\ t.o = c.o
          BY <3>2 DEF CopyOk
        <4> QED
          BY <4>1, <1>4
      <3>7. alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
        BY <1>7, <3>2, <3>3
      <3>8. \A d \in deferred' : d.kind = "commit" => d \in deferred
        BY <1>5, <1>7
      <3>9. CopyOk(c)
        BY <3>2
      <3> QED
        BY <1>1, <2>1, <3>4, <3>5, <3>6, <3>7, <3>8, <3>9 DEF CopyOk, Live, Mem
    <2>3. TasksOk'
      <3>1. /\ \A x \in tasks : \A u \in x.units : alloc'[u] = alloc[u]
            /\ \A x \in tasks : x.kind = "prefetch" => alloc'[x.h] = alloc[x.h]
        <4>1. \A x \in tasks :
                /\ x.units \subseteq AllUnits /\ x.held
                /\ x.kind = "prefetch" => x.h \in HostUnits
          BY <1>0, TasksHeld DEF WorkTyped, IndInv, TasksOk
        <4>2. /\ \A x \in tasks : \A u \in x.units : Held(u)'
              /\ \A x \in tasks : x.kind = "prefetch" => Held(x.h)'
          BY <4>1 DEF Held, HeldIn
        <4> QED
          BY <1>7, <4>1, <4>2 DEF AllUnits
      <3>2. /\ \A x \in tasks' : x \in tasks
            /\ \A x \in tasks : x.kind = "put" => hcache'[x.k] = hcache[x.k] /\ vis'[x.k].h = vis[x.k].h
            /\ \A q \in Owners : ostate[q] # "new" => ostate'[q] # "new"
            /\ \A q \in Owners : ostate'[q] = "live" => ostate[q] = "live"
        BY <1>5
      <3>3. \A x \in tasks : x.kind \in {"import", "lost"} =>
              \A u \in x.writes :
                /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                /\ \A d \in deferred' : u \notin d.units
        <4> SUFFICES ASSUME NEW x \in tasks, x.kind \in {"import", "lost"}, NEW u \in x.writes
                     PROVE  /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                            /\ \A d \in deferred' : u \notin d.units
          OBVIOUS
        <4>1. /\ \A q \in Owners, p \in Positions : table[q][p].u # u
              /\ \A d \in deferred : u \notin d.units
              /\ u \in Units
          BY <1>0 DEF IndInv, TasksOk, WorkTyped
        <4>2. u \notin U
          BY <1>4, <4>1
        <4> QED
          BY <1>4, <1>5, <1>7, <4>1, <4>2 DEF Empty
      <3>4. \A q \in Owners :
              (ostate'[q] = "live" /\ \E x \in tasks : x.kind = "lend" /\ x.o = q) =>
                  /\ \E x \in tasks' : x.kind = "lend" /\ x.o = q
                  /\ TableUnits(q)' = TableUnits(q)
        BY <1>4 DEF TableUnits
      (* A lost import's blocks are in no table, so the release takes none.  *)
      <3>9. \A x \in tasks : x.kind = "lost" =>
              \A u \in x.writes :
                /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                /\ \A k \in Keys : cache'[k] # u
                /\ \A d \in deferred' : u \notin d.units
                /\ \A c \in copies' : c.read # u /\ c.write # u
        <4>1. \A x \in tasks : x.kind = "lost" =>
                \A u \in x.writes :
                  (\A k \in Keys : cache[k] # u) /\ (\A c \in copies : c.read # u /\ c.write # u)
          BY DEF IndInv, TasksOk
        <4> QED
          BY <1>5, <3>3, <4>1
      <3>5. \A x \in tasks : x.kind = "import" =>
              /\ ~Lending(x.o)'
              /\ ostate'[x.o] = "live" =>
                   \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
        <4> SUFFICES ASSUME NEW x \in tasks, x.kind = "import"
                     PROVE  /\ ~Lending(x.o)'
                            /\ ostate'[x.o] = "live" =>
                                 \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
          OBVIOUS
        <4>1. /\ ~Lending(x.o) /\ x.o \in Owners /\ x.o # r.o
              /\ Live(x.o) => \A y \in x.places : table[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])
              /\ x.places \subseteq Positions \X Units
          BY <1>0, <1>4 DEF IndInv, TasksOk, WorkTyped
        <4> QED
          BY <1>4, <1>5, <2>1, <4>1 DEF Live, CopyFor
      <3>6. \A x \in tasks' : x.kind = "lend" =>
              ostate'[x.o] = "live" /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = x.o
        BY <1>5, <1>7 DEF IndInv, TasksOk, Live
      <3>7. \A x \in tasks : x.kind = "import" =>
              /\ \A u \in x.writes :
                   /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                   /\ \A k \in Keys : cache'[k] # u
                   /\ \A d \in deferred' : u \notin d.units
                   /\ \A c \in copies' : c.read # u /\ c.write # u
              /\ ~Lending(x.o)'
              /\ ostate'[x.o] = "live" =>
                   \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
        <4> SUFFICES ASSUME NEW x \in tasks, x.kind = "import"
                     PROVE  /\ \A u \in x.writes :
                                 /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                                 /\ \A k \in Keys : cache'[k] # u
                                 /\ \A d \in deferred' : u \notin d.units
                                 /\ \A c \in copies' : c.read # u /\ c.write # u
                            /\ ~Lending(x.o)'
                            /\ ostate'[x.o] = "live" =>
                                 \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
          OBVIOUS
        <4>1. \A u \in x.writes : (\A k \in Keys : cache[k] # u) /\ (\A c \in copies : c.read # u /\ c.write # u)
          BY DEF IndInv, TasksOk
        <4> QED
          BY <1>5, <3>3, <3>5, <4>1
      <3>8. TasksOk
        BY DEF IndInv
      (* The release holds device blocks of the owner's table; a lend's or  *)
      (* a transfer's host blocks stay its own, at positions still empty.   *)
      <3>10. /\ UNCHANGED <<valid, lost>>
             /\ \A x \in tasks' : x.kind = "lend" => \A y \in x.places : table'[x.o][y[1]] = Empty
             /\ \A x \in tasks' : (x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE)) =>
                  \A u \in x.units :
                    /\ \A d \in deferred' : u \notin d.units
                    /\ \A c \in copies' : c.read # u /\ c.write # u
        <4>1. \A u \in U : u \in Units
          BY <1>4 DEF RelUnits, OwnerTyped, Empty, Private, Shared
        <4>2. \A d \in deferred' : d \in deferred \/ d.units = U
          BY <1>5, <1>7
        <4>3. \A x \in tasks : x.kind = "lend" =>
                \A y \in x.places : table[x.o][y[1]] = Empty => table'[x.o][y[1]] = Empty
          <5> SUFFICES ASSUME NEW x \in tasks, x.kind = "lend", NEW y \in x.places,
                              table[x.o][y[1]] = Empty
                       PROVE  table'[x.o][y[1]] = Empty
            OBVIOUS
          <5>1. x.o \in Owners /\ y[1] \in Positions
            BY LentHeld DEF IndInv
          <5> QED
            BY <5>1, <1>4 DEF Empty
        <4>4. UNCHANGED <<valid, lost>>
          BY <1>1
        <4>5. \A x \in tasks' : x.kind = "lend" => \A y \in x.places : table'[x.o][y[1]] = Empty
          BY <4>3, LentHeld DEF IndInv
        <4>6. \A x \in tasks' : (x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE)) =>
                \A u \in x.units :
                  /\ \A d \in deferred' : u \notin d.units
                  /\ \A c \in copies' : c.read # u /\ c.write # u
          <5> SUFFICES ASSUME NEW x \in tasks',
                              x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE),
                              NEW u \in x.units
                       PROVE  /\ \A d \in deferred' : u \notin d.units
                              /\ \A c \in copies' : c.read # u /\ c.write # u
            OBVIOUS
          <5>1. /\ u \in HostUnits
                /\ \A d \in deferred : u \notin d.units
                /\ \A c \in copies : c.read # u /\ c.write # u
            BY LentHeld DEF IndInv
          <5>2. u \notin U
            BY <4>1, <5>1, Sizes
          <5> QED
            BY <4>2, <5>1, <5>2
        <4> QED
          BY <4>4, <4>5, <4>6
      <3> QED
        BY <3>1, <3>2, <3>4, <3>6, <3>7, <3>8, <3>9, <3>10, TasksStay
    <2> QED
      BY <2>2, <2>3
  <1>14. LendingUnmapped' /\ TablesMapped' /\ HandoffOk'
    <2>1. \A h \in handoff' : (\E x \in requests' : Names(x, h)) = (\E x \in requests : Names(x, h))
      BY <1>1, TakeCommon DEF Kept
    <2>3. \A x \in Owners, p \in Rows : \A u :
            ~(x = r.o /\ p \in r.ps) => HoldsAt(x, p, u)' = HoldsAt(x, p, u)
      BY <1>4 DEF HoldsAt, Rows
    <2>4. LendingUnmapped'
      <3>1. \A o \in Owners : Lending(o)' = Lending(o)
        BY <1>5, <1>7 DEF Lending
      <3> QED
        BY <1>1, <1>5, <1>7, <3>1 DEF IndInv, LendingUnmapped, Kept
    <2>5. TablesMapped'
      BY <1>1, <1>4, <1>5, <1>7, <2>3 DEF IndInv, TablesMapped, Live, Empty
    <2>6. HandoffOk'
      BY <1>0, <1>1, <1>4, <1>5, <1>7, <2>1, <2>3 DEF IndInv, HandoffOk, Live, Kept, Empty,
                                                         RequestTyped
    <2> QED
      BY <2>4, <2>5, <2>6
  <1>15. TrialVisibility' /\ NoBad'
    BY <1>1, <1>4 DEF IndInv, TrialVisibility, MadeBy, NoBad, Empty, Shared
  <1>17. CrossingsOk' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
    <2>1. \A d \in deferred : d.kind = "replicate" => \A u \in d.units : alloc'[u] = alloc[u]
      <3> SUFFICES ASSUME NEW d \in deferred, d.kind = "replicate", NEW u \in d.units
                   PROVE  alloc'[u] = alloc[u]
        OBVIOUS
      <3>1. u \in AllUnits /\ d \in deferred'
        BY <1>0, <1>7 DEF WorkTyped
      <3>2. Held(u)'
        BY <3>1 DEF Held, HeldIn
      <3> QED
        BY <1>7, <3>1, <3>2
    <2>2. \A t \in tasks : t.kind = "replicate" => \A u \in t.writes : alloc'[u] = alloc[u]
      <3> SUFFICES ASSUME NEW t \in tasks, t.kind = "replicate", NEW u \in t.writes
                   PROVE  alloc'[u] = alloc[u]
        OBVIOUS
      <3>1. u \in t.units /\ u \in AllUnits /\ t.held
        BY <1>0, TasksHeld DEF IndInv, CrossingsOk, WorkTyped
      <3>2. Held(u)'
        BY <3>1 DEF Held, HeldIn
      <3> QED
        BY <1>7, <3>1, <3>2
    <2>3. \A o \in Owners : Lending(o)' => Lending(o)
      BY <1>5, <1>7 DEF Lending
    <2>0. Crossings' = Crossings /\ HandoffTasks' = HandoffTasks
      BY HandoffTasksFrame
    <2>4. CrossingsOk'
      BY <1>1, <1>4, <1>5, <1>7, <2>0, <2>1, <2>2, <2>3, CrossingsTake DEF IndInv
    <2>5. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
      BY <1>1, <2>0, CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame DEF IndInv
    <2> QED
      BY <2>4, <2>5
  <1>16. BatchesOk'
    <2>1. SUFFICES ASSUME NEW b \in inflight PROVE BatchOk(b)'
      BY <1>1, BatchesOkEach
    <2>2. BatchOk(b)
      BY BatchesOkEach DEF IndInv
    <2>3. ASSUME NEW o \in Owners, NEW u, Covered(b, o, u)
          PROVE  Covered(b, o, u)' /\ Held(u)'
      <3>1. CASE /\ Live(o) /\ (ogroup[o] = b.g \/ b.g \in ReadersOf(o))
                 /\ \E p \in Rows :
                      /\ HoldsAt(o, p, u)
                      /\ \A x \in requests :
                           TakesRow(x, o, p) =>
                               b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
                 /\ \A d \in deferred : (d.kind = "lend" /\ d.o = o) => d.after[b.g] >= b.seq
                 /\ ~\E t \in tasks : t.kind = "lend" /\ t.o = o
        <4>1. PICK p \in Rows :
                /\ HoldsAt(o, p, u)
                /\ \A x \in requests :
                     TakesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
          BY <3>1
        <4>2. CASE o = r.o /\ p \in r.ps
          <5>1. r.after[b.g] >= b.seq
            BY <1>4, <4>1, <4>2
          <5>2. ~Reached(r.after)
            BY <1>4, <5>1, NotReached
          <5>3. u \in U /\ U # {}
            BY <1>4, <4>1, <4>2 DEF HoldsAt
          <5>4. NR \in deferred' /\ Held(u)'
            BY <1>7, <1>8, <5>2, <5>3
          <5> QED
            BY <1>5, <5>1, <5>3, <5>4 DEF Covered
        <4>3. CASE ~(o = r.o /\ p \in r.ps)
          <5>1. HoldsAt(o, p, u)'
            BY <1>4, <4>1, <4>3 DEF HoldsAt, Rows
          <5>2. Covered(b, o, u)'
            BY <1>1, <1>5, <1>7, <3>1, <4>1, <5>1 DEF Covered, Live
          <5>3. Held(u)'
            BY <5>1 DEF HoldsAt, Held, HeldIn, Rows
          <5> QED
            BY <5>2, <5>3
        <4> QED
          BY <4>2, <4>3
      <3>2. CASE \E d \in deferred : d.kind = "release" /\ u \in d.units /\ d.after[b.g] >= b.seq
        BY <1>7, <3>2 DEF Covered, Held, HeldIn
      <3> QED
        BY <2>3, <3>1, <3>2 DEF Covered
    <2>4. \A y \in b.reads : y[1] \in Owners /\ y[2] \in AllUnits /\ y[2] \notin free
                             /\ Covered(b, y[1], y[2])
      BY <1>0, <2>2 DEF BatchOk, RequestTyped
    <2>5. \A y \in b.reads :
            Covered(b, y[1], y[2])' /\ y[2] \notin free' /\ alloc'[y[2]] = alloc[y[2]]
      BY <1>7, <2>3, <2>4
    <2>6. \A o \in Owners, p \in Positions :
            (\A x \in requests :
               FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
            => \A x \in requests' :
                 FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
      BY <1>1, TakeCommon DEF Kept
    <2>7. \A y \in b.writes, p \in Positions : table'[y[1]][p].u = y[2] => table[y[1]][p].u = y[2]
      BY <1>4, <2>2, <2>4 DEF BatchOk, Empty, AllUnits
    <2> QED
      BY <1>1, <1>5, <1>7, <2>2, <2>5, <2>6, <2>7 DEF BatchOk, Mem
  <1> QED
    BY <1>7, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17 DEF IndInv

LEMMA TakeRelease_Inv ==
  ASSUME IndInv, NEW r \in requests, TakeRelease(r), UNCHANGED rare
  PROVE  IndInv'
  <1>1. /\ r.kind = "release" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ handoff' = Kept(r)
        /\ UNCHANGED <<dbt, launched, inflight>>
    BY TakeRelease_Effect
  <1>2. CASE UNCHANGED <<pool, alloc, sharedKey>>
    BY <1>1, <1>2, TakeIdle DEF Kept
  <1> QED
    BY <1>1, <1>2, TakeRelease_Effect, TakeRelease_Taken

-----------------------------------------------------------------------------
(* TakeDetach                                                              *)

(* The blocks and slot row a detach takes away, with the host blocks the   *)
(* owner's lend holds since swaps moved its positions to the host, and the *)
(* owner's table and slot without them.                                    *)
LentUnits(r) == UNION {t.units : t \in {x \in tasks : x.kind = "lend" /\ x.o = r.o}}
DetUnits(r) == ({table[r.o][p].u : p \in Positions} \cup {oslot[r.o]} \cup LentUnits(r)) \ {NONE}
DetTable(r) == [table EXCEPT ![r.o] = [p \in Positions |-> Empty]]
DetSlot(r) == [oslot EXCEPT ![r.o] = NONE]
(* The tasks without the owner's lend, which ends with it.                 *)
DetTasks(r) == {x \in tasks : ~(x.kind = "lend" /\ x.o = r.o)}

LEMMA TakeDetach_Effect ==
  ASSUME NEW r \in requests, TakeDetach(r)
  PROVE  /\ r.kind = "detach" /\ r.sg \subseteq r.by
         /\ requests' = requests \ {r}
         /\ handoff' = Kept(r)
         /\ UNCHANGED <<dbt, launched, inflight>>
         /\ \/ UNCHANGED <<pool, alloc, sharedKey>>
            \/ /\ Live(r.o) /\ OwnerEpoch[r.o] = r.e
               /\ table' = DetTable(r) /\ oslot' = DetSlot(r)
               /\ ostate' = [ostate EXCEPT ![r.o] = "gone"]
               /\ \/ /\ ~Reached(r.after) /\ DetUnits(r) # {}
                     /\ deferred' = deferred \cup {ReleaseWait(DetUnits(r), r.after)}
                     /\ UNCHANGED <<free, alloc, sharedKey>>
                  \/ /\ ~(~Reached(r.after) /\ DetUnits(r) # {})
                     /\ DropWith(DetUnits(r), DetTable(r), DetSlot(r), cache, hcache, deferred,
                                 copies, DetTasks(r))
                     /\ UNCHANGED deferred
               /\ tasks' = DetTasks(r)
               /\ UNCHANGED <<ogroup, cache, hcache, copies, ncopy, trial, member, valid, vis>>
  (* Under the design the detach keeps what the owner's tasks hold (R9),  *)
  (* and lets go of no copy's blocks (H5 is off).                          *)
  <1>1. On("R9") /\ "H1" \notin Hazards /\ "H5" \notin Hazards /\ On("R1") /\ On("R3")
         /\ "H7" \notin Hazards
    BY Design DEF On, AllRules
  <1>2. /\ r.kind = "detach" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ handoff' = Kept(r)
        /\ UNCHANGED <<dbt, launched, inflight>>
    BY DEF TakeDetach, Submittable, StampGroups
  <1>3. CASE ~(ostate[r.o] = "live" /\ OwnSession(r.o, r.e))
    BY <1>1, <1>2, <1>3 DEF TakeDetach
  <1>4. CASE ostate[r.o] = "live" /\ OwnSession(r.o, r.e)
    <2> DEFINE mine == {t \in tasks : t.kind \in {"import", "replicate"} /\ t.o = r.o /\ t.held}
               keeps == On("R9") /\ "H1" \notin Hazards
               tsk == {IF t \in mine /\ ~keeps THEN [t EXCEPT !.held = FALSE] ELSE t :
                         t \in {x \in tasks : ~(x.kind = "lend" /\ x.o = r.o)}}
               extra == IF keeps THEN {} ELSE UNION {t.units : t \in mine}
               cps == IF "H5" \in Hazards THEN {c \in copies : c.o # r.o} ELSE copies
               let == UNION {{c.read, c.write} : c \in copies \ cps}
               lent == UNION {t.units : t \in {x \in tasks : x.kind = "lend" /\ x.o = r.o}}
    <2>1. /\ tasks' = tsk
          /\ copies' = cps
          /\ ReleaseUnits(({table[r.o][p].u : p \in Positions} \cup {oslot[r.o]} \cup extra
                              \cup let \cup lent) \ {NONE},
                          r.after,
                          [table EXCEPT ![r.o] = [p \in Positions |-> Empty]],
                          [oslot EXCEPT ![r.o] = NONE],
                          tsk, cps)
          /\ ostate' = [ostate EXCEPT ![r.o] = IF @ = "live" THEN "gone" ELSE @]
          /\ UNCHANGED <<ogroup, cache, hcache, ncopy, valid, vis, trial, member>>
      BY <1>1, <1>4 DEF TakeDetach
    <2>2. /\ tsk = DetTasks(r)
          /\ cps = copies
          /\ ({table[r.o][p].u : p \in Positions} \cup {oslot[r.o]} \cup extra \cup let \cup lent)
               \ {NONE} = DetUnits(r)
          /\ [table EXCEPT ![r.o] = [p \in Positions |-> Empty]] = DetTable(r)
          /\ [oslot EXCEPT ![r.o] = NONE] = DetSlot(r)
          /\ [ostate EXCEPT ![r.o] = IF @ = "live" THEN "gone" ELSE @]
               = [ostate EXCEPT ![r.o] = "gone"]
      BY <1>1, <1>4 DEF DetTasks, DetUnits, DetTable, DetSlot, LentUnits
    <2>3. /\ tasks' = DetTasks(r)
          /\ copies' = copies
          /\ ReleaseUnits(DetUnits(r), r.after, DetTable(r), DetSlot(r), DetTasks(r), copies)
          /\ ostate' = [ostate EXCEPT ![r.o] = "gone"]
      BY <2>1, <2>2
    <2>4. Live(r.o) /\ OwnerEpoch[r.o] = r.e
      BY <1>1, <1>4 DEF Live, OwnSession
    <2>5. /\ table' = DetTable(r) /\ oslot' = DetSlot(r)
          /\ \/ /\ ~Reached(r.after) /\ DetUnits(r) # {}
                /\ deferred' = deferred \cup {ReleaseWait(DetUnits(r), r.after)}
                /\ UNCHANGED <<free, alloc, sharedKey>>
             \/ /\ ~(~Reached(r.after) /\ DetUnits(r) # {})
                /\ DropWith(DetUnits(r), DetTable(r), DetSlot(r), cache, hcache, deferred,
                            copies, DetTasks(r))
                /\ UNCHANGED deferred
      BY <1>1, <2>3 DEF ReleaseUnits, ReleaseWait
    <2>6. UNCHANGED <<ogroup, cache, hcache, copies, ncopy, trial, member, valid, vis>>
      BY <2>1, <2>3
    <2> QED
      BY <1>2, <2>3, <2>4, <2>5, <2>6
  <1> QED
    BY <1>3, <1>4

(* What a detach taken with effect says of its owner, the executors'      *)
(* tables and the completions it keeps.                                    *)
LEMMA TakeDetach_Facts ==
  ASSUME IndInv, NEW r \in requests, r.kind = "detach", r.sg \subseteq r.by,
         Live(r.o), OwnerEpoch[r.o] = r.e
  PROVE  /\ r.o \in Owners /\ r.after \in Stamps
         /\ oslot[r.o] \in Slots /\ alloc[oslot[r.o]] = r.o
         /\ \A x \in Owners, p \in Positions :
              DetTable(r)[x][p] = IF x = r.o THEN Empty ELSE table[x][p]
         /\ \A x \in Owners : DetSlot(r)[x] = IF x = r.o THEN NONE ELSE oslot[x]
         /\ DetUnits(r) = TableUnits(r.o) \cup {oslot[r.o]} \cup LentUnits(r)
         /\ TableUnits(r.o) \subseteq Units /\ LentUnits(r) \subseteq HostUnits
         /\ \A u \in DetUnits(r) : alloc[u] = r.o \/ alloc[u] = "shared"
         /\ \A x \in Owners, p \in Positions :
              (table[x][p].k = "private" /\ table[x][p].u \in DetUnits(r)) => x = r.o
         /\ \A x \in Owners : x # r.o => oslot[x] \notin DetUnits(r)
         /\ \A g \in Groups, p \in Rows : dbt[g][r.o][p].u = NONE
         /\ \A h \in Kept(r) : h.o # r.o
         /\ \A b \in inflight, p \in Rows :
              (\A x \in requests :
                 TakesRow(x, r.o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
              => r.after[b.g] >= b.seq
         (* The owner's lend holds host blocks of its own, which nothing    *)
         (* deferred and no copy holds, and no other lend or transfer.      *)
         /\ \A t \in tasks : (t.kind = "lend" /\ t.o = r.o) => t.units \subseteq HostUnits /\ t.h = NONE
         /\ \A u \in LentUnits(r) :
              /\ alloc[u] = r.o
              /\ \A d \in deferred : u \notin d.units
              /\ \A c \in copies : c.read # u /\ c.write # u
         /\ \A t \in tasks : (t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)) =>
              \A u \in t.units : alloc[u] = t.o /\ u \in HostUnits
  <1>0. OwnerTyped /\ RequestTyped
    BY OwnerTypes, RequestTypes
  <1>1. r.o \in Owners /\ r.after \in Stamps
    BY <1>0 DEF RequestTyped
  <1>2. oslot[r.o] \in Slots /\ alloc[oslot[r.o]] = r.o
    BY <1>1 DEF IndInv, OwnersOk
  <1>3. /\ \A x \in Owners, p \in Positions :
             DetTable(r)[x][p] = IF x = r.o THEN Empty ELSE table[x][p]
        /\ \A x \in Owners : DetSlot(r)[x] = IF x = r.o THEN NONE ELSE oslot[x]
    BY <1>0, <1>1 DEF DetTable, DetSlot, OwnerTyped
  <1>11. /\ \A t \in tasks : (t.kind = "lend" /\ t.o = r.o) => t.units \subseteq HostUnits /\ t.h = NONE
         /\ \A u \in LentUnits(r) :
              /\ alloc[u] = r.o
              /\ \A d \in deferred : u \notin d.units
              /\ \A c \in copies : c.read # u /\ c.write # u
         /\ \A t \in tasks : (t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)) =>
              \A u \in t.units : alloc[u] = t.o /\ u \in HostUnits
    BY DEF IndInv, TasksOk, HostHeld, LentUnits
  <1>4. /\ TableUnits(r.o) \subseteq Units /\ LentUnits(r) \subseteq HostUnits
        /\ DetUnits(r) = TableUnits(r.o) \cup {oslot[r.o]} \cup LentUnits(r)
    <2>1. LentUnits(r) \subseteq HostUnits /\ NONE \notin LentUnits(r)
      BY <1>11 DEF LentUnits
    <2> QED
      BY <1>0, <1>1, <1>2, <2>1 DEF TableUnits, DetUnits, OwnerTyped, Empty, Private, Shared
  <1>5. \A u \in TableUnits(r.o) \cup LentUnits(r) : alloc[u] = r.o \/ alloc[u] = "shared"
    BY <1>0, <1>1, <1>11 DEF IndInv, Tables, TableUnits, OwnerTyped, Empty, Private, Shared
  <1>6. \A x \in Owners, p \in Positions :
          (table[x][p].k = "private" /\ table[x][p].u \in DetUnits(r)) => x = r.o
    <2> SUFFICES ASSUME NEW x \in Owners, NEW p \in Positions, table[x][p].k = "private",
                        table[x][p].u \in DetUnits(r)
                 PROVE  x = r.o
      OBVIOUS
    <2>1. alloc[table[x][p].u] = x /\ table[x][p].u \in Units
      BY DEF IndInv, Tables
    <2> QED
      BY <1>2, <1>4, <1>5, <2>1
  <1>7. \A x \in Owners : x # r.o => oslot[x] \notin DetUnits(r)
    <2> SUFFICES ASSUME NEW x \in Owners, x # r.o, oslot[x] \in DetUnits(r) PROVE FALSE
      OBVIOUS
    <2>1. oslot[x] \in Slots /\ oslot[x] = oslot[r.o]
      BY <1>0, <1>2, <1>4 DEF OwnerTyped
    <2>2. Live(x) /\ alloc[oslot[x]] = x
      BY <2>1 DEF IndInv, OwnersOk, Live
    <2> QED
      BY <1>2, <2>1, <2>2
  <1>8. \A g \in Groups, p \in Rows : dbt[g][r.o][p].u = NONE
    BY <1>1, Submitted DEF TakesRow
  <1>9. \A h \in Kept(r) : h.o # r.o
    BY DEF Kept, Names
  <1>10. \A b \in inflight, p \in Rows :
           (\A x \in requests :
              TakesRow(x, r.o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
           => r.after[b.g] >= b.seq
    BY DEF TakesRow
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11

(* The detach is taken with effect: the owner is gone, and what it held    *)
(* waits for the detach's stamps, or is let go now when they are reached.  *)
LEMMA TakeDetach_Taken ==
  ASSUME IndInv, NEW r \in requests, TakeDetach(r), UNCHANGED rare,
         Live(r.o), OwnerEpoch[r.o] = r.e,
         table' = DetTable(r), oslot' = DetSlot(r),
         ostate' = [ostate EXCEPT ![r.o] = "gone"],
         tasks' = DetTasks(r),
         UNCHANGED <<ogroup, cache, hcache, copies, ncopy, trial, member, valid, vis>>,
         \/ /\ ~Reached(r.after) /\ DetUnits(r) # {}
            /\ deferred' = deferred \cup {ReleaseWait(DetUnits(r), r.after)}
            /\ UNCHANGED <<free, alloc, sharedKey>>
         \/ /\ ~(~Reached(r.after) /\ DetUnits(r) # {})
            /\ DropWith(DetUnits(r), DetTable(r), DetSlot(r), cache, hcache, deferred, copies,
                        DetTasks(r))
            /\ UNCHANGED deferred
  PROVE  IndInv'
  <1>0. UnitTyped /\ OwnerTyped /\ PlaneTyped /\ WorkTyped /\ RequestTyped
    BY UnitTypes, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes
  <1>1. /\ r.kind = "detach" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ handoff' = Kept(r)
        /\ UNCHANGED <<dbt, launched, inflight, remote, lost, bad>>
    BY TakeDetach_Effect DEF rare
  <1>2. PICK U : U = DetUnits(r)
    OBVIOUS
  <1>3. PICK NR : NR = ReleaseWait(U, r.after)
    OBVIOUS
  <1>4. /\ r.o \in Owners /\ r.after \in Stamps
        /\ oslot[r.o] \in Slots /\ alloc[oslot[r.o]] = r.o
        /\ \A x \in Owners, p \in Positions : table'[x][p] = IF x = r.o THEN Empty ELSE table[x][p]
        /\ \A x \in Owners : oslot'[x] = IF x = r.o THEN NONE ELSE oslot[x]
        /\ \A x \in Owners : ostate'[x] = IF x = r.o THEN "gone" ELSE ostate[x]
        /\ U = TableUnits(r.o) \cup {oslot[r.o]} \cup LentUnits(r) /\ TableUnits(r.o) \subseteq Units
        /\ LentUnits(r) \subseteq HostUnits
        /\ \A u \in U : alloc[u] = r.o \/ alloc[u] = "shared"
        /\ \A x \in Owners, p \in Positions :
             (table[x][p].k = "private" /\ table[x][p].u \in U) => x = r.o
        /\ \A x \in Owners : x # r.o => oslot[x] \notin U
        /\ \A g \in Groups, p \in Rows : dbt[g][r.o][p].u = NONE
        /\ \A h \in handoff' : h.o # r.o
        /\ \A b \in inflight, p \in Rows :
             (\A x \in requests :
                TakesRow(x, r.o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
             => r.after[b.g] >= b.seq
        /\ \A t \in tasks : (t.kind = "lend" /\ t.o = r.o) => t.units \subseteq HostUnits /\ t.h = NONE
        /\ \A u \in LentUnits(r) :
             /\ alloc[u] = r.o
             /\ \A d \in deferred : u \notin d.units
             /\ \A c \in copies : c.read # u /\ c.write # u
        /\ \A t \in tasks : (t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)) =>
             \A u \in t.units : alloc[u] = t.o /\ u \in HostUnits
    BY <1>0, <1>1, <1>2, TakeDetach_Facts DEF OwnerTyped
  (* The tasks after the step are those before but the owner's lend, whose *)
  (* host blocks the detach takes away with the owner's table and slot.     *)
  <1>20. /\ \A t \in tasks' : t \in tasks
         /\ \A t \in tasks : ~(t.kind = "lend" /\ t.o = r.o) => t \in tasks'
         /\ \A t \in tasks : t.kind # "lend" => t \in tasks'
         /\ \A x \in AllUnits :
              (\E t \in tasks' : t.held /\ (x \in t.units \/ x = t.h))
                => (\E t \in tasks : t.held /\ (x \in t.units \/ x = t.h))
         /\ \A x \in AllUnits :
              (\E t \in tasks : t.held /\ (x \in t.units \/ x = t.h))
                => (\E t \in tasks' : t.held /\ (x \in t.units \/ x = t.h)) \/ x \in LentUnits(r)
         /\ \A o \in Owners : o # r.o =>
              ((\E t \in tasks' : t.kind = "lend" /\ t.o = o)
                 <=> (\E t \in tasks : t.kind = "lend" /\ t.o = o))
         /\ Crossings' = Crossings
         /\ \A o \in Owners : Lending(o)' => Lending(o)
         /\ \A o \in Owners : Importing(o)' = Importing(o)
    <2>1. NONE \notin AllUnits
      BY DEF AllUnits
    <2> QED
      BY <1>4, <2>1 DEF DetTasks, Crossings, Lending, Importing, ReleaseWait, LentUnits
  <1>5. /\ NR.kind = "release" /\ NR.units = U /\ NR.after = r.after
        /\ NR.o = NONE /\ NR.p = NONE /\ NR.k = NONE /\ NR.c = 0 /\ NR.g = NONE /\ NR.to = NONE
    BY <1>3 DEF ReleaseWait
  <1>6. /\ \A x \in Owners : x # r.o => Live(x)' = Live(x)
        /\ ~Live(r.o)'
        /\ \A x \in Owners : ostate'[x] # "new" <=> ostate[x] # "new" \/ x = r.o
    BY <1>4 DEF Live
  (* The owners' tables and slots after the step hold what they held      *)
  (* before, but what the owner held.                                      *)
  <1>7. /\ \A x \in AllUnits :
             (\E o \in Owners, p \in Positions : table'[o][p].u = x) =>
                 \E o \in Owners, p \in Positions : table[o][p].u = x
        /\ \A x \in AllUnits : (\E o \in Owners : oslot'[o] = x) => \E o \in Owners : oslot[o] = x
        /\ \A x \in AllUnits :
             (\/ \E o \in Owners, p \in Positions : table[o][p].u = x
              \/ \E o \in Owners : oslot[o] = x) =>
                 \/ \E o \in Owners, p \in Positions : table'[o][p].u = x
                 \/ \E o \in Owners : oslot'[o] = x
                 \/ x \in U
        /\ \A x \in U : (\E p \in Positions : table[r.o][p].u = x) \/ oslot[r.o] = x \/ x \in LentUnits(r)
        /\ \A o \in Owners, p \in Positions : table'[o][p].u # NONE => table'[o][p] = table[o][p]
        /\ \A o \in Owners : oslot'[o] # NONE => oslot'[o] = oslot[o]
    BY <1>4 DEF Empty, AllUnits, TableUnits
  <1>8. /\ \A x \in AllUnits : Held(x)' => Held(x)
        /\ \A x \in AllUnits : Held(x)' => alloc'[x] = alloc[x] /\ sharedKey'[x] = sharedKey[x]
        /\ \A x \in AllUnits : (Held(x)' /\ x \notin free) => x \notin free'
        /\ \A d \in deferred' : d \in deferred \/ d = NR
        /\ \A d \in deferred : d \in deferred'
        /\ (~Reached(r.after) /\ U # {}) => NR \in deferred'
        /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
        /\ AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
        /\ UnitTyped' /\ WorkTyped'
    <2>1. \A x : Held(x)' = HeldIn(x, table', oslot', cache, hcache, deferred', copies, tasks')
      BY DEF Held
    <2>2. \A x \in U : Held(x)
      <3>1. \A x \in LentUnits(r) : \E t \in tasks : t.held /\ x \in t.units
        BY TasksHeld DEF LentUnits
      <3> QED
        BY <1>4, <1>7, <3>1 DEF Held, HeldIn
    <2>3. AllocOwner'
      <3>1. \A x \in AllUnits : alloc'[x] = alloc[x] \/ alloc'[x] = NONE
        <4>1. CASE UNCHANGED alloc
          BY <4>1
        <4>2. CASE ~UNCHANGED alloc
          <5>1. PICK G : alloc' = Reset(alloc, G)
            BY <4>2 DEF DropWith
          <5> QED
            BY <5>1 DEF Reset
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <1>6, <3>1 DEF IndInv, AllocOwner, NONE
    <2>4. CASE /\ ~Reached(r.after) /\ DetUnits(r) # {}
               /\ deferred' = deferred \cup {ReleaseWait(DetUnits(r), r.after)}
               /\ UNCHANGED <<free, alloc, sharedKey>>
      <3>1. deferred' = deferred \cup {NR}
        BY <1>2, <1>3, <2>4
      <3>2. \A x \in AllUnits : Held(x)' = Held(x)
        <4>1. \A x : (\E d \in deferred' : x \in d.units)
                       = ((\E d \in deferred : x \in d.units) \/ x \in U)
          BY <1>5, <3>1
        <4>2. \A x \in AllUnits :
                HeldIn(x, table', oslot', cache, hcache, deferred', copies, tasks')
                  = HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
          <5> SUFFICES ASSUME NEW x \in AllUnits
                       PROVE  HeldIn(x, table', oslot', cache, hcache, deferred', copies, tasks')
                                = HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
            OBVIOUS
          (* What the detach lets go waits in the release, and was held.       *)
          <5>1. CASE x \in U
            <6>1. HeldIn(x, table', oslot', cache, hcache, deferred', copies, tasks')
              BY <4>1, <5>1 DEF HeldIn
            <6>2. HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
              BY <2>2, <5>1 DEF Held
            <6> QED
              BY <6>1, <6>2
          (* Anything else is held after the step as it was before.            *)
          <5>2. CASE x \notin U
            <6>1. (\E d \in deferred' : x \in d.units) = (\E d \in deferred : x \in d.units)
              BY <4>1, <5>2
            <6>2. LentUnits(r) \subseteq U
              BY <1>4
            <6>3. (\E t \in tasks' : t.held /\ (x \in t.units \/ x = t.h))
                    = (\E t \in tasks : t.held /\ (x \in t.units \/ x = t.h))
              BY <1>20, <5>2, <6>2
            <6>4. (\/ \E o \in Owners, p \in Positions : table'[o][p].u = x
                   \/ \E o \in Owners : oslot'[o] = x)
                    = (\/ \E o \in Owners, p \in Positions : table[o][p].u = x
                       \/ \E o \in Owners : oslot[o] = x)
              BY <1>7, <5>2
            <6> QED
              BY <6>1, <6>3, <6>4 DEF HeldIn
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <2>1, <4>2 DEF Held
      <3>3. UnitTyped'
        BY <1>0, <2>4 DEF UnitTyped
      <3>4. WorkTyped'
        <4>1. U \subseteq AllUnits
          BY <1>4 DEF AllUnits
        <4>2. \A d \in deferred' :
                /\ d.units \subseteq AllUnits /\ d.after \in Stamps
                /\ d.o \in Owners \cup {NONE} /\ d.p \in Positions \cup {NONE}
                /\ d.k \in Keys \cup {NONE}
                /\ d.c \in 0 .. MaxCopies /\ d.g \in Groups \cup {NONE} /\ d.to \in Groups \cup {NONE}
          BY <1>0, <1>4, <1>5, <3>1, <4>1 DEF WorkTyped
        <4>3. \A t \in tasks' : t \in tasks
          BY <1>20
        <4> QED
          BY <1>0, <4>2, <4>3 DEF WorkTyped
      <3>5. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
            /\ SharedIff' /\ SharedCached' /\ CacheShared'
        BY <1>0, <2>4, <3>2 DEF IndInv, FreeClean, NoLeak, InRegion, Outside, Regions, OneRegion,
                                SharedIff, SharedCached, CacheShared, UnitTyped
      <3> QED
        BY <1>2, <2>3, <2>4, <3>1, <3>2, <3>3, <3>4, <3>5
    <2>5. CASE /\ ~(~Reached(r.after) /\ DetUnits(r) # {})
               /\ DropWith(DetUnits(r), DetTable(r), DetSlot(r), cache, hcache, deferred, copies,
                           DetTasks(r))
               /\ UNCHANGED deferred
      <3> DEFINE G == ReclaimedWith(U, DetTable(r), DetSlot(r), cache, hcache, deferred, copies,
                                    DetTasks(r))
      <3>1. /\ free' = free \cup G /\ alloc' = Reset(alloc, G) /\ sharedKey' = Reset(sharedKey, G)
            /\ G = {x \in U : ~Held(x)'}
        BY <1>2, <2>1, <2>5, ReclaimedHeld DEF DropWith, On, AllRules, DetTasks
      <3>2. /\ \A x \in AllUnits : Held(x)' => Held(x)
            /\ \A x \in AllUnits : Held(x) => Held(x)' \/ x \in G
            /\ \A x \in G : Held(x) /\ ~Held(x)'
            /\ G \subseteq AllUnits
        <4>1. \A x \in AllUnits :
                HeldIn(x, table', oslot', cache, hcache, deferred, copies, tasks')
                  => HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
          BY <1>7, <1>20 DEF HeldIn
        <4>2. \A x \in AllUnits :
                HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
                  => HeldIn(x, table', oslot', cache, hcache, deferred, copies, tasks') \/ x \in U
          <5>1. LentUnits(r) \subseteq U
            BY <1>4
          <5> QED
            BY <1>7, <1>20, <5>1 DEF HeldIn
        <4>3. U \subseteq AllUnits
          BY <1>4 DEF AllUnits
        <4> QED
          BY <2>1, <2>2, <2>5, <3>1, <4>1, <4>2, <4>3 DEF Held
      <3>3. /\ \A v \in AllUnits : alloc'[v] = IF v \in G THEN NONE ELSE alloc[v]
            /\ \A v \in AllUnits : sharedKey'[v] = IF v \in G THEN NONE ELSE sharedKey[v]
        BY <3>1 DEF Reset
      <3>4. FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
        BY <1>0, <2>5, <3>1, <3>2, <3>3, FreeReclaim DEF IndInv
      <3>5. \A k \in Keys : \A x \in AllUnits : (cache[k] = x \/ hcache[k] = x) => Held(x)'
        BY <2>1, <2>5 DEF HeldIn
      <3>6. SharedIff' /\ SharedCached' /\ CacheShared'
        BY <1>0, <2>5, <3>1, <3>3, <3>5 DEF IndInv, SharedIff, SharedCached, CacheShared,
                                            UnitTyped, AllUnits, NONE
      <3>7. UnitTyped' /\ WorkTyped'
        BY <1>0, <1>20, <2>5, <3>1, <3>2 DEF UnitTyped, WorkTyped, Reset
      <3>8. (~Reached(r.after) /\ U # {}) => FALSE
        BY <1>2, <2>5
      <3> QED
        BY <2>3, <2>5, <3>1, <3>2, <3>3, <3>4, <3>6, <3>7, <3>8
    <2> QED
      BY <2>4, <2>5
  <1>9. \A x \in U : NR \in deferred' => Held(x)'
    BY <1>5 DEF Held, HeldIn
  <1>10. TypeInv'
    <2>1. OwnerTyped'
      BY <1>0, <1>4, <1>7 DEF OwnerTyped, DetTable, DetSlot, Empty, Private, Shared
    <2>2. RequestTyped'
      BY <1>0, <1>1 DEF RequestTyped, Kept
    <2>3. PlaneTyped'
      BY <1>0, <1>1, PlaneTypedFrame
    <2> QED
      BY <1>8, <2>1, <2>2, <2>3, TypeInvNext
  <1>11. Tables' /\ OwnersOk'
    <2>1. \A o \in Owners, p \in Positions :
            table'[o][p].u # NONE =>
                /\ table'[o][p].u \in AllUnits
                /\ \A x \in AllUnits : x = table'[o][p].u => Held(x)'
      BY <1>0, <1>7 DEF Held, HeldIn, OwnerTyped, Empty, Private, Shared, AllUnits
    <2>2. \A o \in Owners : oslot'[o] # NONE =>
            oslot'[o] \in AllUnits /\ \A x \in AllUnits : x = oslot'[o] => Held(x)'
      BY <1>0, <1>7 DEF Held, HeldIn, OwnerTyped, AllUnits
    <2>3. Tables'
      BY <1>4, <1>6, <1>7, <1>8, <2>1 DEF IndInv, Tables, Mem, Empty
    <2>4. OwnersOk'
      BY <1>1, <1>4, <1>6, <1>7, <1>8, <2>2 DEF IndInv, OwnersOk, Empty
    <2> QED
      BY <2>3, <2>4
  <1>12. RequestsOk' /\ LostOk'
    BY <1>1, TakeCommon DEF Kept
  <1>13. DeferredOk'
    <2>1. SUFFICES ASSUME NEW d \in deferred' PROVE DeferOk(d)'
      BY DeferredOkEach
    <2>2. \A o \in Owners, p \in Positions :
            table'[o][p].k = "private" => table'[o][p] = table[o][p] /\ o # r.o
      BY <1>4 DEF Empty
    <2>3. CASE d \in deferred
      <3>1. DeferOk(d)
        BY <2>3, DeferredOkEach DEF IndInv
      <3>2. d.kind = "commit" => \A u \in d.units : u \in AllUnits /\ Held(u)'
        BY <1>0, <1>8, <2>3, <3>1 DEF DeferOk, Held, HeldIn, AllUnits
      <3>3. d.kind = "release" => \A o \in Owners : oslot'[o] \notin d.units
        BY <1>4, <3>1 DEF DeferOk, AllUnits
      (* What the deferred work holds stays held, so keeps its allocation.   *)
      <3>4. \A u \in d.units : alloc'[u] = alloc[u]
        <4> SUFFICES ASSUME NEW u \in d.units PROVE alloc'[u] = alloc[u]
          OBVIOUS
        <4>1. u \in AllUnits
          BY <1>0, <2>3 DEF WorkTyped
        <4>2. d \in deferred'
          BY <1>8, <2>3
        <4>3. Held(u)'
          BY <4>2 DEF Held, HeldIn
        <4> QED
          BY <1>8, <4>1, <4>3
      <3>5. CASE d.kind = "release"
        <4>1. \A o \in Owners, p \in Positions :
                table'[o][p].k = "private" => table'[o][p].u \notin d.units
          BY <2>2, <3>1, <3>5 DEF DeferOk
        <4> QED
          BY <3>1, <3>3, <3>4, <3>5, <4>1 DEF DeferOk
      <3>6. CASE d.kind = "commit"
        <4>1. \A o \in Owners, p \in Positions :
                table'[o][p].u \in d.units => o = d.o /\ p = d.p /\ table'[o][p].k = "private"
          <5> SUFFICES ASSUME NEW o \in Owners, NEW p \in Positions, table'[o][p].u \in d.units
                       PROVE  o = d.o /\ p = d.p /\ table'[o][p].k = "private"
            OBVIOUS
          <5>1. table'[o][p].u # NONE
            BY <3>1, <3>6 DEF DeferOk
          <5>2. table'[o][p] = table[o][p]
            BY <1>7, <5>1
          <5> QED
            BY <3>1, <3>6, <5>2 DEF DeferOk
        <4>2. \A e \in deferred' : (e.kind = "commit" /\ e.units = d.units) => e = d
          BY <1>5, <1>8, <3>1, <3>6 DEF DeferOk
        <4> QED
          BY <1>1, <3>1, <3>4, <3>6, <4>1, <4>2 DEF DeferOk
      <3>7. CASE d.kind \in {"finish", "lend", "replicate"}
        <4>1. \A e \in deferred' : e.kind = "finish" => e \in deferred
          BY <1>5, <1>8
        <4>2. d.kind = "lend" => ostate'[d.o] # "new" /\ ~Importing(d.o)'
          BY <1>6, <1>20, <3>1 DEF DeferOk
        <4> QED
          BY <3>1, <3>7, <4>1, <4>2 DEF DeferOk
      <3> QED
        BY <3>1, <3>5, <3>6, <3>7 DEF DeferOk
    <2>4. CASE d = NR
      <3>1. /\ \A o \in Owners : oslot'[o] \notin U
            /\ \A o \in Owners, p \in Positions : table'[o][p].k = "private" => table'[o][p].u \notin U
            /\ \A c \in copies : ~c.fill => c.write \notin U
            /\ U \subseteq AllUnits
            /\ \A u \in U : u \in HostUnits => alloc'[u] \in Owners
        <4>1. \A o \in Owners : oslot'[o] \notin U
          BY <1>4 DEF AllUnits
        <4>2. \A o \in Owners, p \in Positions : table'[o][p].k = "private" => table'[o][p].u \notin U
          BY <1>4, <2>2
        <4>3. \A c \in copies : ~c.fill => c.write \notin U
          <5> SUFFICES ASSUME NEW c \in copies, ~c.fill, c.write \in U PROVE FALSE
            OBVIOUS
          <5>1. CopyOk(c)
            BY CopiesOkEach DEF IndInv
          <5>2. c.write # oslot[r.o]
            BY <1>4, <5>1 DEF CopyOk
          <5>3. c.write \notin LentUnits(r)
            BY <1>4
          <5>4. c.write \in TableUnits(r.o)
            BY <1>4, <5>2, <5>3
          <5> QED
            BY <1>4, <5>1, <5>4 DEF CopyOk, TableUnits
        <4>4. \A u \in U : u \in HostUnits => alloc'[u] \in Owners
          <5> SUFFICES ASSUME NEW u \in U, u \in HostUnits PROVE alloc'[u] \in Owners
            OBVIOUS
          <5>1. u \in LentUnits(r)
            BY <1>4, <1>0 DEF TableUnits, OwnerTyped, AllUnits
          <5>2. Held(u)'
            BY <2>4, <1>9 DEF Held, HeldIn
          <5> QED
            BY <5>1, <5>2, <1>4, <1>8 DEF AllUnits
        <4> QED
          BY <1>4, <4>1, <4>2, <4>3, <4>4 DEF AllUnits
      <3> QED
        BY <1>4, <1>5, <2>4, <3>1 DEF DeferOk
    <2> QED
      BY <1>8, <2>3, <2>4
  <1>14. CopiesOk' /\ TasksOk'
    <2>1. \A o \in Owners : Lending(o)' => Lending(o)
      BY <1>20
    <2>2. CopiesOk'
      <3>1. SUFFICES ASSUME NEW c \in copies PROVE CopyOk(c)'
        BY CopiesOkEach
      <3>2. CopyOk(c) /\ c.read \in AllUnits /\ c.write \in AllUnits
        BY <1>0, CopiesOkEach DEF IndInv, WorkTyped
      <3>3. Held(c.read)' /\ Held(c.write)'
        BY DEF Held, HeldIn
      <3>4. \A o \in Owners, p \in Positions : table'[o][p].u = c.write => table[o][p].u = c.write
        BY <1>4, <3>2 DEF Empty, AllUnits
      <3>5. c.kind \in {"clone", "load"} => table'[c.o][c.p] = Empty
        BY <1>4, <3>2 DEF CopyOk
      <3>6. c.o \in Owners => (ostate'[c.o] # "new" /\ (Live(c.o)' => Live(c.o)))
        BY <1>6, <3>2 DEF CopyOk
      <3>7. alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
        BY <1>8, <3>2, <3>3
      (* A swap's owner that stays live is not the detached owner, so keeps  *)
      (* its lend and its table.                                             *)
      <3>8. (c.kind = "swap" /\ Live(c.o)') =>
              /\ \E t \in tasks' : t.kind = "lend" /\ t.o = c.o
              /\ table'[c.o][c.p] = table[c.o][c.p]
        <4> SUFFICES ASSUME c.kind = "swap", Live(c.o)'
                     PROVE  /\ \E t \in tasks' : t.kind = "lend" /\ t.o = c.o
                            /\ table'[c.o][c.p] = table[c.o][c.p]
          OBVIOUS
        <4>1. c.o \in Owners /\ c.p \in Positions /\ c.o # r.o /\ Live(c.o)
          BY <1>6, <3>2, <3>6 DEF CopyOk
        <4>2. \E t \in tasks : t.kind = "lend" /\ t.o = c.o
          BY <3>2, <4>1 DEF CopyOk
        <4> QED
          BY <1>4, <1>20, <4>1, <4>2
      <3>9. \A d \in deferred' : d.kind = "commit" => d \in deferred
        BY <1>5, <1>8
      <3>10. \A u : (\A t \in tasks : u \notin t.units) => \A t \in tasks' : u \notin t.units
        BY <1>20
      <3>11. CopyOk(c)
        BY <3>2
      <3> QED
        BY <1>1, <2>1, <3>4, <3>5, <3>6, <3>7, <3>8, <3>9, <3>10, <3>11 DEF CopyOk, Mem
    <2>3. TasksOk'
      <3>1. /\ \A x \in tasks' : \A u \in x.units : alloc'[u] = alloc[u]
            /\ \A x \in tasks : x.kind = "prefetch" => alloc'[x.h] = alloc[x.h]
        <4>1. \A x \in tasks :
                /\ x.units \subseteq AllUnits /\ x.held
                /\ x.kind = "prefetch" => x.h \in HostUnits
          BY <1>0, TasksHeld DEF WorkTyped, IndInv, TasksOk
        <4>2. /\ \A x \in tasks' : \A u \in x.units : Held(u)'
              /\ \A x \in tasks : x.kind = "prefetch" => Held(x.h)'
          <5>1. \A x \in tasks : x.kind = "prefetch" => x \in tasks'
            BY <1>20
          <5> QED
            BY <1>20, <4>1, <5>1 DEF Held, HeldIn
        <4> QED
          BY <1>8, <1>20, <4>1, <4>2 DEF AllUnits
      <3>2. /\ \A x \in tasks : x.kind = "put" => hcache'[x.k] = hcache[x.k] /\ vis'[x.k].h = vis[x.k].h
            /\ \A q \in Owners : ostate[q] # "new" => ostate'[q] # "new"
            /\ \A q \in Owners : ostate'[q] = "live" => ostate[q] = "live" /\ q # r.o
        BY <1>6 DEF Live
      <3>3. \A x \in tasks : x.kind \in {"import", "lost"} =>
              \A u \in x.writes :
                /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                /\ \A d \in deferred' : u \notin d.units
        <4> SUFFICES ASSUME NEW x \in tasks, x.kind \in {"import", "lost"}, NEW u \in x.writes
                     PROVE  /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                            /\ \A d \in deferred' : u \notin d.units
          OBVIOUS
        <4>1. /\ \A q \in Owners, p \in Positions : table[q][p].u # u
              /\ \A d \in deferred : u \notin d.units
              /\ u \in Units
          BY <1>0 DEF IndInv, TasksOk, WorkTyped
        <4>2. u \notin U
          <5>1. u # oslot[r.o]
            BY <1>4, <4>1
          <5> QED
            BY <1>4, <4>1, <5>1 DEF TableUnits
        <4> QED
          BY <1>4, <1>5, <1>8, <4>1, <4>2 DEF Empty
      <3>4. \A q \in Owners :
              (ostate'[q] = "live" /\ \E x \in tasks : x.kind = "lend" /\ x.o = q) =>
                  \E x \in tasks' : x.kind = "lend" /\ x.o = q
        BY <1>4, <1>20, <3>2
      <3>5. \A x \in tasks : x.kind = "import" =>
              /\ ~Lending(x.o)'
              /\ ostate'[x.o] = "live" =>
                   \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
        <4> SUFFICES ASSUME NEW x \in tasks, x.kind = "import"
                     PROVE  /\ ~Lending(x.o)'
                            /\ ostate'[x.o] = "live" =>
                                 \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
          OBVIOUS
        <4>1. /\ ~Lending(x.o) /\ x.o \in Owners
              /\ Live(x.o) => \A y \in x.places : table[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])
              /\ x.places \subseteq Positions \X Units
          BY <1>0 DEF IndInv, TasksOk, WorkTyped
        <4> QED
          BY <1>4, <1>20, <3>2, <4>1 DEF Live, CopyFor
      <3>6. \A x \in tasks' : x.kind = "lend" =>
              /\ ostate'[x.o] = "live" /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = x.o
              /\ \A y \in x.places : table'[x.o][y[1]] = Empty
        <4> SUFFICES ASSUME NEW x \in tasks', x.kind = "lend"
                     PROVE  /\ ostate'[x.o] = "live" /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = x.o
                            /\ \A y \in x.places : table'[x.o][y[1]] = Empty
          OBVIOUS
        <4>0. x \in tasks /\ x.o # r.o
          BY <1>20 DEF DetTasks
        <4>1. x \in tasks /\ x.o # r.o /\ x.o \in Owners
          BY <4>0 DEF IndInv, TasksOk
        <4>2. /\ Live(x.o) /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = x.o
              /\ \A y \in x.places : table[x.o][y[1]] = Empty /\ y[1] \in Positions
          BY <4>1 DEF IndInv, TasksOk
        <4> QED
          BY <1>4, <1>5, <1>8, <4>1, <4>2 DEF Live
      (* A remaining lend's or transfer's host blocks are its owner's, not  *)
      (* the detached owner's: the release holds none of them.               *)
      <3>10. \A x \in tasks' : (x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE)) =>
               \A u \in x.units :
                 /\ \A d \in deferred' : u \notin d.units
                 /\ \A c \in copies' : c.read # u /\ c.write # u
        <4> SUFFICES ASSUME NEW x \in tasks', x.kind = "lend" \/ (x.kind = "borrow" /\ x.to # NONE),
                            NEW u \in x.units
                     PROVE  /\ \A d \in deferred' : u \notin d.units
                            /\ \A c \in copies' : c.read # u /\ c.write # u
          OBVIOUS
        <4>1. x \in tasks /\ HostHeld(x) /\ x.o \in Owners
          BY <1>20 DEF IndInv, TasksOk
        <4>2. alloc[u] = x.o /\ u \in HostUnits
          BY <4>1, <1>4
        <4>3. x.kind = "lend" => x.o # r.o
          BY <1>20 DEF DetTasks
        <4>4. x.kind = "borrow" => x.o # r.o
          <5>1. x.kind = "borrow" /\ x.to # NONE => ~Live(x.o)
            BY <4>1 DEF IndInv, TasksOk
          <5> QED
            BY <5>1, <1>4
        <4>5. u \notin U
          <5>1. u \notin LentUnits(r)
            BY <4>2, <4>3, <4>4, <1>4
          <5> QED
            BY <5>1, <4>2, <1>4, <1>0 DEF TableUnits, OwnerTyped, AllUnits
        <4> QED
          BY <4>1, <4>5, <1>5, <1>8
      <3>7. \A x \in tasks : x.kind = "import" =>
              /\ \A u \in x.writes :
                   /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                   /\ \A k \in Keys : cache'[k] # u
                   /\ \A d \in deferred' : u \notin d.units
                   /\ \A c \in copies' : c.read # u /\ c.write # u
              /\ ~Lending(x.o)'
              /\ ostate'[x.o] = "live" =>
                   \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
        <4> SUFFICES ASSUME NEW x \in tasks, x.kind = "import"
                     PROVE  /\ \A u \in x.writes :
                                 /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                                 /\ \A k \in Keys : cache'[k] # u
                                 /\ \A d \in deferred' : u \notin d.units
                                 /\ \A c \in copies' : c.read # u /\ c.write # u
                            /\ ~Lending(x.o)'
                            /\ ostate'[x.o] = "live" =>
                                 \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
          OBVIOUS
        <4>1. \A u \in x.writes : (\A k \in Keys : cache[k] # u) /\ (\A c \in copies : c.read # u /\ c.write # u)
          BY DEF IndInv, TasksOk
        <4> QED
          BY <3>3, <3>5, <4>1
      <3>8. /\ TasksOk
            /\ \A x \in tasks' : x \in tasks
            /\ \A q \in Owners : ostate'[q] = "live" => ostate[q] = "live"
        BY <1>20, <3>2 DEF IndInv
      (* A lost import, of the owner or another, keeps holding what it      *)
      (* wrote: the detach releases its table and slot, which hold none.    *)
      <3>9. \A x \in tasks : x.kind = "lost" =>
              \A u \in x.writes :
                /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                /\ \A k \in Keys : cache'[k] # u
                /\ \A d \in deferred' : u \notin d.units
                /\ \A c \in copies' : c.read # u /\ c.write # u
        <4>1. \A x \in tasks : x.kind = "lost" =>
                \A u \in x.writes :
                  (\A k \in Keys : cache[k] # u) /\ (\A c \in copies : c.read # u /\ c.write # u)
          BY DEF IndInv, TasksOk
        <4> QED
          BY <3>3, <4>1
      <3>11. UNCHANGED <<valid, lost>>
        BY <1>1
      <3> QED
        BY <3>1, <3>2, <3>4, <3>6, <3>7, <3>8, <3>9, <3>10, <3>11, TasksStay
    <2> QED
      BY <2>2, <2>3
  <1>15. LendingUnmapped' /\ TablesMapped' /\ HandoffOk'
    <2>1. \A h \in handoff' : (\E x \in requests' : Names(x, h)) = (\E x \in requests : Names(x, h))
      BY <1>1, TakeCommon DEF Kept
    <2>2. \A x \in Owners, p \in Rows : \A u :
            x # r.o => HoldsAt(x, p, u)' = HoldsAt(x, p, u)
      BY <1>4 DEF HoldsAt, Rows
    <2>6. \A u : (\E t \in tasks' : t.kind = "replicate" /\ u \in t.units)
                   <=> (\E t \in tasks : t.kind = "replicate" /\ u \in t.units)
      BY <1>20
    <2>3. LendingUnmapped'
      <3>1. \A d, e \in deferred' : (d.kind = "lend" /\ e.kind = "lend") => d \in deferred /\ e \in deferred
        BY <1>5, <1>8
      <3> QED
        BY <1>1, <1>5, <1>8, <1>20, <3>1 DEF IndInv, LendingUnmapped, Kept
    <2>7. \A u : (\E t \in tasks' : u \in Reads(t)) => (\E t \in tasks : u \in Reads(t))
      BY <1>20
    <2>4. TablesMapped'
      BY <1>1, <1>4, <1>5, <1>6, <1>8, <2>2, <2>6, <2>7 DEF IndInv, TablesMapped, Empty
    (* A completion kept is of another owner, whose rows, validity and     *)
    (* state the detach leaves alone.                                       *)
    <2>5. HandoffOk'
      <3> SUFFICES ASSUME NEW y \in handoff'
                   PROVE  /\ y.o \in Owners /\ y.g \in Groups /\ GroupEpoch[y.g] = OwnerEpoch[y.o]
                          /\ (~\E x \in requests' : Names(x, y)) =>
                               /\ ostate'[y.o] = "live"
                               /\ ogroup'[y.o] = y.g \/ ReaderRow(y.g, y.o, y.p, y.u, y.w)'
                               /\ HoldsAt(y.o, y.p, y.u)'
                               /\ (y.p \in Positions /\ y.w) =>
                                    /\ table'[y.o][y.p].k = "private"
                                    /\ ~\E d \in deferred' :
                                          d.kind \in {"commit", "replicate"} /\ y.u \in d.units
                                    /\ ~\E t \in tasks' : t.kind = "replicate" /\ y.u \in t.units
                                    /\ ~\E t \in tasks' : y.u \in Reads(t)
        BY DEF HandoffOk, Live
      <3>1. y \in handoff /\ y.o # r.o /\ y.o \in Owners /\ y.p \in Rows
        BY <1>0, <1>1, <1>4 DEF Kept, RequestTyped
      <3>2. (\E x \in requests' : Names(x, y)) = (\E x \in requests : Names(x, y))
        BY <2>1
      <3>3. /\ y.o \in Owners /\ y.g \in Groups /\ GroupEpoch[y.g] = OwnerEpoch[y.o]
            /\ (~\E x \in requests : Names(x, y)) =>
                 /\ ostate[y.o] = "live"
                 /\ ogroup[y.o] = y.g \/ ReaderRow(y.g, y.o, y.p, y.u, y.w)
                 /\ HoldsAt(y.o, y.p, y.u)
                 /\ (y.p \in Positions /\ y.w) =>
                      /\ table[y.o][y.p].k = "private"
                      /\ ~\E d \in deferred : d.kind \in {"commit", "replicate"} /\ y.u \in d.units
                      /\ ~\E t \in tasks : t.kind = "replicate" /\ y.u \in t.units
                      /\ ~\E t \in tasks : y.u \in Reads(t)
        BY <3>1 DEF IndInv, HandoffOk, Live
      <3>4. /\ ostate'[y.o] = ostate[y.o]
            /\ HoldsAt(y.o, y.p, y.u)' = HoldsAt(y.o, y.p, y.u)
            /\ y.p \in Positions => table'[y.o][y.p] = table[y.o][y.p]
            /\ ReaderRow(y.g, y.o, y.p, y.u, y.w)' = ReaderRow(y.g, y.o, y.p, y.u, y.w)
        BY <1>4, <2>2, <3>1
      <3>5. \A d \in deferred' : d.kind \in {"commit", "replicate"} => d \in deferred
        BY <1>5, <1>8
      <3> QED
        BY <2>6, <2>7, <3>2, <3>3, <3>4, <3>5
    <2> QED
      BY <2>3, <2>4, <2>5
  <1>16. TrialVisibility' /\ NoBad'
    BY <1>1, <1>4, <1>20 DEF IndInv, TrialVisibility, MadeBy, NoBad, Empty, Shared
  <1>18. CrossingsOk' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
    <2>1. \A d \in deferred : d.kind = "replicate" => \A u \in d.units : alloc'[u] = alloc[u]
      <3> SUFFICES ASSUME NEW d \in deferred, d.kind = "replicate", NEW u \in d.units
                   PROVE  alloc'[u] = alloc[u]
        OBVIOUS
      <3>1. u \in AllUnits /\ d \in deferred'
        BY <1>0, <1>8 DEF WorkTyped
      <3>2. Held(u)'
        BY <3>1 DEF Held, HeldIn
      <3> QED
        BY <1>8, <3>1, <3>2
    <2>2. \A t \in tasks : t.kind = "replicate" => \A u \in t.writes : alloc'[u] = alloc[u]
      <3> SUFFICES ASSUME NEW t \in tasks, t.kind = "replicate", NEW u \in t.writes
                   PROVE  alloc'[u] = alloc[u]
        OBVIOUS
      <3>1. u \in t.units /\ u \in AllUnits /\ t.held /\ t \in tasks'
        BY <1>0, <1>20, TasksHeld DEF IndInv, CrossingsOk, WorkTyped
      <3>2. Held(u)'
        BY <3>1 DEF Held, HeldIn
      <3> QED
        BY <1>8, <3>1, <3>2
    <2>3. \A o \in Owners : Lending(o)' => Lending(o)
      BY <1>20
    <2>4. \A o \in Owners : ostate[o] # "new" => ostate'[o] # "new"
      BY <1>6
    <2>5. CrossingsOk'
      BY <1>1, <1>5, <1>8, <1>20, <2>1, <2>2, <2>3, <2>4, CrossingsTake DEF IndInv
    <2>6. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
      <3>1. ImportsPlaced'
        BY <1>1, <1>20 DEF IndInv, ImportsPlaced
      <3> QED
        BY <1>1, <1>20, <3>1, CopiesPlacedFrame, CrossingsPlacedFrame DEF IndInv
    <2> QED
      BY <2>5, <2>6
  <1>17. BatchesOk'
    <2>1. SUFFICES ASSUME NEW b \in inflight PROVE BatchOk(b)'
      BY <1>1, BatchesOkEach
    <2>2. BatchOk(b)
      BY BatchesOkEach DEF IndInv
    <2>3. ASSUME NEW o \in Owners, NEW u \in AllUnits, Covered(b, o, u)
          PROVE  Covered(b, o, u)' /\ Held(u)'
      <3>1. CASE /\ Live(o) /\ (ogroup[o] = b.g \/ b.g \in ReadersOf(o))
                 /\ \E p \in Rows :
                      /\ HoldsAt(o, p, u)
                      /\ \A x \in requests :
                           TakesRow(x, o, p) =>
                               b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
                 /\ \A d \in deferred : (d.kind = "lend" /\ d.o = o) => d.after[b.g] >= b.seq
                 /\ ~\E t \in tasks : t.kind = "lend" /\ t.o = o
        <4>1. PICK p \in Rows :
                /\ HoldsAt(o, p, u)
                /\ \A x \in requests :
                     TakesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
          BY <3>1
        <4>2. CASE o = r.o
          <5>1. r.after[b.g] >= b.seq
            BY <1>4, <4>1, <4>2
          <5>2. ~Reached(r.after)
            BY <1>4, <5>1, NotReached
          <5>3. u \in U /\ U # {}
            <6>1. u # NONE
              BY DEF AllUnits
            <6> QED
              BY <1>4, <4>1, <4>2, <6>1 DEF HoldsAt, TableUnits, Rows
          <5>4. NR \in deferred' /\ Held(u)'
            BY <1>8, <1>9, <5>2, <5>3
          <5> QED
            BY <1>5, <5>1, <5>3, <5>4 DEF Covered
        <4>3. CASE o # r.o
          <5>1. HoldsAt(o, p, u)'
            BY <1>4, <4>1, <4>3 DEF HoldsAt, Rows
          <5>2. Covered(b, o, u)'
            BY <1>1, <1>5, <1>6, <1>8, <1>20, <3>1, <4>1, <4>3, <5>1 DEF Covered
          <5>3. Held(u)'
            BY <5>1 DEF HoldsAt, Held, HeldIn, Rows
          <5> QED
            BY <5>2, <5>3
        <4> QED
          BY <4>2, <4>3
      <3>2. CASE \E d \in deferred : d.kind = "release" /\ u \in d.units /\ d.after[b.g] >= b.seq
        BY <1>8, <3>2 DEF Covered, Held, HeldIn
      <3> QED
        BY <2>3, <3>1, <3>2 DEF Covered
    <2>4. \A y \in b.reads : y[1] \in Owners /\ y[2] \in AllUnits /\ y[2] \notin free
                             /\ Covered(b, y[1], y[2])
      BY <1>0, <2>2 DEF BatchOk, RequestTyped
    <2>5. \A y \in b.reads :
            Covered(b, y[1], y[2])' /\ y[2] \notin free' /\ alloc'[y[2]] = alloc[y[2]]
      BY <1>8, <2>3, <2>4
    <2>6. \A o \in Owners, p \in Positions :
            (\A x \in requests :
               FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq))
            => \A x \in requests' :
                 FreezesRow(x, o, p) => b.g \in x.sg /\ (b.g \in x.by => x.after[b.g] >= b.seq)
      BY <1>1, TakeCommon DEF Kept
    <2>7. \A y \in b.writes, p \in Positions : table'[y[1]][p].u = y[2] => table[y[1]][p].u = y[2]
      BY <1>4, <2>2, <2>4 DEF BatchOk, Empty, AllUnits
    <2> QED
      BY <1>1, <1>5, <1>8, <2>2, <2>5, <2>6, <2>7 DEF BatchOk, Mem
  <1> QED
    BY <1>8, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18 DEF IndInv

LEMMA TakeDetach_Inv ==
  ASSUME IndInv, NEW r \in requests, TakeDetach(r), UNCHANGED rare
  PROVE  IndInv'
  <1>1. /\ r.kind = "detach" /\ r.sg \subseteq r.by
        /\ requests' = requests \ {r}
        /\ handoff' = Kept(r)
        /\ UNCHANGED <<dbt, launched, inflight>>
    BY TakeDetach_Effect
  <1>2. CASE UNCHANGED <<pool, alloc, sharedKey>>
    BY <1>1, <1>2, TakeIdle DEF Kept
  <1> QED
    BY <1>1, <1>2, TakeDetach_Effect, TakeDetach_Taken

-----------------------------------------------------------------------------

THEOREM Step6 ==
    IndInv /\ (/\ \E r \in requests :
                    TakeRelease(r) \/ TakeDetach(r) \/ TakeCommit(r) \/ TakeFinish(r) \/ TakeLend(r)
               /\ UNCHANGED rare)
    => IndInv'
  BY TakeRelease_Inv, TakeDetach_Inv, TakeCommit_Inv, TakeFinish_Inv, TakeLend_Inv
=============================================================================
