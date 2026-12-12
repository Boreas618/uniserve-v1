------------------------------- MODULE KvStep9 -------------------------------
(***************************************************************************)
(* The inductive step of IndInv for the tasks of the host tier: Prefetch,  *)
(* StoreRemote, Deadline, PrefetchEnd and PutEnd.                          *)
(***************************************************************************)
EXTENDS KvFrame

USE Sizes, Design DEF On, AllRules

-----------------------------------------------------------------------------
(* Task t is a record of the fields of Task alone.                         *)
TaskRecord(t) ==
  t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
       expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
       units |-> t.units, writes |-> t.writes, places |-> t.places]

(* The prefetch a group's admission asks for: a task that fills that       *)
(* group's host parts.                                                     *)
PrefetchTask(k, h, g) == [Task("prefetch", k, h) EXCEPT !.to = g]

-----------------------------------------------------------------------------
(* The crossings, and where copies and crossings read, across a step that  *)
(* changes no deferred work, copy, owner or batch, no task of a handoff or *)
(* a crossing, and the allocation, validity and visibility of no device    *)
(* unit and of no host unit a copy touches.                              *)
LEMMA TierCrossings ==
  ASSUME CrossingsOk, CrossingsPlaced, CopiesPlaced,
         UNCHANGED <<deferred, copies, ostate, ogroup, lost, cache, inflight, trial>>,
         HandoffTasks' = HandoffTasks, Crossings' = Crossings,
         \A u \in Units : alloc'[u] = alloc[u] /\ valid'[u] = valid[u],
         \A k \in Keys : vis'[k].d = vis[k].d,
         \A c \in copies : /\ c.read \in HostUnits => valid'[c.read] = valid[c.read]
                           /\ c.write \in HostUnits => valid'[c.write] = valid[c.write]
  PROVE  CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
  <1>1. \A t : (t \in tasks' /\ t.kind = "replicate") <=> (t \in tasks /\ t.kind = "replicate")
    BY DEF Crossings
  <1>3. \A o : Lending(o)' = Lending(o)
    BY HandoffTasksSame
  <1>4. \A d \in deferred : CrossWaitOk(d) => CrossWaitOk(d)'
    <2> SUFFICES ASSUME NEW d \in deferred, CrossWaitOk(d), d.kind = "replicate"
                 PROVE  CrossWaitOk(d)'
      BY DEF CrossWaitOk
    <2>1. PICK u \in Units : d.units = {u} /\ (alloc[u] = d.o \/ alloc[u] = "shared")
      BY DEF CrossWaitOk
    <2> QED
      BY <1>3, <2>1 DEF CrossWaitOk, ReadersOf, MadeBy
  <1>5. \A t \in tasks : (t.kind = "replicate" /\ CrossTaskOk(t)) => CrossTaskOk(t)'
    <2> SUFFICES ASSUME NEW t \in tasks, t.kind = "replicate", CrossTaskOk(t)
                 PROVE  CrossTaskOk(t)'
      OBVIOUS
    <2>1. PICK u \in Units : t.units = {u} /\ t.writes = {u}
      BY DEF CrossTaskOk
    <2>2. \A x \in tasks' : x.kind = "replicate" => x \in tasks
      BY <1>1
    <2> QED
      BY <1>3, <2>1, <2>2 DEF CrossTaskOk, ReadersOf, Mem
  <1>6. CrossingsOk'
    <2>1. \A d \in deferred' : CrossWaitOk(d)'
      BY <1>4, CrossingsOkEach
    <2>2. \A t \in tasks' : CrossTaskOk(t)'
      <3> SUFFICES ASSUME NEW t \in tasks', t.kind = "replicate" PROVE CrossTaskOk(t)'
        BY DEF CrossTaskOk
      <3>1. t \in tasks /\ CrossTaskOk(t)
        BY <1>1, CrossingsOkEach
      <3> QED
        BY <3>1, <1>5
    <2> QED
      BY <2>1, <2>2, CrossingsOkEach
  <1>7. CrossingsPlaced'
    <2> SUFFICES ASSUME NEW t \in tasks', t.kind = "replicate" PROVE CrossingPlaced(t)'
      BY PlacedEach DEF CrossingPlaced
    <2>1. t \in tasks /\ CrossingPlaced(t)
      BY <1>1, PlacedEach
    <2>2. t.units \subseteq Units
      BY <2>1, CrossingsOkEach DEF CrossTaskOk
    <2> QED
      BY <2>1, <2>2 DEF CrossingPlaced, Mem
  <1>8. CopiesPlaced'
    <2> SUFFICES ASSUME NEW c \in copies PROVE CopyPlaced(c)'
      BY PlacedEach
    <2>1. CopyPlaced(c)
      BY PlacedEach
    <2> QED
      BY <2>1 DEF CopyPlaced, Mem
  <1> QED
    BY <1>6, <1>7, <1>8

-----------------------------------------------------------------------------
(* A step that changes only the prefetches and remote stores and leaves    *)
(* every unit held as it was keeps every conjunct but the types, the       *)
(* tasks and trial visibility.                                             *)

LEMMA TierFrame ==
  ASSUME IndInv,
         UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                     trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                     sharedKey, lost, bad>>,
         HandoffTasks' = HandoffTasks, Crossings' = Crossings, TaskUnits' \subseteq TaskUnits,
         \A v \in AllUnits : Held(v)' <=> Held(v)
  PROVE  /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
         /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ DeferredOk' /\ CopiesOk'
         /\ LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk'
         /\ BatchesOk' /\ NoBad' /\ CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
         /\ ImportsPlaced'
  <1>1. free \subseteq AllUnits
    BY DEF IndInv, TypeInv, TypeOK
  <1>2. FreeClean'
    BY <1>1 DEF IndInv, FreeClean
  <1>3. NoLeak'
    BY DEF IndInv, NoLeak, InRegion
  <1>4. /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
        /\ Tables' /\ OwnersOk' /\ DeferredOk' /\ CopiesOk' /\ LendingUnmapped' /\ LostOk'
        /\ TablesMapped' /\ HandoffOk' /\ RequestsOk' /\ BatchesOk' /\ NoBad' /\ ImportsPlaced'
    BY OutsideFrame, RegionsFrame, AllocOwnerFrame, SharedIffFrame, SharedCachedFrame,
       CacheSharedFrame, TablesFrame, OwnersOkFrame, DeferredOkFrame, CopiesOkFrame,
       LendingUnmappedFrame, LostOkFrame, TablesMappedFrame, HandoffOkFrame, RequestsOkFrame,
       BatchesOkFrame, NoBadFrame, ImportsPlacedFrame DEF IndInv
  <1>5. CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
    BY TierCrossings DEF IndInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5

(* The types of every variable but the tasks and the remote store's keys,  *)
(* after a step that changes only those.                                   *)
LEMMA TierTypes ==
  ASSUME IndInv,
         UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                     trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                     sharedKey, lost, bad>>,
         remote' \subseteq Keys,
         \A t \in tasks' :
           /\ t.units \subseteq AllUnits /\ t.writes \subseteq AllUnits
           /\ t.k \in Keys \cup {NONE} /\ t.h \in HostUnits \cup {NONE}
           /\ t.o \in Owners \cup {NONE} /\ t.to \in Groups \cup Epochs \cup {NONE}
           /\ t.kind # "borrow" => t.to \in Groups \cup {NONE}
           /\ t.places \subseteq Positions \X (Units \cup HostUnits)
           /\ t.kind \in {"import", "lost"} => t.places \subseteq Positions \X Units
           /\ t.p \in Positions \cup {NONE}
           /\ t.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> t.k = NONE
           /\ t.kind = "prefetch" => t.to \in Groups
           /\ TaskRecord(t)
  PROVE  TypeInv'
  BY DEF IndInv, TypeInv, TypeOK, Stamps, TaskRecord

-----------------------------------------------------------------------------
(* A task keeps what TasksOk states of it across a step of the host tier:  *)
(* one that leaves the owners, the tables, the device cache, the copies    *)
(* and the deferred work alone, keeps the allocation of what the task      *)
(* holds, and adds or removes only prefetches and remote stores, which hold *)
(* no unit of the tasks' own.                                              *)
LEMMA TierTaskStays ==
  ASSUME NEW x, TaskOk(x), x.units \subseteq AllUnits,
         UNCHANGED <<ostate, table, cache, copies, deferred, lost>>,
         \A u \in x.units : alloc'[u] = alloc[u] /\ valid'[u] = valid[u],
         x.kind = "prefetch" =>
           /\ alloc'[x.h] = alloc[x.h]
           /\ \A y \in tasks' : (y.kind = "prefetch" /\ y.h = x.h) => y = x,
         x.kind = "put" => hcache'[x.k] = hcache[x.k] /\ vis'[x.k].h = vis[x.k].h,
         \A y \in tasks' : y \in tasks \/ (y.kind \in {"prefetch", "put"} /\ y.units = {}),
         \A y \in tasks : y.kind \notin {"prefetch", "put"} => y \in tasks'
  PROVE  TaskOk(x)'
  <1>1. /\ \A q : Lending(q)' => Lending(q)
        /\ \A q : Importing(q)' => Importing(q)
        /\ \A q \in Owners, p \in Positions : CopyFor(q, p)' = CopyFor(q, p)
        /\ \A q : (\E y \in tasks : y.kind = "lend" /\ y.o = q) => (\E y \in tasks' : y.kind = "lend" /\ y.o = q)
    BY DEF Lending, Importing, CopyFor
  <1>2. /\ x.held
        /\ x.kind \in {"import", "lend", "borrow", "prefetch", "put", "replicate", "lost"}
        /\ x.kind \in {"import", "lend", "borrow", "lost"} =>
             /\ x.h = NONE /\ x.p = NONE /\ (x.kind # "borrow" => x.to = NONE)
             /\ x.o \in Owners /\ ostate'[x.o] # "new"
             /\ x.units \subseteq Units \cup HostUnits /\ x.writes \subseteq Units
        /\ x.kind \in {"lend", "borrow"} => x.writes = {}
    BY DEF TaskOk
  (* A lost import's blocks keep their holder: no task added holds a unit. *)
  <1>8. x.kind = "lost" => OrphanOk(x)'
    <2> SUFFICES ASSUME x.kind = "lost" PROVE OrphanOk(x)'
      OBVIOUS
    <2>1. OrphanOk(x)
      BY DEF TaskOk
    <2>2. \A u \in x.writes : u \in x.units /\ u # NONE
      BY <2>1, <1>2 DEF OrphanOk
    <2> QED
      BY <2>1, <2>2 DEF OrphanOk
  (* The host blocks a lend or a transfer's borrow holds keep their        *)
  (* allocation and content, and no deferred work or copy takes them.      *)
  <1>9. HostHeld(x) => HostHeld(x)'
    BY DEF HostHeld
  <1>3. x.kind = "lend" =>
          /\ Live(x.o)'
          /\ \A y \in tasks' : (y.kind = "lend" /\ y.o = x.o) => y = x
          /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = x.o
          /\ ~Importing(x.o)'
          /\ HostHeld(x)'
          /\ \A y \in x.places : table'[x.o][y[1]] = Empty
    BY <1>1, <1>9 DEF TaskOk, Live
  <1>4. /\ (x.kind = "borrow" /\ x.to = NONE) =>
             /\ x.places = {}
             /\ Live(x.o)' => \E y \in tasks' : y.kind = "lend" /\ y.o = x.o
        /\ (x.kind = "borrow" /\ x.to # NONE) =>
             /\ ~Live(x.o)' /\ x.to \in Epochs \ lost'
             /\ HostHeld(x)'
             /\ \A y \in tasks' : (y.kind = "borrow" /\ y.to # NONE /\ y.o = x.o) => y = x
    BY <1>1, <1>9 DEF TaskOk, Live
  <1>5. x.kind = "import" =>
          /\ x.writes = {y[2] : y \in x.places} /\ x.writes \subseteq x.units
          /\ \A y, z \in x.places : (y[1] = z[1] \/ y[2] = z[2]) => y = z
          /\ \A u \in x.writes :
               /\ alloc'[u] = x.o
               /\ \A o \in Owners, p \in Positions : table'[o][p].u # u
               /\ \A k \in Keys : cache'[k] # u
               /\ \A d \in deferred' : u \notin d.units
               /\ \A c \in copies' : c.read # u /\ c.write # u
               /\ \A y \in tasks' : y # x => u \notin y.units
          /\ \A y \in tasks' : (y.kind = "import" /\ y.o = x.o) => y = x
          /\ ~Lending(x.o)'
          /\ Live(x.o)' => \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
    <2> SUFFICES ASSUME x.kind = "import"
                 PROVE  /\ x.writes = {y[2] : y \in x.places} /\ x.writes \subseteq x.units
                        /\ \A y, z \in x.places : (y[1] = z[1] \/ y[2] = z[2]) => y = z
                        /\ \A u \in x.writes :
                             /\ alloc'[u] = x.o
                             /\ \A o \in Owners, p \in Positions : table'[o][p].u # u
                             /\ \A k \in Keys : cache'[k] # u
                             /\ \A d \in deferred' : u \notin d.units
                             /\ \A c \in copies' : c.read # u /\ c.write # u
                             /\ \A y \in tasks' : y # x => u \notin y.units
                        /\ \A y \in tasks' : (y.kind = "import" /\ y.o = x.o) => y = x
                        /\ ~Lending(x.o)'
                        /\ Live(x.o)' => \A y \in x.places : table'[x.o][y[1]] = Empty
                                                             /\ ~CopyFor(x.o, y[1])'
      OBVIOUS
    <2>1. /\ x.writes = {y[2] : y \in x.places} /\ x.writes \subseteq x.units
          /\ \A y, z \in x.places : (y[1] = z[1] \/ y[2] = z[2]) => y = z
          /\ \A u \in x.writes :
               /\ alloc[u] = x.o
               /\ \A o \in Owners, p \in Positions : table[o][p].u # u
               /\ \A k \in Keys : cache[k] # u
               /\ \A d \in deferred : u \notin d.units
               /\ \A c \in copies : c.read # u /\ c.write # u
               /\ \A y \in tasks : y # x => u \notin y.units
          /\ \A y \in tasks : (y.kind = "import" /\ y.o = x.o) => y = x
          /\ ~Lending(x.o)
          /\ Live(x.o) => \A y \in x.places : table[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])
      BY DEF TaskOk
    <2>2. \A u \in x.writes : \A y \in tasks' : y # x => u \notin y.units
      BY <2>1
    <2>3. \A y \in tasks' : (y.kind = "import" /\ y.o = x.o) => y = x
      BY <2>1
    <2>5. \A u \in x.writes :
            /\ alloc'[u] = x.o
            /\ \A o \in Owners, p \in Positions : table'[o][p].u # u
            /\ \A k \in Keys : cache'[k] # u
            /\ \A c \in copies' : c.read # u /\ c.write # u
            /\ \A d \in deferred' : u \notin d.units
      BY <2>1
    <2>6. ~Lending(x.o)'
      BY <1>1, <2>1
    <2>7. Live(x.o)' => \A y \in x.places : table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
      <3> SUFFICES ASSUME Live(x.o)', NEW y \in x.places
                   PROVE  table'[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])'
        OBVIOUS
      <3>1. Live(x.o)
        BY DEF Live
      <3>2. table[x.o][y[1]] = Empty /\ ~CopyFor(x.o, y[1])
        BY <2>1, <3>1
      <3>3. CopyFor(x.o, y[1])' = CopyFor(x.o, y[1])
        BY DEF CopyFor
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <2>1, <2>2, <2>3, <2>5, <2>6, <2>7
  <1>6. \A u \in Reads(x) :
          (/\ alloc[u] \in Owners \cup {"shared"}
           /\ valid[u] # {}
           /\ u \in HostUnits => alloc[u] \in Owners)'
    <2> SUFFICES ASSUME NEW u \in Reads(x)
                 PROVE  (/\ alloc[u] \in Owners \cup {"shared"}
                         /\ valid[u] # {}
                         /\ u \in HostUnits => alloc[u] \in Owners)'
      OBVIOUS
    <2>1. u \in x.units /\ alloc'[u] = alloc[u] /\ valid'[u] = valid[u]
      BY DEF Reads
    <2>2. /\ alloc[u] \in Owners \cup {"shared"}
          /\ valid[u] # {}
          /\ u \in HostUnits => alloc[u] \in Owners
      BY DEF TaskOk
    <2> QED
      BY <2>1, <2>2
  <1>7. /\ x.kind \in {"prefetch", "put"} => x.units = {} /\ x.writes = {} /\ x.places = {}
        /\ x.kind = "prefetch" =>
             /\ x.h \in HostUnits /\ alloc'[x.h] = "task"
             /\ \A y \in tasks' : (y.kind = "prefetch" /\ y.h = x.h) => y = x
        /\ x.kind = "put" => x.h \in HostUnits /\ hcache'[x.k] = x.h /\ vis'[x.k].h = NONE
    BY DEF TaskOk
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF TaskOk

-----------------------------------------------------------------------------
(* Prefetch                                                                *)

(* Prefetch(k, g) taking host unit h, which is free.                       *)
PrefetchAt(k, g, h) ==
  /\ hcache[k] = NONE
  /\ h \in free /\ alloc[h] = NONE /\ sharedKey[h] = NONE /\ Unheld(h)
  /\ \A j \in Keys : cache[j] # h
  /\ free' = free \ {h}
  /\ alloc' = [alloc EXCEPT ![h] = "task"]
  /\ tasks' = tasks \cup {PrefetchTask(k, h, g)}
  /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                 member, valid, vis, dbt, launched, inflight, handoff, requests, sharedKey, remote,
                 lost, bad>>

LEMMA PrefetchPick ==
  ASSUME IndInv, NEW k \in Keys, NEW g \in Groups,
         Prefetch(k, g)
  PROVE  \E h \in HostUnits : PrefetchAt(k, g, h)
  <1>1. PICK h \in free \cap HostUnits :
          /\ free' = free \ {h}
          /\ alloc' = [alloc EXCEPT ![h] = "task"]
          /\ tasks' = tasks \cup {PrefetchTask(k, h, g)}
    BY DEF Prefetch, PrefetchTask
  <1>2. /\ hcache[k] = NONE
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                       member, valid, vis, dbt, launched, inflight, handoff, requests, sharedKey,
                       remote, lost, bad>>
    BY DEF Prefetch, plane, rare
  <1>3. alloc[h] = NONE /\ sharedKey[h] = NONE /\ ~Held(h)
    BY <1>1 DEF IndInv, FreeClean
  <1>4. Unheld(h) /\ \A j \in Keys : cache[j] # h
    BY <1>3, TasksHeld DEF Held, HeldIn, Unheld
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF PrefetchAt

LEMMA PrefetchInv ==
  ASSUME IndInv, NEW k \in Keys, NEW g \in Groups,
         NEW h \in HostUnits, PrefetchAt(k, g, h)
  PROVE  IndInv'
  <1> DEFINE t0 == PrefetchTask(k, h, g)
  <1>1. TypeOK
    BY TypeFacts
  <1>2. /\ t0.kind = "prefetch" /\ t0.k = k /\ t0.h = h /\ t0.held
        /\ t0.units = {} /\ t0.writes = {} /\ t0.places = {} /\ t0.o = NONE /\ t0.to = g
        /\ t0.p = NONE
        /\ TaskRecord(t0)
    BY DEF PrefetchTask, Task, TaskRecord
  <1>3. /\ h \in AllUnits /\ h \notin Units /\ h \notin Slots /\ h # NONE
        /\ h \in member
    BY DEF AllUnits, PrefetchAt, IndInv, Regions
  <1>4. \A v \in AllUnits : v # h => alloc'[v] = alloc[v]
    BY <1>1 DEF PrefetchAt, TypeOK
  <1>5. alloc'[h] = "task"
    BY <1>1, <1>3 DEF PrefetchAt, TypeOK
  <1>6. HandoffTasks' = HandoffTasks /\ Crossings' = Crossings
    BY <1>2 DEF PrefetchAt, HandoffTasks, Crossings
  <1>7. \A v \in AllUnits : Held(v)' <=> Held(v) \/ v = h
    BY <1>2, <1>3 DEF PrefetchAt, Held, HeldIn
  <1>8. TypeInv'
    <2>1. TypeOK'
      BY <1>1, <1>3, <1>5 DEF PrefetchAt, TypeOK
    <2>2. UnitTyped'
      BY <2>1 DEF TypeOK, UnitTyped
    <2>3. OwnerTyped' /\ PlaneTyped' /\ RequestTyped'
      BY OwnerTypes, PlaneTypes, RequestTypes, OwnerTypedFrame, PlaneTypedFrame, RequestTypedFrame
         DEF PrefetchAt
    <2>4. WorkTyped'
      BY <1>2, <1>3, WorkTypes DEF PrefetchAt, WorkTyped, TaskRecord
    <2> QED
      BY <2>2, <2>3, <2>4, TypeInvNext
  <1>9. FreeClean'
    <2> SUFFICES ASSUME NEW v \in free' PROVE alloc'[v] = NONE /\ sharedKey'[v] = NONE /\ ~Held(v)'
      BY DEF FreeClean
    <2>1. v \in free /\ v # h /\ v \in AllUnits
      BY <1>1 DEF PrefetchAt, TypeOK
    <2>2. alloc[v] = NONE /\ sharedKey[v] = NONE /\ ~Held(v)
      BY <2>1 DEF IndInv, FreeClean
    <2> QED
      BY <1>4, <1>7, <2>1, <2>2 DEF PrefetchAt
  <1>10. NoLeak'
    <2> SUFFICES ASSUME NEW v \in AllUnits
                 PROVE  IF InRegion(v)' THEN v \in free' \/ Held(v)' ELSE v \notin free' /\ ~Held(v)'
      BY DEF NoLeak
    <2>1. CASE v = h
      BY <2>1, <1>3, <1>7 DEF InRegion, PrefetchAt
    <2>2. CASE v # h
      BY <2>2, <1>7 DEF InRegion, PrefetchAt, IndInv, NoLeak
    <2> QED
      BY <2>1, <2>2
  <1>11. Outside' /\ Regions' /\ AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
    <2>1. \A v \in AllUnits \ member : alloc'[v] = alloc[v]
      BY <1>3, <1>4 DEF AllUnits
    <2>2. Outside' /\ Regions'
      BY <2>1 DEF PrefetchAt, IndInv, Outside, Regions, OneRegion
    <2>3. AllocOwner' /\ SharedIff' /\ SharedCached'
      BY <1>4, <1>5 DEF PrefetchAt, IndInv, AllocOwner, SharedIff, SharedCached
    <2>4. CacheShared'
      BY CacheSharedFrame DEF PrefetchAt, IndInv
    <2> QED
      BY <2>2, <2>3, <2>4
  <1>12. Tables' /\ OwnersOk' /\ DeferredOk'
    <2>1. \A v \in Units \cup Slots : alloc'[v] = alloc[v]
      BY <1>3, <1>4 DEF AllUnits
    <2>2. \A q \in Owners, p \in Positions : table[q][p].u \in Units \cup {NONE}
      BY <1>1 DEF TypeOK
    <2>3. \A q \in Owners : oslot[q] \in Slots \cup {NONE}
      BY <1>1 DEF TypeOK
    <2>4. \A d \in deferred : d.kind = "commit" => d.units \subseteq Units
      BY DEF IndInv, DeferredOk
    <2>5. \A q : Importing(q)' = Importing(q)
      BY <1>6, HandoffTasksSame
    (* A release holds no free unit, so not the prefetch's host block.     *)
    <2>6. \A d \in deferred : \A v \in d.units : alloc'[v] = alloc[v]
      <3>1. \A d \in deferred : d.units \subseteq AllUnits /\ h \notin d.units
        BY WorkTypes DEF IndInv, WorkTyped, PrefetchAt, Unheld
      <3> QED
        BY <3>1, <1>4
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF PrefetchAt, IndInv, Tables, OwnersOk, DeferredOk,
         Live, Mem
  <1>13. CopiesOk'
    <2>1. \A c \in copies : c.read # h /\ c.write # h
      BY DEF PrefetchAt, Unheld
    <2>2. \A c \in copies : c.read \in AllUnits /\ c.write \in AllUnits
      BY DEF IndInv, TypeInv
    <2>3. \A q : Lending(q)' = Lending(q)
      BY <1>6, HandoffTasksSame DEF PrefetchAt
    <2>4. \A c \in copies : \A x \in tasks' : x \in tasks \/ x.units = {}
      BY <1>2 DEF PrefetchAt
    <2> QED
      BY <1>2, <1>4, <1>6, <2>1, <2>2, <2>3, <2>4 DEF PrefetchAt, IndInv, CopiesOk, Live, Mem
  <1>14. TasksOk'
    <2> SUFFICES ASSUME NEW t \in tasks' PROVE TaskOk(t)'
      BY TasksOkEach
    <2>1. \A x \in tasks : x.kind = "prefetch" => x.h # h
      BY DEF PrefetchAt, Unheld
    <2>2. CASE t = t0
      BY <2>2, <1>2, <1>5, <2>1 DEF PrefetchAt, TaskOk, Reads
    <2>3. CASE t # t0
      <3>1. t \in tasks
        BY <2>3 DEF PrefetchAt
      <3>2. t.h # h /\ h \notin t.units
        BY <3>1 DEF PrefetchAt, Unheld
      <3>3. TaskOk(t)
        BY <3>1, TasksOkEach DEF IndInv
      <3>4. /\ \A u \in t.units : alloc'[u] = alloc[u]
            /\ Reads(t) \subseteq t.units
        <4>1. t.units \subseteq AllUnits
          BY <3>1, WorkTypes DEF WorkTyped
        <4> QED
          BY <3>2, <4>1, <1>4 DEF Reads
      <3>5. /\ \A x \in tasks' : x \in tasks \/ (x.kind \in {"prefetch", "put"} /\ x.units = {})
            /\ \A x \in tasks : x \in tasks'
        BY <1>2 DEF PrefetchAt
      <3>6. t.kind = "prefetch" =>
              /\ alloc'[t.h] = alloc[t.h]
              /\ \A y \in tasks' : (y.kind = "prefetch" /\ y.h = t.h) => y = t
        <4>1. t.kind = "prefetch" => t.h \in AllUnits /\ \A y \in tasks : (y.kind = "prefetch" /\ y.h = t.h) => y = t
          BY <3>3 DEF TaskOk, AllUnits
        <4> QED
          BY <1>2, <1>4, <3>2, <4>1 DEF PrefetchAt
      <3>7. t.units \subseteq AllUnits
        BY <3>1, WorkTypes DEF WorkTyped
      <3> QED
        BY <3>3, <3>4, <3>5, <3>6, <3>7, TierTaskStays DEF PrefetchAt
    <2> QED
      BY <2>2, <2>3
  <1>15. LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk' /\ NoBad'
    <2>1. UNCHANGED <<deferred, dbt, handoff, lost, inflight, requests, ostate, ogroup, oslot,
                      table, launched, ncopy, copies, bad, valid>>
      BY DEF PrefetchAt
    <2> QED
      BY <1>6, <2>1, LendingUnmappedFrame, LostOkFrame, TablesMappedFrame, HandoffOkFrame,
         RequestsOkFrame, NoBadFrame DEF IndInv
  <1>16. BatchesOk'
    <2>1. \A b \in inflight : \A x \in b.reads : x[2] # h
      BY DEF IndInv, BatchesOk, PrefetchAt
    <2>2. \A b \in inflight : b.writes \subseteq b.reads
      BY DEF IndInv, BatchesOk
    <2>3. \A b \in inflight : \A x \in b.reads : x[2] \in AllUnits
      BY RequestTypes DEF RequestTyped
    <2>4. \A b, o, u : Covered(b, o, u)' = Covered(b, o, u)
      BY <1>6, CoveredFrame DEF PrefetchAt
    <2> QED
      BY <1>4, <2>1, <2>2, <2>3, <2>4 DEF PrefetchAt, IndInv, BatchesOk, Mem
  <1>17. TrialVisibility'
    BY <1>2 DEF PrefetchAt, IndInv, TrialVisibility, MadeBy
  <1>18. CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
    <2>1. \A u \in Units : alloc'[u] = alloc[u]
      BY <1>3, <1>4 DEF AllUnits
    <2> QED
      BY <1>6, <2>1, TierCrossings DEF PrefetchAt, IndInv
  <1>19. ImportsPlaced'
    BY <1>6, ImportsPlacedFrame DEF PrefetchAt, IndInv
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19
       DEF IndInv

-----------------------------------------------------------------------------
(* StoreRemote                                                             *)

(* StoreRemote(k), with what IndInv says of the host block it reads.       *)
StoreRemoteAt(k) ==
  /\ hcache[k] \in HostUnits /\ alloc[hcache[k]] = "shared" /\ sharedKey[hcache[k]] = k
  /\ \A j \in Keys : hcache[j] = hcache[k] => j = k
  /\ vis[k].h = NONE
  /\ tasks' = tasks \cup {Task("put", k, hcache[k])}
  /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                 member, valid, vis, dbt, launched, inflight, handoff, requests, alloc, sharedKey,
                 remote, lost, bad>>

LEMMA StoreRemotePick ==
  ASSUME IndInv, NEW k \in Keys, StoreRemote(k)
  PROVE  StoreRemoteAt(k)
  <1>1. /\ hcache[k] # NONE /\ vis[k].h = NONE
        /\ tasks' = tasks \cup {Task("put", k, hcache[k])}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                       trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY DEF StoreRemote, plane, rare
  <1>2. /\ hcache[k] \in HostUnits /\ alloc[hcache[k]] = "shared" /\ sharedKey[hcache[k]] = k
        /\ \A j \in Keys : hcache[j] = hcache[k] => j = k
    BY <1>1, HostCached
  <1> QED
    BY <1>1, <1>2 DEF StoreRemoteAt

LEMMA StoreRemoteInv ==
  ASSUME IndInv, NEW k \in Keys, StoreRemoteAt(k)
  PROVE  IndInv'
  <1> DEFINE t0 == Task("put", k, hcache[k])
  <1>1. /\ t0.kind = "put" /\ t0.k = k /\ t0.h = hcache[k] /\ t0.held
        /\ t0.units = {} /\ t0.writes = {} /\ t0.places = {} /\ t0.o = NONE /\ t0.to = NONE
    BY DEF Task
  <1>2. HandoffTasks' = HandoffTasks /\ Crossings' = Crossings /\ TaskUnits' \subseteq TaskUnits
    BY <1>1 DEF StoreRemoteAt, HandoffTasks, Crossings, TaskUnits
  <1>3. \A v \in AllUnits : Held(v)' <=> Held(v)
    BY <1>1 DEF StoreRemoteAt, Held, HeldIn, AllUnits
  <1>4. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
        /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ DeferredOk' /\ CopiesOk'
        /\ LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk'
        /\ BatchesOk' /\ NoBad' /\ CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
        /\ ImportsPlaced'
    BY <1>2, <1>3, TierFrame DEF StoreRemoteAt
  <1>5. TypeInv'
    <2>1. remote' \subseteq Keys
      BY DEF StoreRemoteAt, IndInv, TypeInv
    <2>2. \A t \in tasks' :
            /\ t.units \subseteq AllUnits /\ t.writes \subseteq AllUnits
            /\ t.k \in Keys \cup {NONE} /\ t.h \in HostUnits \cup {NONE}
            /\ t.o \in Owners \cup {NONE} /\ t.to \in Groups \cup Epochs \cup {NONE}
            /\ t.kind # "borrow" => t.to \in Groups \cup {NONE}
            /\ t.places \subseteq Positions \X (Units \cup HostUnits)
            /\ t.kind \in {"import", "lost"} => t.places \subseteq Positions \X Units
            /\ t.p \in Positions \cup {NONE}
            /\ t.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> t.k = NONE
            /\ t.kind = "prefetch" => t.to \in Groups
            /\ TaskRecord(t)
      BY <1>1, WorkTypes DEF StoreRemoteAt, WorkTyped, Task, TaskRecord
    <2> QED
      BY <2>1, <2>2, TierTypes DEF StoreRemoteAt
  <1>6. TasksOk'
    <2> SUFFICES ASSUME NEW t \in tasks' PROVE TaskOk(t)'
      BY TasksOkEach
    <2>1. CASE t = t0
      BY <2>1, <1>1 DEF StoreRemoteAt, TaskOk, Reads
    <2>2. CASE t # t0
      <3>1. t \in tasks
        BY <2>2 DEF StoreRemoteAt
      <3>2. TaskOk(t)
        BY <3>1, TasksOkEach DEF IndInv
      <3>3. /\ \A x \in tasks' : x \in tasks \/ (x.kind \in {"prefetch", "put"} /\ x.units = {})
            /\ \A x \in tasks : x \in tasks'
            /\ \A y \in tasks' : (y.kind = "prefetch" /\ y.h = t.h) => y \in tasks
        BY <1>1 DEF StoreRemoteAt
      <3>4. t.kind = "prefetch" => \A y \in tasks : (y.kind = "prefetch" /\ y.h = t.h) => y = t
        BY <3>2 DEF TaskOk
      <3>5. t.units \subseteq AllUnits
        BY <3>1, WorkTypes DEF WorkTyped
      <3> QED
        BY <3>2, <3>3, <3>4, <3>5, TierTaskStays DEF StoreRemoteAt
    <2> QED
      BY <2>1, <2>2
  <1>7. TrialVisibility'
    <2>1. \A j \in Keys : (hcache[j] # NONE /\ vis[j].h # NONE) => hcache[j] # hcache[k]
      BY DEF StoreRemoteAt
    <2> QED
      BY <1>1, <2>1 DEF StoreRemoteAt, IndInv, TrialVisibility, MadeBy
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7 DEF IndInv

-----------------------------------------------------------------------------
(* Deadline: a prefetch or a remote store is replaced by one that differs  *)
(* from it only in whether its deadline passed.                            *)

LEMMA RelabelInv ==
  ASSUME IndInv, NEW t \in tasks, t.kind \in {"prefetch", "put"}, NEW x,
         x.kind = t.kind, x.k = t.k, x.h = t.h, x.o = t.o, x.to = t.to,
         x.p = t.p, x.places = t.places, x.held = t.held, x.units = t.units, x.writes = t.writes,
         TaskRecord(x),
         tasks' = (tasks \ {t}) \cup {x},
         UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                     trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                     sharedKey, remote, lost, bad>>
  PROVE  IndInv'
  <1>1. HandoffTasks' = HandoffTasks /\ Crossings' = Crossings /\ TaskUnits' \subseteq TaskUnits
    BY DEF HandoffTasks, Crossings, TaskUnits
  <1>2. \A v \in AllUnits : Held(v)' <=> Held(v)
    BY DEF Held, HeldIn
  <1>3. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
        /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ DeferredOk' /\ CopiesOk'
        /\ LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk'
        /\ BatchesOk' /\ NoBad' /\ CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
        /\ ImportsPlaced'
    BY <1>1, <1>2, TierFrame
  <1>4. TypeInv'
    <2>1. \A y \in tasks' :
            /\ y.units \subseteq AllUnits /\ y.writes \subseteq AllUnits
            /\ y.k \in Keys \cup {NONE} /\ y.h \in HostUnits \cup {NONE}
            /\ y.o \in Owners \cup {NONE} /\ y.to \in Groups \cup Epochs \cup {NONE}
            /\ y.kind # "borrow" => y.to \in Groups \cup {NONE}
            /\ y.places \subseteq Positions \X (Units \cup HostUnits)
            /\ y.kind \in {"import", "lost"} => y.places \subseteq Positions \X Units
            /\ y.p \in Positions \cup {NONE}
            /\ y.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> y.k = NONE
            /\ y.kind = "prefetch" => y.to \in Groups
            /\ TaskRecord(y)
      BY DEF IndInv, TypeInv, TaskRecord
    <2>2. remote' \subseteq Keys
      BY DEF IndInv, TypeInv
    <2> QED
      BY <2>1, <2>2, TierTypes
  <1>5. TasksOk'
    <2>1. /\ t.held
          /\ t.kind = "prefetch" =>
               /\ t.h \in HostUnits /\ alloc[t.h] = "task"
               /\ \A y \in tasks : (y.kind = "prefetch" /\ y.h = t.h) => y = t
          /\ t.kind = "put" => t.h \in HostUnits /\ hcache[t.k] = t.h /\ vis[t.k].h = NONE
          /\ t.units = {} /\ t.writes = {} /\ t.places = {}
      BY DEF IndInv, TasksOk
    <2>2. \A y \in tasks : (y # t /\ y.kind = "prefetch") => y.h # t.h \/ t.kind # "prefetch"
      BY DEF IndInv, TasksOk
    <2> SUFFICES ASSUME NEW y \in tasks' PROVE TaskOk(y)'
      BY TasksOkEach
    <2>3. CASE y = x
      BY <2>3, <2>1, <2>2 DEF TaskOk, Reads
    <2>4. CASE y # x
      <3>1. y \in tasks /\ y # t
        BY <2>4
      <3>2. y.kind = "prefetch" => t.h # y.h \/ t.kind # "prefetch"
        BY <3>1 DEF IndInv, TasksOk
      <3>3. TaskOk(y)
        BY <3>1, TasksOkEach DEF IndInv
      <3>4. /\ \A z \in tasks' : z \in tasks \/ (z.kind \in {"prefetch", "put"} /\ z.units = {})
            /\ \A z \in tasks : z.kind \notin {"prefetch", "put"} => z \in tasks'
        BY <2>1
      <3>5. y.kind = "prefetch" =>
              \A z \in tasks' : (z.kind = "prefetch" /\ z.h = y.h) => z = y
        <4>1. y.kind = "prefetch" => \A z \in tasks : (z.kind = "prefetch" /\ z.h = y.h) => z = y
          BY <3>3 DEF TaskOk
        <4> QED
          BY <3>1, <3>2, <4>1
      <3>6. y.units \subseteq AllUnits
        BY <3>1, WorkTypes DEF WorkTyped
      <3> QED
        BY <3>3, <3>4, <3>5, <3>6, TierTaskStays
    <2> QED
      BY <2>3, <2>4
  <1>6. TrialVisibility'
    BY DEF IndInv, TrialVisibility, MadeBy
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA DeadlineInv ==
  ASSUME IndInv, NEW t \in tasks, Deadline(t)
  PROVE  IndInv'
  <1> DEFINE x == [t EXCEPT !.expired = TRUE, !.held = On("R9")]
  <1>1. /\ t.kind \in {"prefetch", "put"}
        /\ tasks' = (tasks \ {t}) \cup {x}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                       trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY DEF Deadline, TierTasks, plane, rare
  <1>2. t.kind \in {"prefetch", "put"} /\ t.held
    BY <1>1 DEF IndInv, TasksOk
  <1>3. TaskRecord(t)
    BY DEF IndInv, TypeInv, TaskRecord
  <1>4. /\ x.kind = t.kind /\ x.k = t.k /\ x.h = t.h /\ x.o = t.o /\ x.to = t.to
        /\ x.p = t.p /\ x.places = t.places /\ x.held = t.held /\ x.units = t.units
        /\ x.writes = t.writes
        /\ TaskRecord(x)
    BY <1>2, <1>3 DEF TaskRecord
  <1> QED
    BY <1>1, <1>2, <1>4, RelabelInv

-----------------------------------------------------------------------------
(* PrefetchEnd                                                             *)

(* The host block of a prefetch is the prefetch's alone.                   *)
LEMMA PrefetchSole ==
  ASSUME IndInv, NEW t \in tasks, t.kind = "prefetch"
  PROVE  /\ t.h \in HostUnits /\ alloc[t.h] = "task" /\ t.held /\ t.h \notin free
         /\ t.units = {} /\ t.places = {}
         /\ \A q \in Owners, r \in Positions : table[q][r].u # t.h
         /\ \A q \in Owners : oslot[q] # t.h
         /\ \A j \in Keys : cache[j] # t.h /\ hcache[j] # t.h
         /\ \A d \in deferred : t.h \notin d.units
         /\ \A c \in copies : c.read # t.h /\ c.write # t.h
         /\ \A x \in tasks : x # t => t.h \notin x.units /\ t.h # x.h
         /\ \A b \in inflight : \A y \in b.reads : y[2] # t.h
  <1>1. TypeOK
    BY TypeFacts
  <1>2. /\ t.h \in HostUnits /\ alloc[t.h] = "task" /\ t.held
        /\ t.units = {} /\ t.places = {}
        /\ \A x \in tasks : (x.kind = "prefetch" /\ x.h = t.h) => x = t
    BY DEF IndInv, TasksOk
  <1>3. t.h \notin Units /\ t.h \notin Slots /\ t.h # NONE /\ t.h \in AllUnits
    BY <1>2 DEF AllUnits
  <1>4. t.h \notin free
    <2>1. Held(t.h)
      BY <1>2 DEF Held, HeldIn
    <2> QED
      BY <2>1 DEF IndInv, FreeClean
  <1>5. \A j \in Keys : hcache[j] # t.h
    <2> SUFFICES ASSUME NEW j \in Keys, hcache[j] = t.h PROVE FALSE
      OBVIOUS
    <2>1. sharedKey[t.h] = j
      BY <1>3 DEF IndInv, CacheShared
    <2> QED
      BY <2>1, <1>2, <1>3 DEF IndInv, SharedIff
  <1>6. \A d \in deferred : t.h \notin d.units
    <2> SUFFICES ASSUME NEW d \in deferred PROVE t.h \notin d.units
      OBVIOUS
    <2>1. /\ d.kind \in {"release", "commit", "finish", "lend", "replicate"}
          /\ d.kind = "release" => \A u \in d.units : u \in HostUnits => alloc[u] \in Owners
          /\ d.kind \in {"finish", "lend"} => d.units = {}
          /\ d.kind = "commit" => d.units \subseteq Units
      BY DEF IndInv, DeferredOk
    <2>2. d.kind = "replicate" => d.units \subseteq Units
      BY DEF IndInv, CrossingsOk
    <2> QED
      BY <2>1, <2>2, <1>2, <1>3
  (* A copy reads a shared block, a slot row or a device block, and writes  *)
  (* a device block, a host block of its own or of an owner's swap, or a   *)
  (* cached block: none is the prefetch's.                                 *)
  <1>7. \A c \in copies : c.read # t.h /\ c.write # t.h
    <2> SUFFICES ASSUME NEW c \in copies PROVE c.read # t.h /\ c.write # t.h
      OBVIOUS
    <2>1. /\ IF c.kind = "save" THEN c.read \in Slots
             ELSE IF c.kind = "swap" THEN c.read \in Units
             ELSE alloc[c.read] = "shared"
          /\ ~c.fill =>
               /\ c.kind \in {"clone", "load", "store", "save", "swap"}
               /\ c.kind \in {"clone", "load"} => c.write \in Units
               /\ c.kind \in {"store", "save"} => alloc[c.write] = "copy"
               /\ c.kind = "swap" => alloc[c.write] = c.o
          /\ c.fill =>
               \/ c.kind = "load" /\ cache[c.k] = c.write
               \/ c.kind = "restore" /\ c.write \in Slots
               \/ c.kind = "store" /\ hcache[c.k] = c.write
          /\ c.kind = "swap" => c.o \in Owners
      BY DEF IndInv, CopiesOk
    <2>2. c.kind # "swap" => c.k \in Keys
      BY DEF IndInv, TypeInv
    <2>3. c.kind # "swap" => cache[c.k] \in Units \cup {NONE}
      BY <1>1, <2>2 DEF TypeOK
    <2> QED
      BY <2>1, <2>2, <2>3, <1>2, <1>3, <1>5
  (* What another task holds is a device block, or a block an import or a   *)
  (* borrow reads, shared or an owner's, or a host block of a lend or of a  *)
  (* transfer's borrow, its owner's: none is the prefetch's.               *)
  <1>8. \A x \in tasks : x # t => t.h \notin x.units /\ t.h # x.h
    <2> SUFFICES ASSUME NEW x \in tasks, x # t PROVE t.h \notin x.units /\ t.h # x.h
      OBVIOUS
    <2>1. /\ x.kind \in {"import", "lend", "borrow", "prefetch", "put", "replicate", "lost"}
          /\ x.kind \in {"import", "lend", "borrow", "lost"} => x.h = NONE /\ x.writes \subseteq Units
          /\ x.kind \in {"lend", "borrow"} => x.writes = {}
          /\ x.kind = "lend" => HostHeld(x)
          /\ \A u \in Reads(x) : alloc[u] \in Owners \cup {"shared"}
          /\ x.kind \in {"prefetch", "put"} => x.units = {}
          /\ x.kind = "put" => hcache[x.k] = x.h
      BY DEF IndInv, TasksOk
    <2>2. x.kind = "put" => x.k \in Keys
      BY DEF IndInv, TypeInv
    <2>3. x.kind = "replicate" => x.units \subseteq Units /\ x.h = NONE
      BY DEF IndInv, CrossingsOk
    <2>4. x.kind = "lend" => \A u \in x.units : alloc[u] \in Owners
      BY <2>1 DEF HostHeld, IndInv, TasksOk
    <2>5. x.kind \in {"import", "borrow", "lost"} => x.units \subseteq x.writes \cup Reads(x)
      BY DEF Reads
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <1>2, <1>3, <1>5
  <1>9. \A b \in inflight : \A y \in b.reads : y[2] # t.h
    <2> SUFFICES ASSUME NEW b \in inflight, NEW y \in b.reads PROVE y[2] # t.h
      OBVIOUS
    <2>1. y[1] \in Owners /\ alloc[y[2]] \in {y[1], "shared"}
      BY DEF IndInv, BatchesOk
    <2> QED
      BY <2>1, <1>2
  <1>10. /\ \A q \in Owners, r \in Positions : table[q][r].u # t.h
         /\ \A q \in Owners : oslot[q] # t.h
         /\ \A j \in Keys : cache[j] # t.h
    BY <1>1, <1>3 DEF TypeOK
  <1> QED
    BY <1>2, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10

(* The tasks other than a prefetch t keep the properties TasksOk states    *)
(* when t leaves and its host block changes allocation or is cached under  *)
(* t's key, which no remote store reads.                                   *)
LEMMA TasksWithout ==
  ASSUME IndInv, NEW t \in tasks, t.kind = "prefetch",
         tasks' = tasks \ {t},
         UNCHANGED <<deferred, copies, oslot, ostate, table, cache, lost>>,
         \A u \in Units \cup HostUnits : u # t.h => valid'[u] = valid[u],
         \A v \in AllUnits : v # t.h => alloc'[v] = alloc[v],
         \A j \in Keys : hcache[j] # NONE => hcache'[j] = hcache[j],
         \A j \in Keys : hcache[j] # NONE => vis'[j].h = vis[j].h
  PROVE  TasksOk'
  <1>1. \A x \in tasks : x # t => t.h \notin x.units /\ t.h # x.h
    BY PrefetchSole
  <1>2. t.h \in HostUnits
    BY PrefetchSole
  <1> SUFFICES ASSUME NEW y \in tasks' PROVE TaskOk(y)'
    BY TasksOkEach
  <1>3. y \in tasks /\ y # t
    OBVIOUS
  <1>4. /\ y.units \subseteq AllUnits
        /\ \A u \in y.units : alloc'[u] = alloc[u] /\ valid'[u] = valid[u]
        /\ Reads(y) \subseteq y.units
    <2>1. y.units \subseteq AllUnits
      BY <1>3, WorkTypes DEF WorkTyped
    (* A task holds device blocks and host blocks, no slot row.            *)
    <2>2. y.units \subseteq Units \cup HostUnits
      <3>1. /\ y.kind \in {"import", "lend", "borrow", "prefetch", "put", "replicate", "lost"}
            /\ y.kind \in {"import", "lend", "borrow", "lost"} => y.units \subseteq Units \cup HostUnits
            /\ y.kind \in {"prefetch", "put"} => y.units = {}
        BY <1>3 DEF IndInv, TasksOk
      <3>2. y.kind = "replicate" => y.units \subseteq Units
        BY <1>3 DEF IndInv, CrossingsOk
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>1, <1>3, <2>1, <2>2 DEF Reads
  <1>5. y.kind = "prefetch" => y.h \in AllUnits
    BY <1>3 DEF IndInv, TasksOk, AllUnits
  <1>6. y.kind = "put" => y.k \in Keys /\ hcache[y.k] # NONE
    <2>1. y.k \in Keys \cup {NONE} /\ (y.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> y.k = NONE)
      BY <1>3, WorkTypes DEF WorkTyped
    <2>2. y.kind = "put" => hcache[y.k] = y.h /\ y.h \in HostUnits
      BY <1>3 DEF IndInv, TasksOk
    <2> QED
      BY <2>1, <2>2
  <1>7. TaskOk(y)
    BY <1>3, TasksOkEach DEF IndInv
  <1>8. y.kind = "prefetch" =>
          /\ alloc'[y.h] = alloc[y.h]
          /\ \A z \in tasks' : (z.kind = "prefetch" /\ z.h = y.h) => z = y
    BY <1>1, <1>3, <1>5, <1>7 DEF TaskOk
  <1>9. y.kind = "put" => hcache'[y.k] = hcache[y.k] /\ vis'[y.k].h = vis[y.k].h
    BY <1>6
  <1> QED
    BY <1>4, <1>7, <1>8, <1>9, TierTaskStays

(* PrefetchEnd(t, found) when it caches the host block, valid on the host  *)
(* parts of the group that asked for it.                                   *)
LEMMA PrefetchCachedInv ==
  ASSUME IndInv, NEW t \in tasks, t.kind = "prefetch", hcache[t.k] = NONE,
         tasks' = tasks \ {t},
         hcache' = [hcache EXCEPT ![t.k] = t.h],
         free' = free,
         alloc' = [alloc EXCEPT ![t.h] = "shared"],
         sharedKey' = [sharedKey EXCEPT ![t.h] = t.k],
         bad' = bad,
         vis' = [vis EXCEPT ![t.k].h = NONE],
         valid' = [valid EXCEPT ![t.h] = GroupParts[t.to]],
         UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, trial, member,
                     dbt, launched, inflight, handoff, requests, remote, lost>>
  PROVE  IndInv'
  <1>1. TypeOK
    BY TypeFacts
  <1>2. /\ t.h \in HostUnits /\ alloc[t.h] = "task" /\ t.held /\ t.h \notin free
        /\ t.units = {} /\ t.places = {}
        /\ \A q \in Owners, r \in Positions : table[q][r].u # t.h
        /\ \A q \in Owners : oslot[q] # t.h
        /\ \A j \in Keys : cache[j] # t.h /\ hcache[j] # t.h
        /\ \A d \in deferred : t.h \notin d.units
        /\ \A c \in copies : c.read # t.h /\ c.write # t.h
        /\ \A x \in tasks : x # t => t.h \notin x.units /\ t.h # x.h
        /\ \A b \in inflight : \A y \in b.reads : y[2] # t.h
    BY PrefetchSole
  <1>3. t.k \in Keys /\ t.h \in AllUnits /\ t.h \notin Units /\ t.h \notin Slots
    BY <1>2 DEF IndInv, TypeInv, AllUnits
  <1>4. /\ \A v \in AllUnits : v # t.h => alloc'[v] = alloc[v] /\ sharedKey'[v] = sharedKey[v]
        /\ alloc'[t.h] = "shared" /\ sharedKey'[t.h] = t.k
    BY <1>1, <1>3 DEF TypeOK
  <1>5. /\ \A j \in Keys : j # t.k => hcache'[j] = hcache[j]
        /\ hcache'[t.k] = t.h
    BY <1>1, <1>3 DEF TypeOK
  <1>6. /\ \A j \in Keys : j # t.k => vis'[j] = vis[j]
        /\ \A j \in Keys : vis'[j].d = vis[j].d
        /\ vis'[t.k].h = NONE
        /\ vis' \in [Keys -> [d : Epochs \cup {NONE}, h : Epochs \cup {NONE}]]
    <2>1. vis \in [Keys -> [d : Epochs \cup {NONE}, h : Epochs \cup {NONE}]]
      BY DEF IndInv, TypeInv
    <2> QED
      BY <2>1, <1>3
  <1>7. HandoffTasks' = HandoffTasks /\ Crossings' = Crossings /\ TaskUnits' \subseteq TaskUnits
    BY DEF HandoffTasks, Crossings, TaskUnits
  (* Validity changes on the prefetch's host block alone, which no copy    *)
  (* touches.                                                              *)
  <1>20. /\ t.to \in Groups /\ GroupParts[t.to] \subseteq HostParts
         /\ \A v \in Units \cup HostUnits : v # t.h => valid'[v] = valid[v]
         /\ \A v \in Units : valid'[v] = valid[v]
         /\ valid'[t.h] = GroupParts[t.to]
         /\ \A c \in copies : /\ c.read \in HostUnits => valid'[c.read] = valid[c.read]
                              /\ c.write \in HostUnits => valid'[c.write] = valid[c.write]
    <2>1. t.to \in Groups
      BY WorkTypes DEF WorkTyped
    <2>2. valid \in [Units \cup HostUnits -> SUBSET (Memories \cup HostParts)]
      BY <1>1 DEF TypeOK
    <2> QED
      BY <1>2, <1>3, <2>1, <2>2
  <1>8. \A v \in AllUnits : Held(v)' <=> Held(v)
    <2>1. \A v \in AllUnits : v # t.h =>
            ((\E j \in Keys : cache'[j] = v \/ hcache'[j] = v) <=> (\E j \in Keys : cache[j] = v \/ hcache[j] = v))
      BY <1>5, <1>3 DEF AllUnits
    <2>2. \A v \in AllUnits : v # t.h =>
            ((\E x \in tasks' : x.held /\ (v \in x.units \/ v = x.h))
               <=> (\E x \in tasks : x.held /\ (v \in x.units \/ v = x.h)))
      BY <1>2 DEF AllUnits
    <2>3. Held(t.h)' /\ Held(t.h)
      BY <1>5, <1>2, <1>3 DEF Held, HeldIn
    <2> QED
      BY <2>1, <2>2, <2>3 DEF Held, HeldIn
  <1>9. TypeInv'
    <2>1. hcache' \in [Keys -> HostUnits \cup {NONE}]
      BY <1>1, <1>2, <1>3 DEF TypeOK
    <2>2. /\ alloc' \in [AllUnits -> Owners \cup {NONE, "shared", "copy", "task"}]
          /\ sharedKey' \in [AllUnits -> Keys \cup {NONE}]
      BY <1>1, <1>3 DEF TypeOK
    <2>3. \A j \in Keys : vis'[j].d \in Epochs \cup {NONE} /\ vis'[j].h \in Epochs \cup {NONE}
      BY <1>6
    <2>5. /\ valid' \in [Units \cup HostUnits -> SUBSET (Memories \cup HostParts)]
          /\ \A u \in Units : valid'[u] \subseteq Memories
          /\ \A h \in HostUnits : valid'[h] \subseteq HostParts
      BY <1>1, <1>2, <1>20 DEF TypeOK
    <2>4. TypeOK'
      BY <1>1, <2>1, <2>2, <2>3, <2>5 DEF TypeOK
    <2> QED
      BY <2>4, <1>6 DEF IndInv, TypeInv, Stamps
  <1>10. FreeClean' /\ NoLeak'
    <2>1. free \subseteq AllUnits
      BY <1>1 DEF TypeOK
    <2>2. \A v \in free : v # t.h
      BY <1>2
    <2> QED
      BY <1>4, <1>8, <2>1, <2>2 DEF IndInv, FreeClean, NoLeak, InRegion
  <1>11. Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
    (* The prefetch's host block is allocated, so it is in its region.     *)
    <2>1. t.h \in member
      BY <1>2, <1>3 DEF IndInv, Outside, NONE
    <2>2. Outside'
      <3> SUFFICES ASSUME NEW v \in AllUnits \ member'
                   PROVE  alloc'[v] = NONE /\ sharedKey'[v] = NONE
        BY DEF Outside
      <3>1. v # t.h /\ v \in AllUnits \ member
        BY <2>1 DEF AllUnits
      <3>2. alloc[v] = NONE /\ sharedKey[v] = NONE
        BY <3>1 DEF IndInv, Outside
      <3> QED
        BY <1>4, <3>1, <3>2
    <2>3. Regions' /\ AllocOwner' /\ SharedIff'
      BY <1>3, <1>4 DEF IndInv, Regions, OneRegion, AllocOwner, SharedIff, AllUnits
    <2> QED
      BY <2>2, <2>3
  <1>12. SharedCached'
    <2> SUFFICES ASSUME NEW v \in AllUnits, alloc'[v] = "shared"
                 PROVE  cache'[sharedKey'[v]] = v \/ hcache'[sharedKey'[v]] = v
      BY DEF SharedCached
    <2>1. CASE v = t.h
      BY <2>1, <1>4, <1>5
    <2>2. CASE v # t.h
      <3>1. alloc[v] = "shared" /\ sharedKey'[v] = sharedKey[v]
        BY <2>2, <1>4
      <3>2. cache[sharedKey[v]] = v \/ hcache[sharedKey[v]] = v
        BY <3>1 DEF IndInv, SharedCached
      <3>3. sharedKey[v] \in Keys
        BY <3>1, <1>1 DEF IndInv, SharedIff, TypeOK
      <3>4. hcache[sharedKey[v]] = v => sharedKey[v] # t.k
        BY <3>1 DEF AllUnits
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <1>5
    <2> QED
      BY <2>1, <2>2
  <1>13. CacheShared'
    <2> SUFFICES ASSUME NEW j \in Keys
                 PROVE  /\ cache'[j] # NONE => cache'[j] \in Units /\ sharedKey'[cache'[j]] = j
                        /\ hcache'[j] # NONE => hcache'[j] \in HostUnits /\ sharedKey'[hcache'[j]] = j
      BY DEF CacheShared
    <2>1. /\ cache[j] # NONE => cache[j] \in Units /\ sharedKey[cache[j]] = j
          /\ hcache[j] # NONE => hcache[j] \in HostUnits /\ sharedKey[hcache[j]] = j
      BY DEF IndInv, CacheShared
    <2>2. CASE j = t.k
      BY <2>1, <2>2, <1>2, <1>3, <1>4, <1>5 DEF AllUnits
    <2>3. CASE j # t.k
      BY <2>1, <2>3, <1>2, <1>3, <1>4, <1>5 DEF AllUnits
    <2> QED
      BY <2>2, <2>3
  <1>14. Tables' /\ OwnersOk' /\ DeferredOk'
    <2>1. \A v \in Units \cup Slots : alloc'[v] = alloc[v]
      BY <1>3, <1>4 DEF AllUnits
    <2>2. \A q \in Owners, p \in Positions : table[q][p].u \in Units \cup {NONE}
      BY <1>1 DEF TypeOK
    <2>3. \A q \in Owners : oslot[q] \in Slots \cup {NONE}
      BY <1>1 DEF TypeOK
    <2>4. \A d \in deferred : d.kind = "commit" => d.units \subseteq Units
      BY DEF IndInv, DeferredOk
    <2>5. \A q : Importing(q)' = Importing(q)
      BY <1>7, HandoffTasksSame
    (* No release holds the prefetch's host block (PrefetchSole).          *)
    <2>6. \A d \in deferred : \A v \in d.units : alloc'[v] = alloc[v]
      <3>1. \A d \in deferred : d.units \subseteq AllUnits /\ t.h \notin d.units
        BY <1>2, WorkTypes DEF IndInv, WorkTyped
      <3> QED
        BY <3>1, <1>4
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <1>20 DEF IndInv, Tables, OwnersOk, DeferredOk, Live,
         Mem
  <1>15. CopiesOk'
    <2>1. \A c \in copies : alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
      <3>1. \A c \in copies : c.read \in AllUnits /\ c.write \in AllUnits
        BY DEF IndInv, TypeInv
      <3> QED
        BY <3>1, <1>2, <1>4
    <2>2. \A c \in copies : ~c.fill => \A q \in Owners, r \in Positions : table'[q][r].u # c.write
      BY DEF IndInv, CopiesOk
    <2>3. /\ \A c \in copies : c.kind \in {"clone", "load"} => table'[c.o][c.p] = table[c.o][c.p]
          /\ \A c \in copies : c.fill /\ c.kind = "load" =>
               cache'[c.k] = cache[c.k] /\ valid'[c.write] = valid[c.write]
      <3>1. \A c \in copies : c.fill /\ c.kind = "load" => c.write \in Units
        <4> SUFFICES ASSUME NEW c \in copies, c.fill, c.kind = "load" PROVE c.write \in Units
          OBVIOUS
        <4>1. cache[c.k] = c.write /\ c.write \in AllUnits /\ c.k \in Keys
          BY DEF IndInv, CopiesOk, TypeInv
        <4> QED
          BY <4>1, <1>1 DEF TypeOK, AllUnits
      <3> QED
        BY <3>1, <1>20
    (* A store fills the host block of a key that has one, not t.k.        *)
    <2>4. \A c \in copies : c.fill /\ c.kind = "store" => hcache'[c.k] = hcache[c.k]
      <3> SUFFICES ASSUME NEW c \in copies, c.fill, c.kind = "store"
                   PROVE  hcache'[c.k] = hcache[c.k]
        OBVIOUS
      <3>1. hcache[c.k] = c.write /\ c.write \in HostUnits /\ c.k \in Keys
        BY DEF IndInv, CopiesOk, TypeInv
      <3>2. c.k # t.k
        BY <3>1 DEF NONE
      <3> QED
        BY <3>1, <3>2, <1>5
    <2> QED
      BY <1>7, <2>1, <2>2, <2>3, <2>4, CopiesStay DEF IndInv
  <1>16. TasksOk'
    <2>1. \A v \in AllUnits : v # t.h => alloc'[v] = alloc[v]
      BY <1>4
    <2>2. \A j \in Keys : hcache[j] # NONE => hcache'[j] = hcache[j] /\ vis'[j].h = vis[j].h
      BY <1>5, <1>6
    <2> QED
      BY <2>1, <2>2, <1>20, TasksWithout
  <1>17. LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk' /\ NoBad'
    BY <1>7, <1>20, LendingUnmappedFrame, LostOkFrame, HostValidMapped, RequestsOkFrame, NoBadFrame
       DEF IndInv
  <1>18. BatchesOk'
    <2>1. \A b, o, u : Covered(b, o, u)' = Covered(b, o, u)
      BY <1>7, CoveredFrame
    <2>2. \A b \in inflight : \A y \in b.reads : y[2] \in AllUnits /\ y[2] # t.h
      BY <1>2, RequestTypes DEF RequestTyped
    <2>3. \A b \in inflight : b.writes \subseteq b.reads
      BY DEF IndInv, BatchesOk
    <2> QED
      BY <2>1, <2>2, <2>3, <1>4, <1>20 DEF IndInv, BatchesOk, Mem
  <1>19. TrialVisibility'
    <2>1. \A j \in Keys : hcache'[j] # NONE /\ vis'[j].h # NONE => hcache'[j] = hcache[j] /\ vis'[j].h = vis[j].h
      BY <1>5, <1>6
    <2>2. \A j \in Keys : hcache[j] # t.h
      BY <1>2
    <2>3. \A c \in copies : (c.kind = "store" /\ c.fill) => c.k # t.k
      <3> SUFFICES ASSUME NEW c \in copies, c.kind = "store", c.fill PROVE c.k # t.k
        OBVIOUS
      <3>1. hcache[c.k] = c.write /\ c.write \in HostUnits
        BY DEF IndInv, CopiesOk
      <3> QED
        BY <3>1 DEF NONE
    <2>4. \A j \in Keys : j # t.k => vis'[j].h = vis[j].h
      BY <1>6
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <1>6 DEF IndInv, TrialVisibility, MadeBy
  <1>21. CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
    <2>1. \A u \in Units : alloc'[u] = alloc[u] /\ valid'[u] = valid[u]
      BY <1>3, <1>4, <1>20 DEF AllUnits
    <2>2. \A j \in Keys : vis'[j].d = vis[j].d
      BY <1>6
    <2>3. \A c \in copies : /\ c.read \in HostUnits => valid'[c.read] = valid[c.read]
                            /\ c.write \in HostUnits => valid'[c.write] = valid[c.write]
      BY <1>20
    <2>4. CrossingsOk /\ CrossingsPlaced /\ CopiesPlaced
      BY DEF IndInv
    <2>5. /\ HandoffTasks' = HandoffTasks /\ Crossings' = Crossings
          /\ UNCHANGED <<deferred, copies, ostate, ogroup, lost, cache, inflight, trial>>
      BY <1>7
    <2> QED
      BY ONLY <2>1, <2>2, <2>3, <2>4, <2>5, TierCrossings
  <1>22. ImportsPlaced'
    BY <1>7, ImportsPlacedFrame DEF IndInv
  <1> QED
    BY <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19, <1>21, <1>22
       DEF IndInv

(* PrefetchEnd(t, found) when it lets go of the host block.                *)
LEMMA PrefetchDroppedInv ==
  ASSUME IndInv, NEW t \in tasks, t.kind = "prefetch",
         tasks' = tasks \ {t},
         free' = free \cup {t.h},
         alloc' = [u \in AllUnits |-> IF u = t.h THEN NONE ELSE alloc[u]],
         sharedKey' = [u \in AllUnits |-> IF u = t.h THEN NONE ELSE sharedKey[u]],
         UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                     member, valid, vis, dbt, launched, inflight, handoff, requests, remote, lost,
                     bad>>
  PROVE  IndInv'
  <1>1. TypeOK
    BY TypeFacts
  <1>2. /\ t.h \in HostUnits /\ alloc[t.h] = "task" /\ t.held /\ t.h \notin free
        /\ t.units = {} /\ t.places = {}
        /\ \A q \in Owners, r \in Positions : table[q][r].u # t.h
        /\ \A q \in Owners : oslot[q] # t.h
        /\ \A j \in Keys : cache[j] # t.h /\ hcache[j] # t.h
        /\ \A d \in deferred : t.h \notin d.units
        /\ \A c \in copies : c.read # t.h /\ c.write # t.h
        /\ \A x \in tasks : x # t => t.h \notin x.units /\ t.h # x.h
        /\ \A b \in inflight : \A y \in b.reads : y[2] # t.h
    BY PrefetchSole
  <1>3. /\ t.h \in AllUnits /\ t.h \notin Units /\ t.h \notin Slots
        /\ t.h \in member
    BY <1>2 DEF AllUnits, IndInv, Outside, NONE
  <1>4. /\ \A v \in AllUnits : v # t.h => alloc'[v] = alloc[v] /\ sharedKey'[v] = sharedKey[v]
        /\ alloc'[t.h] = NONE /\ sharedKey'[t.h] = NONE
    BY <1>3
  <1>5. HandoffTasks' = HandoffTasks /\ Crossings' = Crossings /\ TaskUnits' \subseteq TaskUnits
    BY DEF HandoffTasks, Crossings, TaskUnits
  <1>6. \A v \in AllUnits : Held(v)' <=> Held(v) /\ v # t.h
    BY <1>2 DEF Held, HeldIn, AllUnits
  <1>7. TypeInv'
    <2>1. TypeOK'
      BY <1>1, <1>3 DEF TypeOK
    <2> QED
      BY <2>1 DEF IndInv, TypeInv, Stamps
  <1>8. FreeClean' /\ NoLeak'
    <2>1. free \subseteq AllUnits
      BY <1>1 DEF TypeOK
    <2>2. FreeClean'
      BY <1>3, <1>4, <1>6, <2>1 DEF IndInv, FreeClean
    <2>3. NoLeak'
      BY <1>3, <1>6 DEF IndInv, NoLeak, InRegion
    <2> QED
      BY <2>2, <2>3
  <1>9. Outside' /\ Regions' /\ AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
    <2>1. \A v \in AllUnits \ member : alloc'[v] = alloc[v] /\ sharedKey'[v] = sharedKey[v]
      BY <1>3, <1>4 DEF AllUnits
    <2>4. Outside'
      BY <2>1 DEF IndInv, Outside
    <2>5. Regions'
      BY <1>3 DEF IndInv, Regions, OneRegion
    <2>6. AllocOwner' /\ SharedIff'
      BY <1>4 DEF IndInv, AllocOwner, SharedIff, NONE
    <2>2. SharedCached'
      <3> SUFFICES ASSUME NEW v \in AllUnits, alloc'[v] = "shared"
                   PROVE  cache'[sharedKey'[v]] = v \/ hcache'[sharedKey'[v]] = v
        BY DEF SharedCached
      <3>1. v # t.h /\ alloc[v] = "shared" /\ sharedKey'[v] = sharedKey[v]
        BY <1>4 DEF NONE
      <3> QED
        BY <3>1 DEF IndInv, SharedCached
    <2>3. CacheShared'
      BY <1>2, <1>4 DEF IndInv, CacheShared, AllUnits
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6
  <1>10. Tables' /\ OwnersOk' /\ DeferredOk'
    <2>1. \A v \in Units \cup Slots : alloc'[v] = alloc[v]
      BY <1>3, <1>4 DEF AllUnits
    <2>2. \A q \in Owners, p \in Positions : table[q][p].u \in Units \cup {NONE}
      BY <1>1 DEF TypeOK
    <2>3. \A q \in Owners : oslot[q] \in Slots \cup {NONE}
      BY <1>1 DEF TypeOK
    <2>4. \A d \in deferred : d.kind = "commit" => d.units \subseteq Units
      BY DEF IndInv, DeferredOk
    <2>5. \A q : Importing(q)' = Importing(q)
      BY <1>5, HandoffTasksSame
    (* No release holds the prefetch's host block (PrefetchSole).          *)
    <2>6. \A d \in deferred : \A v \in d.units : alloc'[v] = alloc[v]
      <3>1. \A d \in deferred : d.units \subseteq AllUnits /\ t.h \notin d.units
        BY <1>2, WorkTypes DEF IndInv, WorkTyped
      <3> QED
        BY <3>1, <1>4
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF IndInv, Tables, OwnersOk, DeferredOk, Live, Mem
  <1>11. CopiesOk'
    <2>1. \A c \in copies : alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
      <3>1. \A c \in copies : c.read \in AllUnits /\ c.write \in AllUnits
        BY DEF IndInv, TypeInv
      <3> QED
        BY <3>1, <1>2, <1>4
    <2>2. \A c \in copies : ~c.fill => \A q \in Owners, r \in Positions : table'[q][r].u # c.write
      BY DEF IndInv, CopiesOk
    <2>3. /\ \A c \in copies : c.kind \in {"clone", "load"} => table'[c.o][c.p] = table[c.o][c.p]
          /\ \A c \in copies : c.fill /\ c.kind = "load" =>
               cache'[c.k] = cache[c.k] /\ valid'[c.write] = valid[c.write]
      OBVIOUS
    <2> QED
      BY <1>5, <2>1, <2>2, <2>3, CopiesStay DEF IndInv
  <1>12. TasksOk'
    BY <1>4, TasksWithout
  <1>13. LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk' /\ NoBad'
    BY <1>5, LendingUnmappedFrame, LostOkFrame, TablesMappedFrame, HandoffOkFrame, RequestsOkFrame,
       NoBadFrame DEF IndInv
  <1>14. BatchesOk'
    <2>1. \A b, o, u : Covered(b, o, u)' = Covered(b, o, u)
      BY <1>5, CoveredFrame
    <2>2. \A b \in inflight : \A y \in b.reads : y[2] \in AllUnits /\ y[2] # t.h
      BY <1>2, RequestTypes DEF RequestTyped
    <2>3. \A b \in inflight : b.writes \subseteq b.reads
      BY DEF IndInv, BatchesOk
    <2> QED
      BY <2>1, <2>2, <2>3, <1>4 DEF IndInv, BatchesOk, Mem
  <1>15. TrialVisibility'
    BY DEF IndInv, TrialVisibility, MadeBy
  <1>16. CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
    <2>1. \A u \in Units : alloc'[u] = alloc[u]
      BY <1>3, <1>4 DEF AllUnits
    <2> QED
      BY <1>5, <2>1, TierCrossings DEF IndInv
  <1>17. ImportsPlaced'
    BY <1>5, ImportsPlacedFrame DEF IndInv
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17 DEF IndInv

LEMMA PrefetchEndInv ==
  ASSUME IndInv, NEW t \in tasks, NEW found \in BOOLEAN, PrefetchEnd(t, found)
  PROVE  IndInv'
  <1>1. /\ t.kind = "prefetch" /\ tasks' = tasks \ {t}
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, trial, member,
                       dbt, launched, inflight, handoff, requests, remote, lost>>
    BY DEF PrefetchEnd, plane
  <1>2. t.held /\ t.h \in HostUnits
    BY <1>1, PrefetchSole
  <1>3. CASE found /\ ~t.expired /\ t.held /\ hcache[t.k] = NONE
    <2>1. /\ hcache' = [hcache EXCEPT ![t.k] = t.h]
          /\ free' = free
          /\ alloc' = [alloc EXCEPT ![t.h] = "shared"]
          /\ sharedKey' = [sharedKey EXCEPT ![t.h] = t.k]
          /\ bad' = bad
          /\ vis' = [vis EXCEPT ![t.k].h = NONE]
          /\ valid' = [valid EXCEPT ![t.h] = GroupParts[t.to]]
      BY <1>3 DEF PrefetchEnd
    <2> QED
      BY <1>1, <1>3, <2>1, PrefetchCachedInv
  <1>4. CASE ~(found /\ ~t.expired /\ t.held /\ hcache[t.k] = NONE)
    <2>1. /\ DropWith({t.h}, table, oslot, cache, hcache, deferred, copies, tasks')
          /\ UNCHANGED <<hcache, bad, vis, valid>>
      BY <1>2, <1>4 DEF PrefetchEnd
    <2>2. ~HeldIn(t.h, table, oslot, cache, hcache, deferred, copies, tasks')
      BY <1>1, PrefetchSole DEF HeldIn
    <2>3. ReclaimedWith({t.h}, table, oslot, cache, hcache, deferred, copies, tasks') = {t.h}
      BY <2>2, ReclaimedHeld
    <2>4. /\ free' = free \cup {t.h}
          /\ alloc' = [u \in AllUnits |-> IF u = t.h THEN NONE ELSE alloc[u]]
          /\ sharedKey' = [u \in AllUnits |-> IF u = t.h THEN NONE ELSE sharedKey[u]]
      BY <2>1, <2>3 DEF DropWith, Reset
    <2> QED
      BY <1>1, <2>1, <2>4, PrefetchDroppedInv
  <1> QED
    BY <1>3, <1>4

-----------------------------------------------------------------------------
(* PutEnd                                                                  *)

LEMMA PutEndInv ==
  ASSUME IndInv, NEW t \in tasks, NEW stored \in BOOLEAN, PutEnd(t, stored)
  PROVE  IndInv'
  <1>1. /\ t.kind = "put" /\ tasks' = tasks \ {t}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                       trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, lost>>
    BY DEF PutEnd, plane
  <1>2. /\ t.held /\ t.h \in HostUnits /\ hcache[t.k] = t.h /\ t.units = {} /\ t.places = {}
        /\ t.k \in Keys
    BY <1>1 DEF IndInv, TasksOk, TypeInv
  <1>3. /\ remote' \subseteq Keys
        /\ bad' = bad
    <2>1. CASE stored /\ ~t.expired
      BY <2>1, <1>2 DEF PutEnd, IndInv, TypeInv
    <2>2. CASE ~(stored /\ ~t.expired)
      BY <2>2 DEF PutEnd, IndInv, TypeInv
    <2> QED
      BY <2>1, <2>2
  <1>4. HandoffTasks' = HandoffTasks /\ Crossings' = Crossings /\ TaskUnits' \subseteq TaskUnits
    BY <1>1 DEF HandoffTasks, Crossings, TaskUnits
  <1>5. \A v \in AllUnits : Held(v)' <=> Held(v)
    BY <1>1, <1>2 DEF Held, HeldIn, AllUnits
  <1>6. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
        /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ DeferredOk' /\ CopiesOk'
        /\ LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk'
        /\ BatchesOk' /\ NoBad' /\ CrossingsOk' /\ CrossingsPlaced' /\ CopiesPlaced'
        /\ ImportsPlaced'
    BY <1>1, <1>3, <1>4, <1>5, TierFrame
  <1>7. TypeInv'
    <2>1. \A y \in tasks' :
            /\ y.units \subseteq AllUnits /\ y.writes \subseteq AllUnits
            /\ y.k \in Keys \cup {NONE} /\ y.h \in HostUnits \cup {NONE}
            /\ y.o \in Owners \cup {NONE} /\ y.to \in Groups \cup Epochs \cup {NONE}
            /\ y.kind # "borrow" => y.to \in Groups \cup {NONE}
            /\ y.places \subseteq Positions \X (Units \cup HostUnits)
            /\ y.kind \in {"import", "lost"} => y.places \subseteq Positions \X Units
            /\ y.p \in Positions \cup {NONE}
            /\ y.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> y.k = NONE
            /\ y.kind = "prefetch" => y.to \in Groups
            /\ TaskRecord(y)
      BY <1>1 DEF IndInv, TypeInv, TaskRecord
    <2> QED
      BY <1>1, <1>3, <2>1, TierTypes
  <1>8. TasksOk'
    <2> SUFFICES ASSUME NEW y \in tasks' PROVE TaskOk(y)'
      BY TasksOkEach
    <2>1. y \in tasks /\ y # t /\ TaskOk(y)
      BY <1>1, TasksOkEach DEF IndInv
    <2>2. y.units \subseteq AllUnits
      BY <2>1, WorkTypes DEF WorkTyped
    <2>3. y.kind = "prefetch" => \A z \in tasks' : (z.kind = "prefetch" /\ z.h = y.h) => z = y
      BY <1>1, <2>1 DEF TaskOk
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, TierTaskStays
  <1>9. TrialVisibility'
    BY <1>1 DEF IndInv, TrialVisibility, MadeBy
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9 DEF IndInv

-----------------------------------------------------------------------------
(* The group                                                               *)

Next9 ==
  \/ \E k \in Keys, g \in Groups : Prefetch(k, g)
  \/ \E k \in Keys : StoreRemote(k)
  \/ \E t \in tasks : Deadline(t)
  \/ \E t \in tasks, ok \in BOOLEAN : PrefetchEnd(t, ok) \/ PutEnd(t, ok)

THEOREM Step9 == IndInv /\ Next9 => IndInv'
  <1> SUFFICES ASSUME IndInv, Next9 PROVE IndInv'
    OBVIOUS
  <1>1. CASE \E k \in Keys, g \in Groups : Prefetch(k, g)
    <2>1. PICK k \in Keys, g \in Groups : Prefetch(k, g)
      BY <1>1
    <2>2. PICK h \in HostUnits : PrefetchAt(k, g, h)
      BY <2>1, PrefetchPick
    <2> QED
      BY <2>2, PrefetchInv
  <1>2. CASE \E k \in Keys : StoreRemote(k)
    BY <1>2, StoreRemotePick, StoreRemoteInv
  <1>3. CASE \E t \in tasks : Deadline(t)
    BY <1>3, DeadlineInv
  <1>4. CASE \E t \in tasks, ok \in BOOLEAN : PrefetchEnd(t, ok) \/ PutEnd(t, ok)
    BY <1>4, PrefetchEndInv, PutEndInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Next9
=============================================================================
