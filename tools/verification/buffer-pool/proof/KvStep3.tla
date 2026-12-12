------------------------------- MODULE KvStep3 -------------------------------
(***************************************************************************)
(* The inductive step of IndInv for eviction, the end of a trial and       *)
(* resizing: Evict, EvictHost, CommitUpdate, Rollback, Shrink and Grow.    *)
(***************************************************************************)
EXTENDS KvInductive, KvProof, KvFrame, TLAPS

USE Sizes, Design
(* The host blocks a lend or a transfer holds are read through.           *)
USE DEF HostHeld

-----------------------------------------------------------------------------
(* Evict                                                                   *)

LEMMA Evict_Effect ==
  ASSUME IndInv, NEW k \in Keys, Evict(k)
  PROVE  LET u == cache[k] IN
         /\ u \in Units /\ u \in member /\ u \notin free /\ Held(u)
         /\ alloc[u] = "shared" /\ sharedKey[u] = k
         /\ \A o \in Owners, p \in Positions : table[o][p].u # u
         /\ \A o \in Owners : oslot[o] # u
         /\ \A d \in deferred : u \notin d.units
         /\ \A c \in copies : c.read # u /\ c.write # u
         /\ \A t \in tasks : u \notin t.units /\ t.h # u
         /\ \A j \in Keys : cache[j] = u => j = k
         /\ \A j \in Keys : hcache[j] # u
         /\ \A v \in AllUnits : alloc'[v] = IF v = u THEN NONE ELSE alloc[v]
         /\ \A v \in AllUnits : sharedKey'[v] = IF v = u THEN NONE ELSE sharedKey[v]
         /\ \A j \in Keys : cache'[j] = IF j = k THEN NONE ELSE cache[j]
         /\ cache' = [cache EXCEPT ![k] = NONE]
         /\ free' = free \cup {u}
         /\ alloc' = [alloc EXCEPT ![u] = NONE]
         /\ sharedKey' = [sharedKey EXCEPT ![u] = NONE]
         /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, tasks, trial,
                        member, valid, vis, dbt, launched, inflight, handoff, requests>>
  <1> DEFINE u == cache[k]
  <1>0. UnitTyped /\ OwnerTyped /\ WorkTyped
    BY UnitTypes, OwnerTypes, WorkTypes
  <1>1. /\ u # NONE /\ Evictable(u)
        /\ cache' = [cache EXCEPT ![k] = NONE]
        /\ Drop({u}, table, oslot, cache', hcache, deferred, copies)
        /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, tasks, trial,
                       member, valid, vis, dbt, launched, inflight, handoff, requests>>
    BY DEF Evict, plane
  <1>2. u \in Units /\ alloc[u] = "shared" /\ sharedKey[u] = k
    BY <1>0, <1>1 DEF IndInv, CacheShared, SharedIff, UnitTyped, AllUnits
  <1>3. /\ \A o \in Owners, p \in Positions : table[o][p] # Shared(u)
        /\ \A d \in deferred : u \notin d.units
        /\ \A c \in copies : c.read # u /\ c.write # u
        /\ \A t \in tasks : t.held => u \notin t.units
    BY <1>1 DEF Evictable, Pinned, On, AllRules
  <1>4. \A o \in Owners, p \in Positions : table[o][p].u # u
    BY <1>0, <1>2, <1>3 DEF IndInv, Tables, OwnerTyped, Empty, Private, Shared
  <1>5. \A t \in tasks : u \notin t.units /\ t.h # u
    BY <1>0, <1>2, <1>3 DEF IndInv, TasksOk, WorkTyped
  <1>6. \A j \in Keys : cache[j] = u => j = k
    BY <1>2 DEF IndInv, CacheShared
  <1>7. /\ \A o \in Owners : oslot[o] # u
        /\ \A j \in Keys : hcache[j] # u
    BY <1>0, <1>2 DEF OwnerTyped, UnitTyped
  <1>8. Held(u) /\ u \in member /\ u \notin free
    BY <1>2 DEF IndInv, NoLeak, FreeClean, Held, HeldIn, InRegion, AllUnits
  <1>9. ~HeldIn(u, table, oslot, cache', hcache, deferred, copies, tasks)
    BY <1>0, <1>1, <1>3, <1>4, <1>5, <1>6, <1>7 DEF HeldIn, UnitTyped
  <1>10. ReclaimedWith({u}, table, oslot, cache', hcache, deferred, copies, tasks) = {u}
    BY <1>9, ReclaimedHeld DEF On, AllRules
  <1>11. /\ free' = free \cup {u}
         /\ alloc' = [alloc EXCEPT ![u] = NONE]
         /\ sharedKey' = [sharedKey EXCEPT ![u] = NONE]
    BY <1>0, <1>1, <1>2, <1>10 DEF Drop, DropWith, Reset, UnitTyped, AllUnits
  <1>12. /\ \A v \in AllUnits : alloc'[v] = IF v = u THEN NONE ELSE alloc[v]
         /\ \A v \in AllUnits : sharedKey'[v] = IF v = u THEN NONE ELSE sharedKey[v]
         /\ \A j \in Keys : cache'[j] = IF j = k THEN NONE ELSE cache[j]
    BY <1>0, <1>1, <1>11 DEF UnitTyped
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>11, <1>12

LEMMA Evict_Held ==
  ASSUME IndInv, NEW k \in Keys, Evict(k)
  PROVE  \A v \in AllUnits : Held(v)' = (Held(v) /\ v # cache[k])
  <1> SUFFICES ASSUME NEW v \in AllUnits
               PROVE  Held(v)' = (Held(v) /\ v # cache[k])
    OBVIOUS
  <1>1. CASE v # cache[k]
    BY <1>1, Evict_Effect DEF Held, HeldIn, AllUnits
  <1>2. CASE v = cache[k]
    BY <1>2, Evict_Effect DEF Held, HeldIn
  <1> QED
    BY <1>1, <1>2

LEMMA Evict_Typed ==
  ASSUME IndInv, NEW k \in Keys, Evict(k), UNCHANGED rare
  PROVE  TypeInv'
  <1>1. UnitTyped'
    BY UnitTypes, Evict_Effect DEF UnitTyped, AllUnits
  <1>2. OwnerTyped' /\ PlaneTyped' /\ WorkTyped' /\ RequestTyped'
    BY OwnerTypes, PlaneTypes, WorkTypes, RequestTypes, OwnerTypedFrame, PlaneTypedFrame,
       WorkTypedFrame, RequestTypedFrame, Evict_Effect DEF rare
  <1> QED
    BY <1>1, <1>2, TypeInvNext

LEMMA Evict_Free ==
  ASSUME IndInv, NEW k \in Keys, Evict(k)
  PROVE  FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
  <1> DEFINE u == cache[k]
  <1>1. /\ \A v \in AllUnits : alloc'[v] = IF v \in {u} THEN NONE ELSE alloc[v]
        /\ \A v \in AllUnits : sharedKey'[v] = IF v \in {u} THEN NONE ELSE sharedKey[v]
        /\ {u} \subseteq AllUnits
    BY Evict_Effect DEF AllUnits
  <1>2. /\ \A v \in AllUnits : Held(v)' => Held(v)
        /\ \A v \in AllUnits : Held(v) => Held(v)' \/ v \in {u}
        /\ \A v \in {u} : Held(v) /\ ~Held(v)'
    BY Evict_Held, Evict_Effect DEF AllUnits
  <1> QED
    BY <1>1, <1>2, Evict_Effect, UnitTypes, FreeReclaim DEF IndInv

LEMMA Evict_Shared ==
  ASSUME IndInv, NEW k \in Keys, Evict(k), UNCHANGED rare
  PROVE  AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared' /\ TrialVisibility'
  <1> DEFINE u == cache[k]
  <1>0. UnitTyped
    BY UnitTypes
  <1>1. AllocOwner' /\ SharedIff'
    BY Evict_Effect DEF IndInv, AllocOwner, SharedIff, AllUnits, NONE
  <1>2. \A v \in AllUnits : alloc[v] = "shared" => sharedKey[v] \in Keys
    BY <1>0 DEF IndInv, SharedIff, UnitTyped
  <1>3. SharedCached'
    BY <1>2, Evict_Effect DEF IndInv, SharedCached, AllUnits, NONE
  <1>4. CacheShared'
    BY <1>0, Evict_Effect DEF IndInv, CacheShared, UnitTyped, AllUnits
  <1>5. \A t \in tasks : NONE \notin t.units
    BY WorkTypes DEF WorkTyped, AllUnits
  <1>6. TrialVisibility'
    BY <1>5, Evict_Effect DEF IndInv, TrialVisibility, MadeBy
  <1> QED
    BY <1>1, <1>3, <1>4, <1>6

LEMMA Evict_Owners ==
  ASSUME IndInv, NEW k \in Keys, Evict(k), UNCHANGED rare
  PROVE  Tables' /\ OwnersOk' /\ DeferredOk' /\ CopiesOk' /\ TasksOk'
  <1> DEFINE u == cache[k]
  <1>0. UnitTyped /\ OwnerTyped /\ WorkTyped
    BY UnitTypes, OwnerTypes, WorkTypes
  <1>1. Tables'
    BY <1>0, Evict_Effect DEF IndInv, Tables, Live, Mem, OwnerTyped, AllUnits
  <1>2. OwnersOk'
    BY <1>0, Evict_Effect DEF IndInv, OwnersOk, Live, AllUnits, rare
  <1>3. DeferredOk'
    BY <1>0, Evict_Effect DEF IndInv, DeferredOk, Importing, WorkTyped, AllUnits, rare
  <1>4. CopiesOk'
    <2>1. \A c \in copies : (c.fill /\ c.kind = "load") => c.k # k
      BY Evict_Effect DEF IndInv, CopiesOk
    <2>2. \A c \in copies : /\ c.read \in AllUnits /\ c.write \in AllUnits /\ c.k \in Keys \cup {NONE}
                           /\ c.kind # "swap" => c.k \in Keys
      BY <1>0 DEF WorkTyped
    (* The evicted block is held by no copy, so every copy's blocks keep    *)
    (* their allocation; no table, key of a filling load, or host copy      *)
    (* changes but the evicted key's device block.                          *)
    <2>3. /\ \A c \in copies : alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
          /\ \A c \in copies : c.fill /\ c.kind = "load" =>
                                cache'[c.k] = cache[c.k] /\ valid'[c.write] = valid[c.write]
          /\ \A c \in copies : c.fill /\ c.kind = "store" => hcache'[c.k] = hcache[c.k]
          /\ \A c \in copies : ~c.fill => \A q \in Owners, r \in Positions : table'[q][r].u # c.write
          /\ \A c \in copies : c.kind \in {"clone", "load", "swap"} => table'[c.o][c.p] = table[c.o][c.p]
      <3>1. \A c \in copies : alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
        <4> SUFFICES ASSUME NEW c \in copies
                     PROVE  alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
          OBVIOUS
        <4>1. c.read \in AllUnits /\ c.write \in AllUnits
          BY <1>0 DEF WorkTyped
        <4>2. c.read # cache[k] /\ c.write # cache[k]
          BY Evict_Effect
        <4>3. \A v \in AllUnits : alloc'[v] = IF v = cache[k] THEN NONE ELSE alloc[v]
          BY Evict_Effect
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>2. \A c \in copies : c.fill /\ c.kind = "load" =>
              cache'[c.k] = cache[c.k] /\ valid'[c.write] = valid[c.write]
        <4> SUFFICES ASSUME NEW c \in copies, c.fill, c.kind = "load"
                     PROVE  cache'[c.k] = cache[c.k] /\ valid'[c.write] = valid[c.write]
          OBVIOUS
        <4>1. c.k \in Keys /\ c.k # k
          <5>1. c.k \in Keys
            BY <1>0 DEF WorkTyped
          <5>2. c.k # k
            BY <2>1
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, Evict_Effect
      <3>3. \A c \in copies : c.fill /\ c.kind = "store" => hcache'[c.k] = hcache[c.k]
        BY Evict_Effect
      <3>4. \A c \in copies : ~c.fill => \A q \in Owners, r \in Positions : table'[q][r].u # c.write
        <4>1. \A c \in copies : ~c.fill => \A q \in Owners, r \in Positions : table[q][r].u # c.write
          BY DEF IndInv, CopiesOk
        <4> QED
          BY <4>1, Evict_Effect
      <3>5. \A c \in copies : c.kind \in {"clone", "load", "swap"} => table'[c.o][c.p] = table[c.o][c.p]
        BY Evict_Effect
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5
    <2>4. HandoffTasks' = HandoffTasks /\ TaskUnits' \subseteq TaskUnits
      BY Evict_Effect, HandoffTasksFrame
    <2> QED
      BY <2>3, <2>4, Evict_Effect, CopiesStay DEF IndInv, rare
  <1>5. TasksOk'
    <2>1. \A t \in tasks : t.units \subseteq AllUnits /\ (t.h # NONE => t.h \in AllUnits)
      BY <1>0 DEF WorkTyped, AllUnits
    <2>2. \A t \in tasks : \A x \in t.units : alloc'[x] = alloc[x]
      BY <2>1, Evict_Effect
    <2>3. \A t \in tasks : t.kind \in {"import", "lost"} =>
            \A x \in t.writes :
              /\ \A o \in Owners, p \in Positions : table'[o][p].u # x
              /\ \A j \in Keys : cache'[j] # x
      <3> SUFFICES ASSUME NEW t \in tasks, t.kind \in {"import", "lost"}, NEW x \in t.writes
                   PROVE  /\ \A o \in Owners, p \in Positions : table'[o][p].u # x
                          /\ \A j \in Keys : cache'[j] # x
        OBVIOUS
      <3>1. /\ \A o \in Owners, p \in Positions : table[o][p].u # x
            /\ \A j \in Keys : cache[j] # x
            /\ x \in Units
        BY DEF IndInv, TasksOk
      <3> QED
        BY <3>1, Evict_Effect
    <2>4. \A t \in tasks : t.kind = "prefetch" => alloc'[t.h] = alloc[t.h]
      <3>1. \A t \in tasks : t.kind = "prefetch" => t.h # NONE
        BY DEF IndInv, TasksOk
      <3> QED
        BY <2>1, <3>1, Evict_Effect
    (* The eviction changes no validity and no table.                       *)
    <2>5. /\ \A t \in tasks : \A x \in t.units : valid[x] # {} => valid'[x] # {}
          /\ \A t \in tasks : t.kind = "lend" => \A x \in t.places : table'[t.o][x[1]] = table[t.o][x[1]]
      BY Evict_Effect
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, Evict_Effect, TasksKeep DEF IndInv, TableUnits, rare
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA Evict_Plane ==
  ASSUME IndInv, NEW k \in Keys, Evict(k), UNCHANGED rare
  PROVE  /\ LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk' /\ NoBad'
         /\ BatchesOk'
  <1> DEFINE u == cache[k]
  <1>1. UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, tasks, trial,
                    member, valid, vis, dbt, launched, inflight, handoff, requests, remote, lost, bad>>
    BY Evict_Effect DEF rare
  <1>2. LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk' /\ NoBad'
    BY <1>1, LendingUnmappedFrame, LostOkFrame, TablesMappedFrame, HandoffOkFrame, RequestsOkFrame,
       NoBadFrame, HandoffTasksFrame DEF IndInv
  <1>3. \A b \in inflight : \A x \in b.reads : x[2] \notin {u} /\ alloc'[x[2]] = alloc[x[2]]
    <2>1. \A b \in inflight : \A x \in b.reads : x[2] \in AllUnits
      BY RequestTypes DEF RequestTyped
    <2>2. \A b \in inflight : \A x \in b.reads : x[2] # u
      BY ReadHeld, Evict_Effect, RequestTypes DEF RequestTyped
    <2> QED
      BY <2>1, <2>2, Evict_Effect
  <1> QED
    BY <1>1, <1>2, <1>3, Evict_Effect, BatchesKeep DEF IndInv

(* The crossings and P8: the evicted block is held by no crossing and no  *)
(* copy, and no validity changes.                                          *)
LEMMA Evict_Cross ==
  ASSUME IndInv, NEW k \in Keys, Evict(k), UNCHANGED rare
  PROVE  CrossingsOk' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
  <1> DEFINE u == cache[k]
  <1>0. WorkTyped
    BY WorkTypes
  <1>1. UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, tasks, trial,
                    member, valid, vis, dbt, launched, inflight, handoff, requests, remote, lost, bad>>
    BY Evict_Effect DEF rare
  <1>2. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
    BY <1>1, HandoffTasksFrame, CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame DEF IndInv
  <1>3. \A o \in Owners : Lending(o)' = Lending(o)
    BY <1>1 DEF Lending
  <1>4. \A x \in AllUnits \ {u} : alloc'[x] = alloc[x]
    BY Evict_Effect
  <1>5. \A j \in Keys : cache'[j] # NONE => cache'[j] = cache[j]
    BY Evict_Effect
  <1>6. \A d \in deferred : CrossWaitOk(d)'
    <2> SUFFICES ASSUME NEW d \in deferred PROVE CrossWaitOk(d)'
      OBVIOUS
    <2>1. CrossWaitOk(d) /\ u \notin d.units /\ d.units \subseteq AllUnits
      BY <1>0, Evict_Effect, CrossingsOkEach DEF IndInv, WorkTyped
    <2>2. \A j \in Keys : cache'[j] \in d.units => cache[j] = cache'[j]
      BY <1>5, <2>1 DEF AllUnits
    <2> QED
      BY <1>1, <1>3, <1>4, <2>1, <2>2 DEF CrossWaitOk, ReadersOf, MadeBy
  <1>7. \A t \in tasks : CrossTaskOk(t)'
    <2> SUFFICES ASSUME NEW t \in tasks PROVE CrossTaskOk(t)'
      OBVIOUS
    <2>1. CrossTaskOk(t) /\ u \notin t.units /\ t.units \subseteq AllUnits
      BY <1>0, Evict_Effect, CrossingsOkEach DEF IndInv, WorkTyped
    <2> QED
      BY <1>1, <1>3, <1>4, <2>1 DEF CrossTaskOk, ReadersOf, Mem
  <1> QED
    BY <1>1, <1>2, <1>6, <1>7, CrossingsOkEach

LEMMA Evict_Inv ==
  ASSUME IndInv, NEW k \in Keys, Evict(k), UNCHANGED rare
  PROVE  IndInv'
  BY Evict_Typed, Evict_Free, Evict_Shared, Evict_Owners, Evict_Plane, Evict_Cross DEF IndInv

-----------------------------------------------------------------------------
(* EvictHost                                                               *)

(* BatchesKeep, for a step that changes the validity of host units alone.  *)
LEMMA HostValidBatches ==
  ASSUME BatchesOk, NEW G,
         \A b \in inflight : \A x \in b.reads : x[2] \notin G /\ alloc'[x[2]] = alloc[x[2]],
         free' \subseteq free \cup G,
         \A v \in Units : valid'[v] = valid[v],
         UNCHANGED <<inflight, launched, ostate, ogroup, oslot, table, requests, deferred,
                     tasks, copies, lost>>
  PROVE  BatchesOk'
  <1>1. \A b, o, u : Covered(b, o, u)' = Covered(b, o, u)
    BY CoveredFrame, HandoffTasksFrame
  <1>2. \A b \in inflight : b.writes \subseteq b.reads
    BY DEF BatchesOk
  <1> QED
    BY <1>1, <1>2 DEF BatchesOk, Mem

LEMMA EvictHost_Effect ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k)
  PROVE  LET h == hcache[k] IN
         /\ h \in HostUnits /\ h \notin free /\ Held(h)
         /\ alloc[h] = "shared" /\ sharedKey[h] = k
         /\ \A o \in Owners, p \in Positions : table[o][p].u # h
         /\ \A o \in Owners : oslot[o] # h
         /\ \A d \in deferred : h \notin d.units
         /\ \A c \in copies : c.read # h /\ c.write # h
         /\ \A t \in tasks : h \notin t.units /\ t.h # h
         /\ \A j \in Keys : hcache[j] = h => j = k
         /\ \A j \in Keys : cache[j] # h
         /\ \A v \in AllUnits : alloc'[v] = IF v = h THEN NONE ELSE alloc[v]
         /\ \A v \in AllUnits : sharedKey'[v] = IF v = h THEN NONE ELSE sharedKey[v]
         /\ \A j \in Keys : hcache'[j] = IF j = k THEN NONE ELSE hcache[j]
         /\ hcache' = [hcache EXCEPT ![k] = NONE]
         /\ free' = free \cup {h}
         /\ alloc' = [alloc EXCEPT ![h] = NONE]
         /\ sharedKey' = [sharedKey EXCEPT ![h] = NONE]
         /\ valid' = [valid EXCEPT ![h] = {}]
         /\ \A v \in Units \cup HostUnits : valid'[v] = IF v = h THEN {} ELSE valid[v]
         /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, tasks, trial,
                        member, vis, dbt, launched, inflight, handoff, requests>>
  <1> DEFINE h == hcache[k]
  <1>0. UnitTyped /\ OwnerTyped /\ WorkTyped
    BY UnitTypes, OwnerTypes, WorkTypes
  <1>1. /\ h # NONE
        /\ \A c \in copies : c.read # h /\ c.write # h
        /\ \A t \in tasks : t.held => t.h # h
        /\ hcache' = [hcache EXCEPT ![k] = NONE]
        /\ valid' = [valid EXCEPT ![h] = {}]
        /\ Drop({h}, table, oslot, cache, hcache', deferred, copies)
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, tasks, trial,
                       member, vis, dbt, launched, inflight, handoff, requests>>
    BY DEF EvictHost, plane, On, AllRules
  <1>2. h \in HostUnits /\ alloc[h] = "shared" /\ sharedKey[h] = k
    BY <1>0, <1>1 DEF IndInv, CacheShared, SharedIff, UnitTyped, AllUnits
  <1>3. \A d \in deferred : h \notin d.units
    BY <1>2 DEF IndInv, DeferredOk, CrossingsOk
  (* A cached host block is shared: no task holds it, since a task holds    *)
  (* only device blocks, and host blocks of an owner's lend or transfer.    *)
  <1>4. \A t \in tasks : h \notin t.units /\ t.h # h
    <2> SUFFICES ASSUME NEW t \in tasks PROVE h \notin t.units /\ t.h # h
      OBVIOUS
    <2>1. TaskOk(t)
      BY TasksOkEach DEF IndInv
    <2>2. t.h # h
      BY <1>1, <2>1 DEF TaskOk
    <2>3. h \notin Reads(t)
      BY <2>1, <1>2 DEF TaskOk
    <2>4. t.kind \in {"import", "lend", "borrow", "lost"} => h \notin t.writes
      BY <2>1, <1>2 DEF TaskOk
    <2>5. (t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)) => h \notin t.units
      BY <2>1, <1>2 DEF TaskOk, HostHeld
    <2>6. t.kind = "replicate" => h \notin t.units
      <3>1. t.kind = "replicate" => \E u \in Units : t.units = {u}
        BY CrossingsOkEach DEF IndInv, CrossTaskOk
      <3> QED
        BY <3>1, <1>2
    <2>7. t.kind \in {"prefetch", "put"} => t.units = {}
      BY <2>1 DEF TaskOk
    <2>8. t.kind \in {"import", "borrow", "lost"} => t.units = Reads(t) \cup t.writes
      BY <2>1 DEF TaskOk, Reads, OrphanOk
    <2>9. t.kind \in {"import", "lend", "borrow", "prefetch", "put", "replicate", "lost"}
      BY <2>1 DEF TaskOk
    <2>10. CASE t.kind \in {"import", "lost"}
      BY <2>10, <2>3, <2>4, <2>8, <2>2
    <2>11. CASE t.kind = "borrow" /\ t.to = NONE
      BY <2>11, <2>3, <2>4, <2>8, <2>2
    <2>12. CASE t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)
      BY <2>12, <2>5, <2>2
    <2>13. CASE t.kind = "replicate"
      BY <2>13, <2>6, <2>2
    <2>14. CASE t.kind \in {"prefetch", "put"}
      BY <2>14, <2>7, <2>2
    <2> QED
      BY <2>9, <2>10, <2>11, <2>12, <2>13, <2>14
  <1>5. \A j \in Keys : hcache[j] = h => j = k
    BY <1>2 DEF IndInv, CacheShared
  <1>6. /\ \A o \in Owners, p \in Positions : table[o][p].u # h
        /\ \A o \in Owners : oslot[o] # h
        /\ \A j \in Keys : cache[j] # h
    BY <1>0, <1>2 DEF OwnerTyped, UnitTyped, Empty, Private, Shared
  <1>7. Held(h) /\ h \notin free
    BY <1>2 DEF IndInv, FreeClean, Held, HeldIn
  <1>8. ~HeldIn(h, table, oslot, cache, hcache', deferred, copies, tasks)
    BY <1>0, <1>1, <1>3, <1>4, <1>5, <1>6 DEF HeldIn, UnitTyped
  <1>9. ReclaimedWith({h}, table, oslot, cache, hcache', deferred, copies, tasks) = {h}
    BY <1>8, ReclaimedHeld DEF On, AllRules
  <1>10. /\ free' = free \cup {h}
         /\ alloc' = [alloc EXCEPT ![h] = NONE]
         /\ sharedKey' = [sharedKey EXCEPT ![h] = NONE]
    BY <1>0, <1>1, <1>2, <1>9 DEF Drop, DropWith, Reset, UnitTyped, AllUnits
  <1>11. /\ \A v \in AllUnits : alloc'[v] = IF v = h THEN NONE ELSE alloc[v]
         /\ \A v \in AllUnits : sharedKey'[v] = IF v = h THEN NONE ELSE sharedKey[v]
         /\ \A j \in Keys : hcache'[j] = IF j = k THEN NONE ELSE hcache[j]
    BY <1>0, <1>1, <1>10 DEF UnitTyped
  <1>12. \A v \in Units \cup HostUnits : valid'[v] = IF v = h THEN {} ELSE valid[v]
    BY <1>0, <1>1, <1>2 DEF UnitTyped
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>10, <1>11, <1>12

LEMMA EvictHost_Held ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k)
  PROVE  \A v \in AllUnits : Held(v)' = (Held(v) /\ v # hcache[k])
  <1> SUFFICES ASSUME NEW v \in AllUnits
               PROVE  Held(v)' = (Held(v) /\ v # hcache[k])
    OBVIOUS
  <1>1. CASE v # hcache[k]
    BY <1>1, EvictHost_Effect DEF Held, HeldIn, AllUnits
  <1>2. CASE v = hcache[k]
    BY <1>2, EvictHost_Effect DEF Held, HeldIn
  <1> QED
    BY <1>1, <1>2

(* The validity of every device unit stays; the evicted host block holds  *)
(* nothing.                                                                *)
LEMMA EvictHost_Valid ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k)
  PROVE  /\ \A v \in Units : valid'[v] = valid[v]
         /\ \A v \in HostUnits : v # hcache[k] => valid'[v] = valid[v]
         /\ ValidTyped'
  <1>1. hcache[k] \in HostUnits /\ \A v \in Units : v # hcache[k]
    BY EvictHost_Effect, Sizes
  <1>2. ValidTyped
    BY UnitTypes DEF UnitTyped, ValidTyped
  <1>3. valid' = [valid EXCEPT ![hcache[k]] = {}]
    BY EvictHost_Effect
  <1> QED
    BY <1>1, <1>2, <1>3 DEF ValidTyped

LEMMA EvictHost_Typed ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k), UNCHANGED rare
  PROVE  TypeInv'
  <1>1. UnitTyped'
    BY UnitTypes, EvictHost_Effect, EvictHost_Valid DEF UnitTyped, ValidTyped, AllUnits
  <1>2. OwnerTyped' /\ PlaneTyped' /\ WorkTyped' /\ RequestTyped'
    BY OwnerTypes, PlaneTypes, WorkTypes, RequestTypes, OwnerTypedFrame, PlaneTypedFrame,
       WorkTypedFrame, RequestTypedFrame, EvictHost_Effect DEF rare
  <1> QED
    BY <1>1, <1>2, TypeInvNext

LEMMA EvictHost_Free ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k)
  PROVE  FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
  <1> DEFINE h == hcache[k]
  <1>1. /\ \A v \in AllUnits : alloc'[v] = IF v \in {h} THEN NONE ELSE alloc[v]
        /\ \A v \in AllUnits : sharedKey'[v] = IF v \in {h} THEN NONE ELSE sharedKey[v]
        /\ {h} \subseteq AllUnits
    BY EvictHost_Effect DEF AllUnits
  <1>2. /\ \A v \in AllUnits : Held(v)' => Held(v)
        /\ \A v \in AllUnits : Held(v) => Held(v)' \/ v \in {h}
        /\ \A v \in {h} : Held(v) /\ ~Held(v)'
    BY EvictHost_Held, EvictHost_Effect DEF AllUnits
  <1> QED
    BY <1>1, <1>2, EvictHost_Effect, UnitTypes, FreeReclaim DEF IndInv

LEMMA EvictHost_Shared ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k), UNCHANGED rare
  PROVE  AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared' /\ TrialVisibility'
  <1>0. UnitTyped
    BY UnitTypes
  <1>1. AllocOwner' /\ SharedIff'
    BY EvictHost_Effect DEF IndInv, AllocOwner, SharedIff, AllUnits, NONE
  <1>2. \A v \in AllUnits : alloc[v] = "shared" => sharedKey[v] \in Keys
    BY <1>0 DEF IndInv, SharedIff, UnitTyped
  <1>3. SharedCached'
    BY <1>2, EvictHost_Effect DEF IndInv, SharedCached, AllUnits, NONE
  <1>4. CacheShared'
    BY <1>0, EvictHost_Effect DEF IndInv, CacheShared, UnitTyped, AllUnits
  <1>5. TrialVisibility'
    BY EvictHost_Effect DEF IndInv, TrialVisibility, MadeBy
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5

LEMMA EvictHost_Owners ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k), UNCHANGED rare
  PROVE  Tables' /\ OwnersOk' /\ DeferredOk' /\ CopiesOk' /\ TasksOk'
  <1>0. UnitTyped /\ OwnerTyped /\ WorkTyped
    BY UnitTypes, OwnerTypes, WorkTypes
  <1>1. Tables'
    <2>1. \A o \in Owners, p \in Positions : table[o][p].u # NONE => table[o][p].u \in Units
      BY <1>0 DEF OwnerTyped, Empty, Private, Shared
    <2> QED
      BY <1>0, <2>1, EvictHost_Effect, EvictHost_Valid DEF IndInv, Tables, Live, Mem, OwnerTyped,
                                                           AllUnits
  <1>2. OwnersOk'
    BY <1>0, EvictHost_Effect DEF IndInv, OwnersOk, Live, AllUnits, rare
  <1>3. DeferredOk'
    BY <1>0, EvictHost_Effect DEF IndInv, DeferredOk, Importing, WorkTyped, AllUnits, rare
  <1>4. CopiesOk'
    <2>1. SUFFICES ASSUME NEW c \in copies PROVE CopyOk(c)'
      BY EvictHost_Effect, CopiesOkEach
    <2>2. /\ CopyOk(c) /\ c.read \in AllUnits /\ c.write \in AllUnits /\ c.k \in Keys \cup {NONE}
          /\ c.kind # "swap" => c.k \in Keys
      BY <1>0, CopiesOkEach DEF IndInv, WorkTyped
    <2>3. /\ c.read # hcache[k] /\ c.write # hcache[k]
          /\ alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
      BY <2>2, EvictHost_Effect
    <2>4. (c.fill /\ c.kind = "load") => c.write \in Units /\ valid'[c.write] = valid[c.write]
      BY <2>2, <1>0, EvictHost_Valid DEF CopyOk, UnitTyped, AllUnits
    <2>5. (c.fill /\ c.kind = "store") => hcache'[c.k] = hcache[c.k]
      BY <2>2, <2>3, EvictHost_Effect DEF CopyOk
    <2>6. \A q \in Owners : Lending(q)' = Lending(q)
      BY EvictHost_Effect DEF Lending
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <2>6, EvictHost_Effect DEF CopyOk, Live, Mem, rare
  <1>5. TasksOk'
    <2>1. \A t \in tasks : t.units \subseteq AllUnits /\ (t.h # NONE => t.h \in AllUnits)
                           /\ t.k \in Keys \cup {NONE}
      BY <1>0 DEF WorkTyped, AllUnits
    <2>2. \A t \in tasks : t.kind = "put" => t.k # k /\ t.k \in Keys
      BY <1>0, EvictHost_Effect DEF IndInv, TasksOk, WorkTyped
    <2>3. \A t \in tasks : \A x \in t.units : alloc'[x] = alloc[x]
      BY <2>1, EvictHost_Effect
    <2>4. \A t \in tasks : t.kind = "prefetch" => alloc'[t.h] = alloc[t.h]
      <3>1. \A t \in tasks : t.kind = "prefetch" => t.h # NONE
        BY DEF IndInv, TasksOk
      <3> QED
        BY <2>1, <3>1, EvictHost_Effect
    <2>5. \A t \in tasks : t.kind = "put" => hcache'[t.k] = hcache[t.k]
      BY <2>2, EvictHost_Effect
    <2>6. \A t \in tasks : t.kind \in {"import", "lost"} =>
            \A x \in t.writes :
              /\ \A o \in Owners, p \in Positions : table'[o][p].u # x
              /\ \A j \in Keys : cache'[j] # x
      \* The host eviction leaves the tables and the device cache as they are, so an import's
      \* blocks stay unnamed by them; TasksOk states it of the state before.
      <3>1. table' = table /\ cache' = cache
        BY EvictHost_Effect
      <3>2. \A t \in tasks : t.kind \in {"import", "lost"} =>
              \A x \in t.writes :
                /\ \A o \in Owners, p \in Positions : table[o][p].u # x
                /\ \A j \in Keys : cache[j] # x
        BY DEF IndInv, TasksOk
      <3> QED
        BY <3>1, <3>2
    (* No task holds the evicted host block, so where its blocks are valid  *)
    (* stays; no table changes.                                             *)
    <2>7. /\ \A t \in tasks : \A x \in t.units : valid[x] # {} => valid'[x] # {}
          /\ \A t \in tasks : t.kind = "lend" => \A x \in t.places : table'[t.o][x[1]] = table[t.o][x[1]]
      <3>1. \A t \in tasks : \A x \in t.units : x # hcache[k] /\ x \in AllUnits
        BY <2>1, EvictHost_Effect
      (* A task holds device and host blocks, no slot row.                    *)
      <3>2. \A t \in tasks : t.units \subseteq Units \cup HostUnits
        <4> SUFFICES ASSUME NEW t \in tasks PROVE t.units \subseteq Units \cup HostUnits
          OBVIOUS
        <4>1. TaskOk(t)
          BY TasksOkEach DEF IndInv
        <4>2. t.kind = "replicate" => t.units \subseteq Units
          BY CrossingsOkEach DEF IndInv, CrossTaskOk
        <4> QED
          BY <4>1, <4>2 DEF TaskOk
      <3> QED
        BY <3>1, <3>2, EvictHost_Effect DEF AllUnits
    <2> QED
      BY <2>3, <2>4, <2>5, <2>6, <2>7, EvictHost_Effect, TasksKeep DEF IndInv, TableUnits, rare
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA EvictHost_Plane ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k), UNCHANGED rare
  PROVE  /\ LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk' /\ NoBad'
         /\ BatchesOk'
  <1> DEFINE h == hcache[k]
  <1>1. UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, tasks, trial,
                    member, vis, dbt, launched, inflight, handoff, requests, remote, lost, bad>>
    BY EvictHost_Effect DEF rare
  <1>2. LendingUnmapped' /\ LostOk' /\ RequestsOk' /\ NoBad'
    BY <1>1, LendingUnmappedFrame, LostOkFrame, RequestsOkFrame, NoBadFrame, HandoffTasksFrame
       DEF IndInv
  <1>3. TablesMapped' /\ HandoffOk'
    BY <1>1, HandoffTasksFrame, EvictHost_Valid, HostValidMapped
  <1>4. \A b \in inflight : \A x \in b.reads : x[2] \notin {h} /\ alloc'[x[2]] = alloc[x[2]]
    <2>1. \A b \in inflight : \A x \in b.reads : x[2] \in AllUnits
      BY RequestTypes DEF RequestTyped
    <2>2. \A b \in inflight : \A x \in b.reads : x[2] # h
      BY ReadHeld, EvictHost_Effect, RequestTypes DEF RequestTyped
    <2> QED
      BY <2>1, <2>2, EvictHost_Effect
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, EvictHost_Effect, EvictHost_Valid, HostValidBatches DEF IndInv

(* The crossings and P8: the evicted host block is held by no crossing and *)
(* no copy, and the validity of every block they hold stays.               *)
LEMMA EvictHost_Cross ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k), UNCHANGED rare
  PROVE  CrossingsOk' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
  <1> DEFINE h == hcache[k]
  <1>0. WorkTyped /\ h \in HostUnits
    BY WorkTypes, EvictHost_Effect
  <1>1. UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, tasks, trial,
                    member, vis, dbt, launched, inflight, handoff, requests, remote, lost, bad>>
    BY EvictHost_Effect DEF rare
  <1>2. \A o \in Owners : Lending(o)' = Lending(o)
    BY <1>1 DEF Lending
  <1>3. \A x \in AllUnits \ {h} : alloc'[x] = alloc[x]
    BY EvictHost_Effect
  <1>4. CopiesPlaced'
    <2> SUFFICES ASSUME NEW c \in copies PROVE CopyPlaced(c)'
      BY <1>1, PlacedEach
    <2>1. CopyPlaced(c) /\ c.read # h /\ c.write # h
      BY EvictHost_Effect, PlacedEach DEF IndInv
    <2> QED
      BY <2>1, EvictHost_Effect DEF CopyPlaced, Mem
  <1>5. CrossingsPlaced'
    <2> SUFFICES ASSUME NEW t \in tasks PROVE CrossingPlaced(t)'
      BY <1>1, PlacedEach
    <2>1. CrossingPlaced(t) /\ CrossTaskOk(t)
      BY PlacedEach, CrossingsOkEach DEF IndInv
    <2>2. t.kind = "replicate" => t.units \subseteq Units
      BY <2>1 DEF CrossTaskOk
    <2> QED
      BY <1>1, <2>1, <2>2, EvictHost_Valid DEF CrossingPlaced, Mem
  <1>6. \A d \in deferred : CrossWaitOk(d)'
    <2> SUFFICES ASSUME NEW d \in deferred PROVE CrossWaitOk(d)'
      OBVIOUS
    <2>1. CrossWaitOk(d) /\ h \notin d.units /\ d.units \subseteq AllUnits
      BY <1>0, EvictHost_Effect, CrossingsOkEach DEF IndInv, WorkTyped
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1 DEF CrossWaitOk, ReadersOf, MadeBy
  <1>7. \A t \in tasks : CrossTaskOk(t)'
    <2> SUFFICES ASSUME NEW t \in tasks PROVE CrossTaskOk(t)'
      OBVIOUS
    <2>1. CrossTaskOk(t) /\ h \notin t.units /\ t.units \subseteq AllUnits
      BY <1>0, EvictHost_Effect, CrossingsOkEach DEF IndInv, WorkTyped
    <2>2. t.kind = "replicate" => t.writes \subseteq Units
      BY <2>1 DEF CrossTaskOk
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1, <2>2, EvictHost_Valid DEF CrossTaskOk, ReadersOf, Mem
  <1>8. ImportsPlaced'
    BY <1>1, HandoffTasksFrame, ImportsPlacedFrame DEF IndInv
  <1> QED
    BY <1>1, <1>4, <1>5, <1>6, <1>7, <1>8, CrossingsOkEach

LEMMA EvictHost_Inv ==
  ASSUME IndInv, NEW k \in Keys, EvictHost(k), UNCHANGED rare
  PROVE  IndInv'
  BY EvictHost_Typed, EvictHost_Free, EvictHost_Shared, EvictHost_Owners, EvictHost_Plane,
     EvictHost_Cross DEF IndInv

-----------------------------------------------------------------------------
(* CommitUpdate and Rollback                                               *)

(* Every conjunct but TypeInv, OwnersOk, TasksOk, CrossingsOk and          *)
(* TrialVisibility reads neither trial nor vis.                            *)
LEMMA TrialFrame ==
  ASSUME IndInv,
         UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                     tasks, valid, member, dbt, launched, inflight, handoff, requests, alloc,
                     sharedKey, remote, lost, bad>>
  PROVE  /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
         /\ SharedCached' /\ CacheShared' /\ Tables' /\ DeferredOk' /\ CopiesOk'
         /\ LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ RequestsOk'
         /\ BatchesOk' /\ NoBad' /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
  BY FreeCleanFrame, NoLeakFrame, OutsideFrame, RegionsFrame, AllocOwnerFrame, SharedIffFrame,
     SharedCachedFrame, CacheSharedFrame, TablesFrame, DeferredOkFrame, CopiesOkFrame,
     LendingUnmappedFrame, LostOkFrame, TablesMappedFrame, HandoffOkFrame, RequestsOkFrame,
     BatchesOkFrame, NoBadFrame, CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame,
     HandoffTasksFrame DEF IndInv

LEMMA CommitUpdate_Inv ==
  ASSUME IndInv, NEW e \in Epochs, CommitUpdate(e), UNCHANGED rare
  PROVE  IndInv'
  <1>0. PlaneTyped
    BY PlaneTypes
  <1>1. /\ trial[e] = "yes"
        /\ trial' = [trial EXCEPT ![e] = "no"]
        /\ vis' = [k \in Keys |-> [d |-> IF vis[k].d = e THEN NONE ELSE vis[k].d,
                                   h |-> IF vis[k].h = e THEN NONE ELSE vis[k].h]]
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                       tasks, valid, member, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY DEF CommitUpdate, plane, rare
  <1>2. /\ \A k \in Keys : /\ vis'[k].d = IF vis[k].d = e THEN NONE ELSE vis[k].d
                           /\ vis'[k].h = IF vis[k].h = e THEN NONE ELSE vis[k].h
        /\ \A x \in Epochs : trial'[x] = IF x = e THEN "no" ELSE trial[x]
    BY <1>0, <1>1 DEF PlaneTyped
  <1>3. TypeInv'
    <2>1. PlaneTyped'
      BY <1>0, <1>1, <1>2 DEF PlaneTyped
    <2> QED
      BY <1>1, <2>1, UnitTypes, OwnerTypes, WorkTypes, RequestTypes, UnitTypedFrame,
         OwnerTypedFrame, WorkTypedFrame, RequestTypedFrame, TypeInvNext
  <1>4. OwnersOk'
    BY <1>1, <1>2 DEF IndInv, OwnersOk, Live
  <1>5. TasksOk'
    <2>1. \A t \in tasks : t.kind = "put" => t.k \in Keys
      BY WorkTypes DEF IndInv, TasksOk, WorkTyped
    <2> QED
      BY <1>1, <1>2, <2>1 DEF IndInv, TasksOk, Live, TableUnits, Mem, NONE, Reads, Lending,
                            Importing, CopyFor
  <1>6. \A x \in Epochs : MadeBy(x)' = IF x = e THEN NONE ELSE MadeBy(x)
    BY <1>1, <1>2 DEF MadeBy
  (* A copy of a key's visibility that MadeBy of an epoch states keeps it.  *)
  <1>7. \A k \in Keys, x \in Epochs :
          /\ vis[k].d = MadeBy(x) => vis'[k].d = MadeBy(x)'
          /\ vis[k].h = MadeBy(x) => vis'[k].h = MadeBy(x)'
    <2> SUFFICES ASSUME NEW k \in Keys, NEW x \in Epochs
                 PROVE  /\ vis[k].d = MadeBy(x) => vis'[k].d = MadeBy(x)'
                        /\ vis[k].h = MadeBy(x) => vis'[k].h = MadeBy(x)'
      OBVIOUS
    <2>1. MadeBy(x) \in {NONE, x} /\ (x = e => MadeBy(x) = e)
      BY <1>1 DEF MadeBy
    <2> QED
      BY <1>2, <1>6, <2>1, Sizes DEF NONE
  <1>8. TrialVisibility'
    <2>1. \A c \in copies : c.g \in Groups /\ GroupEpoch[c.g] \in Epochs
      BY DEF IndInv, CopiesOk
    <2>2. \A t \in tasks : t.kind = "replicate" => OwnerEpoch[t.o] \in Epochs
      BY CrossingsOkEach DEF IndInv, CrossTaskOk
    <2>3. /\ \A k \in Keys :
               \A c \in copies :
                 (c.kind = "load" /\ c.fill /\ c.k = k) => vis'[k].d = MadeBy(GroupEpoch[c.g])'
          /\ \A k \in Keys :
               \A c \in copies :
                 (c.kind = "store" /\ c.fill /\ c.k = k) => vis'[k].h = MadeBy(GroupEpoch[c.g])'
          /\ \A k \in Keys :
               \A t \in tasks :
                 (t.kind = "replicate" /\ cache[k] \in t.units) =>
                     vis'[k].d = MadeBy(OwnerEpoch[t.o])'
      BY <1>7, <2>1, <2>2 DEF IndInv, TrialVisibility
    <2>4. \A k \in Keys :
            /\ (cache[k] # NONE /\ vis'[k].d # NONE) =>
                 /\ \A o \in Owners, p \in Positions :
                      table[o][p] = Shared(cache[k]) => OwnerEpoch[o] = vis'[k].d
                 /\ \A c \in copies : c.read = cache[k] => GroupEpoch[c.g] = vis'[k].d
            /\ (hcache[k] # NONE /\ vis'[k].h # NONE) =>
                 /\ \A c \in copies : c.read = hcache[k] => GroupEpoch[c.g] = vis'[k].h
                 /\ \A t \in tasks : t.kind = "put" => t.h # hcache[k]
      BY <1>1, <1>2 DEF IndInv, TrialVisibility, NONE
    <2> QED
      BY <1>1, <2>3, <2>4 DEF TrialVisibility
  <1>9. CrossingsOk'
    <2>1. \A d \in deferred : CrossWaitOk(d)'
      <3> SUFFICES ASSUME NEW d \in deferred PROVE CrossWaitOk(d)'
        OBVIOUS
      <3>1. CrossWaitOk(d)
        BY CrossingsOkEach DEF IndInv
      <3>2. d.kind = "replicate" =>
              \A k \in Keys : cache[k] \in d.units => vis'[k].d = MadeBy(OwnerEpoch[d.o])'
        BY <1>7, <3>1 DEF CrossWaitOk
      <3> QED
        BY <1>1, <3>1, <3>2 DEF CrossWaitOk, Lending, ReadersOf
    <2>2. \A t \in tasks : CrossTaskOk(t)'
      BY <1>1, CrossingsOkEach DEF IndInv, CrossTaskOk, Lending, ReadersOf, Mem
    <2> QED
      BY <1>1, <2>1, <2>2, CrossingsOkEach
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, <1>8, <1>9, TrialFrame DEF IndInv

LEMMA Rollback_Inv ==
  ASSUME IndInv, NEW e \in Epochs, Rollback(e), UNCHANGED rare
  PROVE  IndInv'
  <1>0. PlaneTyped
    BY PlaneTypes
  <1>1. /\ trial[e] = "yes"
        /\ \A o \in Owners : OwnerEpoch[o] = e => ostate[o] # "live"
        /\ trial' = [trial EXCEPT ![e] = "rolled"]
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                       tasks, valid, vis, member, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY DEF Rollback, plane, rare
  <1>2. \A x \in Epochs : trial'[x] = IF x = e THEN "rolled" ELSE trial[x]
    BY <1>0, <1>1 DEF PlaneTyped
  <1>3. TypeInv'
    <2>1. PlaneTyped'
      BY <1>0, <1>1, <1>2 DEF PlaneTyped
    <2> QED
      BY <1>1, <2>1, UnitTypes, OwnerTypes, WorkTypes, RequestTypes, UnitTypedFrame,
         OwnerTypedFrame, WorkTypedFrame, RequestTypedFrame, TypeInvNext
  <1>4. OwnersOk'
    BY <1>1, <1>2 DEF IndInv, OwnersOk, Live
  <1>5. TasksOk'
    BY <1>1, TasksOkFrame DEF IndInv
  <1>6. \A x \in Epochs : MadeBy(x)' = MadeBy(x)
    BY <1>1, <1>2 DEF MadeBy
  <1>7. TrialVisibility'
    <2>1. \A c \in copies : c.g \in Groups /\ GroupEpoch[c.g] \in Epochs
      BY DEF IndInv, CopiesOk
    <2>2. \A t \in tasks : t.kind = "replicate" => OwnerEpoch[t.o] \in Epochs
      BY CrossingsOkEach DEF IndInv, CrossTaskOk
    <2> QED
      BY <1>1, <1>6, <2>1, <2>2 DEF IndInv, TrialVisibility
  <1>8. CrossingsOk'
    <2>1. \A d \in deferred : d.kind = "replicate" => OwnerEpoch[d.o] \in Epochs
      BY CrossingsOkEach DEF IndInv, CrossWaitOk
    <2> QED
      BY <1>1, <1>6, <2>1 DEF IndInv, CrossingsOk, Lending, ReadersOf, Mem
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, <1>7, <1>8, TrialFrame DEF IndInv

-----------------------------------------------------------------------------
(* Shrink and Grow                                                         *)

(* Every conjunct but TypeInv, FreeClean, NoLeak, Outside, Regions and     *)
(* BatchesOk reads neither free nor member.                                *)
LEMMA ResizeFrame ==
  ASSUME IndInv,
         UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, tasks,
                     valid, vis, trial, dbt, launched, inflight, handoff, requests, alloc,
                     sharedKey, remote, lost, bad>>
  PROVE  /\ AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk'
         /\ DeferredOk' /\ CopiesOk' /\ TasksOk' /\ LendingUnmapped' /\ LostOk' /\ TablesMapped'
         /\ HandoffOk' /\ RequestsOk' /\ TrialVisibility' /\ NoBad' /\ CrossingsOk'
         /\ CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
  <1>1. CrossingsOk'
    BY DEF IndInv, CrossingsOk, Lending, ReadersOf, Mem, MadeBy
  <1> QED
    BY <1>1, AllocOwnerFrame, SharedIffFrame, SharedCachedFrame, CacheSharedFrame, TablesFrame,
       OwnersOkFrame, DeferredOkFrame, CopiesOkFrame, TasksOkFrame, LendingUnmappedFrame, LostOkFrame,
       TablesMappedFrame, HandoffOkFrame, RequestsOkFrame, TrialVisibilityFrame, NoBadFrame,
       CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame, HandoffTasksFrame DEF IndInv

LEMMA Shrink_Inv ==
  ASSUME IndInv, NEW u \in AllUnits, Shrink(u), UNCHANGED rare
  PROVE  IndInv'
  <1>1. /\ u \in free /\ u \in Movable
        /\ free' = free \ {u}
        /\ member' = member \ {u}
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, tasks,
                       valid, vis, trial, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY DEF Shrink, plane, rare
  <1>2. alloc[u] = NONE /\ sharedKey[u] = NONE /\ ~Held(u)
    BY <1>1 DEF IndInv, FreeClean
  <1>3. \A v : Held(v)' = Held(v)
    BY <1>1 DEF Held, HeldIn
  <1>4. TypeInv'
    <2>1. UnitTyped'
      BY <1>1, UnitTypes DEF UnitTyped
    <2> QED
      BY <1>1, <2>1, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes, OwnerTypedFrame,
         PlaneTypedFrame, WorkTypedFrame, RequestTypedFrame, TypeInvNext
  <1>5. FreeClean' /\ NoLeak'
    BY <1>1, <1>2, <1>3 DEF IndInv, FreeClean, NoLeak, InRegion
  <1>6. Outside' /\ Regions'
    BY <1>1, <1>2 DEF IndInv, Outside, Regions, OneRegion
  <1>7. BatchesOk'
    <2>1. /\ \A b \in inflight : \A x \in b.reads : x[2] \notin {} /\ alloc'[x[2]] = alloc[x[2]]
          /\ free' \subseteq free \cup {}
      BY <1>1
    <2> QED
      BY <1>1, <2>1, BatchesKeep DEF IndInv
  <1> QED
    BY <1>1, <1>4, <1>5, <1>6, <1>7, ResizeFrame DEF IndInv

LEMMA Grow_Inv ==
  ASSUME IndInv, NEW u \in AllUnits, Grow(u), UNCHANGED rare
  PROVE  IndInv'
  <1>1. /\ u \in Movable /\ u \notin member
        /\ u \in Units => \A v \in member \cap Units : UnitChunk[v] # UnitChunk[u]
        /\ free' = free \cup {u}
        /\ member' = member \cup {u}
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, tasks,
                       valid, vis, trial, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY DEF Grow, plane, rare, On, AllRules
  <1>2. alloc[u] = NONE /\ sharedKey[u] = NONE /\ ~Held(u) /\ u \notin free
    BY <1>1 DEF IndInv, Outside, NoLeak, InRegion, AllUnits
  <1>3. \A v : Held(v)' = Held(v)
    BY <1>1 DEF Held, HeldIn
  <1>4. TypeInv'
    <2>1. UnitTyped'
      BY <1>1, UnitTypes DEF UnitTyped, AllUnits
    <2> QED
      BY <1>1, <2>1, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes, OwnerTypedFrame,
         PlaneTypedFrame, WorkTypedFrame, RequestTypedFrame, TypeInvNext
  <1>5. FreeClean' /\ NoLeak'
    BY <1>1, <1>2, <1>3 DEF IndInv, FreeClean, NoLeak, InRegion
  <1>6. Outside' /\ Regions'
    BY <1>1, <1>2 DEF IndInv, Outside, Regions, OneRegion
  <1>7. BatchesOk'
    <2>1. \A b \in inflight : \A x \in b.reads : x[2] \notin {u}
      BY <1>2, ReadHeld, RequestTypes DEF Held, HeldIn, RequestTyped
    <2> QED
      BY <1>1, <2>1, BatchesKeep DEF IndInv
  <1> QED
    BY <1>1, <1>4, <1>5, <1>6, <1>7, ResizeFrame DEF IndInv

-----------------------------------------------------------------------------

THEOREM Step3 ==
    IndInv /\ (/\ \/ \E k \in Keys : Evict(k) \/ EvictHost(k)
                  \/ \E e \in Epochs : CommitUpdate(e) \/ Rollback(e)
                  \/ \E u \in AllUnits : Shrink(u) \/ Grow(u)
               /\ UNCHANGED rare)
    => IndInv'
  BY Evict_Inv, EvictHost_Inv, CommitUpdate_Inv, Rollback_Inv, Shrink_Inv, Grow_Inv
=============================================================================
