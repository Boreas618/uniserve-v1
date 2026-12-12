------------------------------- MODULE KvStep12 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for the close of a borrow's connection and *)
(* the loss of an import's executor: BorrowerGone, Revoked, ImportLost and *)
(* LostEnd. Under R9 the close and the loss let nothing go: BorrowerGone   *)
(* marks the borrow `expired` and ImportLost makes the import a lost one,  *)
(* each a task that keeps the owner, the blocks and the places of the one  *)
(* it replaces (`HandoffFrame`). The answer to the revocation and the      *)
(* report of the lost import's end let the task go as a returned borrow or *)
(* a failed import does (KvStep8's `TaskDrop`).                            *)
(***************************************************************************)
EXTENDS KvStep8

USE Sizes, Design

-----------------------------------------------------------------------------
(* A frame lemma, as `TierFrame` of KvStep9 is: a borrow replaced by a     *)
(* borrow, or an import by a lost import, of the same owner, blocks and    *)
(* places, with every other variable unchanged (its frame condition; J.    *)
(* McCarthy and P. J. Hayes, "Some Philosophical Problems from the        *)
(* Standpoint of Artificial Intelligence", Machine Intelligence 4, 1969),  *)
(* keeps IndInv.                                                           *)

LEMMA HandoffFrame ==
  ASSUME IndInv, NEW t \in tasks, NEW x,
         \/ t.kind = "borrow" /\ x.kind = "borrow"
         \/ t.kind = "import" /\ x.kind = "lost",
         t.to = NONE,
         x.k = t.k, x.h = t.h, x.p = t.p, x.o = t.o, x.to = t.to, x.held = t.held,
         x.units = t.units, x.writes = t.writes, x.places = t.places,
         x = [kind |-> x.kind, k |-> x.k, h |-> x.h,
              expired |-> x.expired, p |-> x.p, o |-> x.o, to |-> x.to, held |-> x.held,
              units |-> x.units, writes |-> x.writes, places |-> x.places],
         tasks' = (tasks \ {t}) \cup {x},
         UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                     trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                     sharedKey, remote, lost, bad>>
  PROVE  IndInv'
  <1>0. /\ UnitTyped /\ OwnerTyped /\ PlaneTyped /\ WorkTyped /\ RequestTyped
    BY UnitTypes, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes
  <1>1. /\ TaskOk(t)
        /\ t.held /\ t.h = NONE /\ t.p = NONE /\ t.to = NONE
        /\ t.o \in Owners /\ ostate[t.o] # "new" /\ t.units \subseteq Units \cup HostUnits
        /\ t.writes \subseteq Units
        /\ t.kind \in {"borrow", "import"} /\ x.kind \in {"borrow", "lost"}
    BY TaskFacts DEF TaskOk
  (* The tasks after the step: x, and every task but t.                    *)
  <1>2. /\ \A z \in tasks' : z = x \/ (z \in tasks /\ z # t)
        /\ \A z \in tasks : z # t => z \in tasks'
        /\ x \in tasks'
    OBVIOUS
  (* What reads the tasks only through their holds, their lends, their      *)
  (* crossings, the tasks of the tiers and what the handoff's tasks read    *)
  (* sees the same tasks; an owner imports after the step only if it did.  *)
  <1>3. \A u \in AllUnits : Held(u)' = Held(u)
    <2>1. \A u : (\E z \in tasks' : z.held /\ (u \in z.units \/ u = z.h))
                   <=> (\E z \in tasks : z.held /\ (u \in z.units \/ u = z.h))
      BY <1>2
    <2> QED
      BY <2>1 DEF Held, HeldIn
  <1>4. /\ \A q : Lending(q)' = Lending(q)
        /\ \A q : Importing(q)' => Importing(q)
        /\ Crossings' = Crossings
        /\ \A q : (\E z \in tasks' : z.kind = "lend" /\ z.o = q)
                    <=> (\E z \in tasks : z.kind = "lend" /\ z.o = q)
        /\ \A z \in tasks' : z.kind \in {"replicate", "prefetch", "put", "lend", "import"} => z \in tasks
        /\ \A z \in tasks : z.kind \in {"replicate", "prefetch", "put", "lend"} => z \in tasks'
        /\ Reads(x) = Reads(t)
    <2>1. \A z \in tasks' : z.kind \in {"replicate", "prefetch", "put", "lend", "import"} => z \in tasks
      BY <1>1, <1>2
    <2>2. \A z \in tasks : z.kind \in {"replicate", "prefetch", "put", "lend"} => z \in tasks'
      BY <1>1, <1>2
    <2>3. Reads(x) = Reads(t)
      BY <1>1 DEF Reads
    <2> QED
      BY <2>1, <2>2, <2>3 DEF Lending, Importing, Crossings
  <1>5. TypeInv'
    <2>1. WorkTyped'
      <3>1. /\ x.units \subseteq AllUnits /\ x.writes \subseteq AllUnits
            /\ x.k \in Keys \cup {NONE} /\ x.h \in HostUnits \cup {NONE}
            /\ x.o \in Owners \cup {NONE}
            /\ x.to \in Groups \cup Epochs \cup {NONE} /\ (x.kind # "borrow" => x.to \in Groups \cup {NONE})
            /\ x.p \in Positions \cup {NONE}
            /\ x.places \subseteq Positions \X (Units \cup HostUnits)
            /\ x.kind \in {"import", "lost"} => x.places \subseteq Positions \X Units
            /\ x.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> x.k = NONE
            /\ x.kind = "prefetch" => x.to \in Groups
        <4>1. /\ t.units \subseteq AllUnits /\ t.writes \subseteq AllUnits
              /\ t.k \in Keys \cup {NONE} /\ t.h \in HostUnits \cup {NONE}
              /\ t.o \in Owners \cup {NONE}
              /\ t.p \in Positions \cup {NONE}
              /\ t.places \subseteq Positions \X (Units \cup HostUnits)
              /\ t.kind \in {"import", "lost"} => t.places \subseteq Positions \X Units
              /\ t.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> t.k = NONE
          BY <1>0 DEF WorkTyped
        <4> QED
          BY <4>1, <1>1
      <3> QED
        BY <1>0, <1>2, <3>1 DEF WorkTyped
    <2> QED
      BY <1>0, <2>1, UnitTypedFrame, OwnerTypedFrame, PlaneTypedFrame, RequestTypedFrame,
         TypeInvNext
  <1>6. /\ FreeClean' /\ NoLeak' /\ Outside' /\ Regions' /\ AllocOwner' /\ SharedIff'
        /\ SharedCached' /\ CacheShared' /\ Tables' /\ OwnersOk' /\ LostOk' /\ RequestsOk'
        /\ NoBad' /\ CopiesPlaced'
    <2>1. FreeClean' /\ NoLeak'
      BY <1>3, UnitTypes DEF IndInv, FreeClean, NoLeak, InRegion, UnitTyped
    <2> QED
      BY <2>1, OutsideFrame, RegionsFrame, AllocOwnerFrame, SharedIffFrame, SharedCachedFrame,
         CacheSharedFrame, TablesFrame, OwnersOkFrame, LostOkFrame, RequestsOkFrame, NoBadFrame,
         CopiesPlacedFrame DEF IndInv
  <1>7. DeferredOk' /\ LendingUnmapped'
    <2>1. DeferredOk'
      BY <1>4 DEF IndInv, DeferredOk
    <2>2. LendingUnmapped'
      BY <1>4 DEF IndInv, LendingUnmapped
    <2> QED
      BY <2>1, <2>2
  <1>8. CopiesOk'
    <2>1. \A u : (\A z \in tasks : u \notin z.units) => \A z \in tasks' : u \notin z.units
      BY <1>2
    <2> QED
      BY <1>4, <2>1 DEF IndInv, CopiesOk, Live, Mem
  <1>9. TablesMapped' /\ HandoffOk' /\ CrossingsPlaced'
    <2>1. ReadsKept
      BY <1>2, <1>4 DEF ReadsKept
    <2> QED
      BY <1>4, <2>1, TablesMappedFrame, HandoffOkFrame, CrossingsPlacedFrame DEF IndInv
  <1>10. BatchesOk'
    <2>1. \A b, q, u : Covered(b, q, u)' = Covered(b, q, u)
      BY <1>4 DEF Covered, Live, HoldsAt, ReadersOf
    <2> QED
      BY <2>1 DEF IndInv, BatchesOk, Mem
  <1>11. CrossingsOk' /\ TrialVisibility'
    <2>1. \A z : (z \in tasks' /\ z.kind \in {"replicate", "put"})
                   <=> (z \in tasks /\ z.kind \in {"replicate", "put"})
      BY <1>4
    <2>2. CrossingsOk'
      BY <1>4, <2>1 DEF IndInv, CrossingsOk, Lending, ReadersOf, Mem, MadeBy
    <2>3. TrialVisibility'
      BY <2>1 DEF IndInv, TrialVisibility, MadeBy
    <2> QED
      BY <2>2, <2>3
  <1>12. ImportsPlaced'
    <2> SUFFICES ASSUME NEW z \in tasks' PROVE ImportPlaced(z)'
      BY PlacedEach
    <2>1. CASE z = x
      <3>1. ImportPlaced(t)
        BY PlacedEach DEF IndInv
      <3> QED
        BY <2>1, <3>1, <1>1 DEF ImportPlaced
    <2>2. CASE z # x
      <3>1. z \in tasks /\ ImportPlaced(z)
        BY <2>2, <1>2, PlacedEach DEF IndInv
      <3> QED
        BY <3>1 DEF ImportPlaced
    <2> QED
      BY <2>1, <2>2
  <1>13. TasksOk'
    <2> SUFFICES ASSUME NEW z \in tasks' PROVE TaskOk(z)'
      BY TasksOkEach
    <2>1. CASE z = x
      <3>1. \A u \in Reads(x) :
              /\ alloc'[u] \in Owners \cup {"shared"}
              /\ valid'[u] # {}
              /\ u \in HostUnits => alloc'[u] \in Owners
        BY <1>1, <1>4 DEF TaskOk
      <3>2. CASE t.kind = "borrow"
        <4>1. x.kind = "borrow"
          BY <3>2
        <4>2. (ostate'[x.o] = "live") => \E y \in tasks' : y.kind = "lend" /\ y.o = x.o
          <5>1. ostate[t.o] = "live" => \E y \in tasks : y.kind = "lend" /\ y.o = t.o
            BY <1>1, <3>2 DEF TaskOk, Live
          <5> QED
            BY <5>1, <1>4
        <4>3. t.writes = {} /\ t.places = {} /\ x.to = NONE
          BY <1>1, <3>2 DEF TaskOk
        <4> QED
          BY <2>1, <4>1, <4>2, <4>3, <3>1, <1>1 DEF TaskOk, Live
      <3>3. CASE t.kind = "import"
        <4>1. x.kind = "lost"
          BY <3>3
        (* What the import wrote is its owner's and held by it alone; it   *)
        (* stays so, held by the lost import that replaces it.             *)
        <4>2. OrphanOk(x)'
          <5>1. /\ t.writes = {y[2] : y \in t.places} /\ t.writes \subseteq t.units
                /\ \A y, w \in t.places : (y[1] = w[1] \/ y[2] = w[2]) => y = w
                /\ \A u \in t.writes :
                     /\ alloc[u] = t.o
                     /\ \A o \in Owners, p \in Positions : table[o][p].u # u
                     /\ \A k \in Keys : cache[k] # u
                     /\ \A d \in deferred : u \notin d.units
                     /\ \A c \in copies : c.read # u /\ c.write # u
                     /\ \A y \in tasks : y # t => u \notin y.units
            BY <1>1, <3>3 DEF TaskOk
          <5>2. \A u \in t.writes : \A y \in tasks' : y # x => u \notin y.units
            BY <5>1, <1>2
          <5> QED
            BY <5>1, <5>2 DEF OrphanOk
        <4> QED
          BY <2>1, <4>1, <4>2, <3>1, <1>1 DEF TaskOk, Live
      <3> QED
        BY <3>2, <3>3, <1>1
    <2>2. CASE z # x
      <3>1. z \in tasks /\ z # t /\ TaskOk(z)
        BY <2>2, <1>2, TaskFacts
      <3>2. z.units \subseteq AllUnits
        BY <3>1, TaskFacts
      (* No block z writes is one t holds, so none is one x holds.         *)
      <3>3. z.kind \in {"import", "lost"} =>
              \A u \in z.writes :
                /\ \A o \in Owners, p \in Positions : table'[o][p].u # u
                /\ \A k \in Keys : cache'[k] # u
                /\ \A d \in deferred' : u \notin d.units
                /\ \A c \in copies' : c.read # u /\ c.write # u
                /\ \A y \in tasks' : y # z => u \notin y.units
        <4> SUFFICES ASSUME z.kind \in {"import", "lost"}, NEW u \in z.writes
                     PROVE  /\ \A o \in Owners, p \in Positions : table'[o][p].u # u
                            /\ \A k \in Keys : cache'[k] # u
                            /\ \A d \in deferred' : u \notin d.units
                            /\ \A c \in copies' : c.read # u /\ c.write # u
                            /\ \A y \in tasks' : y # z => u \notin y.units
          OBVIOUS
        <4>1. /\ \A o \in Owners, p \in Positions : table[o][p].u # u
              /\ \A k \in Keys : cache[k] # u
              /\ \A d \in deferred : u \notin d.units
              /\ \A c \in copies : c.read # u /\ c.write # u
              /\ \A y \in tasks : y # z => u \notin y.units
          <5>1. CASE z.kind = "import"
            BY <5>1, <3>1 DEF TaskOk
          <5>2. CASE z.kind = "lost"
            <6>1. OrphanOk(z)
              BY <5>2, <3>1 DEF TaskOk
            <6> QED
              BY <6>1 DEF OrphanOk
          <5> QED
            BY <5>1, <5>2
        <4>2. u \notin x.units
          BY <4>1, <3>1, <1>1
        <4> QED
          BY <4>1, <4>2, <1>2
      <3>4. z.kind = "import" =>
              /\ \A y \in tasks' : (y.kind = "import" /\ y.o = z.o) => y = z
              /\ ~Lending(z.o)'
              /\ ostate'[z.o] = "live" =>
                   \A y \in z.places : table'[z.o][y[1]] = Empty /\ ~CopyFor(z.o, y[1])'
        <4>1. z.kind = "import" =>
                /\ \A y \in tasks : (y.kind = "import" /\ y.o = z.o) => y = z
                /\ ~Lending(z.o)
                /\ ostate[z.o] = "live" =>
                     \A y \in z.places : table[z.o][y[1]] = Empty /\ ~CopyFor(z.o, y[1])
          BY <3>1 DEF TaskOk, Live
        <4>2. \A q, p : CopyFor(q, p)' = CopyFor(q, p)
          BY DEF CopyFor
        <4> QED
          BY <4>1, <4>2, <1>4
      <3>5. z.kind = "lend" =>
              /\ ostate'[z.o] = "live"
              /\ \A y \in tasks' : (y.kind = "lend" /\ y.o = z.o) => y = z
              /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = z.o
              /\ ~Importing(z.o)'
              /\ \A y \in z.places : table'[z.o][y[1]] = Empty
        <4>1. z.kind = "lend" =>
                /\ ostate[z.o] = "live"
                /\ \A y \in tasks : (y.kind = "lend" /\ y.o = z.o) => y = z
                /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = z.o
                /\ ~Importing(z.o)
                /\ \A y \in z.places : table[z.o][y[1]] = Empty
          BY <3>1 DEF TaskOk, Live
        <4> QED
          BY <4>1, <1>4
      <3>6. /\ (z.kind = "borrow" /\ z.to = NONE /\ ostate'[z.o] = "live") =>
                 \E y \in tasks' : y.kind = "lend" /\ y.o = z.o
            /\ (z.kind = "borrow" /\ z.to # NONE) =>
                 /\ ostate'[z.o] # "live"
                 /\ z.to \notin lost'
                 /\ \A y \in tasks' : (y.kind = "borrow" /\ y.to # NONE /\ y.o = z.o) => y = z
            /\ z.kind = "prefetch" => \A y \in tasks' : (y.kind = "prefetch" /\ y.h = z.h) => y = z
            /\ (z.kind = "lend" \/ (z.kind = "borrow" /\ z.to # NONE)) =>
                 \A u \in z.units :
                   /\ \A d \in deferred' : u \notin d.units
                   /\ \A c \in copies' : c.read # u /\ c.write # u
            /\ \A u \in z.units : valid[u] # {} => valid'[u] # {}
        <4>1. /\ (z.kind = "borrow" /\ z.to = NONE /\ ostate[z.o] = "live") =>
                   \E y \in tasks : y.kind = "lend" /\ y.o = z.o
              /\ (z.kind = "borrow" /\ z.to # NONE) =>
                   /\ ostate[z.o] # "live"
                   /\ z.to \notin lost
                   /\ \A y \in tasks : (y.kind = "borrow" /\ y.to # NONE /\ y.o = z.o) => y = z
              /\ z.kind = "prefetch" => \A y \in tasks : (y.kind = "prefetch" /\ y.h = z.h) => y = z
              /\ (z.kind = "lend" \/ (z.kind = "borrow" /\ z.to # NONE)) => HostHeld(z)
          BY <3>1 DEF TaskOk, Live
        <4>2. x.to = NONE /\ x.kind \in {"borrow", "lost"}
          BY <1>1
        <4> QED
          BY <4>1, <4>2, <1>2, <1>4 DEF HostHeld
      <3> QED
        BY <3>1, <3>3, <3>4, <3>5, <3>6, TaskKeep
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF IndInv

-----------------------------------------------------------------------------
(* BorrowerGone: the borrow, marked expired, keeps holding the lent blocks *)
(* for its revocation (R9).                                                *)

LEMMA BorrowerGone_Inv ==
  ASSUME IndInv, NEW t \in tasks, BorrowerGone(t), UNCHANGED rare
  PROVE  IndInv'
  <1> DEFINE x == [t EXCEPT !.expired = TRUE, !.held = On("R9") /\ "H15" \notin Hazards]
  <1>1. t.held /\ t.kind = "borrow" /\ t.to = NONE
    BY TaskFacts DEF BorrowerGone, TaskOk
  <1>2. t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
             expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
             units |-> t.units, writes |-> t.writes, places |-> t.places]
    BY DEF IndInv, TypeInv
  <1>3. x.held = TRUE
    BY <1>2 DEF On, AllRules
  <1>4. /\ tasks' = (tasks \ {t}) \cup {x}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                       trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY <1>3 DEF BorrowerGone, plane, rare
  <1>5. /\ x.kind = t.kind /\ x.k = t.k /\ x.h = t.h /\ x.p = t.p /\ x.o = t.o /\ x.to = t.to
        /\ x.held = t.held /\ x.units = t.units /\ x.writes = t.writes /\ x.places = t.places
        /\ x = [kind |-> x.kind, k |-> x.k, h |-> x.h,
                expired |-> x.expired, p |-> x.p, o |-> x.o, to |-> x.to, held |-> x.held,
                units |-> x.units, writes |-> x.writes, places |-> x.places]
    BY <1>1, <1>2, <1>3
  <1> QED
    BY <1>1, <1>4, <1>5, HandoffFrame

(* Revoked: once nothing reads the lent blocks, the borrow lets them go.   *)
LEMMA Revoked_Inv ==
  ASSUME IndInv, NEW t \in tasks, Revoked(t), UNCHANGED rare
  PROVE  IndInv'
  <1>1. t.held /\ t.kind = "borrow"
    BY TaskFacts DEF Revoked, TaskOk
  <1>2. /\ tasks' = tasks \ {t}
        /\ DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, valid,
                       vis, trial, member, dbt, launched, inflight, handoff, requests>>
    BY <1>1 DEF Revoked, plane
  <1> QED
    BY <1>1, <1>2, TaskDrop DEF rare

-----------------------------------------------------------------------------
(* ImportLost: the import fails, and the lost import that replaces it      *)
(* keeps holding what it reads and writes (R9).                            *)

LEMMA ImportLost_Inv ==
  ASSUME IndInv, NEW t \in tasks, ImportLost(t), UNCHANGED rare
  PROVE  IndInv'
  <1> DEFINE x == [t EXCEPT !.kind = "lost", !.held = On("R9") /\ "H16" \notin Hazards]
  <1>1. t.held /\ t.kind = "import" /\ t.to = NONE
    BY TaskFacts DEF ImportLost, TaskOk
  <1>2. t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
             expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
             units |-> t.units, writes |-> t.writes, places |-> t.places]
    BY DEF IndInv, TypeInv
  <1>3. x.held = TRUE
    BY <1>2 DEF On, AllRules
  <1>4. /\ tasks' = (tasks \ {t}) \cup {x}
        /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                       trial, member, valid, vis, dbt, launched, inflight, handoff, requests, alloc,
                       sharedKey, remote, lost, bad>>
    BY <1>3 DEF ImportLost, plane, rare
  <1>5. /\ x.kind = "lost" /\ x.k = t.k /\ x.h = t.h /\ x.p = t.p /\ x.o = t.o /\ x.to = t.to
        /\ x.held = t.held /\ x.units = t.units /\ x.writes = t.writes /\ x.places = t.places
        /\ x = [kind |-> x.kind, k |-> x.k, h |-> x.h,
                expired |-> x.expired, p |-> x.p, o |-> x.o, to |-> x.to, held |-> x.held,
                units |-> x.units, writes |-> x.writes, places |-> x.places]
    BY <1>1, <1>2, <1>3
  <1> QED
    BY <1>1, <1>4, <1>5, HandoffFrame

(* LostEnd: the end of the lost import is reported, and it lets go of what *)
(* it held.                                                                *)
LEMMA LostEnd_Inv ==
  ASSUME IndInv, NEW t \in tasks, LostEnd(t), UNCHANGED rare
  PROVE  IndInv'
  <1>1. t.held /\ t.kind = "lost"
    BY TaskFacts DEF LostEnd, TaskOk
  <1>2. /\ tasks' = tasks \ {t}
        /\ DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, valid,
                       vis, trial, member, dbt, launched, inflight, handoff, requests>>
    BY <1>1 DEF LostEnd, plane
  <1> QED
    BY <1>1, <1>2, TaskDrop DEF rare

-----------------------------------------------------------------------------

THEOREM Step12 ==
    IndInv /\ (/\ \E t \in tasks : BorrowerGone(t) \/ Revoked(t) \/ ImportLost(t) \/ LostEnd(t)
               /\ UNCHANGED rare)
    => IndInv'
  BY BorrowerGone_Inv, Revoked_Inv, ImportLost_Inv, LostEnd_Inv

=============================================================================
