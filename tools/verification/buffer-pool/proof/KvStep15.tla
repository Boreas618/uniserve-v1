------------------------------- MODULE KvStep15 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for the transfer of a lend: Transfer and   *)
(* TransferImport. A transfer ends a lend that lies wholly in host memory  *)
(* as its importer's return ends it (`GiveBack`), but a borrow takes over  *)
(* its host blocks, with their positions, for the session that imports     *)
(* them; the owner's table is empty already, so only its slot row is let   *)
(* go. An import of that session then reads the host blocks from the       *)
(* borrow and starts as an import of a lend does (KvStep8's                *)
(* `ImportStart_Inv`).                                                     *)
(***************************************************************************)
EXTENDS KvStep8

USE Sizes, Design

-----------------------------------------------------------------------------
(* Transfer                                                                *)

(* The borrow Transfer makes of lend t for the session of epoch e.        *)
TransferBorrow(t, e) ==
    [Task("borrow", NONE, NONE) EXCEPT !.o = t.o, !.to = e, !.units = t.units, !.places = t.places]

LEMMA TransferBorrowFields ==
  ASSUME NEW t, NEW e
  PROVE  TransferBorrow(t, e) =
           [kind |-> "borrow", k |-> NONE, h |-> NONE,
            expired |-> FALSE, p |-> NONE, o |-> t.o, to |-> e, held |-> TRUE,
            units |-> t.units, writes |-> {}, places |-> t.places]
  BY DEF TransferBorrow, Task

LEMMA Transfer_Effect ==
  ASSUME NEW o \in Owners, NEW e \in Epochs, Transfer(o, e)
  PROVE  /\ OnHost(o) /\ ~LendRead(o) /\ ~Transferred(o)
         /\ e \notin lost /\ e # OwnerEpoch[o]
         /\ LentBy(o) \in tasks /\ LentBy(o).kind = "lend" /\ LentBy(o).o = o
         /\ tasks' = (tasks \ {LentBy(o)}) \cup {TransferBorrow(LentBy(o), e)}
         /\ table' = BackTable(o)
         /\ oslot' = BackSlot(o)
         /\ ostate' = [ostate EXCEPT ![o] = "gone"]
         /\ DropWith(({oslot[o]} \cup LentBy(o).units) \ {NONE}, BackTable(o), BackSlot(o), cache,
                     hcache, deferred, copies, tasks')
         /\ UNCHANGED <<ogroup, cache, hcache, deferred, copies, ncopy, valid, vis, trial, member,
                        dbt, launched, inflight, handoff, requests>>
  <1>1. OnHost(o)
    BY DEF Transfer
  <1>2. LentBy(o) \in tasks /\ LentBy(o).kind = "lend" /\ LentBy(o).o = o
    BY <1>1 DEF OnHost, Standing, LentBy
  <1>3. "H18" \notin Hazards
    BY Design
  <1> QED
    BY <1>2, <1>3 DEF Transfer, LentBy, TransferBorrow, BackTable, BackSlot, plane

(* What IndInv says of the owner whose lend is transferred and of its lend: *)
(* the owner is attached, its table is empty, it is named in no executor's  *)
(* table, nothing copies for it or crosses its blocks, no borrow reads its  *)
(* lend, and its lend, its only one, holds host blocks by position.         *)
LEMMA Transfer_Facts ==
  ASSUME IndInv, NEW o \in Owners, NEW e \in Epochs, Transfer(o, e), NEW t, t = LentBy(o)
  PROVE  /\ t \in tasks /\ t.kind = "lend" /\ t.o = o
         /\ TaskOk(t) /\ t.held
         /\ Live(o) /\ Lending(o) /\ ~Importing(o)
         /\ t.h = NONE /\ t.writes = {} /\ HostHeld(t)
         /\ t.units \subseteq HostUnits
         /\ \A p \in Positions : table[o][p] = Empty
         /\ oslot[o] \in Slots /\ alloc[oslot[o]] = o
         /\ \A q \in Owners : q # o => oslot[q] # oslot[o]
         /\ \A g \in Groups, p \in Rows : dbt[g][o][p].u = NONE
         /\ \A h \in handoff : h.o # o
         /\ \A c \in copies : c.o # o
         /\ \A x \in tasks : (x.kind = "lend" /\ x.o = o) => x = t
         /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = o
         /\ \A x \in tasks : x.kind = "borrow" => x.o # o
         /\ \A d \in deferred : d.kind = "replicate" => d.o # o
         /\ \A x \in tasks : x.kind = "replicate" => x.o # o
         /\ e \notin lost
  <1>0. /\ UnitTyped /\ OwnerTyped /\ PlaneTyped /\ WorkTyped /\ RequestTyped
    BY UnitTypes, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes
  <1>1. /\ t \in tasks /\ t.kind = "lend" /\ t.o = o
        /\ OnHost(o) /\ ~LendRead(o) /\ ~Transferred(o)
        /\ e \notin lost
    BY Transfer_Effect
  <1>2. /\ TaskOk(t) /\ t.held /\ Live(o) /\ ~Importing(o) /\ t.h = NONE /\ t.writes = {}
        /\ HostHeld(t)
        /\ \A x \in tasks : (x.kind = "lend" /\ x.o = o) => x = t
        /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = o
    BY <1>1, TaskFacts DEF TaskOk
  <1>3. t.units \subseteq HostUnits
    BY <1>2 DEF HostHeld
  <1>4. Lending(o)
    BY <1>1 DEF Lending
  <1>5. \A p \in Positions : table[o][p] = Empty
    BY <1>1 DEF OnHost
  <1>7. oslot[o] \in Slots /\ alloc[oslot[o]] = o /\ \A q \in Owners : q # o => oslot[q] # oslot[o]
    <2>1. oslot[o] \in Slots /\ alloc[oslot[o]] = o
      BY <1>2 DEF IndInv, OwnersOk, Live
    <2>2. \A q \in Owners : q # o => oslot[q] # oslot[o]
      <3> SUFFICES ASSUME NEW q \in Owners, q # o, oslot[q] = oslot[o] PROVE FALSE
        OBVIOUS
      <3>1. ostate[q] = "live"
        BY <2>1, <1>0, Sizes DEF IndInv, OwnersOk, OwnerTyped, Live
      <3> QED
        BY <2>1, <3>1 DEF IndInv, OwnersOk, Live
    <2> QED
      BY <2>1, <2>2
  <1>8. /\ \A g \in Groups, p \in Rows : dbt[g][o][p].u = NONE
        /\ \A h \in handoff : h.o # o
    BY <1>4 DEF IndInv, LendingUnmapped
  (* A copy for a live owner that lends is a swap of it, and none runs.    *)
  <1>9. \A c \in copies : c.o # o
    <2> SUFFICES ASSUME NEW c \in copies, c.o = o PROVE FALSE
      OBVIOUS
    <2>1. CopyOk(c)
      BY CopiesOkEach DEF IndInv
    <2>2. c.kind = "swap"
      BY <2>1, <1>2, <1>4 DEF CopyOk
    <2> QED
      BY <1>1, <2>2 DEF OnHost, Swapping
  <1>10. \A x \in tasks : x.kind = "borrow" => x.o # o
    BY <1>1 DEF LendRead, Transferred
  <1>11. /\ \A d \in deferred : d.kind = "replicate" => d.o # o
         /\ \A x \in tasks : x.kind = "replicate" => x.o # o
    BY <1>4, CrossingsOkEach DEF IndInv, CrossWaitOk, CrossTaskOk
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>7, <1>8, <1>9, <1>10, <1>11

(* The units the holders hold that are slot rows: owners' slots, a          *)
(* release's, a save's source and a restore's destination.                 *)
LEMMA SlotHolders ==
  ASSUME IndInv, NEW s \in Slots
  PROVE  /\ \A q \in Owners, p \in Positions : table[q][p].u # s
         /\ \A k \in Keys : cache[k] # s /\ hcache[k] # s
         /\ \A y \in tasks : s \notin y.units /\ s # y.h
         /\ \A d \in deferred : s \in d.units => d.kind = "release"
         /\ \A c \in copies : (c.read = s \/ c.write = s) => c.o \in Owners /\ alloc[s] = c.o
  <1>0. /\ UnitTyped /\ OwnerTyped /\ WorkTyped
    BY UnitTypes, OwnerTypes, WorkTypes
  <1>1. \A q \in Owners, p \in Positions : table[q][p].u # s
    <2>1. \A q \in Owners, p \in Positions : table[q][p].u \in Units \cup {NONE}
      BY <1>0 DEF OwnerTyped, Empty, Private, Shared
    <2> QED
      BY <2>1, Sizes
  <1>2. \A k \in Keys : cache[k] # s /\ hcache[k] # s
    BY <1>0, Sizes DEF UnitTyped
  <1>3. \A y \in tasks : s \notin y.units /\ s # y.h
    <2> SUFFICES ASSUME NEW y \in tasks PROVE s \notin y.units /\ s # y.h
      OBVIOUS
    <2>1. TaskOk(y) /\ y.h \in HostUnits \cup {NONE}
      BY TaskFacts
    <2>2. y.kind = "replicate" => y.units \subseteq Units
      BY CrossingsOkEach DEF IndInv, CrossTaskOk
    <2>3. y.units \subseteq Units \cup HostUnits
      BY <2>1, <2>2 DEF TaskOk
    <2> QED
      BY <2>1, <2>3, Sizes
  <1>4. \A d \in deferred : s \in d.units => d.kind = "release"
    <2> SUFFICES ASSUME NEW d \in deferred, s \in d.units PROVE d.kind = "release"
      OBVIOUS
    <2>1. DeferOk(d)
      BY DeferredOkEach DEF IndInv
    <2>2. CrossWaitOk(d)
      BY CrossingsOkEach DEF IndInv
    <2> QED
      BY <2>1, <2>2, Sizes DEF DeferOk, CrossWaitOk
  <1>5. \A c \in copies : (c.read = s \/ c.write = s) => c.o \in Owners /\ alloc[s] = c.o
    <2> SUFFICES ASSUME NEW c \in copies, c.read = s \/ c.write = s
                 PROVE  c.o \in Owners /\ alloc[s] = c.o
      OBVIOUS
    <2>1. CopyOk(c)
      BY CopiesOkEach DEF IndInv
    <2>2. c.k \in Keys \cup {NONE} /\ (c.kind # "swap" => c.k \in Keys)
      BY <1>0 DEF WorkTyped
    <2>5. alloc[s] # "shared"
      <3> SUFFICES ASSUME alloc[s] = "shared" PROVE FALSE
        OBVIOUS
      <3>1. sharedKey[s] \in Keys
        BY <1>0, Sizes DEF IndInv, SharedIff, UnitTyped, AllUnits
      <3>2. cache[sharedKey[s]] = s \/ hcache[sharedKey[s]] = s
        BY Sizes DEF IndInv, SharedCached, AllUnits
      <3> QED
        BY <3>1, <3>2, <1>2
    <2>3. CASE c.read = s
      BY <2>1, <2>3, <2>5, Sizes DEF CopyOk
    <2>4. CASE c.write = s
      BY <2>1, <2>2, <2>4, <1>0, Sizes DEF CopyOk, UnitTyped
    <2> QED
      BY <2>3, <2>4
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

LEMMA Transfer_Inv ==
  ASSUME IndInv, NEW o \in Owners, NEW e \in Epochs, Transfer(o, e), UNCHANGED rare
  PROVE  IndInv'
  <1>0. /\ UnitTyped /\ OwnerTyped /\ PlaneTyped /\ WorkTyped /\ RequestTyped
    BY UnitTypes, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes
  (* The lend and the owner's slot row, named by constants so that the       *)
  (* facts about the next state speak of them as they are now.             *)
  <1>p. PICK t \in tasks : t = LentBy(o)
    BY Transfer_Effect
  <1>q. PICK s \in Slots : s = oslot[o]
    BY <1>p, Transfer_Facts
  <1> DEFINE b == TransferBorrow(t, e)
  <1>1. /\ tasks' = (tasks \ {t}) \cup {b}
        /\ table' = BackTable(o)
        /\ oslot' = BackSlot(o)
        /\ ostate' = [ostate EXCEPT ![o] = "gone"]
        /\ DropWith(({s} \cup t.units) \ {NONE}, BackTable(o), BackSlot(o), cache, hcache, deferred,
                    copies, tasks')
        /\ UNCHANGED <<ogroup, cache, hcache, deferred, copies, ncopy, valid, vis, trial, member,
                       dbt, launched, inflight, handoff, requests, remote, lost, bad>>
    BY <1>p, <1>q, Transfer_Effect DEF rare
  <1>2. /\ t.kind = "lend" /\ t.o = o /\ TaskOk(t) /\ t.held
        /\ Live(o) /\ Lending(o) /\ ~Importing(o)
        /\ t.h = NONE /\ t.writes = {} /\ HostHeld(t) /\ t.units \subseteq HostUnits
        /\ \A p \in Positions : table[o][p] = Empty
        /\ alloc[s] = o /\ \A q \in Owners : q # o => oslot[q] # s
        /\ \A g \in Groups, p \in Rows : dbt[g][o][p].u = NONE
        /\ \A h \in handoff : h.o # o
        /\ \A c \in copies : c.o # o
        /\ \A y \in tasks : (y.kind = "lend" /\ y.o = o) => y = t
        /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = o
        /\ \A y \in tasks : y.kind = "borrow" => y.o # o
        /\ \A d \in deferred : d.kind = "replicate" => d.o # o
        /\ \A y \in tasks : y.kind = "replicate" => y.o # o
        /\ e \notin lost
    BY <1>p, <1>q, Transfer_Facts
  <1>3. b = [kind |-> "borrow", k |-> NONE, h |-> NONE,
             expired |-> FALSE, p |-> NONE, o |-> o, to |-> e, held |-> TRUE,
             units |-> t.units, writes |-> {}, places |-> t.places]
    BY <1>2, TransferBorrowFields
  (* The tables after the step, entry by entry: the owner's table, empty    *)
  (* already, stays empty; the slots: the owner's row is let go.            *)
  <1>b. /\ \A q \in Owners, p \in Positions : BackTable(o)[q][p] = table[q][p]
        /\ \A q \in Owners, p \in Positions : table'[q][p] = table[q][p]
        /\ DOMAIN table' = Owners /\ \A q \in Owners : DOMAIN table'[q] = Positions
        /\ \A q \in Owners : q # o => table'[q] = table[q]
        /\ \A q \in Owners : BackSlot(o)[q] = IF q = o THEN NONE ELSE oslot[q]
        /\ \A q \in Owners : oslot'[q] = IF q = o THEN NONE ELSE oslot[q]
    <2>1. DOMAIN table = Owners /\ \A q \in Owners : DOMAIN table[q] = Positions
          /\ oslot \in [Owners -> Slots \cup {NONE}]
      BY <1>0 DEF OwnerTyped
    <2> QED
      BY <2>1, <1>1, <1>2 DEF BackTable, BackSlot
  <1>a. /\ \A q \in Owners, p \in Positions : table[q][p].u # s
        /\ \A k \in Keys : cache[k] # s /\ hcache[k] # s
        /\ \A y \in tasks : s \notin y.units /\ s # y.h
        /\ \A d \in deferred : s \in d.units => d.kind = "release"
        /\ \A c \in copies : (c.read = s \/ c.write = s) => c.o \in Owners /\ alloc[s] = c.o
    BY SlotHolders
  (* Nothing but the owner held its slot row: a release holds no owner's    *)
  (* slot, and a save or a restore of it would be a copy of the owner.     *)
  <1>c. /\ \A d \in deferred : s \notin d.units
        /\ \A c \in copies : c.read # s /\ c.write # s
    <2>1. \A d \in deferred : s \notin d.units
      <3> SUFFICES ASSUME NEW d \in deferred, s \in d.units PROVE FALSE
        OBVIOUS
      <3>1. d.kind = "release" /\ DeferOk(d)
        BY <1>a, DeferredOkEach DEF IndInv
      <3> QED
        BY <3>1, <1>q DEF DeferOk
    <2>2. \A c \in copies : c.read # s /\ c.write # s
      BY <1>a, <1>2, Sizes
    <2> QED
      BY <2>1, <2>2
  <1>4. /\ ~HeldIn(s, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
        /\ \A x \in t.units : HeldIn(x, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
        /\ \A x \in AllUnits : x # s =>
             (HeldIn(x, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
                <=> HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks))
        /\ HeldIn(s, table, oslot, cache, hcache, deferred, copies, tasks)
    <2>1. \A y \in tasks' : s \notin y.units /\ s # y.h
      BY <1>1, <1>3, <1>a, Sizes
    <2>2. \A q \in Owners : BackSlot(o)[q] # s
      BY <1>b, <1>2, Sizes
    <2>3. ~HeldIn(s, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
      BY <2>1, <2>2, <1>a, <1>b, <1>c DEF HeldIn
    <2>4. \A x \in t.units : HeldIn(x, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
      BY <1>1, <1>3 DEF HeldIn
    <2>5. \A x \in AllUnits : x # s =>
            (HeldIn(x, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
               <=> HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks))
      <3> SUFFICES ASSUME NEW x \in AllUnits, x # s
                   PROVE  HeldIn(x, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
                            <=> HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
        OBVIOUS
      <3>1. x # NONE
        BY Sizes DEF AllUnits
      <3>2. (\E q \in Owners, p \in Positions : BackTable(o)[q][p].u = x)
              <=> (\E q \in Owners, p \in Positions : table[q][p].u = x)
        BY <1>b
      <3>3. (\E q \in Owners : BackSlot(o)[q] = x) <=> (\E q \in Owners : oslot[q] = x)
        BY <1>b, <1>q, <3>1
      <3>4. (\E y \in tasks' : y.held /\ (x \in y.units \/ x = y.h))
              <=> (\E y \in tasks : y.held /\ (x \in y.units \/ x = y.h))
        BY <1>1, <1>2, <1>3, <3>1
      <3> QED
        BY <3>2, <3>3, <3>4 DEF HeldIn
    <2>6. HeldIn(s, table, oslot, cache, hcache, deferred, copies, tasks)
      BY <1>q DEF HeldIn
    <2> QED
      BY <2>3, <2>4, <2>5, <2>6
  <1>5. /\ free' = free \cup {s}
        /\ alloc' = Reset(alloc, {s}) /\ sharedKey' = Reset(sharedKey, {s})
    <2>1. ReclaimedWith(({s} \cup t.units) \ {NONE}, BackTable(o), BackSlot(o), cache, hcache,
                        deferred, copies, tasks') = {s}
      <3>1. ReclaimedWith(({s} \cup t.units) \ {NONE}, BackTable(o), BackSlot(o), cache, hcache,
                          deferred, copies, tasks')
              = {x \in ({s} \cup t.units) \ {NONE} :
                   ~HeldIn(x, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')}
        BY ReclaimedHeld
      <3>2. s # NONE
        BY Sizes
      <3> QED
        BY <3>1, <3>2, <1>4
    <2> QED
      BY <1>1, <2>1 DEF DropWith
  <1>6. /\ \A v \in AllUnits : alloc'[v] = IF v = s THEN NONE ELSE alloc[v]
        /\ \A v \in AllUnits : sharedKey'[v] = IF v = s THEN NONE ELSE sharedKey[v]
        /\ s \in AllUnits
    BY <1>5 DEF Reset, AllUnits
  (* The holders after the step: Held' is HeldIn of the step's tables.     *)
  <1>h. /\ \A x \in AllUnits : x = s => ~Held(x)' /\ Held(x)
        /\ \A x \in AllUnits : x # s => (Held(x)' = Held(x))
    <2>1. \A x : Held(x)' = HeldIn(x, BackTable(o), BackSlot(o), cache, hcache, deferred, copies, tasks')
      BY <1>1 DEF Held
    <2>2. \A x : Held(x) = HeldIn(x, table, oslot, cache, hcache, deferred, copies, tasks)
      BY DEF Held
    <2>3. \A x \in AllUnits : x = s => ~Held(x)' /\ Held(x)
      BY <2>1, <2>2, <1>4
    <2>4. \A x \in AllUnits : x # s => (Held(x)' = Held(x))
      <3> SUFFICES ASSUME NEW x \in AllUnits, x # s PROVE Held(x)' = Held(x)
        OBVIOUS
      <3>1. Held(x)' <=> Held(x)
        BY <2>1, <2>2, <1>4
      <3>2. Held(x)' \in BOOLEAN /\ Held(x) \in BOOLEAN
        BY <2>1, <2>2 DEF HeldIn
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>3, <2>4
  (* The owners after the step: o is gone, every other owner as it was.    *)
  <1>7. /\ \A q \in Owners : q # o => ostate'[q] = ostate[q] /\ oslot'[q] = oslot[q]
        /\ ostate'[o] = "gone" /\ oslot'[o] = NONE
        /\ \A q \in Owners : ostate'[q] = "live" => ostate[q] = "live" /\ q # o
    <2>1. ostate \in [Owners -> {"new", "live", "gone"}]
      BY <1>0 DEF OwnerTyped
    <2> QED
      BY <2>1, <1>1, <1>b
  (* The tasks after the step: the borrow, and every task but the lend.    *)
  <1>8. /\ \A y \in tasks' : y = b \/ (y \in tasks /\ y # t)
        /\ \A y \in tasks : y # t => y \in tasks'
        /\ b \in tasks' /\ b \notin tasks
        /\ \A q : Lending(q)' => Lending(q) /\ q # o
        /\ \A q : Importing(q)' = Importing(q)
        /\ Crossings' = Crossings
        /\ \A q : q # o => ((\E y \in tasks' : y.kind = "lend" /\ y.o = q)
                              <=> (\E y \in tasks : y.kind = "lend" /\ y.o = q))
        /\ \A u : (\E y \in tasks' : u \in Reads(y)) => ((\E y \in tasks : u \in Reads(y)) \/ u \in t.units)
        /\ \A y \in tasks' : y.kind \in {"import", "lost", "replicate", "prefetch", "put"} => y \in tasks
    <2>1. b \notin tasks
      BY <1>2, <1>3
    <2>2. \A q : Lending(q)' => Lending(q) /\ q # o
      BY <1>1, <1>2, <1>3 DEF Lending
    <2>3. Reads(b) \subseteq t.units
      <3>1. b.kind = "borrow" /\ b.units = t.units /\ b.writes = {}
        BY <1>3
      <3>2. Reads(b) = b.units \ b.writes
        BY <3>1 DEF Reads
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1, <2>2, <2>3 DEF Importing, Crossings
  <1>9. TypeInv'
    <2>1. UnitTyped'
      BY <1>0, <1>1, <1>5, <1>6 DEF UnitTyped, Reset
    <2>2. OwnerTyped'
      <3>1. ostate' \in [Owners -> {"new", "live", "gone"}] /\ oslot' \in [Owners -> Slots \cup {NONE}]
        BY <1>0, <1>1 DEF OwnerTyped, BackSlot
      <3>2. \A q \in Owners, p \in Positions :
              \/ table'[q][p] = Empty
              \/ table'[q][p] = Private(table'[q][p].u) /\ table'[q][p].u \in Units
              \/ table'[q][p] = Shared(table'[q][p].u) /\ table'[q][p].u \in Units
        BY <1>0, <1>b DEF OwnerTyped
      <3>3. ogroup' \in [Owners -> Groups \cup {NONE}]
        BY <1>0, <1>1 DEF OwnerTyped
      <3> QED
        BY <3>1, <3>2, <3>3, <1>b DEF OwnerTyped
    <2>3. WorkTyped'
      <3>1. /\ b.units \subseteq AllUnits /\ b.writes \subseteq AllUnits
            /\ b.k \in Keys \cup {NONE} /\ b.h \in HostUnits \cup {NONE}
            /\ b.o \in Owners \cup {NONE} /\ b.to \in Groups \cup Epochs \cup {NONE}
            /\ b.p \in Positions \cup {NONE}
            /\ b.places \subseteq Positions \X (Units \cup HostUnits)
            /\ b = [kind |-> b.kind, k |-> b.k, h |-> b.h,
                    expired |-> b.expired, p |-> b.p, o |-> b.o, to |-> b.to, held |-> b.held,
                    units |-> b.units, writes |-> b.writes, places |-> b.places]
        BY <1>2, <1>3 DEF HostHeld, AllUnits
      <3> QED
        BY <1>0, <1>1, <1>3, <1>8, <3>1 DEF WorkTyped
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, PlaneTypedFrame, RequestTypedFrame, TypeInvNext
  <1>10. FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
    <2>1. \A v \in AllUnits : Held(v)' => Held(v)
      BY <1>h
    <2>2. \A v \in AllUnits : Held(v) => Held(v)' \/ v \in {s}
      BY <1>h
    <2>3. \A v \in {s} : Held(v) /\ ~Held(v)'
      BY <1>h, <1>6
    <2>4. \A v \in AllUnits : alloc'[v] = IF v \in {s} THEN NONE ELSE alloc[v]
      BY <1>6
    <2>5. \A v \in AllUnits : sharedKey'[v] = IF v \in {s} THEN NONE ELSE sharedKey[v]
      BY <1>6
    <2>6. {s} \subseteq AllUnits /\ free' = free \cup {s}
      BY <1>5, <1>6
    <2> QED
      BY <1>0, <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, FreeReclaim DEF IndInv
  <1>11. AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
    <2>1. AllocOwner'
      BY <1>6, <1>7 DEF IndInv, AllocOwner, NONE
    <2>2. SharedIff'
      BY <1>6 DEF IndInv, SharedIff, NONE
    <2>3. SharedCached'
      <3>1. alloc[s] # "shared"
        BY <1>2, Sizes
      <3> QED
        BY <1>1, <1>6, <3>1 DEF IndInv, SharedCached, NONE
    <2>4. CacheShared'
      BY <1>1, <1>6, <1>a DEF IndInv, CacheShared, AllUnits
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>12. Tables' /\ OwnersOk'
    <2>1. \A q \in Owners, p \in Positions : table[q][p].u # NONE =>
            table[q][p].u # s /\ table[q][p].u \in AllUnits
      BY <1>0, <1>a DEF OwnerTyped, Empty, Private, Shared, AllUnits
    <2>2. \A q \in Owners, p \in Positions : table[q][p].k # "none" => q # o
      BY <1>2 DEF Empty
    <2>3. Tables'
      BY <1>1, <1>b, <1>6, <1>7, <2>1, <2>2 DEF IndInv, Tables, Live, Mem
    <2>4. OwnersOk'
      <3>1. \A q \in Owners : Live(q) /\ q # o => oslot[q] # s /\ oslot[q] \in AllUnits
        BY <1>2 DEF IndInv, OwnersOk, AllUnits
      <3> QED
        BY <1>1, <1>2, <1>b, <1>6, <1>7, <3>1 DEF IndInv, OwnersOk, Live, Empty
    <2> QED
      BY <2>3, <2>4
  <1>13. DeferredOk'
    <2>1. SUFFICES ASSUME NEW d \in deferred PROVE DeferOk(d)'
      BY <1>1, DeferredOkEach
    <2>2. DeferOk(d) /\ d.units \subseteq AllUnits
      BY <1>0, DeferredOkEach DEF IndInv, WorkTyped
    <2>3. \A u \in d.units : alloc'[u] = alloc[u]
      BY <2>2, <1>6, <1>c
    <2>4. \A q \in Owners, p \in Positions : table'[q][p] = table[q][p] \/ table'[q][p] = Empty
      BY <1>b
    <2>5. \A q \in Owners : oslot'[q] = oslot[q] \/ oslot'[q] = NONE
      BY <1>b
    <2>6. d.kind = "lend" => ostate'[d.o] # "new" /\ (Importing(d.o)' => Importing(d.o))
      <3>1. d.kind = "lend" => d.o # o /\ d.o \in Owners
        BY <1>2, <2>2 DEF DeferOk
      <3> QED
        BY <3>1, <2>2, <1>3, <1>7, <1>8 DEF DeferOk, Importing
    <2> QED
      BY <1>1, <2>2, <2>3, <2>4, <2>5, <2>6, DeferKeep
  <1>14. CopiesOk'
    <2>1. SUFFICES ASSUME NEW c \in copies PROVE CopyOk(c)'
      BY <1>1, CopiesOkEach
    <2>2. CopyOk(c) /\ c.read \in AllUnits /\ c.write \in AllUnits /\ c.o # o
      BY <1>0, <1>2, CopiesOkEach DEF IndInv, WorkTyped
    <2>3. alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
      BY <1>6, <1>c, <2>2
    <2>4. c.write \notin t.units
      BY <2>2, <1>2 DEF HostHeld
    <2>5. c.o \in Owners => ostate'[c.o] = ostate[c.o] /\ table'[c.o] = table[c.o]
      BY <2>2, <1>7, <1>b
    <2>6. c.o \in Owners => ((\E y \in tasks' : y.kind = "lend" /\ y.o = c.o)
                               <=> (\E y \in tasks : y.kind = "lend" /\ y.o = c.o))
      BY <1>8, <2>2
    <2>7. \A u : (\A y \in tasks : u \notin y.units) => \A y \in tasks' : u \notin y.units
      BY <1>8, <1>3
    <2>8. ~c.fill => \A q \in Owners, p \in Positions : table'[q][p].u # c.write
      BY <2>2, <1>b DEF CopyOk
    <2> QED
      <3>1. CASE c.kind \in {"clone", "load", "swap"}
        BY <3>1, <1>1, <1>7, <1>8, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8 DEF CopyOk, Live, Mem
      <3>2. CASE c.kind \in {"store", "save", "restore"}
        BY <3>2, <1>1, <1>7, <1>8, <2>2, <2>3, <2>5, <2>8 DEF CopyOk, Live, Mem
      <3> QED
        BY <3>1, <3>2, <2>2 DEF CopyOk
  <1>15. TasksOk'
    <2>1. SUFFICES ASSUME NEW y \in tasks' PROVE TaskOk(y)'
      BY TasksOkEach
    <2>2. CASE y = b
      <3>1. /\ y.kind = "borrow" /\ y.held /\ y.h = NONE /\ y.p = NONE /\ y.o = o /\ y.to = e
            /\ y.units = t.units /\ y.places = t.places /\ y.writes = {}
        BY <2>2, <1>3
      <3>2. \A u \in t.units :
              /\ u \in HostUnits /\ alloc'[u] = o /\ valid'[u] # {}
              /\ \A d \in deferred' : u \notin d.units
              /\ \A c \in copies' : c.read # u /\ c.write # u
        <4>1. \A u \in t.units :
                /\ u \in HostUnits /\ alloc[u] = o /\ valid[u] # {}
                /\ \A d \in deferred : u \notin d.units
                /\ \A c \in copies : c.read # u /\ c.write # u
          BY <1>2 DEF HostHeld
        <4>2. \A u \in t.units : u # s /\ u \in AllUnits
          BY <4>1, Sizes DEF AllUnits
        <4> QED
          BY <4>1, <4>2, <1>6, <1>1
      <3>3. HostHeld(y)'
        <4>1. /\ t.places \subseteq Positions \X HostUnits
              /\ t.units = {x[2] : x \in t.places}
              /\ \A x1, x2 \in t.places : (x1[1] = x2[1] \/ x1[2] = x2[2]) => x1 = x2
          BY <1>2 DEF HostHeld
        <4>2. /\ y.places \subseteq Positions \X HostUnits
              /\ y.units = {x[2] : x \in y.places}
              /\ \A x1, x2 \in y.places : (x1[1] = x2[1] \/ x1[2] = x2[2]) => x1 = x2
          BY <4>1, <3>1
        <4>3. \A u \in y.units :
                /\ alloc'[u] = y.o /\ valid'[u] # {}
                /\ \A d \in deferred' : u \notin d.units
                /\ \A c \in copies' : c.read # u /\ c.write # u
          <5> SUFFICES ASSUME NEW u \in y.units
                       PROVE  /\ alloc'[u] = y.o /\ valid'[u] # {}
                              /\ \A d \in deferred' : u \notin d.units
                              /\ \A c \in copies' : c.read # u /\ c.write # u
            OBVIOUS
          <5>1. u \in t.units /\ y.o = o
            BY <3>1
          <5> QED
            BY <5>1, <3>2
        <4> QED
          BY <4>2, <4>3 DEF HostHeld
      <3>4. \A u \in Reads(y) :
              /\ alloc'[u] \in Owners \cup {"shared"}
              /\ valid'[u] # {}
              /\ u \in HostUnits => alloc'[u] \in Owners
        <4>1. Reads(y) = y.units \ y.writes
          BY <3>1 DEF Reads
        <4> QED
          BY <4>1, <3>1, <3>2
      <3>5. \A x \in tasks' : (x.kind = "borrow" /\ x.to # NONE /\ x.o = o) => x = y
        BY <2>2, <1>2, <1>8
      <3>6. /\ ostate'[o] = "gone" /\ e \notin lost' /\ e # NONE /\ y.units \subseteq Units \cup HostUnits
        BY <1>1, <1>2, <1>7, <3>1, Sizes
      <3> QED
        BY <3>1, <3>3, <3>4, <3>5, <3>6 DEF TaskOk, Live
    <2>3. CASE y # b
      <3>1. y \in tasks /\ y # t /\ TaskOk(y)
        BY <2>3, <1>8, TaskFacts
      <3>2. \A u \in y.units \cup {y.h} : u # NONE => alloc'[u] = alloc[u]
        <4>1. y.units \subseteq AllUnits /\ y.h \in HostUnits \cup {NONE}
          BY <3>1, TaskFacts
        <4>2. \A u \in y.units \cup {y.h} : u # s
          BY <3>1, <1>a
        <4> QED
          BY <4>1, <4>2, <1>6 DEF AllUnits
      <3>3. y.kind = "lend" =>
              /\ ostate'[y.o] = "live"
              /\ \A x \in tasks' : (x.kind = "lend" /\ x.o = y.o) => x = y
              /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = y.o
              /\ ~Importing(y.o)'
              /\ \A x \in y.places : table'[y.o][x[1]] = Empty
        <4> SUFFICES ASSUME y.kind = "lend"
                     PROVE  /\ ostate'[y.o] = "live"
                            /\ \A x \in tasks' : (x.kind = "lend" /\ x.o = y.o) => x = y
                            /\ ~\E d \in deferred' : d.kind = "lend" /\ d.o = y.o
                            /\ ~Importing(y.o)'
                            /\ \A x \in y.places : table'[y.o][x[1]] = Empty
          OBVIOUS
        <4>1. /\ y.o # o /\ y.o \in Owners
              /\ ostate[y.o] = "live"
              /\ \A x \in tasks : (x.kind = "lend" /\ x.o = y.o) => x = y
              /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = y.o
              /\ ~Importing(y.o)
              /\ \A x \in y.places : table[y.o][x[1]] = Empty /\ x[1] \in Positions
          <5>1. y.places \subseteq Positions \X HostUnits
            BY <3>1 DEF TaskOk, HostHeld
          <5> QED
            BY <5>1, <3>1, <1>2 DEF TaskOk, Live
        <4> QED
          BY <4>1, <1>1, <1>3, <1>b, <1>7, <1>8 DEF Importing
      <3>4. /\ (y.kind = "borrow" /\ y.to = NONE /\ ostate'[y.o] = "live") =>
                 \E x \in tasks' : x.kind = "lend" /\ x.o = y.o
            /\ (y.kind = "borrow" /\ y.to # NONE) =>
                 /\ ostate'[y.o] # "live"
                 /\ y.to \notin lost'
                 /\ \A x \in tasks' : (x.kind = "borrow" /\ x.to # NONE /\ x.o = y.o) => x = y
        <4>1. /\ (y.kind = "borrow" /\ y.to = NONE /\ ostate[y.o] = "live") =>
                   \E x \in tasks : x.kind = "lend" /\ x.o = y.o
              /\ (y.kind = "borrow" /\ y.to # NONE) =>
                   /\ ostate[y.o] # "live"
                   /\ y.to \notin lost
                   /\ \A x \in tasks : (x.kind = "borrow" /\ x.to # NONE /\ x.o = y.o) => x = y
              /\ y.kind = "borrow" => y.o # o /\ y.o \in Owners
          BY <3>1, <1>2 DEF TaskOk, Live
        <4> QED
          BY <4>1, <1>1, <1>3, <1>7, <1>8
      <3>5. /\ y.kind = "prefetch" => \A x \in tasks' : (x.kind = "prefetch" /\ x.h = y.h) => x = y
            /\ (y.kind = "lend" \/ (y.kind = "borrow" /\ y.to # NONE)) =>
                 \A u \in y.units :
                   /\ \A d \in deferred' : u \notin d.units
                   /\ \A c \in copies' : c.read # u /\ c.write # u
            /\ \A u \in y.units : valid[u] # {} => valid'[u] # {}
            /\ y.o \in Owners /\ ostate[y.o] # "new" => ostate'[y.o] # "new"
            /\ y.kind = "put" => hcache'[y.k] = hcache[y.k] /\ vis'[y.k] = vis[y.k]
        <4>1. y.kind = "prefetch" => \A x \in tasks : (x.kind = "prefetch" /\ x.h = y.h) => x = y
          BY <3>1 DEF TaskOk
        <4>2. (y.kind = "lend" \/ (y.kind = "borrow" /\ y.to # NONE)) => HostHeld(y)
          BY <3>1 DEF TaskOk
        <4> QED
          BY <4>1, <4>2, <1>1, <1>3, <1>7, <1>8 DEF HostHeld
      <3>6. y.kind = "import" =>
              /\ \A u \in y.writes :
                   /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                   /\ \A k \in Keys : cache'[k] # u
                   /\ \A d \in deferred' : u \notin d.units
                   /\ \A c \in copies' : c.read # u /\ c.write # u
                   /\ \A x \in tasks' : x # y => u \notin x.units
              /\ \A x \in tasks' : (x.kind = "import" /\ x.o = y.o) => x = y
              /\ ~Lending(y.o)'
              /\ ostate'[y.o] = "live" =>
                   \A x \in y.places : table'[y.o][x[1]] = Empty /\ ~CopyFor(y.o, x[1])'
        <4> SUFFICES ASSUME y.kind = "import"
                     PROVE  /\ \A u \in y.writes :
                                 /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                                 /\ \A k \in Keys : cache'[k] # u
                                 /\ \A d \in deferred' : u \notin d.units
                                 /\ \A c \in copies' : c.read # u /\ c.write # u
                                 /\ \A x \in tasks' : x # y => u \notin x.units
                            /\ \A x \in tasks' : (x.kind = "import" /\ x.o = y.o) => x = y
                            /\ ~Lending(y.o)'
                            /\ ostate'[y.o] = "live" =>
                                 \A x \in y.places : table'[y.o][x[1]] = Empty /\ ~CopyFor(y.o, x[1])'
          OBVIOUS
        <4>1. /\ \A u \in y.writes :
                   /\ \A q \in Owners, p \in Positions : table[q][p].u # u
                   /\ \A k \in Keys : cache[k] # u
                   /\ \A d \in deferred : u \notin d.units
                   /\ \A c \in copies : c.read # u /\ c.write # u
                   /\ \A x \in tasks : x # y => u \notin x.units
              /\ \A x \in tasks : (x.kind = "import" /\ x.o = y.o) => x = y
              /\ ~Lending(y.o)
              /\ ostate[y.o] = "live" =>
                   \A x \in y.places : table[y.o][x[1]] = Empty /\ ~CopyFor(y.o, x[1])
              /\ y.places \subseteq Positions \X Units /\ y.o \in Owners
          <5>1. y.places \subseteq Positions \X Units
            BY <3>1, <1>0 DEF WorkTyped
          <5> QED
            BY <5>1, <3>1 DEF TaskOk, Live
        <4>2. \A u \in y.writes : u \notin b.units
          BY <4>1, <3>1, <1>2, <1>3
        <4>3. \A q, p : CopyFor(q, p)' = CopyFor(q, p)
          BY <1>1 DEF CopyFor
        <4> QED
          BY <4>1, <4>2, <4>3, <1>1, <1>b, <1>7, <1>8
      <3>7. y.kind = "lost" =>
              \A u \in y.writes :
                /\ \A q \in Owners, p \in Positions : table'[q][p].u # u
                /\ \A k \in Keys : cache'[k] # u
                /\ \A d \in deferred' : u \notin d.units
                /\ \A c \in copies' : c.read # u /\ c.write # u
                /\ \A x \in tasks' : x # y => u \notin x.units
        <4>1. y.kind = "lost" => OrphanOk(y)
          BY <3>1 DEF TaskOk
        <4>2. y.kind = "lost" => \A u \in y.writes : u \notin b.units
          BY <4>1, <3>1, <1>2, <1>3 DEF OrphanOk
        <4> QED
          BY <4>1, <4>2, <1>1, <1>b, <1>8 DEF OrphanOk
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <3>7, TaskKeep
    <2> QED
      BY <2>2, <2>3
  <1>16. LendingUnmapped' /\ LostOk' /\ RequestsOk' /\ NoBad'
    <2>1. LendingUnmapped'
      BY <1>1, <1>8 DEF IndInv, LendingUnmapped
    <2> QED
      BY <1>1, <2>1, LostOkFrame, RequestsOkFrame, NoBadFrame DEF IndInv
  (* No executor's table names the owner, nor a host block, which is all    *)
  (* the borrow reads.                                                       *)
  <1>17. TablesMapped' /\ HandoffOk'
    <2>0. \A q \in Owners, r \in Rows : \A u \in t.units : ~HoldsAt(q, r, u)
      <3>1. \A q \in Owners : oslot[q] \in Slots \cup {NONE}
        BY <1>0 DEF OwnerTyped
      <3>2. \A q \in Owners, p \in Positions : table[q][p].u \in Units \cup {NONE}
        BY <1>0 DEF OwnerTyped, Empty, Private, Shared
      <3> QED
        BY <3>1, <3>2, <1>2, Sizes DEF HoldsAt, Rows
    <2>1. \A q \in Owners, r \in Rows : \A u : HoldsAt(q, r, u)' = HoldsAt(q, r, u) \/ q = o
      BY <1>b DEF HoldsAt
    <2>2. \A u : (\E x \in tasks' : x.kind = "replicate" /\ u \in x.units)
                   <=> (\E x \in tasks : x.kind = "replicate" /\ u \in x.units)
      BY <1>8, <1>3 DEF Crossings
    <2>3. TablesMapped'
      <3> SUFFICES ASSUME NEW g \in Groups, NEW q \in Owners, NEW r \in Rows, dbt[g][q][r].u # NONE
                   PROVE  (/\ Live(q)
                           /\ ogroup[q] = g \/ ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w)
                           /\ HoldsAt(q, r, dbt[g][q][r].u)
                           /\ (r \in Positions /\ dbt[g][q][r].w) =>
                                /\ table[q][r].k = "private"
                                /\ ~\E d \in deferred :
                                      d.kind \in {"commit", "replicate"} /\ dbt[g][q][r].u \in d.units
                                /\ ~\E x \in tasks :
                                      x.kind = "replicate" /\ dbt[g][q][r].u \in x.units
                                /\ ~\E x \in tasks : dbt[g][q][r].u \in Reads(x))'
        BY <1>1 DEF TablesMapped
      <3>1. /\ Live(q)
            /\ ogroup[q] = g \/ ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w)
            /\ HoldsAt(q, r, dbt[g][q][r].u)
            /\ (r \in Positions /\ dbt[g][q][r].w) =>
                 /\ table[q][r].k = "private"
                 /\ ~\E d \in deferred :
                       d.kind \in {"commit", "replicate"} /\ dbt[g][q][r].u \in d.units
                 /\ ~\E x \in tasks : x.kind = "replicate" /\ dbt[g][q][r].u \in x.units
                 /\ ~\E x \in tasks : dbt[g][q][r].u \in Reads(x)
        BY DEF IndInv, TablesMapped
      <3>2. q # o /\ dbt[g][q][r].u \notin t.units
        BY <3>1, <2>0, <1>2
      <3>3. /\ Live(q)' /\ ogroup'[q] = ogroup[q] /\ HoldsAt(q, r, dbt[g][q][r].u)'
            /\ table'[q] = table[q] /\ dbt' = dbt /\ deferred' = deferred /\ valid' = valid
        BY <3>1, <3>2, <1>1, <1>7, <1>b DEF Live, HoldsAt
      <3>4. ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w) =>
              ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w)'
        BY <3>3 DEF ReaderRow, ReadersOf, Mem
      <3>5. (r \in Positions /\ dbt[g][q][r].w) => ~\E x \in tasks' : dbt[g][q][r].u \in Reads(x)
        BY <3>1, <3>2, <1>3, <1>8 DEF Reads
      <3> QED
        BY <3>1, <3>3, <3>4, <3>5, <2>2
    <2>4. HandoffOk'
      <3> SUFFICES ASSUME NEW h \in handoff
                   PROVE  (/\ h.o \in Owners /\ h.g \in Groups /\ GroupEpoch[h.g] = OwnerEpoch[h.o]
                           /\ (~\E r \in requests : Names(r, h)) =>
                                /\ Live(h.o)
                                /\ ogroup[h.o] = h.g \/ ReaderRow(h.g, h.o, h.p, h.u, h.w)
                                /\ HoldsAt(h.o, h.p, h.u)
                                /\ (h.p \in Positions /\ h.w) =>
                                     /\ table[h.o][h.p].k = "private"
                                     /\ ~\E d \in deferred :
                                           d.kind \in {"commit", "replicate"} /\ h.u \in d.units
                                     /\ ~\E x \in tasks :
                                           x.kind = "replicate" /\ h.u \in x.units
                                     /\ ~\E x \in tasks : h.u \in Reads(x))'
        BY <1>1 DEF HandoffOk
      <3>1. /\ h.o \in Owners /\ h.g \in Groups /\ GroupEpoch[h.g] = OwnerEpoch[h.o]
            /\ (~\E r \in requests : Names(r, h)) =>
                 /\ Live(h.o)
                 /\ ogroup[h.o] = h.g \/ ReaderRow(h.g, h.o, h.p, h.u, h.w)
                 /\ HoldsAt(h.o, h.p, h.u)
                 /\ (h.p \in Positions /\ h.w) =>
                      /\ table[h.o][h.p].k = "private"
                      /\ ~\E d \in deferred : d.kind \in {"commit", "replicate"} /\ h.u \in d.units
                      /\ ~\E x \in tasks : x.kind = "replicate" /\ h.u \in x.units
                      /\ ~\E x \in tasks : h.u \in Reads(x)
        BY DEF IndInv, HandoffOk
      <3>2. h.o # o /\ h.p \in Rows
        BY <1>2, RequestTypes DEF RequestTyped
      <3>3. (~\E r \in requests : Names(r, h)) => h.u \notin t.units
        BY <3>1, <3>2, <2>0
      <3>4. /\ Live(h.o)' = Live(h.o) /\ ogroup'[h.o] = ogroup[h.o]
            /\ HoldsAt(h.o, h.p, h.u)' = HoldsAt(h.o, h.p, h.u)
            /\ table'[h.o] = table[h.o] /\ handoff' = handoff /\ requests' = requests
            /\ deferred' = deferred /\ valid' = valid
        BY <3>1, <3>2, <1>1, <1>7, <1>b DEF Live, HoldsAt
      <3>5. ReaderRow(h.g, h.o, h.p, h.u, h.w) => ReaderRow(h.g, h.o, h.p, h.u, h.w)'
        BY <3>4 DEF ReaderRow, ReadersOf, Mem
      <3>6. ((~\E r \in requests : Names(r, h)) /\ h.p \in Positions /\ h.w) =>
              ~\E x \in tasks' : h.u \in Reads(x)
        BY <3>1, <3>3, <1>8
      <3> QED
        BY <3>1, <3>4, <3>5, <3>6, <2>2 DEF Names
    <2> QED
      BY <2>3, <2>4
  <1>18. BatchesOk'
    <2>1. SUFFICES ASSUME NEW c \in inflight PROVE BatchOk(c)'
      BY <1>1, BatchesOkEach
    <2>2. BatchOk(c)
      BY BatchesOkEach DEF IndInv
    <2>3. \A x \in c.reads : x[2] # s /\ alloc'[x[2]] = alloc[x[2]] /\ x[2] \notin free'
      <3> SUFFICES ASSUME NEW x \in c.reads PROVE x[2] # s /\ alloc'[x[2]] = alloc[x[2]] /\ x[2] \notin free'
        OBVIOUS
      <3>1. x[1] \in Owners /\ x[2] \notin free /\ alloc[x[2]] \in {x[1], "shared"} /\ Covered(c, x[1], x[2])
            /\ x[2] \in AllUnits
        BY <2>2, <1>0 DEF BatchOk, RequestTyped
      <3>2. x[2] # s
        <4> SUFFICES ASSUME x[2] = s PROVE FALSE
          OBVIOUS
        <4>1. x[1] = o
          BY <3>1, <1>2, Sizes
        <4>2. \E d \in deferred : d.kind = "release" /\ s \in d.units
          BY <3>1, <4>1, <1>2 DEF Covered
        <4> QED
          BY <4>2, <1>c
      <3> QED
        BY <3>1, <3>2, <1>5, <1>6
    <2>4. \A q \in Owners : \A u : Covered(c, q, u)' = Covered(c, q, u)
      <3>1. \A u : Covered(c, o, u)' = Covered(c, o, u)
        <4>1. ~Live(o)' /\ (\E x \in tasks : x.kind = "lend" /\ x.o = o)
          BY <1>7, <1>2 DEF Live
        <4> QED
          BY <4>1, <1>1 DEF Covered
      <3>2. \A q \in Owners : \A u : q # o => Covered(c, q, u)' = Covered(c, q, u)
        <4> SUFFICES ASSUME NEW q \in Owners, NEW u, q # o PROVE Covered(c, q, u)' = Covered(c, q, u)
          OBVIOUS
        <4>1. /\ Live(q)' = Live(q) /\ ogroup'[q] = ogroup[q]
              /\ \A r \in Rows : HoldsAt(q, r, u)' = HoldsAt(q, r, u)
              /\ ((\E x \in tasks' : x.kind = "lend" /\ x.o = q)
                    <=> (\E x \in tasks : x.kind = "lend" /\ x.o = q))
          BY <1>1, <1>3, <1>7, <1>8, <1>b DEF Live, HoldsAt
        <4> QED
          BY <4>1, <1>1 DEF Covered, Live, ReadersOf
      <3> QED
        BY <3>1, <3>2
    <2>5. \A x \in c.writes : x \in c.reads
      BY <2>2 DEF BatchOk
    <2>6. \A x \in c.writes, r \in requests, p \in Positions :
            (FreezesRow(r, x[1], p) /\ table'[x[1]][p].u = x[2]) => table[x[1]][p].u = x[2]
      BY <1>b, <2>2, RequestTypes DEF BatchOk, RequestTyped
    <2> QED
      BY <1>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF BatchOk, Mem
  <1>19. CrossingsOk'
    <2>1. \A d \in deferred : CrossWaitOk(d)'
      <3> SUFFICES ASSUME NEW d \in deferred, d.kind = "replicate" PROVE CrossWaitOk(d)'
        BY DEF CrossWaitOk
      <3>1. CrossWaitOk(d) /\ d.o # o /\ d.o \in Owners
        BY <1>2, CrossingsOkEach DEF IndInv, CrossWaitOk
      <3>2. \A u \in d.units : alloc'[u] = alloc[u]
        BY <3>1, <1>6, <1>c, <1>0 DEF WorkTyped
      <3>3. ostate'[d.o] = ostate[d.o] /\ (Lending(d.o)' => Lending(d.o))
        BY <3>1, <1>7, <1>8
      <3> QED
        BY <1>1, <3>1, <3>2, <3>3 DEF CrossWaitOk, ReadersOf, MadeBy
    <2>2. \A x \in tasks' : CrossTaskOk(x)'
      <3> SUFFICES ASSUME NEW x \in tasks', x.kind = "replicate" PROVE CrossTaskOk(x)'
        BY DEF CrossTaskOk
      <3>1. x \in tasks /\ CrossTaskOk(x) /\ x.o # o /\ x.o \in Owners
        BY <1>8, <1>2, CrossingsOkEach DEF IndInv, CrossTaskOk
      <3>2. \A u \in x.writes : alloc'[u] = alloc[u]
        <4>1. x.writes \subseteq Units
          BY <3>1 DEF CrossTaskOk
        <4> QED
          BY <4>1, <1>6, Sizes DEF AllUnits
      <3>3. ostate'[x.o] = ostate[x.o] /\ (Lending(x.o)' => Lending(x.o))
        BY <3>1, <1>7, <1>8
      <3>4. \A z \in tasks' : z.kind = "replicate" => z \in tasks
        BY <1>8
      <3> QED
        BY <1>1, <3>1, <3>2, <3>3, <3>4 DEF CrossTaskOk, ReadersOf, Mem
    <2> QED
      BY <1>1, <2>1, <2>2, CrossingsOkEach
  <1>20. TrialVisibility'
    <2>1. \A y \in tasks' : y.kind \in {"put", "replicate"} => y \in tasks
      BY <1>8
    <2>2. \A q \in Owners, p \in Positions : table'[q][p] = table[q][p]
      BY <1>b
    <2> QED
      BY <1>1, <2>1, <2>2 DEF IndInv, TrialVisibility, MadeBy
  <1>21. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
    <2>1. CopiesPlaced' /\ CrossingsPlaced'
      BY <1>1, <1>8, CopiesPlacedFrame, CrossingsPlacedFrame DEF IndInv
    (* The borrow reads host blocks, which no batch in flight addresses.    *)
    <2>2. ImportsPlaced'
      <3> SUFFICES ASSUME NEW y \in tasks' PROVE ImportPlaced(y)'
        BY PlacedEach
      <3>1. CASE y = b
        <4>1. \A c \in inflight : \A x \in c.writes : x[2] \notin HostUnits
          <5> SUFFICES ASSUME NEW c \in inflight, NEW x \in c.writes PROVE x[2] \notin HostUnits
            OBVIOUS
          <5>1. x \in c.reads
            BY DEF IndInv, BatchesOk
          <5> QED
            BY <5>1 DEF IndInv, BatchesOk
        <4>2. y.units \ y.writes \subseteq HostUnits
          BY <3>1, <1>3, <1>2
        <4> QED
          BY <4>1, <4>2, <1>1 DEF ImportPlaced
      <3>2. CASE y # b
        BY <3>2, <1>1, <1>8, PlacedEach DEF IndInv, ImportPlaced
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21
       DEF IndInv

-----------------------------------------------------------------------------
(* TransferImport                                                          *)

(* The host blocks TransferImport reads at positions qs from borrow b.     *)
BorrowUnits(b, qs) == {HostBlock(b, q) : q \in qs}

LEMMA TransferImport_Effect ==
  ASSUME NEW o \in Owners, NEW ps \in SUBSET Positions, NEW l \in Owners, TransferImport(o, ps, l)
  PROVE  /\ ostate[o] = "live"
         /\ ~Moving(o)
         /\ \A p \in ps : table[o][p] = Empty /\ ~CopyFor(o, p)
         /\ \E b \in tasks :
              /\ b.kind = "borrow" /\ b.o = l /\ b.to = OwnerEpoch[o]
              /\ \A q \in LentPositions(o, l, ps) : HostAt(b, q)
              /\ \E w \in [ps -> RegionUnits(o)] :
                   /\ Takes(o, ps, w)
                   /\ tasks' = tasks \cup {ImportTask(o, ps, BorrowUnits(b, LentPositions(o, l, ps)), w)}
         /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, trial,
                        member, valid, vis, dbt, launched, inflight, handoff, requests>>
  BY DEF TransferImport, Takes, Taken, BorrowUnits, LentPositions, ImportTask, plane, On, AllRules

(* The host blocks a transfer's borrow holds are blocks an import reads.   *)
LEMMA TransferImport_Reads ==
  ASSUME IndInv, NEW b \in tasks, b.kind = "borrow", NEW o \in Owners, b.to = OwnerEpoch[o],
         NEW ps, \A p \in ps : HostAt(b, p)
  PROVE  ReadsOk(BorrowUnits(b, ps))
  <1>1. /\ TaskOk(b) /\ b.held /\ b.to # NONE /\ HostHeld(b) /\ b.o \in Owners
    <2>1. TaskOk(b) /\ b.held
      BY TaskFacts DEF TaskOk
    <2>2. b.to # NONE
      BY Sizes
    <2> QED
      BY <2>1, <2>2 DEF TaskOk
  <1>2. \A p \in ps : HostBlock(b, p) \in b.units
    <2> SUFFICES ASSUME NEW p \in ps PROVE HostBlock(b, p) \in b.units
      OBVIOUS
    <2>1. PICK x \in b.places : x[1] = p
      BY DEF HostAt
    <2>2. (CHOOSE y \in b.places : y[1] = p) \in b.places
      BY <2>1
    <2> QED
      BY <2>2, <1>1 DEF HostBlock, HostHeld
  <1>3. \A p \in ps : ReadsOk({HostBlock(b, p)})
    BY <1>1, <1>2, HostReadsOk
  <1> QED
    BY <1>3 DEF ReadsOk, BorrowUnits

LEMMA TransferImport_Inv ==
  ASSUME IndInv, NEW o \in Owners, NEW ps \in SUBSET Positions, NEW l \in Owners,
         TransferImport(o, ps, l), UNCHANGED rare
  PROVE  IndInv'
  <1>1. PICK b \in tasks :
          /\ b.kind = "borrow" /\ b.o = l /\ b.to = OwnerEpoch[o]
          /\ \A q \in LentPositions(o, l, ps) : HostAt(b, q)
          /\ \E w \in [ps -> RegionUnits(o)] :
               /\ Takes(o, ps, w)
               /\ tasks' = tasks \cup {ImportTask(o, ps, BorrowUnits(b, LentPositions(o, l, ps)), w)}
    BY TransferImport_Effect
  <1>2. ReadsOk(BorrowUnits(b, LentPositions(o, l, ps)))
    BY <1>1, TransferImport_Reads
  <1>3. PICK w \in [ps -> RegionUnits(o)] :
          ImportStarts(o, ps, BorrowUnits(b, LentPositions(o, l, ps)), w)
    BY <1>1, <1>2, TransferImport_Effect DEF ImportStarts
  <1> QED
    BY <1>3, ImportStart_Inv

-----------------------------------------------------------------------------

THEOREM Step15 ==
    IndInv /\ (/\ \/ \E o \in Owners, e \in Epochs : Transfer(o, e)
                  \/ \E o, l \in Owners, ps \in SUBSET Positions : TransferImport(o, ps, l)
               /\ UNCHANGED rare)
    => IndInv'
  BY Transfer_Inv, TransferImport_Inv

=============================================================================
