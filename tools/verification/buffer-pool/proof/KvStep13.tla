------------------------------- MODULE KvStep13 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for SwapOut: the standing lend of owner o, *)
(* which nothing reads and no swap of which runs, takes one free host unit *)
(* per position its table names, allocated to o, and one swap copy per    *)
(* such position, numbered ncopy + 1 to n, reading the position's device   *)
(* block and writing its host unit. Nothing else changes: the table keeps  *)
(* naming the device blocks until each copy lands (FinishDue), so every    *)
(* holder but the new copies is as it was, and the new host units were     *)
(* free, which no holder, no batch and no task reads.                      *)
(***************************************************************************)
EXTENDS KvInductive, KvProof, KvFrame, TLAPS

USE Sizes, Design DEF On, AllRules

-----------------------------------------------------------------------------
(* The values SwapOut(o) computes for the host units w and the copy        *)
(* numbers id it chooses.                                                  *)

SwapPositions(o) == {p \in Positions : table[o][p] # Empty}
SwapCopy(o, p, w, id) ==
    [Copy("swap", o, p, NONE, ogroup[o], table[o][p].u, w[p]) EXCEPT !.id = id[p]]
SwapCopies(o, w, id) == {SwapCopy(o, p, w, id) : p \in SwapPositions(o)}
SwapTaken(o, w) == {w[p] : p \in SwapPositions(o)}

(* The step SwapOut(o) takes with the host units w and the numbers id,     *)
(* the copies ending at number n.                                          *)
SwapStarts(o, n, w, id) ==
    /\ Standing(o) /\ ~LendRead(o) /\ ~Swapping(o)
    /\ GroupParts[ogroup[o]] # {}
    /\ SwapPositions(o) # {}
    /\ n \in (ncopy + 1) .. MaxCopies
    /\ w \in [SwapPositions(o) -> HostUnits]
    /\ id \in [SwapPositions(o) -> (ncopy + 1) .. n]
    /\ \A p, q \in SwapPositions(o) : p # q => w[p] # w[q] /\ id[p] # id[q]
    /\ \A i \in (ncopy + 1) .. n : \E p \in SwapPositions(o) : id[p] = i
    /\ SwapTaken(o, w) \subseteq free
    /\ free' = free \ SwapTaken(o, w)
    /\ alloc' = [u \in AllUnits |-> IF u \in SwapTaken(o, w) THEN o ELSE alloc[u]]
    /\ sharedKey' = [u \in AllUnits |-> IF u \in SwapTaken(o, w) THEN NONE ELSE sharedKey[u]]
    /\ copies' = copies \cup SwapCopies(o, w, id)
    /\ ncopy' = n
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, tasks, trial, member,
                   valid, vis, dbt, launched, inflight, handoff, requests, remote, lost, bad>>

LEMMA SwapOut_Effect ==
  ASSUME NEW o \in Owners, SwapOut(o), UNCHANGED rare
  PROVE  \E n, w, id : SwapStarts(o, n, w, id)
  BY DEF SwapOut, SwapStarts, SwapPositions, SwapCopy, SwapCopies, SwapTaken, plane, rare

LEMMA SwapCopyFields ==
  ASSUME NEW o, NEW p, NEW w, NEW id
  PROVE  SwapCopy(o, p, w, id) =
           [id |-> id[p], kind |-> "swap", o |-> o, p |-> p, k |-> NONE, g |-> ogroup[o],
            read |-> table[o][p].u, write |-> w[p], fill |-> FALSE,
            parts |-> {}, seq |-> 0, done |-> FALSE, stopped |-> FALSE]
  BY DEF SwapCopy, Copy

-----------------------------------------------------------------------------
(* What IndInv says of the lent owner, its positions and the units taken.  *)

LEMMA SwapFacts ==
  ASSUME IndInv, NEW o \in Owners, NEW n, NEW w, NEW id, SwapStarts(o, n, w, id)
  PROVE  /\ Live(o) /\ Lending(o) /\ ~Importing(o)
         /\ ogroup[o] \in Groups /\ GroupEpoch[ogroup[o]] = OwnerEpoch[o]
         /\ OwnerEpoch[o] \notin lost
         /\ \A c \in copies : c.o = o => c.kind = "swap"
         /\ \A c \in copies : c.kind # "swap" \/ c.o # o
         /\ \A p \in SwapPositions(o) :
              /\ p \in Positions
              /\ table[o][p] \in {Private(table[o][p].u), Shared(table[o][p].u)}
              /\ table[o][p].u \in Units
              /\ alloc[table[o][p].u] \in {o, "shared"}
              /\ LiesIn(table[o][p].u, ogroup[o]) \in valid[table[o][p].u]
         /\ \A p \in SwapPositions(o) :
              /\ w[p] \in HostUnits /\ w[p] \in free /\ w[p] \in member
              /\ alloc[w[p]] = NONE /\ sharedKey[w[p]] = NONE /\ ~Held(w[p])
         /\ ncopy \in Nat /\ n \in Nat /\ n \in 0 .. MaxCopies /\ ncopy < n
         /\ \A c \in copies : c.id \in 1 .. ncopy
  <1>1. PICK t \in tasks : t.kind = "lend" /\ t.o = o
    BY DEF SwapStarts, Standing
  <1>2. Live(o) /\ ~Importing(o)
    BY <1>1, TasksOkEach DEF IndInv, TaskOk
  <1>3. Lending(o)
    BY <1>1 DEF Lending
  <1>4. ogroup[o] \in Groups /\ GroupEpoch[ogroup[o]] = OwnerEpoch[o] /\ OwnerEpoch[o] \notin lost
    BY <1>2 DEF IndInv, OwnersOk
  <1>5. \A c \in copies : c.o = o => c.kind = "swap"
    <2> SUFFICES ASSUME NEW c \in copies, c.o = o, c.kind # "swap" PROVE FALSE
      OBVIOUS
    <2>1. CopyOk(c)
      BY CopiesOkEach DEF IndInv
    <2> QED
      BY <2>1, <1>2, <1>3 DEF CopyOk
  <1>6. \A c \in copies : c.kind # "swap" \/ c.o # o
    BY DEF SwapStarts, Swapping
  <1>7. ASSUME NEW p \in SwapPositions(o)
        PROVE  /\ p \in Positions
               /\ table[o][p] \in {Private(table[o][p].u), Shared(table[o][p].u)}
               /\ table[o][p].u \in Units
               /\ alloc[table[o][p].u] \in {o, "shared"}
               /\ LiesIn(table[o][p].u, ogroup[o]) \in valid[table[o][p].u]
    <2>1. p \in Positions /\ table[o][p] # Empty
      BY DEF SwapPositions
    <2>2. \/ table[o][p] = Private(table[o][p].u) /\ table[o][p].u \in Units
          \/ table[o][p] = Shared(table[o][p].u) /\ table[o][p].u \in Units
      BY <2>1, OwnerTypes DEF OwnerTyped
    <2>3. /\ table[o][p].k = "private" => alloc[table[o][p].u] = o
          /\ table[o][p].k = "shared" => alloc[table[o][p].u] = "shared"
          /\ table[o][p].u # NONE => LiesIn(table[o][p].u, ogroup[o]) \in valid[table[o][p].u]
      BY <2>1 DEF IndInv, Tables
    <2> QED
      BY <2>1, <2>2, <2>3 DEF Private, Shared
  <1>8. ASSUME NEW p \in SwapPositions(o)
        PROVE  /\ w[p] \in HostUnits /\ w[p] \in free /\ w[p] \in member
               /\ alloc[w[p]] = NONE /\ sharedKey[w[p]] = NONE /\ ~Held(w[p])
    <2>1. w[p] \in HostUnits /\ w[p] \in free
      BY DEF SwapStarts, SwapTaken
    <2> QED
      BY <2>1 DEF IndInv, FreeClean, Regions
  <1>9. ncopy \in Nat /\ n \in Nat /\ n \in 0 .. MaxCopies /\ ncopy < n
    <2>1. ncopy \in 0 .. MaxCopies
      BY TypeFacts DEF TypeOK
    <2> QED
      BY <2>1 DEF SwapStarts
  <1>10. \A c \in copies : c.id \in 1 .. ncopy
    BY DEF IndInv, CopiesOk
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10

-----------------------------------------------------------------------------

LEMMA SwapOut_Inv ==
  ASSUME IndInv, NEW o \in Owners, SwapOut(o), UNCHANGED rare
  PROVE  IndInv'
  <1>0. /\ UnitTyped /\ OwnerTyped /\ PlaneTyped /\ WorkTyped /\ RequestTyped
    BY UnitTypes, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes
  <1>1. PICK n, w, id : SwapStarts(o, n, w, id)
    BY SwapOut_Effect
  <1> DEFINE PS == SwapPositions(o)
             W == SwapTaken(o, w)
             NC == SwapCopies(o, w, id)
             C(p) == SwapCopy(o, p, w, id)
  <1>2. /\ Live(o) /\ Lending(o) /\ ~Importing(o)
        /\ ogroup[o] \in Groups /\ GroupEpoch[ogroup[o]] = OwnerEpoch[o]
        /\ OwnerEpoch[o] \notin lost
        /\ \A c \in copies : c.o = o => c.kind = "swap"
        /\ \A c \in copies : c.kind # "swap" \/ c.o # o
        /\ \A p \in PS :
             /\ p \in Positions
             /\ table[o][p] \in {Private(table[o][p].u), Shared(table[o][p].u)}
             /\ table[o][p].u \in Units
             /\ alloc[table[o][p].u] \in {o, "shared"}
             /\ LiesIn(table[o][p].u, ogroup[o]) \in valid[table[o][p].u]
        /\ \A p \in PS :
             /\ w[p] \in HostUnits /\ w[p] \in free /\ w[p] \in member
             /\ alloc[w[p]] = NONE /\ sharedKey[w[p]] = NONE /\ ~Held(w[p])
        /\ ncopy \in Nat /\ n \in Nat /\ n \in 0 .. MaxCopies /\ ncopy < n
        /\ \A c \in copies : c.id \in 1 .. ncopy
    BY <1>1, SwapFacts
  <1>3. /\ free' = free \ W
        /\ alloc' = [u \in AllUnits |-> IF u \in W THEN o ELSE alloc[u]]
        /\ sharedKey' = [u \in AllUnits |-> IF u \in W THEN NONE ELSE sharedKey[u]]
        /\ copies' = copies \cup NC
        /\ ncopy' = n
        /\ w \in [PS -> HostUnits]
        /\ id \in [PS -> (ncopy + 1) .. n]
        /\ \A p, q \in PS : p # q => w[p] # w[q] /\ id[p] # id[q]
        /\ GroupParts[ogroup[o]] # {}
        /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, tasks, trial, member,
                       valid, vis, dbt, launched, inflight, handoff, requests, remote, lost, bad>>
    BY <1>1 DEF SwapStarts
  (* The new copies, field by field.                                       *)
  <1>4. \A p \in PS :
          C(p) = [id |-> id[p], kind |-> "swap", o |-> o, p |-> p, k |-> NONE, g |-> ogroup[o],
                  read |-> table[o][p].u, write |-> w[p], fill |-> FALSE,
                  parts |-> {}, seq |-> 0, done |-> FALSE, stopped |-> FALSE]
    BY SwapCopyFields
  <1>5. /\ \A c \in NC : \E p \in PS : c = C(p)
        /\ \A p \in PS : C(p) \in NC
        /\ \A c \in copies' : c \in copies \/ c \in NC
        /\ \A c \in copies : c \in copies'
    BY <1>3 DEF SwapCopies
  (* The units taken: host units, free and held by nothing before the step. *)
  <1>6. /\ W \subseteq HostUnits /\ W \subseteq AllUnits /\ W \subseteq free /\ W \subseteq member
        /\ \A u \in W : alloc[u] = NONE /\ sharedKey[u] = NONE /\ ~Held(u)
        /\ \A u \in W : Unheld(u) /\ \A k \in Keys : cache[k] # u
        /\ \A u \in W : \A b \in inflight : \A x \in b.reads : x[2] # u
    <2>1. \A u \in W : \E p \in PS : u = w[p]
      BY DEF SwapTaken
    <2>2. \A u \in W : u \in HostUnits /\ u \in free /\ u \in member
                       /\ alloc[u] = NONE /\ sharedKey[u] = NONE /\ ~Held(u)
      BY <2>1, <1>2
    <2>3. \A u \in W : Unheld(u) /\ \A k \in Keys : cache[k] # u
      BY <2>2, TasksHeld DEF Held, HeldIn, Unheld
    <2>4. \A u \in W : \A b \in inflight : \A x \in b.reads : x[2] # u
      BY <2>2 DEF IndInv, BatchesOk
    <2> QED
      BY <2>2, <2>3, <2>4 DEF AllUnits
  (* What a new copy reads and writes.                                      *)
  <1>7. \A p \in PS :
          /\ C(p).read = table[o][p].u /\ C(p).write = w[p] /\ C(p).o = o /\ C(p).p = p
          /\ C(p).kind = "swap" /\ ~C(p).fill /\ C(p).g = ogroup[o] /\ C(p).id = id[p]
          /\ C(p).read \in Units /\ C(p).write \in W /\ C(p).write \in HostUnits
          /\ Held(C(p).read)
    <2> SUFFICES ASSUME NEW p \in PS
                 PROVE  /\ C(p).read = table[o][p].u /\ C(p).write = w[p] /\ C(p).o = o
                        /\ C(p).p = p /\ C(p).kind = "swap" /\ ~C(p).fill /\ C(p).g = ogroup[o]
                        /\ C(p).id = id[p]
                        /\ C(p).read \in Units /\ C(p).write \in W /\ C(p).write \in HostUnits
                        /\ Held(C(p).read)
      OBVIOUS
    <2>1. p \in Positions /\ table[o][p].u \in Units
      BY <1>2
    <2>2. Held(table[o][p].u)
      BY <2>1 DEF Held, HeldIn
    <2> QED
      BY <1>4, <2>1, <2>2, <1>2 DEF SwapTaken
  (* The new copies' numbers are fresh, distinct and at most n.            *)
  <1>8. /\ \A p \in PS : C(p).id \in (ncopy + 1) .. n
        /\ \A p, q \in PS : C(p).id = C(q).id => p = q
        /\ \A p, q \in PS : C(p).write = C(q).write => p = q
        /\ \A p \in PS : \A c \in copies : c.id # C(p).id
    <2>1. \A p \in PS : C(p).id = id[p] /\ C(p).write = w[p]
      BY <1>7
    <2>2. \A p \in PS : id[p] \in (ncopy + 1) .. n
      BY <1>3
    <2> QED
      BY <2>1, <2>2, <1>2, <1>3
  (* The holders after the step: those before, and the new copies, which   *)
  (* also hold the units taken.                                             *)
  <1>9. /\ \A u \in AllUnits : u \notin W => (Held(u)' <=> Held(u))
        /\ \A u \in W : Held(u)'
    <2>1. \A u \in W : Held(u)'
      <3> SUFFICES ASSUME NEW u \in W PROVE Held(u)'
        OBVIOUS
      <3>1. PICK p \in PS : u = w[p]
        BY DEF SwapTaken
      <3>2. C(p) \in copies' /\ C(p).write = u
        BY <3>1, <1>5, <1>7, <1>3
      <3> QED
        BY <3>2 DEF Held, HeldIn
    <2>2. \A u \in AllUnits : u \notin W => (Held(u)' <=> Held(u))
      <3> SUFFICES ASSUME NEW u \in AllUnits, u \notin W PROVE Held(u)' <=> Held(u)
        OBVIOUS
      <3>1. (\E c \in copies' : u = c.read \/ u = c.write)
              <=> (\/ \E c \in copies : u = c.read \/ u = c.write
                   \/ \E p \in PS : u = table[o][p].u)
        <4>1. ASSUME NEW c \in copies', u = c.read \/ u = c.write
              PROVE  \/ \E x \in copies : u = x.read \/ u = x.write
                     \/ \E p \in PS : u = table[o][p].u
          <5>1. CASE c \in copies
            BY <4>1, <5>1
          <5>2. CASE c \in NC
            <6>1. PICK p \in PS : c = C(p)
              BY <5>2, <1>5
            <6>2. c.read = table[o][p].u /\ c.write \in W
              BY <6>1, <1>7
            <6> QED
              BY <4>1, <6>2
          <5> QED
            BY <5>1, <5>2, <1>5
        <4>2. ASSUME NEW p \in PS, u = table[o][p].u
              PROVE  \E c \in copies' : u = c.read \/ u = c.write
          <5>1. C(p) \in copies' /\ C(p).read = table[o][p].u
            BY <1>5, <1>7, <1>3
          <5> QED
            BY <4>2, <5>1
        <4>3. (\E x \in copies : u = x.read \/ u = x.write) => \E c \in copies' : u = c.read \/ u = c.write
          BY <1>5
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>2. (\E p \in PS : u = table[o][p].u) => \E q \in Owners, r \in Positions : table[q][r].u = u
        BY <1>2
      <3> QED
        BY <3>1, <3>2, <1>3 DEF Held, HeldIn
    <2> QED
      BY <2>1, <2>2
  <1>10. /\ HandoffTasks' = HandoffTasks /\ Crossings' = Crossings /\ TaskUnits' \subseteq TaskUnits
         /\ \A q : Lending(q)' = Lending(q) /\ Importing(q)' = Importing(q)
         /\ \A q : (\E t \in tasks' : t.kind = "lend" /\ t.o = q)
                     <=> (\E t \in tasks : t.kind = "lend" /\ t.o = q)
         /\ ReadsKept
    BY <1>3, HandoffTasksFrame, HandoffTasksSame DEF Lending, Importing, ReadsKept
  <1>11. /\ \A u \in AllUnits : u \notin W => alloc'[u] = alloc[u] /\ sharedKey'[u] = sharedKey[u]
         /\ \A u \in W : alloc'[u] = o /\ sharedKey'[u] = NONE
    BY <1>3, <1>6
  (* No table entry, slot, cache entry, deferred item, task or copy names a *)
  (* unit taken; so each of their units keeps its allocation.               *)
  <1>12. /\ \A q \in Owners, r \in Positions : table[q][r].u \notin W
         /\ \A q \in Owners : oslot[q] \notin W
         /\ \A k \in Keys : cache[k] \notin W /\ hcache[k] \notin W
         /\ \A d \in deferred : d.units \cap W = {}
         /\ \A t \in tasks : t.units \cap W = {} /\ t.h \notin W
         /\ \A c \in copies : c.read \notin W /\ c.write \notin W
    BY <1>6 DEF Unheld
  <1>13. TypeInv'
    <2>1. UnitTyped'
      <3>1. free' \subseteq AllUnits /\ member' \subseteq AllUnits
        BY <1>0, <1>3 DEF UnitTyped
      <3>2. alloc' \in [AllUnits -> Owners \cup {NONE, "shared", "copy", "task"}]
        BY <1>0, <1>3 DEF UnitTyped
      <3>3. sharedKey' \in [AllUnits -> Keys \cup {NONE}]
        BY <1>0, <1>3 DEF UnitTyped
      <3> QED
        BY <1>0, <1>3, <3>1, <3>2, <3>3 DEF UnitTyped
    <2>2. PlaneTyped'
      BY <1>0, <1>2, <1>3 DEF PlaneTyped
    <2>3. WorkTyped'
      <3>1. \A p \in PS :
              /\ C(p).seq \in 0 .. MaxBatch /\ C(p).k \in Keys \cup {NONE}
              /\ (C(p).kind # "swap" => C(p).k \in Keys)
              /\ C(p).o \in Owners \cup {NONE} /\ C(p).p \in Positions \cup {NONE}
              /\ C(p).read \in AllUnits /\ C(p).write \in AllUnits /\ C(p).parts \subseteq HostParts
              /\ C(p) = [id |-> C(p).id, kind |-> C(p).kind, o |-> C(p).o, p |-> C(p).p,
                         k |-> C(p).k, g |-> C(p).g, read |-> C(p).read, write |-> C(p).write,
                         fill |-> C(p).fill, parts |-> C(p).parts, seq |-> C(p).seq,
                         done |-> C(p).done, stopped |-> C(p).stopped]
        <4>1. MaxBatch \in Nat
          OBVIOUS
        <4> QED
          BY <1>4, <1>7, <4>1, <1>2 DEF AllUnits
      <3> QED
        BY <1>0, <1>3, <1>5, <3>1 DEF WorkTyped
    <2> QED
      BY <1>0, <1>3, <2>1, <2>2, <2>3, OwnerTypedFrame, RequestTypedFrame, TypeInvNext
  <1>14. FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
    <2>1. FreeClean'
      BY <1>3, <1>9, <1>11, UnitTypes DEF IndInv, FreeClean, UnitTyped
    <2>2. NoLeak'
      BY <1>3, <1>6, <1>9, UnitTypes DEF IndInv, NoLeak, InRegion, UnitTyped
    <2>3. Outside'
      BY <1>3, <1>6, <1>11 DEF IndInv, Outside
    <2>4. Regions'
      BY <1>3 DEF IndInv, Regions, OneRegion
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>15. AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
    <2>1. AllocOwner' /\ SharedIff'
      BY <1>2, <1>3, <1>11 DEF IndInv, AllocOwner, SharedIff, Live
    <2>2. SharedCached'
      <3> SUFFICES ASSUME NEW u \in AllUnits, alloc'[u] = "shared"
                   PROVE  cache'[sharedKey'[u]] = u \/ hcache'[sharedKey'[u]] = u
        BY DEF SharedCached
      <3>1. u \notin W /\ alloc[u] = "shared" /\ sharedKey'[u] = sharedKey[u]
        BY <1>11
      <3> QED
        BY <3>1, <1>3 DEF IndInv, SharedCached
    <2>3. CacheShared'
      <3>1. \A k \in Keys : cache[k] # NONE => cache[k] \in AllUnits /\ cache[k] \notin W
        BY <1>12 DEF IndInv, CacheShared, AllUnits
      <3>2. \A k \in Keys : hcache[k] # NONE => hcache[k] \in AllUnits /\ hcache[k] \notin W
        BY <1>12 DEF IndInv, CacheShared, AllUnits
      <3> QED
        BY <1>3, <1>11, <3>1, <3>2 DEF IndInv, CacheShared
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>16. Tables' /\ OwnersOk'
    <2>1. \A q \in Owners, r \in Positions :
            table[q][r].u # NONE => table[q][r].u \in AllUnits /\ table[q][r].u \notin W
      BY <1>0, <1>12 DEF OwnerTyped, AllUnits, Empty, Private, Shared
    <2>2. \A q \in Owners : oslot[q] # NONE => oslot[q] \in AllUnits /\ oslot[q] \notin W
      BY <1>0, <1>12 DEF OwnerTyped, AllUnits
    <2>3. \A q \in Owners, r \in Positions : table[q][r].k # "none" => table[q][r].u # NONE
      BY <1>0 DEF OwnerTyped, Empty, Private, Shared
    <2> QED
      BY <1>3, <1>11, <2>1, <2>2, <2>3 DEF IndInv, Tables, OwnersOk, Live, Mem
  <1>17. DeferredOk'
    <2>1. SUFFICES ASSUME NEW d \in deferred PROVE DeferOk(d)'
      BY <1>3, DeferredOkEach
    <2>2. DeferOk(d)
      BY DeferredOkEach DEF IndInv
    <2>3. \A u \in d.units : u \in AllUnits /\ u \notin W /\ alloc'[u] = alloc[u]
      BY <1>0, <1>11, <1>12 DEF WorkTyped
    <2>4. \A c \in NC : c.write \in W
      BY <1>5, <1>7
    <2>5. \A c \in copies' : c \in copies \/ c.write \in W
      BY <1>5, <2>4
    <2>6. d.kind = "finish" => \E c \in copies' :
                                 /\ c.id = d.c
                                 /\ c.seq > 0 => d.after[c.g] >= c.seq
                                 /\ c.seq = 0 => c.stopped
      BY <2>2, <1>5 DEF DeferOk
    <2> QED
      BY <1>3, <1>10, <2>2, <2>3, <2>5, <2>6 DEF DeferOk
  <1>18. CopiesOk'
    <2>1. SUFFICES ASSUME NEW c \in copies' PROVE CopyOk(c)'
      BY CopiesOkEach
    <2>2. CASE c \in copies
      <3>1. CopyOk(c)
        BY <2>2, CopiesOkEach DEF IndInv
      <3>2. /\ c.read \in AllUnits /\ c.write \in AllUnits
            /\ c.read \notin W /\ c.write \notin W
            /\ alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
        BY <2>2, <1>0, <1>11, <1>12 DEF WorkTyped
      (* No new copy shares c's number, writes c's block, or is a clone or a *)
      (* load's owner and position, or a swap's.                            *)
      <3>3. /\ \A x \in NC : x.id # c.id
            /\ \A x \in NC : x.write # c.write
            /\ \A x \in NC : x.kind = "swap" /\ x.o = o /\ ~x.fill
            /\ c.kind \in {"clone", "load", "swap"} => c.o # o \/ c.kind = "swap"
            /\ c.kind = "swap" => c.o # o
        <4>1. \A x \in NC : x.id # c.id /\ x.write # c.write /\ x.kind = "swap" /\ x.o = o /\ ~x.fill
          BY <2>2, <1>5, <1>7, <1>8, <3>2
        <4>2. c.kind = "swap" => c.o # o
          BY <2>2, <1>2
        <4> QED
          BY <4>1, <4>2, <2>2, <1>2
      <3>4. \A x \in copies' : x.id = c.id => x = c
        BY <3>1, <3>3, <1>5 DEF CopyOk
      <3>5. ~c.fill => \A x \in copies' : x.write = c.write => x = c
        BY <3>1, <3>3, <1>5 DEF CopyOk
      <3>6. (c.fill /\ c.kind = "load") =>
              \A x \in copies' : (x.write = c.write /\ LiesIn(x.write, x.g) = LiesIn(c.write, c.g)) => x = c
        BY <3>1, <3>3, <1>5 DEF CopyOk
      <3>7. (c.fill /\ c.kind = "store") => \A x \in copies' : x.write = c.write => x = c
        BY <3>1, <3>3, <1>5 DEF CopyOk
      <3>8. c.kind \in {"clone", "load"} => \A x \in copies' : (x.o = c.o /\ x.p = c.p) => x = c
        <4> SUFFICES ASSUME c.kind \in {"clone", "load"} PROVE \A x \in copies' : (x.o = c.o /\ x.p = c.p) => x = c
          OBVIOUS
        <4>1. c.o \in Owners /\ c.o # o
          <5>1. c.o \in Owners
            BY <3>1 DEF CopyOk
          <5>2. c.o = o => c.kind = "swap"
            BY <2>2, <1>2
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <3>1, <3>3, <1>5 DEF CopyOk
      <3>9. c.kind = "swap" => \A x \in copies' : (x.kind = "swap" /\ x.o = c.o /\ x.p = c.p) => x = c
        BY <3>1, <3>3, <1>5 DEF CopyOk
      <3>10. ~c.fill /\ c.kind \in {"clone", "load", "swap"} => \A t \in tasks' : c.write \notin t.units
        BY <3>1, <1>3 DEF CopyOk
      (* A new swap copy reads a block of the lent owner's table, which a     *)
      (* clone's or a load's new block is not.                              *)
      <3>11. (~c.fill /\ c.kind \in {"clone", "load"}) => \A x \in copies' : x.read # c.write
        <4> SUFFICES ASSUME ~c.fill, c.kind \in {"clone", "load"}, NEW x \in copies'
                     PROVE  x.read # c.write
          OBVIOUS
        <4>1. /\ \A y \in copies : y.read # c.write
              /\ \A q \in Owners, r \in Positions : table[q][r].u # c.write
          BY <3>1 DEF CopyOk
        <4>2. CASE x \in NC
          <5>1. PICK p \in PS : x = C(p)
            BY <4>2, <1>5
          <5> QED
            BY <5>1, <4>1, <1>7, <1>2
        <4> QED
          BY <4>1, <4>2, <1>5
      <3> QED
        BY <3>1, <3>2, <3>4, <3>5, <3>6, <3>7, <3>8, <3>9, <3>10, <3>11, <1>2, <1>3, <1>10
        DEF CopyOk, Live, Mem
    <2>3. CASE c \in NC
      <3>1. PICK p \in PS : c = C(p)
        BY <2>3, <1>5
      <3>2. /\ c.read = table[o][p].u /\ c.write = w[p] /\ c.o = o /\ c.p = p
            /\ c.kind = "swap" /\ ~c.fill /\ c.g = ogroup[o] /\ c.id = id[p]
            /\ c.read \in Units /\ c.write \in W /\ c.write \in HostUnits
            /\ c.seq = 0 /\ ~c.done /\ c.parts = {}
        BY <3>1, <1>4, <1>7
      <3>3. c.id \in 1 .. ncopy' /\ \A x \in copies' : x.id = c.id => x = c
        <4>1. c.id \in (ncopy + 1) .. n
          BY <3>1, <1>8
        <4>2. \A x \in copies : x.id # c.id
          BY <3>1, <1>8
        <4>3. \A x \in NC : x.id = c.id => x = c
          BY <3>1, <1>5, <1>8
        <4> QED
          BY <4>1, <4>2, <4>3, <1>2, <1>3, <1>5
      <3>4. /\ c.g \in Groups /\ GroupEpoch[c.g] \notin lost /\ c.seq <= launched'[c.g]
        <4>1. launched[ogroup[o]] \in 0 .. MaxBatch
          BY <1>0, <1>2 DEF PlaneTyped
        <4> QED
          BY <3>2, <4>1, <1>2, <1>3
      <3>5. alloc'[c.read] \in {c.o, "shared"} /\ c.read \in Units
        BY <3>2, <1>2, <1>11, <1>12 DEF AllUnits
      <3>6. /\ c.write \in HostUnits /\ alloc'[c.write] = c.o
            /\ \A t \in tasks' : c.write \notin t.units
            /\ \A q \in Owners, r \in Positions : table'[q][r].u # c.write
            /\ \A x \in copies' : x.write = c.write => x = c
        <4>1. \A x \in copies : x.write # c.write
          BY <3>2, <1>12
        <4>2. \A x \in NC : x.write = c.write => x = c
          BY <3>1, <1>5, <1>8
        <4> QED
          BY <3>2, <1>3, <1>11, <1>12, <4>1, <4>2, <1>5
      <3>7. /\ Live(c.o)' => /\ \E t \in tasks' : t.kind = "lend" /\ t.o = c.o
                             /\ table'[c.o][c.p].u = c.read
            /\ \A d \in deferred' : (d.kind = "commit" /\ c.read \in d.units) => d.o = c.o
            /\ \A x \in copies' : (x.kind = "swap" /\ x.o = c.o /\ x.p = c.p) => x = c
        <4>1. \E t \in tasks : t.kind = "lend" /\ t.o = o
          BY <1>1 DEF SwapStarts, Standing
        <4>2. \A d \in deferred : (d.kind = "commit" /\ c.read \in d.units) => d.o = o
          <5> SUFFICES ASSUME NEW d \in deferred, d.kind = "commit", c.read \in d.units
                       PROVE  d.o = o
            OBVIOUS
          <5>1. \A q \in Owners, r \in Positions :
                  table[q][r].u \in d.units => q = d.o /\ r = d.p /\ table[q][r].k = "private"
            BY DEF IndInv, DeferredOk
          <5>2. table[o][p].u \in d.units /\ p \in Positions
            BY <3>2, <1>2
          <5> QED
            BY <5>1, <5>2
        <4>3. \A x \in copies' : (x.kind = "swap" /\ x.o = o /\ x.p = p) => x = c
          <5>1. \A x \in copies : ~(x.kind = "swap" /\ x.o = o)
            BY <1>2
          <5>2. \A x \in NC : x.p = p => x = c
            BY <3>1, <1>5, <1>7
          <5> QED
            BY <5>1, <5>2, <1>5
        <4> QED
          BY <3>2, <4>1, <4>2, <4>3, <1>3
      <3>8. OwnerEpoch[c.o] = GroupEpoch[c.g] /\ ostate'[c.o] # "new" /\ ogroup'[c.o] = c.g
        BY <3>2, <1>2, <1>3 DEF Live
      <3>9. GroupParts[c.g] # {} /\ c.o \in Owners /\ c.p \in Positions
        BY <3>2, <1>2, <1>3
      <3>10. GroupEpoch[c.g] \notin lost' /\ ~c.fill /\ ~c.done
        BY <3>2, <3>4, <1>3
      <3> QED
        BY <3>2, <3>3, <3>4, <3>5, <3>6, <3>7, <3>8, <3>9, <3>10, <1>3 DEF CopyOk, Live
    <2> QED
      BY <2>2, <2>3, <1>5
  <1>19. TasksOk'
    <2>1. SUFFICES ASSUME NEW t \in tasks PROVE TaskOk(t)'
      BY <1>3, TasksOkEach
    <2>2. TaskOk(t)
      BY TasksOkEach DEF IndInv
    <2>3. /\ t.units \subseteq AllUnits /\ t.units \cap W = {} /\ t.h \notin W
          /\ \A u \in t.units : alloc'[u] = alloc[u]
          /\ t.h # NONE => alloc'[t.h] = alloc[t.h]
      BY <1>0, <1>11, <1>12 DEF WorkTyped, AllUnits
    (* What the new copies read is the lent owner's table's, and what they  *)
    (* write is a unit taken: neither is a block an import wrote, nor a host *)
    (* block a lend or a transfer's borrow holds.                           *)
    <2>4. \A u \in t.units : \A c \in NC : c.read # u \/ (t.kind \notin {"import", "lost"} /\ u \in Units)
      <3> SUFFICES ASSUME NEW u \in t.units, NEW c \in NC, c.read = u
                   PROVE  t.kind \notin {"import", "lost"} /\ u \in Units
        OBVIOUS
      <3>1. PICK p \in PS : c = C(p)
        BY <1>5
      <3>2. u = table[o][p].u /\ u \in Units /\ p \in Positions
        BY <3>1, <1>7, <1>2
      <3>3. t.kind \in {"import", "lost"} => u \notin t.writes
        <4>1. t.kind = "import" => \A v \in t.writes : \A q \in Owners, r \in Positions : table[q][r].u # v
          BY <2>2 DEF TaskOk
        <4>2. t.kind = "lost" => \A v \in t.writes : \A q \in Owners, r \in Positions : table[q][r].u # v
          BY <2>2 DEF TaskOk, OrphanOk
        <4> QED
          BY <4>1, <4>2, <3>2
      <3>4. t.kind \in {"import", "lost"} => FALSE
        (* An import or a lost import holds what it reads of the lend: then  *)
        (* the lend would be read, which SwapOut refuses.                    *)
        <4> SUFFICES ASSUME t.kind \in {"import", "lost"} PROVE FALSE
          OBVIOUS
        <4>1. u \in t.units \ t.writes /\ t.held
          BY <3>3, <2>2 DEF TaskOk
        <4>2. u \in LendUnits(o)
          BY <3>2 DEF LendUnits
        <4> QED
          BY <4>1, <4>2, <1>1 DEF SwapStarts, LendRead
      <3> QED
        BY <3>2, <3>4
    <2>5. \A u \in t.units : \A c \in NC : c.write # u
      BY <2>3, <1>5, <1>7
    <2>6. t.kind = "import" => /\ \A u \in t.writes : \A c \in copies' : c.read # u /\ c.write # u
                               /\ Live(t.o) => \A x \in t.places : ~CopyFor(t.o, x[1])'
      <3> SUFFICES ASSUME t.kind = "import"
                   PROVE  /\ \A u \in t.writes : \A c \in copies' : c.read # u /\ c.write # u
                          /\ Live(t.o) => \A x \in t.places : ~CopyFor(t.o, x[1])'
        OBVIOUS
      <3>1. /\ t.writes \subseteq t.units
            /\ \A u \in t.writes : \A c \in copies : c.read # u /\ c.write # u
            /\ Live(t.o) => \A x \in t.places : ~CopyFor(t.o, x[1])
            /\ t.o # o
        <4>1. t.o # o
          BY <1>2 DEF Importing
        <4> QED
          BY <2>2, <4>1 DEF TaskOk
      <3>2. \A x \in NC : x.o = o
        BY <1>5, <1>7
      <3> QED
        BY <3>1, <3>2, <2>4, <2>5, <1>5 DEF CopyFor
    <2>7. t.kind = "lost" => OrphanOk(t)'
      <3> SUFFICES ASSUME t.kind = "lost" PROVE OrphanOk(t)'
        OBVIOUS
      <3>1. OrphanOk(t)
        BY <2>2 DEF TaskOk
      <3>2. t.writes \subseteq t.units
        BY <3>1 DEF OrphanOk
      <3>3. \A u \in t.writes : \A c \in copies' : c.read # u /\ c.write # u
        BY <3>1, <3>2, <2>4, <2>5, <1>5 DEF OrphanOk
      <3> QED
        BY <3>1, <3>3, <2>3, <1>3 DEF OrphanOk
    <2>8. (t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)) => HostHeld(t)'
      <3> SUFFICES ASSUME t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE) PROVE HostHeld(t)'
        OBVIOUS
      <3>1. HostHeld(t)
        BY <2>2 DEF TaskOk
      <3>2. t.units \subseteq HostUnits
        BY <3>1 DEF HostHeld
      <3>3. \A u \in t.units : \A c \in copies' : c.read # u /\ c.write # u
        BY <3>1, <3>2, <2>4, <2>5, <1>5 DEF HostHeld
      <3> QED
        BY <3>1, <3>3, <2>3, <1>3 DEF HostHeld
    <2>10. \A u \in Reads(t) : alloc'[u] = alloc[u] /\ valid'[u] = valid[u]
      <3>1. Reads(t) \subseteq t.units
        BY DEF Reads
      <3> QED
        BY <3>1, <2>3, <1>3
    (* What TaskOk states of t, kind by kind, after the step.                *)
    <2>11. CASE t.kind \in {"import", "lost"}
      BY <2>11, <2>2, <2>3, <2>6, <2>7, <2>10, <1>3, <1>10 DEF TaskOk, Live
    <2>12. CASE t.kind \in {"lend", "borrow"}
      BY <2>12, <2>2, <2>3, <2>8, <2>10, <1>3, <1>10 DEF TaskOk, Live
    <2>13. CASE t.kind \notin {"import", "lost", "lend", "borrow"}
      BY <2>13, <2>2, <2>3, <2>10, <1>3 DEF TaskOk, Live, Reads
    <2> QED
      BY <2>11, <2>12, <2>13
  <1>20. LendingUnmapped' /\ LostOk' /\ TablesMapped' /\ HandoffOk' /\ NoBad'
    BY <1>3, <1>10, LendingUnmappedFrame, LostOkFrame, TablesMappedFrame, HandoffOkFrame,
       NoBadFrame DEF IndInv
  <1>21. RequestsOk'
    <2>1. \A r \in requests : r.kind = "finish" => r.c \in 1 .. ncopy
      BY DEF IndInv, RequestsOk
    <2>2. \A r \in requests : r.kind = "finish" => \A x \in NC : x.id # r.c
      BY <2>1, <1>5, <1>8, <1>2
    <2> QED
      BY <1>2, <1>3, <1>5, <2>1, <2>2 DEF IndInv, RequestsOk
  <1>22. BatchesOk'
    <2>1. SUFFICES ASSUME NEW b \in inflight PROVE BatchOk(b)'
      BY <1>3, BatchesOkEach
    <2>2. BatchOk(b)
      BY BatchesOkEach DEF IndInv
    <2>3. \A x \in b.reads : x[2] \in AllUnits /\ x[2] \notin W /\ alloc'[x[2]] = alloc[x[2]]
      BY <1>0, <1>6, <1>11, <2>2 DEF RequestTyped
    <2>4. \A q, u : Covered(b, q, u)' = Covered(b, q, u)
      BY <1>3, <1>10, CoveredFrame
    <2> QED
      BY <1>3, <1>5, <2>2, <2>3, <2>4 DEF BatchOk, Mem
  <1>23. CrossingsOk'
    <2>1. \A d \in deferred : CrossWaitOk(d)'
      <3> SUFFICES ASSUME NEW d \in deferred PROVE CrossWaitOk(d)'
        OBVIOUS
      <3>1. CrossWaitOk(d)
        BY CrossingsOkEach DEF IndInv
      <3>2. \A u \in d.units : u \in AllUnits /\ u \notin W /\ alloc'[u] = alloc[u]
        BY <1>0, <1>11, <1>12 DEF WorkTyped
      <3>3. \A x \in NC : x.write \in W
        BY <1>5, <1>7
      <3> QED
        BY <1>3, <1>5, <1>10, <3>1, <3>2, <3>3 DEF CrossWaitOk, ReadersOf, MadeBy
    <2>2. \A t \in tasks : CrossTaskOk(t)'
      <3> SUFFICES ASSUME NEW t \in tasks PROVE CrossTaskOk(t)'
        OBVIOUS
      <3>1. CrossTaskOk(t)
        BY CrossingsOkEach DEF IndInv
      <3>2. t.kind = "replicate" => \A u \in t.writes : alloc'[u] = alloc[u]
        <4>1. t.kind = "replicate" => t.writes \subseteq t.units /\ t.units \subseteq Units
          BY <3>1 DEF CrossTaskOk
        <4> QED
          BY <4>1, <1>11, <1>6 DEF AllUnits
      <3>3. \A x \in NC : ~x.fill
        BY <1>5, <1>7
      <3> QED
        BY <1>3, <1>5, <1>10, <3>1, <3>2, <3>3 DEF CrossTaskOk, ReadersOf, Mem
    <2> QED
      BY <1>3, <2>1, <2>2, CrossingsOkEach
  <1>24. TrialVisibility'
    <2>1. \A k \in Keys : \A p \in PS :
            (cache[k] = C(p).read /\ vis[k].d # NONE) => GroupEpoch[C(p).g] = vis[k].d
      <3> SUFFICES ASSUME NEW k \in Keys, NEW p \in PS, cache[k] = C(p).read, vis[k].d # NONE
                   PROVE  GroupEpoch[C(p).g] = vis[k].d
        OBVIOUS
      <3>1. /\ C(p).read = table[o][p].u /\ C(p).g = ogroup[o] /\ p \in Positions
            /\ table[o][p].u \in Units /\ cache[k] = table[o][p].u /\ cache[k] # NONE
        BY <1>7, <1>2
      <3>2. alloc[table[o][p].u] = "shared"
        BY <3>1 DEF IndInv, CacheShared, SharedIff, AllUnits
      <3>3. table[o][p] = Shared(cache[k])
        <4>1. table[o][p].k = "private" => alloc[table[o][p].u] = o
          BY <3>1 DEF IndInv, Tables
        <4> QED
          BY <3>1, <3>2, <4>1, <1>2 DEF Private, Shared
      <3>4. OwnerEpoch[o] = vis[k].d
        BY <3>1, <3>3 DEF IndInv, TrialVisibility
      <3> QED
        BY <3>1, <3>4, <1>2
    <2>2. \A k \in Keys : \A x \in NC : hcache[k] # x.read
      <3>1. \A x \in NC : x.read \in Units
        BY <1>5, <1>7
      <3>2. hcache \in [Keys -> HostUnits \cup {NONE}]
        BY <1>0 DEF UnitTyped
      <3> QED
        BY <3>1, <3>2
    <2>3. \A x \in NC : x.kind = "swap" /\ ~x.fill
      BY <1>5, <1>7
    <2> QED
      BY <1>3, <1>5, <2>1, <2>2, <2>3 DEF IndInv, TrialVisibility, MadeBy
  <1>25. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced'
    <2>1. CopiesPlaced'
      <3> SUFFICES ASSUME NEW c \in copies' PROVE CopyPlaced(c)'
        BY PlacedEach
      <3>1. CASE c \in copies
        BY <3>1, <1>3, PlacedEach DEF IndInv, CopyPlaced, Mem
      <3>2. CASE c \in NC
        <4>1. PICK p \in PS : c = C(p)
          BY <3>2, <1>5
        <4>2. c.read = table[o][p].u /\ c.read \in Units /\ c.g = ogroup[o] /\ ~c.fill
          BY <4>1, <1>7
        <4>3. LiesIn(table[o][p].u, ogroup[o]) \in valid[table[o][p].u]
          BY <1>2
        <4> QED
          BY <4>2, <4>3, <1>3 DEF CopyPlaced
      <3> QED
        BY <3>1, <3>2, <1>5
    <2> QED
      BY <1>3, <1>10, <2>1, CrossingsPlacedFrame, ImportsPlacedFrame DEF IndInv
  <1> QED
    BY <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21, <1>22, <1>23, <1>24, <1>25
       DEF IndInv

-----------------------------------------------------------------------------

THEOREM Step13 ==
    IndInv /\ (/\ \E o \in Owners : SwapOut(o)
               /\ UNCHANGED rare)
    => IndInv'
  BY SwapOut_Inv

=============================================================================
