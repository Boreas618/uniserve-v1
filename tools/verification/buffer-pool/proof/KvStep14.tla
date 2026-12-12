------------------------------- MODULE KvStep14 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for Take: owner o, attached and taking no  *)
(* other request, takes from the standing lend of owner l of its session   *)
(* the blocks at positions ps, which o's table leaves free and no copy     *)
(* writes for, with no byte copied. Each block moves from l's table to     *)
(* o's at the same position; a private one becomes o's (`alloc`), a       *)
(* shared one stays shared; o's executor is handed each read-only. No      *)
(* holder changes but the two tables, whose blocks together stay the       *)
(* same; a batch in flight reads no private block of a lent owner, since   *)
(* its rows left every executor's table; and a block an import reads stays *)
(* named writable by no executor, since o's entries are read-only.          *)
(***************************************************************************)
EXTENDS KvInductive, KvProof, KvFrame, TLAPS

USE Sizes, Design DEF On, AllRules

-----------------------------------------------------------------------------
(* The values Take(o, l, ps) computes with no hazard switched on.          *)

TakeTable(o, l, ps) ==
    [table EXCEPT
       ![o] = [p \in Positions |-> IF p \in ps THEN table[l][p] ELSE table[o][p]],
       ![l] = [p \in Positions |-> IF p \in ps THEN Empty ELSE table[l][p]]]
TakeEntry(o, l, p) == [g |-> ogroup[o], o |-> o, p |-> p, u |-> table[l][p].u, w |-> FALSE]
TakeEntries(o, l, ps) == {TakeEntry(o, l, p) : p \in ps}
(* The private blocks that become o's.                                     *)
TakeMoved(l, ps) == {u \in AllUnits : \E p \in ps : table[l][p] = Private(u)}

LEMMA Take_Effect ==
  ASSUME NEW o \in Owners, NEW l \in Owners, NEW ps \in SUBSET Positions, Take(o, l, ps)
  PROVE  /\ ps # {} /\ o # l /\ ostate[o] = "live" /\ OwnerEpoch[o] = OwnerEpoch[l]
         /\ ~Moving(o)
         /\ \A p \in ps : table[o][p] = Empty /\ ~CopyFor(o, p)
         /\ Standing(l) /\ ~Swapping(l)
         /\ \A p \in ps :
              /\ table[l][p] # Empty
              /\ LiesIn(table[l][p].u, ogroup[o]) \in valid[table[l][p].u]
              /\ ~\E d \in deferred : d.kind = "commit" /\ d.o = l /\ d.p = p
         /\ table' = TakeTable(o, l, ps)
         /\ tasks' = tasks
         /\ alloc' = [u \in AllUnits |-> IF \E p \in ps : table[l][p] = Private(u) THEN o ELSE alloc[u]]
         /\ GiveAll(TakeEntries(o, l, ps))
         /\ UNCHANGED <<free, ostate, ogroup, oslot, cache, hcache, deferred, copies, ncopy, trial,
                        member, valid, vis, launched, inflight, requests, sharedKey>>
  <1> DEFINE t == CHOOSE x \in tasks : x.kind = "lend" /\ x.o = l
             host == IF "H20" \in Hazards THEN {p \in ps : HostAt(t, p)} ELSE {}
             block(p) == IF p \in host THEN Private(HostBlock(t, p)) ELSE table[l][p]
  <1>1. host = {} /\ \A p \in ps : block(p) = table[l][p]
    OBVIOUS
  <1>2. {[g |-> ogroup[o], o |-> o, p |-> p, u |-> block(p).u, w |-> FALSE] : p \in ps}
          = TakeEntries(o, l, ps)
    BY <1>1 DEF TakeEntries, TakeEntry
  <1>3. [table EXCEPT
           ![o] = [p \in Positions |-> IF p \in ps THEN block(p) ELSE table[o][p]],
           ![l] = [p \in Positions |-> IF p \in ps THEN Empty ELSE table[l][p]]]
          = TakeTable(o, l, ps)
    BY <1>1 DEF TakeTable
  <1>4. [u \in AllUnits |-> IF \E p \in ps : block(p) = Private(u) THEN o ELSE alloc[u]]
          = [u \in AllUnits |-> IF \E p \in ps : table[l][p] = Private(u) THEN o ELSE alloc[u]]
    BY <1>1
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Take

-----------------------------------------------------------------------------
(* What IndInv says of the two owners and the blocks that move.            *)

LEMMA Take_Facts ==
  ASSUME IndInv, NEW o \in Owners, NEW l \in Owners, NEW ps \in SUBSET Positions, o # l,
         Live(o), ~Moving(o), \A p \in ps : table[o][p] = Empty,
         Standing(l), ~Swapping(l), \A p \in ps : table[l][p] # Empty
  PROVE  /\ Live(l) /\ Lending(l) /\ ~Importing(l) /\ ~Lending(o) /\ ~Importing(o)
         /\ ogroup[o] \in Groups /\ GroupEpoch[ogroup[o]] = OwnerEpoch[o]
         /\ OwnerEpoch[o] \notin lost
         /\ \A p \in ps :
              /\ table[l][p] = Private(table[l][p].u) \/ table[l][p] = Shared(table[l][p].u)
              /\ table[l][p].u \in Units
              /\ table[l][p].k = "private" => alloc[table[l][p].u] = l
              /\ table[l][p].k = "shared" => alloc[table[l][p].u] = "shared"
         /\ \A u \in TakeMoved(l, ps) : u \in Units /\ alloc[u] = l
         /\ \A c \in copies : c.o # l
         /\ \A b \in inflight : \A x \in b.reads : x[2] \notin TakeMoved(l, ps)
         /\ \A g \in Groups, r \in Rows : dbt[g][l][r].u = NONE
         /\ \A h \in handoff : h.o # l
         /\ \A g \in Groups, r \in Rows : r \in ps => dbt[g][o][r].u = NONE
         /\ \A h \in handoff : (h.o = o /\ h.p \in ps) => \E r \in requests : Names(r, h)
  <1>1. PICK t \in tasks : t.kind = "lend" /\ t.o = l
    BY DEF Standing
  <1>2. Live(l) /\ ~Importing(l)
    BY <1>1, TasksOkEach DEF IndInv, TaskOk
  <1>3. Lending(l) /\ ~Lending(o) /\ ~Importing(o)
    BY <1>1 DEF Lending, Moving
  <1>4. ogroup[o] \in Groups /\ GroupEpoch[ogroup[o]] = OwnerEpoch[o] /\ OwnerEpoch[o] \notin lost
    BY DEF IndInv, OwnersOk
  <1>5. \A p \in ps :
          /\ table[l][p] = Private(table[l][p].u) \/ table[l][p] = Shared(table[l][p].u)
          /\ table[l][p].u \in Units
          /\ table[l][p].k = "private" => alloc[table[l][p].u] = l
          /\ table[l][p].k = "shared" => alloc[table[l][p].u] = "shared"
    <2> SUFFICES ASSUME NEW p \in ps
                 PROVE  /\ table[l][p] = Private(table[l][p].u) \/ table[l][p] = Shared(table[l][p].u)
                        /\ table[l][p].u \in Units
                        /\ table[l][p].k = "private" => alloc[table[l][p].u] = l
                        /\ table[l][p].k = "shared" => alloc[table[l][p].u] = "shared"
      OBVIOUS
    <2>1. \/ table[l][p] = Private(table[l][p].u) /\ table[l][p].u \in Units
          \/ table[l][p] = Shared(table[l][p].u) /\ table[l][p].u \in Units
      BY OwnerTypes DEF OwnerTyped
    <2> QED
      BY <2>1 DEF IndInv, Tables
  <1>6. \A u \in TakeMoved(l, ps) : u \in Units /\ alloc[u] = l
    BY <1>5 DEF TakeMoved, Private
  <1>7. \A c \in copies : c.o # l
    <2> SUFFICES ASSUME NEW c \in copies, c.o = l PROVE FALSE
      OBVIOUS
    <2>1. CopyOk(c)
      BY CopiesOkEach DEF IndInv
    <2>2. c.kind # "swap"
      BY DEF Swapping
    <2> QED
      BY <2>1, <2>2, <1>2, <1>3 DEF CopyOk
  (* A batch in flight reads no private block of the lent owner: its rows *)
  (* left every executor's table, and a release holds no private block.   *)
  <1>8. \A b \in inflight : \A x \in b.reads : x[2] \notin TakeMoved(l, ps)
    <2> SUFFICES ASSUME NEW b \in inflight, NEW x \in b.reads, x[2] \in TakeMoved(l, ps)
                 PROVE  FALSE
      OBVIOUS
    <2>1. PICK p \in ps : table[l][p] = Private(x[2])
      BY DEF TakeMoved
    <2>2. alloc[x[2]] = l
      BY <1>6
    <2>3. x[1] \in Owners /\ alloc[x[2]] \in {x[1], "shared"} /\ Covered(b, x[1], x[2])
      BY DEF IndInv, BatchesOk
    <2>4. x[1] = l
      BY <2>2, <2>3
    <2>5. ~\E d \in deferred : d.kind = "release" /\ x[2] \in d.units
      <3>1. p \in Positions /\ table[l][p].k = "private" /\ table[l][p].u = x[2]
        BY <2>1 DEF Private
      <3> QED
        BY <3>1 DEF IndInv, DeferredOk
    <2> QED
      BY <1>1, <2>3, <2>4, <2>5 DEF Covered
  <1>9. /\ \A g \in Groups, r \in Rows : dbt[g][l][r].u = NONE
        /\ \A h \in handoff : h.o # l
    BY <1>3 DEF IndInv, LendingUnmapped
  <1>10. \A g \in Groups, r \in Rows : r \in ps => dbt[g][o][r].u = NONE
    <2> SUFFICES ASSUME NEW g \in Groups, NEW r \in Rows, r \in ps, dbt[g][o][r].u # NONE
                 PROVE  FALSE
      OBVIOUS
    <2>1. HoldsAt(o, r, dbt[g][o][r].u)
      BY DEF IndInv, TablesMapped
    <2>2. r \in Positions /\ table[o][r] = Empty
      OBVIOUS
    <2> QED
      BY <2>1, <2>2 DEF HoldsAt, Empty
  <1>11. \A h \in handoff : (h.o = o /\ h.p \in ps) => \E r \in requests : Names(r, h)
    <2> SUFFICES ASSUME NEW h \in handoff, h.o = o, h.p \in ps, ~\E r \in requests : Names(r, h)
                 PROVE  FALSE
      OBVIOUS
    <2>1. HoldsAt(h.o, h.p, h.u) /\ h.u \in AllUnits
      BY RequestTypes DEF IndInv, HandoffOk, RequestTyped
    <2>2. h.p \in Positions /\ table[o][h.p] = Empty
      OBVIOUS
    <2> QED
      BY <2>1, <2>2 DEF HoldsAt, Empty, AllUnits
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11

(* The rows GiveAll writes: o's entry at each position taken that no       *)
(* request under way names, when completions are handed on at once.        *)
LEMMA Take_Rows ==
  ASSUME NEW o \in Owners, NEW l \in Owners, NEW ps \in SUBSET Positions,
         GiveAll(TakeEntries(o, l, ps)),
         DOMAIN dbt = Groups, \A g \in Groups : DOMAIN dbt[g] = Owners,
         \A g \in Groups, q \in Owners : DOMAIN dbt[g][q] = Rows
  PROVE  /\ handoff' = IF Eager THEN handoff ELSE handoff \cup TakeEntries(o, l, ps)
         /\ DOMAIN dbt' = Groups
         /\ \A g \in Groups : DOMAIN dbt'[g] = Owners
         /\ \A g \in Groups, q \in Owners : DOMAIN dbt'[g][q] = Rows
         /\ \A g \in Groups, q \in Owners, r \in Rows :
              dbt'[g][q][r] =
                IF Eager /\ g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r))
                THEN [u |-> table[l][r].u, w |-> FALSE]
                ELSE dbt[g][q][r]
  <1>1. /\ \A h \in TakeEntries(o, l, ps) : h = TakeEntry(o, l, h.p) /\ h.p \in ps
        /\ \A p \in ps : TakeEntry(o, l, p) \in TakeEntries(o, l, ps)
        /\ \A p \in ps : TakeEntry(o, l, p).g = ogroup[o] /\ TakeEntry(o, l, p).o = o
                         /\ TakeEntry(o, l, p).p = p /\ TakeEntry(o, l, p).u = table[l][p].u
                         /\ TakeEntry(o, l, p).w = FALSE
    BY DEF TakeEntries, TakeEntry
  <1>2. CASE Eager
    <2>1. dbt' = [g \in Groups |-> [q \in Owners |-> [r \in Rows |->
                   IF \E h \in TakeEntries(o, l, ps) : /\ h.g = g /\ h.o = q /\ h.p = r
                                                      /\ ~\E x \in requests : Names(x, h)
                   THEN LET h == CHOOSE x \in TakeEntries(o, l, ps) : x.g = g /\ x.o = q /\ x.p = r
                        IN [u |-> h.u, w |-> h.w]
                   ELSE dbt[g][q][r]]]]
          /\ handoff' = handoff
      BY <1>2 DEF GiveAll
    (* The entry of a row is o's entry at a position taken, if any.        *)
    <2>2. \A g \in Groups, q \in Owners, r \in Rows :
            (\E h \in TakeEntries(o, l, ps) : /\ h.g = g /\ h.o = q /\ h.p = r
                                              /\ ~\E x \in requests : Names(x, h))
              <=> (g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r)))
      <3> SUFFICES ASSUME NEW g \in Groups, NEW q \in Owners, NEW r \in Rows
                   PROVE  (\E h \in TakeEntries(o, l, ps) : /\ h.g = g /\ h.o = q /\ h.p = r
                                                            /\ ~\E x \in requests : Names(x, h))
                            <=> (g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r)))
        OBVIOUS
      <3>1. ASSUME NEW h \in TakeEntries(o, l, ps), h.g = g, h.o = q, h.p = r,
                   ~\E x \in requests : Names(x, h)
            PROVE  g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r))
        <4>1. h = TakeEntry(o, l, r) /\ r \in ps
          BY <3>1, <1>1
        <4> QED
          BY <3>1, <4>1, <1>1 DEF Unnamed
      <3>2. ASSUME g = ogroup[o], q = o, r \in ps, Unnamed(TakeEntry(o, l, r))
            PROVE  \E h \in TakeEntries(o, l, ps) : /\ h.g = g /\ h.o = q /\ h.p = r
                                                   /\ ~\E x \in requests : Names(x, h)
        BY <3>2, <1>1 DEF Unnamed
      <3> QED
        BY <3>1, <3>2
    <2>3. \A g \in Groups, q \in Owners, r \in Rows :
            (g = ogroup[o] /\ q = o /\ r \in ps) =>
              (CHOOSE x \in TakeEntries(o, l, ps) : x.g = g /\ x.o = q /\ x.p = r) = TakeEntry(o, l, r)
      <3> SUFFICES ASSUME NEW g \in Groups, NEW q \in Owners, NEW r \in Rows,
                          g = ogroup[o], q = o, r \in ps
                   PROVE  (CHOOSE x \in TakeEntries(o, l, ps) : x.g = g /\ x.o = q /\ x.p = r)
                            = TakeEntry(o, l, r)
        OBVIOUS
      <3>1. \A x \in TakeEntries(o, l, ps) : (x.g = g /\ x.o = q /\ x.p = r) <=> x = TakeEntry(o, l, r)
        BY <1>1
      <3>2. \E x \in TakeEntries(o, l, ps) : x.g = g /\ x.o = q /\ x.p = r
        BY <1>1
      <3> QED
        BY <3>1, <3>2
    <2>4. \A g \in Groups, q \in Owners, r \in Rows :
            dbt'[g][q][r] =
              IF Eager /\ g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r))
              THEN [u |-> table[l][r].u, w |-> FALSE]
              ELSE dbt[g][q][r]
      BY <1>2, <2>1, <2>2, <2>3, <1>1
    <2> QED
      BY <1>2, <2>1, <2>4
  <1>3. CASE ~Eager
    <2>1. dbt' = dbt /\ handoff' = handoff \cup TakeEntries(o, l, ps)
      BY <1>3 DEF GiveAll
    <2> QED
      BY <1>3, <2>1
  <1> QED
    BY <1>2, <1>3

-----------------------------------------------------------------------------

LEMMA Take_Inv ==
  ASSUME IndInv, NEW o \in Owners, NEW l \in Owners, NEW ps \in SUBSET Positions,
         Take(o, l, ps), UNCHANGED rare
  PROVE  IndInv'
  <1>0. /\ UnitTyped /\ OwnerTyped /\ PlaneTyped /\ WorkTyped /\ RequestTyped
    BY UnitTypes, OwnerTypes, PlaneTypes, WorkTypes, RequestTypes
  <1>1. /\ ps # {} /\ o # l /\ Live(o) /\ OwnerEpoch[o] = OwnerEpoch[l]
        /\ ~Moving(o)
        /\ \A p \in ps : table[o][p] = Empty /\ ~CopyFor(o, p)
        /\ Standing(l) /\ ~Swapping(l)
        /\ \A p \in ps :
             /\ table[l][p] # Empty
             /\ LiesIn(table[l][p].u, ogroup[o]) \in valid[table[l][p].u]
             /\ ~\E d \in deferred : d.kind = "commit" /\ d.o = l /\ d.p = p
        /\ table' = TakeTable(o, l, ps)
        /\ tasks' = tasks
        /\ alloc' = [u \in AllUnits |-> IF \E p \in ps : table[l][p] = Private(u) THEN o ELSE alloc[u]]
        /\ GiveAll(TakeEntries(o, l, ps))
        /\ UNCHANGED <<free, ostate, ogroup, oslot, cache, hcache, deferred, copies, ncopy, trial,
                       member, valid, vis, launched, inflight, requests, sharedKey, remote, lost,
                       bad>>
    BY Take_Effect DEF Live, rare
  <1> DEFINE M == TakeMoved(l, ps)
             E == TakeEntries(o, l, ps)
  <1>2. /\ Live(l) /\ Lending(l) /\ ~Importing(l) /\ ~Lending(o) /\ ~Importing(o)
        /\ ogroup[o] \in Groups /\ GroupEpoch[ogroup[o]] = OwnerEpoch[o]
        /\ OwnerEpoch[o] \notin lost
        /\ \A p \in ps :
             /\ table[l][p] = Private(table[l][p].u) \/ table[l][p] = Shared(table[l][p].u)
             /\ table[l][p].u \in Units
             /\ table[l][p].k = "private" => alloc[table[l][p].u] = l
             /\ table[l][p].k = "shared" => alloc[table[l][p].u] = "shared"
        /\ \A u \in M : u \in Units /\ alloc[u] = l
        /\ \A c \in copies : c.o # l
        /\ \A b \in inflight : \A x \in b.reads : x[2] \notin M
        /\ \A g \in Groups, r \in Rows : dbt[g][l][r].u = NONE
        /\ \A h \in handoff : h.o # l
        /\ \A g \in Groups, r \in Rows : r \in ps => dbt[g][o][r].u = NONE
        /\ \A h \in handoff : (h.o = o /\ h.p \in ps) => \E r \in requests : Names(r, h)
    BY <1>1, Take_Facts
  <1>3. /\ handoff' = IF Eager THEN handoff ELSE handoff \cup E
        /\ DOMAIN dbt' = Groups
        /\ \A g \in Groups : DOMAIN dbt'[g] = Owners
        /\ \A g \in Groups, q \in Owners : DOMAIN dbt'[g][q] = Rows
        /\ \A g \in Groups, q \in Owners, r \in Rows :
             dbt'[g][q][r] =
               IF Eager /\ g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r))
               THEN [u |-> table[l][r].u, w |-> FALSE]
               ELSE dbt[g][q][r]
        /\ \A h \in E : h = TakeEntry(o, l, h.p) /\ h.p \in ps
        /\ \A p \in ps : TakeEntry(o, l, p) \in E
    <2>1. /\ DOMAIN dbt = Groups
          /\ \A g \in Groups : DOMAIN dbt[g] = Owners
          /\ \A g \in Groups, q \in Owners : DOMAIN dbt[g][q] = Rows
      BY <1>0 DEF PlaneTyped
    <2> QED
      BY <1>1, <2>1, Take_Rows DEF TakeEntries, TakeEntry
  (* The owners' tables after the step, entry by entry.                     *)
  <1>4. /\ \A p \in ps : table'[o][p] = table[l][p] /\ table'[l][p] = Empty
        /\ \A q \in Owners, p \in Positions :
             ~((q = o \/ q = l) /\ p \in ps) => table'[q][p] = table[q][p]
        /\ DOMAIN table' = Owners /\ \A q \in Owners : DOMAIN table'[q] = Positions
    <2>1. DOMAIN table = Owners /\ \A q \in Owners : DOMAIN table[q] = Positions
      BY <1>0 DEF OwnerTyped
    <2> QED
      BY <1>1, <2>1 DEF TakeTable
  (* The blocks the tables name together stay the same.                    *)
  <1>5. \A u \in AllUnits :
          (\E q \in Owners, p \in Positions : table'[q][p].u = u)
            <=> (\E q \in Owners, p \in Positions : table[q][p].u = u)
    <2> SUFFICES ASSUME NEW u \in AllUnits
                 PROVE  (\E q \in Owners, p \in Positions : table'[q][p].u = u)
                          <=> (\E q \in Owners, p \in Positions : table[q][p].u = u)
      OBVIOUS
    <2>1. u # NONE /\ Empty.u = NONE
      BY DEF AllUnits, Empty
    <2>2. ASSUME NEW q \in Owners, NEW p \in Positions, table'[q][p].u = u
          PROVE  \E q2 \in Owners, p2 \in Positions : table[q2][p2].u = u
      <3>1. CASE q = o /\ p \in ps
        BY <3>1, <2>2, <1>4
      <3>2. CASE q = l /\ p \in ps
        BY <3>2, <2>2, <2>1, <1>4
      <3>3. CASE ~((q = o \/ q = l) /\ p \in ps)
        BY <3>3, <2>2, <1>4
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>3. ASSUME NEW q \in Owners, NEW p \in Positions, table[q][p].u = u
          PROVE  \E q2 \in Owners, p2 \in Positions : table'[q2][p2].u = u
      <3>1. CASE q = l /\ p \in ps
        BY <3>1, <2>3, <1>4
      <3>2. CASE q = o /\ p \in ps
        BY <3>2, <2>3, <2>1, <1>1
      <3>3. CASE ~((q = o \/ q = l) /\ p \in ps)
        BY <3>3, <2>3, <1>4
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>2, <2>3
  <1>6. \A u \in AllUnits : Held(u)' <=> Held(u)
    BY <1>1, <1>5 DEF Held, HeldIn
  <1>7. /\ \A u \in AllUnits : alloc'[u] = IF u \in M THEN o ELSE alloc[u]
        /\ M \subseteq Units
    BY <1>1, <1>2 DEF TakeMoved
  (* A private block of o, or of an owner other than l, or a shared block, *)
  (* does not move.                                                         *)
  <1>8. /\ \A q \in Owners, p \in Positions :
             table[q][p].k = "private" /\ q # l => table[q][p].u \notin M
        /\ \A u \in M : alloc[u] = l
    BY <1>2 DEF IndInv, Tables
  <1>9. /\ HandoffTasks' = HandoffTasks /\ Crossings' = Crossings /\ TaskUnits' \subseteq TaskUnits
        /\ \A q : Lending(q)' = Lending(q) /\ Importing(q)' = Importing(q)
        /\ \A q : (\E t \in tasks' : t.kind = "lend" /\ t.o = q)
                    <=> (\E t \in tasks : t.kind = "lend" /\ t.o = q)
        /\ ReadsKept
    BY <1>1, HandoffTasksFrame, HandoffTasksSame DEF Lending, Importing, ReadsKept
  <1>10. TypeInv'
    <2>1. UnitTyped'
      BY <1>0, <1>1, <1>7 DEF UnitTyped
    <2>2. OwnerTyped'
      <3>1. \A q \in Owners, p \in Positions :
              \/ table'[q][p] = Empty
              \/ table'[q][p] = Private(table'[q][p].u) /\ table'[q][p].u \in Units
              \/ table'[q][p] = Shared(table'[q][p].u) /\ table'[q][p].u \in Units
        <4> SUFFICES ASSUME NEW q \in Owners, NEW p \in Positions
                     PROVE  \/ table'[q][p] = Empty
                            \/ table'[q][p] = Private(table'[q][p].u) /\ table'[q][p].u \in Units
                            \/ table'[q][p] = Shared(table'[q][p].u) /\ table'[q][p].u \in Units
          OBVIOUS
        <4>1. CASE q = o /\ p \in ps
          BY <4>1, <1>4, <1>0 DEF OwnerTyped
        <4>2. CASE q = l /\ p \in ps
          BY <4>2, <1>4
        <4>3. CASE ~((q = o \/ q = l) /\ p \in ps)
          BY <4>3, <1>4, <1>0 DEF OwnerTyped
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <3>1, <1>0, <1>1, <1>4 DEF OwnerTyped
    <2>3. PlaneTyped'
      <3>1. \A g \in Groups, q \in Owners, r \in Rows : dbt'[g][q][r].u \in AllUnits \cup {NONE}
        BY <1>0, <1>2, <1>3 DEF PlaneTyped, AllUnits
      <3> QED
        BY <1>0, <1>1, <1>3, <3>1 DEF PlaneTyped
    <2>4. WorkTyped'
      BY <1>0, <1>1 DEF WorkTyped
    <2>5. RequestTyped'
      <3>1. \A h \in E : h.g \in Groups /\ h.o \in Owners /\ h.p \in Rows /\ h.u \in AllUnits
        BY <1>2, <1>3 DEF TakeEntry, Rows, AllUnits
      <3> QED
        BY <1>0, <1>1, <1>3, <3>1 DEF RequestTyped
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, TypeInvNext
  <1>11. FreeClean' /\ NoLeak' /\ Outside' /\ Regions'
    <2>1. \A u \in M : u \notin free /\ u \in member
      <3>1. \A u \in M : Held(u) /\ u \in AllUnits
        <4> SUFFICES ASSUME NEW u \in M PROVE Held(u) /\ u \in AllUnits
          OBVIOUS
        <4>1. PICK p \in ps : table[l][p] = Private(u)
          BY DEF TakeMoved
        <4> QED
          BY <4>1 DEF Held, HeldIn, Private, TakeMoved
      <3> QED
        BY <3>1 DEF IndInv, FreeClean, NoLeak, InRegion
    <2>2. FreeClean'
      BY <1>0, <1>1, <1>6, <1>7, <2>1 DEF IndInv, FreeClean, UnitTyped
    <2>3. NoLeak'
      BY <1>1, <1>6 DEF IndInv, NoLeak, InRegion
    <2>4. Outside'
      BY <1>1, <1>7, <2>1 DEF IndInv, Outside
    <2>5. Regions'
      BY <1>1 DEF IndInv, Regions, OneRegion
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5
  <1>12. AllocOwner' /\ SharedIff' /\ SharedCached' /\ CacheShared'
    <2>1. \A u \in M : sharedKey[u] = NONE
      BY <1>8, <1>7 DEF IndInv, SharedIff, AllUnits
    <2>2. AllocOwner'
      BY <1>1, <1>7 DEF IndInv, AllocOwner, Live
    <2>3. SharedIff'
      BY <1>1, <1>7, <1>8, <2>1 DEF IndInv, SharedIff
    <2>4. SharedCached'
      BY <1>1, <1>7, <1>8 DEF IndInv, SharedCached
    <2>5. CacheShared'
      BY <1>1 DEF IndInv, CacheShared
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5
  <1>13. Tables'
    <2> SUFFICES ASSUME NEW q \in Owners, NEW p \in Positions
                 PROVE  /\ table'[q][p].k = "none" => table'[q][p].u = NONE
                        /\ table'[q][p].k = "private" =>
                             table'[q][p].u \in Units /\ alloc'[table'[q][p].u] = q
                        /\ table'[q][p].k = "shared" =>
                             table'[q][p].u \in Units /\ alloc'[table'[q][p].u] = "shared"
                        /\ table'[q][p].k # "none" => ostate'[q] = "live"
                        /\ \A r \in Positions :
                             (table'[q][p].k = "private" /\ table'[q][r].u = table'[q][p].u) => p = r
                        /\ table'[q][p].u # NONE =>
                             LiesIn(table'[q][p].u, ogroup'[q]) \in valid'[table'[q][p].u]
      BY DEF Tables, Live
    <2>0. \A x \in Owners, y \in Positions :
            /\ table[x][y].k = "none" => table[x][y].u = NONE
            /\ table[x][y].k = "private" => table[x][y].u \in Units /\ alloc[table[x][y].u] = x
            /\ table[x][y].k = "shared" => table[x][y].u \in Units /\ alloc[table[x][y].u] = "shared"
            /\ table[x][y].k # "none" => Live(x)
            /\ \A r \in Positions :
                 (table[x][y].k = "private" /\ table[x][r].u = table[x][y].u) => y = r
            /\ table[x][y].u # NONE => LiesIn(table[x][y].u, ogroup[x]) \in valid[table[x][y].u]
      BY DEF IndInv, Tables
    <2>1. CASE q = o /\ p \in ps
      <3>1. table'[o][p] = table[l][p] /\ table[l][p].u \in Units
        BY <2>1, <1>4, <1>2
      <3>2. table[l][p].k = "private" => table[l][p].u \in M /\ alloc'[table[l][p].u] = o
        <4> SUFFICES ASSUME table[l][p].k = "private"
                     PROVE  table[l][p].u \in M /\ alloc'[table[l][p].u] = o
          OBVIOUS
        <4>1. table[l][p] = Private(table[l][p].u)
          BY <2>1, <1>2 DEF Private, Shared
        <4> QED
          BY <4>1, <3>1, <2>1, <1>7 DEF TakeMoved, AllUnits
      <3>3. table[l][p].k = "shared" => alloc'[table[l][p].u] = "shared"
        BY <2>1, <1>2, <1>7, <1>8, <3>1 DEF AllUnits
      (* The private block taken is l's: no other position of o's table      *)
      (* names it, nor does a position o takes name a block of o's.          *)
      <3>4. \A r \in Positions :
              (table[l][p].k = "private" /\ table'[o][r].u = table[l][p].u) => p = r
        <4> SUFFICES ASSUME NEW r \in Positions, table[l][p].k = "private",
                            table'[o][r].u = table[l][p].u
                     PROVE  p = r
          OBVIOUS
        <4>1. alloc[table[l][p].u] = l
          BY <2>1, <1>2
        <4>2. CASE r \in ps
          <5>1. table[l][r].u = table[l][p].u
            BY <4>2, <1>4
          <5> QED
            BY <5>1, <2>0, <2>1
        <4>3. CASE r \notin ps
          <5>1. table[o][r].u = table[l][p].u
            BY <4>3, <1>4
          <5>2. table[o][r].u # NONE
            BY <5>1, <3>1
          <5>3. table[o][r].k \in {"private", "shared"}
            BY <5>2, <2>0, <1>0, <1>1 DEF OwnerTyped, Empty, Private, Shared
          <5> QED
            BY <5>1, <5>3, <4>1, <2>0, <1>1
        <4> QED
          BY <4>2, <4>3
      <3>5. table[l][p].u # NONE => LiesIn(table[l][p].u, ogroup[o]) \in valid[table[l][p].u]
        BY <2>1, <1>1
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3, <3>4, <3>5, <2>0, <1>1 DEF Live
    <2>2. CASE q = l /\ p \in ps
      BY <2>2, <1>4 DEF Empty
    <2>3. CASE ~((q = o \/ q = l) /\ p \in ps)
      <3>1. table'[q][p] = table[q][p]
        BY <2>3, <1>4
      <3>2. table[q][p].k = "private" => table[q][p].u \notin M
        <4> SUFFICES ASSUME table[q][p].k = "private", table[q][p].u \in M PROVE FALSE
          OBVIOUS
        <4>1. alloc[table[q][p].u] = q /\ alloc[table[q][p].u] = l
          BY <2>0, <1>8
        <4>2. q = l
          BY <4>1
        <4>3. PICK p2 \in ps : table[l][p2] = Private(table[q][p].u)
          BY DEF TakeMoved
        <4>4. p2 = p
          BY <4>2, <4>3, <2>0 DEF Private
        <4> QED
          BY <4>2, <4>4, <2>3
      <3>3. table[q][p].k = "shared" => table[q][p].u \notin M
        BY <2>0, <1>8
      <3>4. \A r \in Positions :
              (table[q][p].k = "private" /\ table'[q][r].u = table[q][p].u) => p = r
        <4> SUFFICES ASSUME NEW r \in Positions, table[q][p].k = "private",
                            table'[q][r].u = table[q][p].u
                     PROVE  p = r
          OBVIOUS
        <4>1. table[q][p].u # NONE /\ alloc[table[q][p].u] = q
          BY <2>0
        <4>2. CASE ~((q = o \/ q = l) /\ r \in ps)
          BY <4>2, <1>4, <2>0
        <4>3. CASE q = o /\ r \in ps
          <5>1. table[l][r].u = table[q][p].u
            BY <4>3, <1>4
          <5>2. table[l][r].k \in {"private", "shared"}
            BY <5>1, <4>1, <2>0, <1>0, <1>1 DEF OwnerTyped, Empty, Private, Shared
          <5> QED
            BY <5>1, <5>2, <4>1, <4>3, <2>0, <1>1
        <4>4. CASE q = l /\ r \in ps
          BY <4>4, <4>1, <1>4 DEF Empty
        <4> QED
          BY <4>2, <4>3, <4>4
      <3>5. table[q][p].u # NONE => table[q][p].u \in AllUnits
        BY <1>0 DEF OwnerTyped, Empty, Private, Shared, AllUnits
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5, <2>0, <1>1, <1>7 DEF Live
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>14. OwnersOk'
    <2>1. \A q \in Owners : oslot[q] \in Slots => oslot[q] \notin M /\ alloc'[oslot[q]] = alloc[oslot[q]]
      BY <1>7 DEF AllUnits
    <2>2. \A q \in Owners : ~Live(q) => q # o /\ q # l
      BY <1>1, <1>2
    <2>3. \A q \in Owners : Live(q)' =>
            /\ ogroup'[q] \in Groups
            /\ GroupEpoch[ogroup'[q]] = OwnerEpoch[q]
            /\ OwnerEpoch[q] \notin lost'
            /\ trial'[OwnerEpoch[q]] # "rolled"
            /\ oslot'[q] \in Slots
            /\ alloc'[oslot'[q]] = q
            /\ SlotGroup[oslot'[q]] = ogroup'[q]
      BY <1>1, <2>1 DEF IndInv, OwnersOk, Live
    <2>4. \A q \in Owners : ~Live(q)' => oslot'[q] = NONE /\ \A p \in Positions : table'[q][p] = Empty
      <3> SUFFICES ASSUME NEW q \in Owners, ~Live(q)'
                   PROVE  oslot'[q] = NONE /\ \A p \in Positions : table'[q][p] = Empty
        OBVIOUS
      <3>1. ~Live(q) /\ q # o /\ q # l
        BY <1>1, <2>2 DEF Live
      <3>2. oslot[q] = NONE /\ \A p \in Positions : table[q][p] = Empty
        BY <3>1 DEF IndInv, OwnersOk
      <3> QED
        BY <3>1, <3>2, <1>1, <1>4
    <2> QED
      BY <2>3, <2>4 DEF OwnersOk
  <1>15. DeferredOk'
    <2>1. SUFFICES ASSUME NEW d \in deferred PROVE DeferOk(d)'
      BY <1>1, DeferredOkEach
    <2>2. DeferOk(d)
      BY DeferredOkEach DEF IndInv
    (* A commit of a block that moves would name l's position, which Take  *)
    (* refuses; so a commit's block stays where it was.                     *)
    <2>3. d.kind = "commit" =>
            /\ \A u \in d.units : u \notin M
            /\ \A q \in Owners, p \in Positions : table'[q][p].u \in d.units => table'[q][p] = table[q][p]
      <3> SUFFICES ASSUME d.kind = "commit"
                   PROVE  /\ \A u \in d.units : u \notin M
                          /\ \A q \in Owners, p \in Positions :
                               table'[q][p].u \in d.units => table'[q][p] = table[q][p]
        OBVIOUS
      <3>1. \A q \in Owners, p \in Positions :
              table[q][p].u \in d.units => q = d.o /\ p = d.p /\ table[q][p].k = "private"
        BY <2>2 DEF DeferOk
      <3>2. \A p \in ps : table[l][p].u \notin d.units
        BY <3>1, <1>1
      <3>3. \A u \in d.units : u \notin M
        BY <3>2 DEF TakeMoved, Private
      <3>4. \A q \in Owners, p \in Positions : table'[q][p].u \in d.units => table'[q][p] = table[q][p]
        <4> SUFFICES ASSUME NEW q \in Owners, NEW p \in Positions, table'[q][p].u \in d.units
                     PROVE  table'[q][p] = table[q][p]
          OBVIOUS
        <4>1. d.units \subseteq AllUnits
          BY <1>0 DEF WorkTyped
        <4>2. CASE q = o /\ p \in ps
          BY <4>2, <1>4, <3>2
        <4>3. CASE q = l /\ p \in ps
          BY <4>3, <4>1, <1>4 DEF Empty, AllUnits
        <4>4. CASE ~((q = o \/ q = l) /\ p \in ps)
          BY <4>4, <1>4
        <4> QED
          BY <4>2, <4>3, <4>4
      <3> QED
        BY <3>3, <3>4
    (* What a release holds is no private block of any table, before or    *)
    (* after: the private blocks that move were l's.                        *)
    <2>4. d.kind = "release" =>
            \A q \in Owners, p \in Positions :
              table'[q][p].k = "private" => table'[q][p].u \notin d.units
      <3> SUFFICES ASSUME d.kind = "release", NEW q \in Owners, NEW p \in Positions,
                          table'[q][p].k = "private"
                   PROVE  table'[q][p].u \notin d.units
        OBVIOUS
      <3>1. \A x \in Owners, y \in Positions :
              table[x][y].k = "private" => table[x][y].u \notin d.units
        BY <2>2 DEF DeferOk
      <3>2. CASE q = o /\ p \in ps
        BY <3>2, <3>1, <1>4
      <3>3. CASE q = l /\ p \in ps
        BY <3>3, <1>4 DEF Empty
      <3>4. CASE ~((q = o \/ q = l) /\ p \in ps)
        BY <3>4, <3>1, <1>4
      <3> QED
        BY <3>2, <3>3, <3>4
    <2>5. \A u \in d.units : u \notin M => alloc'[u] = alloc[u]
      BY <1>0, <1>7 DEF WorkTyped
    <2> QED
      BY <1>1, <1>9, <2>2, <2>3, <2>4, <2>5 DEF DeferOk
  <1>16. CopiesOk'
    <2>1. \A c \in copies : c.read \notin M /\ c.write \notin M
      <3> SUFFICES ASSUME NEW c \in copies PROVE c.read \notin M /\ c.write \notin M
        OBVIOUS
      <3>1. CopyOk(c) /\ c.o # l
        BY <1>2, CopiesOkEach DEF IndInv
      <3>2. alloc[c.read] # l \/ c.read \notin Units
        BY <3>1 DEF CopyOk
      <3>3. ~c.fill => alloc[c.write] # l \/ c.write \notin Units
        BY <3>1 DEF CopyOk
      <3>4. c.fill => c.write \notin M
        <4> SUFFICES ASSUME c.fill PROVE c.write \notin M
          OBVIOUS
        <4>1. \/ c.kind = "load" /\ cache[c.k] = c.write
              \/ c.write \in Slots
              \/ c.write \in HostUnits
          BY <3>1 DEF CopyOk
        <4>2. c.kind = "load" /\ cache[c.k] = c.write => alloc[c.write] = "shared"
          <5> SUFFICES ASSUME c.kind = "load", cache[c.k] = c.write PROVE alloc[c.write] = "shared"
            OBVIOUS
          <5>1. c.k \in Keys /\ c.write \in AllUnits
            BY <1>0 DEF WorkTyped
          <5>2. c.write # NONE
            BY <5>1 DEF AllUnits
          <5> QED
            BY <5>1, <5>2 DEF IndInv, CacheShared, SharedIff, AllUnits
        <4> QED
          BY <4>1, <4>2, <1>7, <1>8 DEF AllUnits
      <3> QED
        BY <3>2, <3>3, <3>4, <1>7, <1>8
    <2>2. \A c \in copies : alloc'[c.read] = alloc[c.read] /\ alloc'[c.write] = alloc[c.write]
      BY <2>1, <1>0, <1>7 DEF WorkTyped
    <2>3. \A c \in copies : ~c.fill => \A q \in Owners, r \in Positions : table'[q][r].u # c.write
      <3>1. \A c \in copies : ~c.fill => \A q \in Owners, r \in Positions : table[q][r].u # c.write
        BY DEF IndInv, CopiesOk
      <3>2. \A c \in copies : c.write \in AllUnits
        BY <1>0 DEF WorkTyped
      <3> QED
        BY <3>1, <3>2, <1>5
    <2>4. \A c \in copies : c.kind \in {"clone", "load", "swap"} => table'[c.o][c.p] = table[c.o][c.p]
      <3> SUFFICES ASSUME NEW c \in copies, c.kind \in {"clone", "load", "swap"}
                   PROVE  table'[c.o][c.p] = table[c.o][c.p]
        OBVIOUS
      <3>1. CopyOk(c) /\ c.o # l
        BY <1>2, CopiesOkEach DEF IndInv
      <3>2. c.o \in Owners /\ c.p \in Positions
        BY <3>1 DEF CopyOk
      (* A swap's owner is lent while it is attached; o is not.              *)
      <3>3. c.o = o => c.p \notin ps
        <4> SUFFICES ASSUME c.o = o, c.p \in ps PROVE FALSE
          OBVIOUS
        <4>1. CASE c.kind \in {"clone", "load"}
          BY <4>1, <1>1 DEF CopyFor
        <4>2. CASE c.kind = "swap"
          <5>1. \E t \in tasks : t.kind = "lend" /\ t.o = o
            BY <4>2, <3>1, <1>1 DEF CopyOk
          <5> QED
            BY <5>1, <1>2 DEF Lending
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>1, <3>2, <3>3, <1>4
    <2> QED
      BY <1>1, <1>9, <2>2, <2>3, <2>4, CopiesStay DEF IndInv
  <1>17. TasksOk'
    <2>1. SUFFICES ASSUME NEW t \in tasks PROVE TaskOk(t)'
      BY <1>1, TasksOkEach
    <2>2. TaskOk(t)
      BY TasksOkEach DEF IndInv
    <2>3. t.units \subseteq AllUnits
      BY <1>0 DEF WorkTyped
    (* A block an import wrote, a host block, and a block a prefetch takes  *)
    (* are no table's, so none moves.                                       *)
    <2>4. /\ t.kind \in {"import", "lost"} => \A u \in t.writes : u \notin M /\ alloc'[u] = alloc[u]
          /\ \A u \in t.units : u \in HostUnits => u \notin M /\ alloc'[u] = alloc[u]
          /\ t.h # NONE => alloc'[t.h] = alloc[t.h]
      <3>1. t.kind \in {"import", "lost"} =>
              \A u \in t.writes : \A q \in Owners, r \in Positions : table[q][r].u # u
        BY <2>2 DEF TaskOk, OrphanOk
      <3>2. \A u \in M : \E p \in ps : table[l][p].u = u
        BY DEF TakeMoved, Private
      <3>3. t.writes \subseteq AllUnits /\ t.h \in HostUnits \cup {NONE}
        BY <1>0 DEF WorkTyped
      <3> QED
        BY <3>1, <3>2, <3>3, <1>7, <2>3 DEF AllUnits
    <2>5. t.kind = "import" =>
            /\ \A u \in t.writes : \A q \in Owners, r \in Positions : table'[q][r].u # u
            /\ Live(t.o) => \A x \in t.places : table'[t.o][x[1]] = table[t.o][x[1]]
      <3> SUFFICES ASSUME t.kind = "import"
                   PROVE  /\ \A u \in t.writes : \A q \in Owners, r \in Positions : table'[q][r].u # u
                          /\ Live(t.o) => \A x \in t.places : table'[t.o][x[1]] = table[t.o][x[1]]
        OBVIOUS
      <3>1. /\ \A u \in t.writes : \A q \in Owners, r \in Positions : table[q][r].u # u
            /\ t.writes \subseteq AllUnits /\ t.o \in Owners /\ t.places \subseteq Positions \X Units
        BY <2>2, <1>0 DEF TaskOk, WorkTyped
      <3>2. t.o # o /\ t.o # l
        BY <1>2 DEF Importing
      <3> QED
        BY <3>1, <3>2, <1>4, <1>5
    <2>6. t.kind = "lost" => \A u \in t.writes : \A q \in Owners, r \in Positions : table'[q][r].u # u
      <3> SUFFICES ASSUME t.kind = "lost" PROVE \A u \in t.writes : \A q \in Owners, r \in Positions : table'[q][r].u # u
        OBVIOUS
      <3>1. \A u \in t.writes : \A q \in Owners, r \in Positions : table[q][r].u # u
        BY <2>2 DEF TaskOk, OrphanOk
      <3>2. t.writes \subseteq AllUnits
        BY <1>0 DEF WorkTyped
      <3> QED
        BY <3>1, <3>2, <1>5
    (* A lend's empty positions stay empty: only l's lend may hold a        *)
    (* position Take empties, and o lends nothing.                          *)
    <2>7. t.kind = "lend" => \A x \in t.places : table'[t.o][x[1]] = Empty
      <3> SUFFICES ASSUME t.kind = "lend", NEW x \in t.places PROVE table'[t.o][x[1]] = Empty
        OBVIOUS
      <3>1. table[t.o][x[1]] = Empty /\ t.o \in Owners /\ x[1] \in Positions
        BY <2>2 DEF TaskOk, HostHeld
      <3>2. t.o # o
        BY <1>2 DEF Lending
      <3> QED
        BY <3>1, <3>2, <1>4
    <2>8. (t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE)) => HostHeld(t)'
      <3> SUFFICES ASSUME t.kind = "lend" \/ (t.kind = "borrow" /\ t.to # NONE) PROVE HostHeld(t)'
        OBVIOUS
      <3>1. HostHeld(t)
        BY <2>2 DEF TaskOk
      <3>2. t.units \subseteq HostUnits
        BY <3>1 DEF HostHeld
      <3> QED
        BY <3>1, <3>2, <2>4, <1>1 DEF HostHeld
    <2>9. \A u \in Reads(t) :
            /\ alloc'[u] \in Owners \cup {"shared"}
            /\ valid'[u] # {}
            /\ u \in HostUnits => alloc'[u] \in Owners
      <3> SUFFICES ASSUME NEW u \in Reads(t)
                   PROVE  /\ alloc'[u] \in Owners \cup {"shared"}
                          /\ valid'[u] # {}
                          /\ u \in HostUnits => alloc'[u] \in Owners
        OBVIOUS
      <3>1. /\ alloc[u] \in Owners \cup {"shared"} /\ valid[u] # {}
            /\ u \in HostUnits => alloc[u] \in Owners
        BY <2>2 DEF TaskOk
      <3>2. u \in t.units
        BY DEF Reads
      <3> QED
        BY <3>1, <3>2, <2>3, <2>4, <1>1, <1>7
    <2>10. t.kind = "lost" => OrphanOk(t)'
      <3> SUFFICES ASSUME t.kind = "lost" PROVE OrphanOk(t)'
        OBVIOUS
      <3>1. OrphanOk(t)
        BY <2>2 DEF TaskOk
      <3> QED
        BY <3>1, <2>4, <2>6, <1>1 DEF OrphanOk
    <2>11. t.kind = "import" => \A u \in t.writes : alloc'[u] = alloc[u]
      BY <2>4
    <2>12. t.kind = "prefetch" => alloc'[t.h] = alloc[t.h]
      <3>1. t.kind = "prefetch" => t.h # NONE
        BY <2>2 DEF TaskOk
      <3> QED
        BY <3>1, <2>4
    (* What TaskOk states of t, kind by kind, after the step.                *)
    <2>13. CASE t.kind \in {"import", "lost"}
      BY <2>13, <2>2, <2>5, <2>9, <2>10, <2>11, <1>1, <1>9 DEF TaskOk, Live, CopyFor
    <2>14. CASE t.kind \in {"lend", "borrow"}
      BY <2>14, <2>2, <2>7, <2>8, <2>9, <1>1, <1>9 DEF TaskOk, Live
    <2>15. CASE t.kind \notin {"import", "lost", "lend", "borrow"}
      BY <2>15, <2>2, <2>12, <1>1 DEF TaskOk, Live, Reads
    <2> QED
      BY <2>13, <2>14, <2>15
  <1>18. LendingUnmapped' /\ LostOk'
    <2>1. LendingUnmapped'
      <3> SUFFICES ASSUME NEW q \in Owners, Lending(q)'
                   PROVE  /\ \A g \in Groups, r \in Rows : dbt'[g][q][r].u = NONE
                          /\ \A h \in handoff' : h.o # q
                          /\ \A d, e \in deferred :
                               (d.kind = "lend" /\ e.kind = "lend" /\ d.o = q /\ e.o = q) => d = e
        BY <1>1 DEF LendingUnmapped
      <3>1. Lending(q) /\ q # o
        BY <1>9, <1>2
      <3>2. \A h \in E : h.o = o
        BY <1>3 DEF TakeEntry
      <3> QED
        BY <1>3, <3>1, <3>2 DEF IndInv, LendingUnmapped
    <2>2. LostOk'
      <3>1. \A h \in E : h.g = ogroup[o] /\ GroupEpoch[h.g] \notin lost
        BY <1>2, <1>3 DEF TakeEntry
      <3>2. \A g \in Groups, q \in Owners, r \in Rows :
              dbt'[g][q][r].u # NONE => dbt[g][q][r].u # NONE \/ g = ogroup[o]
        BY <1>3
      <3> QED
        BY <1>1, <1>2, <1>3, <3>1, <3>2 DEF IndInv, LostOk
    <2> QED
      BY <2>1, <2>2
  (* The executors' tables: a new entry is o's read-only entry of the block *)
  (* it took; every other entry is as it was, at a row whose block stays.   *)
  <1>19. TablesMapped'
    <2> SUFFICES ASSUME NEW g \in Groups, NEW q \in Owners, NEW r \in Rows, dbt'[g][q][r].u # NONE
                 PROVE  /\ ostate'[q] = "live"
                        /\ \/ ogroup'[q] = g
                           \/ ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w)'
                        /\ IF r = SLOT THEN oslot'[q] = dbt'[g][q][r].u
                                       ELSE table'[q][r].u = dbt'[g][q][r].u
                        /\ (r \in Positions /\ dbt'[g][q][r].w) =>
                             /\ table'[q][r].k = "private"
                             /\ ~\E d \in deferred' :
                                   d.kind \in {"commit", "replicate"} /\ dbt'[g][q][r].u \in d.units
                             /\ ~\E x \in tasks' : x.kind = "replicate" /\ dbt'[g][q][r].u \in x.units
                             /\ ~\E x \in tasks' : dbt'[g][q][r].u \in Reads(x)
      BY DEF TablesMapped, Live, HoldsAt
    <2>1. CASE Eager /\ g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r))
      <3>1. dbt'[g][q][r] = [u |-> table[l][r].u, w |-> FALSE]
        BY <2>1, <1>3
      <3>2. r \in Positions /\ r # SLOT /\ table'[o][r] = table[l][r]
        BY <2>1, <1>4
      <3> QED
        BY <1>1, <2>1, <3>1, <3>2 DEF Live
    <2>2. CASE ~(Eager /\ g = ogroup[o] /\ q = o /\ r \in ps /\ Unnamed(TakeEntry(o, l, r)))
      <3>1. dbt'[g][q][r] = dbt[g][q][r]
        BY <2>2, <1>3
      <3>2. /\ Live(q)
            /\ ogroup[q] = g \/ ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w)
            /\ HoldsAt(q, r, dbt[g][q][r].u)
            /\ (r \in Positions /\ dbt[g][q][r].w) =>
                 /\ table[q][r].k = "private"
                 /\ ~\E d \in deferred :
                       d.kind \in {"commit", "replicate"} /\ dbt[g][q][r].u \in d.units
                 /\ ~\E x \in tasks : x.kind = "replicate" /\ dbt[g][q][r].u \in x.units
                 /\ ~\E x \in tasks : dbt[g][q][r].u \in Reads(x)
        BY <3>1 DEF IndInv, TablesMapped
      <3>3. ~((q = o \/ q = l) /\ r \in ps)
        BY <3>1, <1>2
      <3>4. r \in Positions => table'[q][r] = table[q][r]
        BY <3>3, <1>4
      <3>5. ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w) =>
              ReaderRow(g, q, r, dbt[g][q][r].u, dbt[g][q][r].w)'
        BY <1>1, <3>1 DEF ReaderRow, ReadersOf, Mem
      <3>6. IF r = SLOT THEN oslot'[q] = dbt'[g][q][r].u ELSE table'[q][r].u = dbt'[g][q][r].u
        BY <3>1, <3>2, <3>4, <1>1 DEF HoldsAt, Rows
      <3> QED
        BY <1>1, <3>1, <3>2, <3>4, <3>5, <3>6 DEF Live
    <2> QED
      BY <2>1, <2>2
  <1>20. HandoffOk'
    <2> SUFFICES ASSUME NEW y \in handoff'
                 PROVE  /\ y.o \in Owners /\ y.g \in Groups /\ GroupEpoch[y.g] = OwnerEpoch[y.o]
                        /\ Unnamed(y) =>
                             /\ ostate'[y.o] = "live"
                             /\ ogroup'[y.o] = y.g \/ ReaderRow(y.g, y.o, y.p, y.u, y.w)'
                             /\ IF y.p = SLOT THEN oslot'[y.o] = y.u ELSE table'[y.o][y.p].u = y.u
                             /\ (y.p \in Positions /\ y.w) =>
                                  /\ table'[y.o][y.p].k = "private"
                                  /\ ~\E d \in deferred' :
                                        d.kind \in {"commit", "replicate"} /\ y.u \in d.units
                                  /\ ~\E x \in tasks' : x.kind = "replicate" /\ y.u \in x.units
                                  /\ ~\E x \in tasks' : y.u \in Reads(x)
      BY <1>1 DEF HandoffOk, Live, Unnamed, HoldsAt
    <2>1. CASE y \in E
      <3>1. y = TakeEntry(o, l, y.p) /\ y.p \in ps
        BY <2>1, <1>3
      <3>2. /\ y.o = o /\ y.g = ogroup[o] /\ y.u = table[l][y.p].u /\ ~y.w
            /\ y.p \in Positions /\ y.p # SLOT
        BY <3>1 DEF TakeEntry
      <3>3. table'[o][y.p] = table[l][y.p]
        BY <3>1, <1>4
      <3> QED
        BY <1>1, <1>2, <3>2, <3>3 DEF Live
    <2>2. CASE y \notin E
      <3>1. y \in handoff
        BY <2>2, <1>3
      <3>2. /\ y.o \in Owners /\ y.g \in Groups /\ GroupEpoch[y.g] = OwnerEpoch[y.o]
            /\ Unnamed(y) =>
                 /\ ostate[y.o] = "live" /\ (ogroup[y.o] = y.g \/ ReaderRow(y.g, y.o, y.p, y.u, y.w))
                 /\ HoldsAt(y.o, y.p, y.u)
                 /\ (y.p \in Positions /\ y.w) =>
                      /\ table[y.o][y.p].k = "private"
                      /\ ~\E d \in deferred : d.kind \in {"commit", "replicate"} /\ y.u \in d.units
                      /\ ~\E x \in tasks : x.kind = "replicate" /\ y.u \in x.units
                      /\ ~\E x \in tasks : y.u \in Reads(x)
        BY <3>1 DEF IndInv, HandoffOk, Live, Unnamed
      <3>3. y.p \in Rows /\ y.u \in AllUnits
        BY <3>1, RequestTypes DEF RequestTyped
      <3>4. Unnamed(y) => ~((y.o = o \/ y.o = l) /\ y.p \in ps)
        BY <3>1, <1>2 DEF Unnamed
      <3>5. Unnamed(y) => (y.p \in Positions => table'[y.o][y.p] = table[y.o][y.p])
        BY <3>2, <3>4, <1>4
      <3>6. (Unnamed(y) /\ ReaderRow(y.g, y.o, y.p, y.u, y.w)) => ReaderRow(y.g, y.o, y.p, y.u, y.w)'
        BY <1>1 DEF ReaderRow, ReadersOf, Mem
      <3> QED
        BY <1>1, <3>2, <3>3, <3>5, <3>6 DEF HoldsAt, Unnamed, Rows
    <2> QED
      BY <2>1, <2>2
  <1>21. RequestsOk'
    <2>1. \A r \in requests :
            r.kind # "finish" =>
              \A g \in Groups, q \in Rows :
                (dbt'[g][r.o][q].u # NONE /\ (TakesRow(r, r.o, q) \/ FreezesRow(r, r.o, q))) =>
                  /\ g \in r.sg
                  /\ g \in r.by => FreezesRow(r, r.o, q) /\ ~dbt'[g][r.o][q].w
      <3> SUFFICES ASSUME NEW r \in requests, r.kind # "finish", NEW g \in Groups, NEW q \in Rows,
                          dbt'[g][r.o][q].u # NONE, TakesRow(r, r.o, q) \/ FreezesRow(r, r.o, q)
                   PROVE  /\ g \in r.sg
                          /\ g \in r.by => FreezesRow(r, r.o, q) /\ ~dbt'[g][r.o][q].w
        OBVIOUS
      <3>1. r.o \in Owners
        BY DEF IndInv, TypeInv
      <3>2. CASE Eager /\ g = ogroup[o] /\ r.o = o /\ q \in ps /\ Unnamed(TakeEntry(o, l, q))
        <4>1. Names(r, TakeEntry(o, l, q))
          BY <3>2, NamesRow DEF TakeEntry
        <4> QED
          BY <3>2, <4>1 DEF Unnamed
      <3>3. CASE ~(Eager /\ g = ogroup[o] /\ r.o = o /\ q \in ps /\ Unnamed(TakeEntry(o, l, q)))
        <4>1. dbt'[g][r.o][q] = dbt[g][r.o][q]
          BY <3>1, <3>3, <1>3
        <4> QED
          BY <3>1, <4>1 DEF IndInv, RequestsOk
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <1>1, <2>1 DEF IndInv, RequestsOk
  <1>22. BatchesOk'
    <2>1. SUFFICES ASSUME NEW b \in inflight PROVE BatchOk(b)'
      BY <1>1, BatchesOkEach
    <2>2. BatchOk(b)
      BY BatchesOkEach DEF IndInv
    (* A cover of a read stays: l's reads are covered by releases, since l  *)
    (* is lent; o held nothing at the positions it takes.                   *)
    <2>3. ASSUME NEW q \in Owners, NEW u \in AllUnits, Covered(b, q, u)
          PROVE  Covered(b, q, u)'
      <3>1. CASE q = l
        <4>1. \E d \in deferred : d.kind = "release" /\ u \in d.units /\ d.after[b.g] >= b.seq
          BY <3>1, <2>3, <1>1 DEF Covered, Standing
        <4> QED
          BY <4>1, <1>1 DEF Covered
      <3>2. CASE q # l
        <4>1. \A r \in Rows : HoldsAt(q, r, u) => HoldsAt(q, r, u)'
          <5> SUFFICES ASSUME NEW r \in Rows, HoldsAt(q, r, u) PROVE HoldsAt(q, r, u)'
            OBVIOUS
          <5>1. CASE r = SLOT
            BY <5>1, <1>1 DEF HoldsAt
          <5>2. CASE r # SLOT
            <6>1. r \in Positions /\ table[q][r].u = u
              BY <5>2 DEF HoldsAt, Rows
            <6>2. ~(q = o /\ r \in ps)
              BY <6>1, <1>1 DEF Empty, AllUnits
            <6> QED
              BY <6>1, <6>2, <3>2, <1>4, <5>2 DEF HoldsAt
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <2>3, <4>1, <1>1, <1>9, CoverStays
      <3> QED
        BY <3>1, <3>2
    <2>4. \A x \in b.reads : x[1] \in Owners /\ x[2] \in AllUnits /\ x[2] \notin M
                             /\ Covered(b, x[1], x[2]) /\ alloc'[x[2]] = alloc[x[2]]
      BY <1>0, <1>2, <1>7, <2>2 DEF BatchOk, RequestTyped
    <2>5. \A x \in b.writes :
            \A r \in requests, p \in Positions :
              (FreezesRow(r, x[1], p) /\ table'[x[1]][p].u = x[2]) => table[x[1]][p].u = x[2]
      <3> SUFFICES ASSUME NEW x \in b.writes, NEW r \in requests, NEW p \in Positions,
                          table'[x[1]][p].u = x[2]
                   PROVE  table[x[1]][p].u = x[2]
        OBVIOUS
      <3>1. x \in b.reads /\ alloc[x[2]] = x[1] /\ x[1] \in Owners /\ x[2] \in AllUnits
        BY <2>2, <2>4 DEF BatchOk
      <3>2. CASE x[1] = o /\ p \in ps
        <4>1. table[l][p].u = x[2]
          BY <3>2, <1>4
        <4>2. alloc[x[2]] \in {l, "shared"}
          BY <4>1, <3>2, <1>2 DEF Private, Shared
        <4> QED
          BY <4>2, <3>1, <3>2, <1>1
      <3>3. CASE x[1] = l /\ p \in ps
        BY <3>3, <3>1, <1>4 DEF Empty, AllUnits
      <3>4. CASE ~((x[1] = o \/ x[1] = l) /\ p \in ps)
        BY <3>4, <3>1, <1>4
      <3> QED
        BY <3>2, <3>3, <3>4
    <2> QED
      BY <1>1, <2>2, <2>3, <2>4, <2>5 DEF BatchOk, Mem
  <1>23. CrossingsOk'
    <2>1. \A d \in deferred : CrossWaitOk(d)'
      <3> SUFFICES ASSUME NEW d \in deferred PROVE CrossWaitOk(d)'
        OBVIOUS
      <3>1. CrossWaitOk(d)
        BY CrossingsOkEach DEF IndInv
      <3>2. d.kind = "replicate" => \A u \in d.units : u \notin M
        <4> SUFFICES ASSUME d.kind = "replicate", NEW u \in d.units, u \in M PROVE FALSE
          OBVIOUS
        <4>1. (alloc[u] = d.o \/ alloc[u] = "shared") /\ ~Lending(d.o)
          BY <3>1 DEF CrossWaitOk
        <4> QED
          BY <4>1, <1>8, <1>2
      <3>3. \A u \in d.units : u \notin M => alloc'[u] = alloc[u]
        BY <1>0, <1>7 DEF WorkTyped
      <3> QED
        BY <1>1, <1>9, <3>1, <3>2, <3>3 DEF CrossWaitOk, ReadersOf, MadeBy
    <2>2. \A t \in tasks : CrossTaskOk(t)'
      <3> SUFFICES ASSUME NEW t \in tasks PROVE CrossTaskOk(t)'
        OBVIOUS
      <3>1. CrossTaskOk(t)
        BY CrossingsOkEach DEF IndInv
      <3>2. t.kind = "replicate" => \A u \in t.writes : u \notin M
        <4> SUFFICES ASSUME t.kind = "replicate", NEW u \in t.writes, u \in M PROVE FALSE
          OBVIOUS
        <4>1. (alloc[u] = t.o \/ alloc[u] = "shared") /\ ~Lending(t.o)
          BY <3>1 DEF CrossTaskOk
        <4> QED
          BY <4>1, <1>8, <1>2
      <3>3. t.kind = "replicate" => t.writes \subseteq AllUnits
        BY <1>0 DEF WorkTyped
      <3> QED
        BY <1>1, <1>9, <3>1, <3>2, <3>3, <1>7 DEF CrossTaskOk, ReadersOf, Mem
    <2> QED
      BY <1>1, <2>1, <2>2, CrossingsOkEach
  <1>24. TrialVisibility'
    <2>1. \A k \in Keys, q \in Owners, p \in Positions :
            table'[q][p] = Shared(cache[k]) =>
              table[q][p] = Shared(cache[k]) \/ (q = o /\ table[l][p] = Shared(cache[k]))
      BY <1>4 DEF Empty, Shared
    <2> QED
      BY <2>1, <1>1 DEF IndInv, TrialVisibility, MadeBy
  <1>25. CopiesPlaced' /\ CrossingsPlaced' /\ ImportsPlaced' /\ NoBad'
    BY <1>1, <1>9, CopiesPlacedFrame, CrossingsPlacedFrame, ImportsPlacedFrame, NoBadFrame DEF IndInv
  <1> QED
    BY <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21, <1>22,
       <1>23, <1>24, <1>25 DEF IndInv

-----------------------------------------------------------------------------

THEOREM Step14 ==
    IndInv /\ (/\ \E o, l \in Owners, ps \in SUBSET Positions : Take(o, l, ps)
               /\ UNCHANGED rare)
    => IndInv'
  BY Take_Inv

=============================================================================
