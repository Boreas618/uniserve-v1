--------------------------- MODULE ReclaimReserve ---------------------------
(* Reservations of a host region's free units for a reclaim                  *)
(* (`core/src/buffer_pool/region.rs`, `Region::reserved`, `take_reserved`).  *)
(*                                                                           *)
(* During a switch the engine reclaims device memory by storing the tail     *)
(* blocks of the device into a host region whose blocks take one unit each.  *)
(* Before it stores, the engine asks the buffer pool to reserve the exact    *)
(* number of units the reclaim needs. A store that names a reservation takes *)
(* its unit from that reservation alone: it borrows neither another          *)
(* reservation's units nor the unreserved free units. A store that names no  *)
(* reservation (an eviction's demotion, a write policy's store, a save, a    *)
(* fetch from a remote host, a request handover's swap-out) takes only free  *)
(* units outside every reservation. Ending a reservation returns what it has *)
(* left to the unreserved free units.                                        *)
(*                                                                           *)
(* The region is counted, not laid out: every block is one unit, so a count  *)
(* of free units states the region's room exactly and a reservation is a     *)
(* count of units, unaffected by fragmentation. A unit a store takes is      *)
(* physically free: a store whose reservation or whose share of the free     *)
(* units allows it, but which finds no free unit, fails with a shortage.     *)
(*                                                                           *)
(* Hazard switched on by name in `Hazards`:                                  *)
(*   - `UnreservedTakesReserved`: a store that names no reservation checks   *)
(*     only that a free unit exists, so it may take a unit a reservation     *)
(*     counts on.                                                            *)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Sessions,     \* finite set of storage session ids
    Reservations, \* finite set of reservation ids
    MaxUnits,     \* largest number of units the region holds
    Hazards       \* active hazard names ({} for the design)

NONE == "none"
On(hz) == hz \in Hazards

\* The outcome of the latest store. `kind` says whether it named a reservation;
\* `left` is the units its reservation had left before the store (0 for a store
\* that names none); `result` is `stored` or `shortage`. Before the first
\* store, `kind` and `result` are `none`.
StoreRecords ==
    [kind : {"none", "reserved", "unreserved"},
     left : 0..MaxUnits,
     result : {"none", "stored", "shortage"}]

VARIABLES
    open,    \* SUBSET Sessions: the sessions that are open
    free,    \* the region's free units, reserved ones included (`free_units`)
    held,    \* the region's units held by host blocks
    owner,   \* [Reservations -> Sessions \cup {NONE}]: the session holding
             \* each reservation, NONE for an id no live reservation uses
    left,    \* [Reservations -> 0..MaxUnits]: the units each live
             \* reservation has left, 0 for an unused id
    last     \* StoreRecords: the latest store and its outcome

vars == <<open, free, held, owner, left, last>>

Live == {r \in Reservations : owner[r] # NONE}

\* The units all live reservations have left (`reserved_units`).
RECURSIVE SumLeft(_)
SumLeft(S) ==
    IF S = {} THEN 0
    ELSE LET r == CHOOSE x \in S : TRUE IN left[r] + SumLeft(S \ {r})

Reserved == SumLeft(Live)

Init ==
    /\ open = Sessions
    /\ free = 0
    /\ held = 0
    /\ owner = [r \in Reservations |-> NONE]
    /\ left = [r \in Reservations |-> 0]
    /\ last = [kind |-> "none", left |-> 0, result |-> "none"]

\* The Storage Server grows the region by one unit; a reservation's request
\* grows it by the exact shortfall, which is a sequence of these steps.
Grow ==
    /\ free + held < MaxUnits
    /\ free' = free + 1
    /\ UNCHANGED <<open, held, owner, left, last>>

\* The pool reserves exactly `n` units for session `s` under the unused id `r`.
\* A request with fewer than `n` unreserved free units is refused and changes
\* nothing: there is no partial reservation, so the refusal is a stutter step.
Reserve(s, r, n) ==
    /\ s \in open
    /\ owner[r] = NONE
    /\ free - Reserved >= n
    /\ owner' = [owner EXCEPT ![r] = s]
    /\ left' = [left EXCEPT ![r] = n]
    /\ UNCHANGED <<open, free, held, last>>

\* A store that names reservation `r` takes one unit from `r`. It is stored
\* when `r` has a unit left and a free unit exists; otherwise it fails with a
\* shortage and changes nothing but the record of the latest store.
StoreReserved(r) ==
    /\ owner[r] # NONE
    /\ LET before == left[r]
           ok == before >= 1 /\ free >= 1
       IN /\ IF ok
             THEN /\ free' = free - 1
                  /\ held' = held + 1
                  /\ left' = [left EXCEPT ![r] = before - 1]
             ELSE UNCHANGED <<free, held, left>>
          /\ last' = [kind |-> "reserved", left |-> before,
                      result |-> IF ok THEN "stored" ELSE "shortage"]
    /\ UNCHANGED <<open, owner>>

\* A store of session `s` that names no reservation. It may take only a free
\* unit outside every reservation; under `UnreservedTakesReserved` it takes
\* any free unit.
StoreUnreserved(s) ==
    /\ s \in open
    /\ LET room == IF On("UnreservedTakesReserved") THEN free ELSE free - Reserved
           ok == room >= 1
       IN /\ IF ok
             THEN /\ free' = free - 1
                  /\ held' = held + 1
             ELSE UNCHANGED <<free, held>>
          /\ last' = [kind |-> "unreserved", left |-> 0,
                      result |-> IF ok THEN "stored" ELSE "shortage"]
    /\ UNCHANGED <<open, owner, left>>

\* Ending reservation `r` returns its units left to the unreserved free units:
\* `free` keeps them and only `Reserved` drops.
EndReserve(r) ==
    /\ owner[r] # NONE
    /\ owner' = [owner EXCEPT ![r] = NONE]
    /\ left' = [left EXCEPT ![r] = 0]
    /\ UNCHANGED <<open, free, held, last>>

\* A host block is released or evicted, and its unit becomes free.
Release ==
    /\ held >= 1
    /\ held' = held - 1
    /\ free' = free + 1
    /\ UNCHANGED <<open, owner, left, last>>

\* The region shrinks by one free unit, never below the units reserved in it.
Shrink ==
    /\ free >= 1
    /\ free - 1 >= Reserved
    /\ free' = free - 1
    /\ UNCHANGED <<open, held, owner, left, last>>

\* Closing session `s` ends every reservation `s` holds.
CloseSession(s) ==
    /\ s \in open
    /\ open' = open \ {s}
    /\ owner' = [r \in Reservations |-> IF owner[r] = s THEN NONE ELSE owner[r]]
    /\ left' = [r \in Reservations |-> IF owner[r] = s THEN 0 ELSE left[r]]
    /\ UNCHANGED <<free, held, last>>

OpenSession(s) ==
    /\ s \notin open
    /\ open' = open \cup {s}
    /\ UNCHANGED <<free, held, owner, left, last>>

\* Closing the region evicts its host blocks, returns its units and ends every
\* reservation in it; a later `Grow` makes the region again.
CloseRegion ==
    /\ free' = 0
    /\ held' = 0
    /\ owner' = [r \in Reservations |-> NONE]
    /\ left' = [r \in Reservations |-> 0]
    /\ UNCHANGED <<open, last>>

Next ==
    \/ Grow
    \/ \E s \in Sessions, r \in Reservations, n \in 1..MaxUnits : Reserve(s, r, n)
    \/ \E r \in Reservations : StoreReserved(r)
    \/ \E s \in Sessions : StoreUnreserved(s)
    \/ \E r \in Reservations : EndReserve(r)
    \/ Release
    \/ Shrink
    \/ \E s \in Sessions : CloseSession(s)
    \/ \E s \in Sessions : OpenSession(s)
    \/ CloseRegion

Spec == Init /\ [][Next]_vars

=============================================================================
