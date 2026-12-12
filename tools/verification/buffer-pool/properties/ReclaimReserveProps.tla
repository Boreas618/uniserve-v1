----------------------- MODULE ReclaimReserveProps --------------------------
EXTENDS ReclaimReserve

TypeOK ==
    /\ open \subseteq Sessions
    /\ free \in 0..MaxUnits
    /\ held \in 0..MaxUnits
    /\ free + held <= MaxUnits
    /\ owner \in [Reservations -> Sessions \cup {NONE}]
    /\ left \in [Reservations -> 0..MaxUnits]
    /\ \A r \in Reservations : owner[r] = NONE => left[r] = 0
    /\ last \in StoreRecords

\* Every live reservation belongs to an open session.
ReservationsOpen == \A r \in Live : owner[r] \in open

\* The units the reservations have left never exceed the region's free units
\* (`reserved_units <= free_units`), so every reserved unit is a free unit.
ReserveWithinFree == Reserved <= free

\* A store that names a reservation with a unit left is never refused for want
\* of room: whatever the other reservations and the stores that name none did,
\* its unit is still free.
ReservedStoreSucceeds ==
    last.kind = "reserved" /\ last.left >= 1 => last.result = "stored"

\* Reachability witnesses (each must be violated under the design).
\* A store that names a reservation is stored.
NoReservedStore == ~(last.kind = "reserved" /\ last.result = "stored")
\* Two reservations stand in the region and a store that names none is refused
\* although free units exist: the reservations hold every free unit.
NoContention ==
    ~(/\ Cardinality(Live) = 2
      /\ last.kind = "unreserved"
      /\ last.result = "shortage"
      /\ free >= 1)

=============================================================================
