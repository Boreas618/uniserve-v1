------------------------- MODULE MC_ReclaimReserve -------------------------
EXTENDS ReclaimReserveProps, TLC

\* Two sessions, each able to hold one of two reservations, and a region of
\* three units: room for two reservations of one unit each and one unreserved
\* unit, so two reservations and a store that names none contend for the same
\* region.
SessionsVal == {"s1", "s2"}
ReservationsVal == {"r1", "r2"}

=============================================================================
