----------------------------- MODULE MC_Device ------------------------------
(* Rooms: one process of one deployment states a limit, reserves an item   *)
(* inside its quota and one outside it, allocates one and two bytes        *)
(* observed at least as large and puts a read-only key, beside the         *)
(* Transfer Server's reservation, on one GPU whose room the server         *)
(* calibrates once at two or three bytes, before or after the first        *)
(* request; allocations are freed before they are put, and a restart in     *)
(* place hands the room over.                                               *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, s1, c1, w, g1
MCHeadOf == h1 :> d1
MCProcOf == p1 :> [d |-> d1, s |-> s1, gen |-> 1]
MCKeyAccess == w :> "ro"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
