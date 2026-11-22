------------------------------ MODULE MC_Quota ------------------------------
(* Quotas: one deployment's two processes of one scope (two generations)  *)
(* state limits and reserve on one GPU beside the read-only tensor they    *)
(* put, of one or two bytes, and the Transfer Server's reservation;         *)
(* processes end in order or are lost and leave their reservations to a    *)
(* relaunch; epochs are kept as their weights and retired.                 *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, p2, s1, c1, w, g1
MCHeadOf == h1 :> d1
MCProcOf == (p1 :> [d |-> d1, s |-> s1, gen |-> 1]) @@ (p2 :> [d |-> d1, s |-> s1, gen |-> 2])
MCKeyAccess == w :> "ro"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
