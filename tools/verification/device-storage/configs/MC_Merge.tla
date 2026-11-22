------------------------------ MODULE MC_Merge ------------------------------
(* Two deployments on one server, each claimed by its head: a process of    *)
(* each puts one read-only key, one on a GPU and one in host storage, and   *)
(* each head moves its deployment's copy to the other location, where the  *)
(* other deployment's copy of the key may lie.                              *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, d2, h1, h2, p1, p2, s1, c1, w, g1, m1
MCHeadOf == (h1 :> d1) @@ (h2 :> d2)
MCProcOf == (p1 :> [d |-> d1, s |-> s1, gen |-> 1]) @@ (p2 :> [d |-> d2, s |-> s1, gen |-> 1])
MCKeyAccess == w :> "ro"
MCKeyOffset == w :> 0
=============================================================================
