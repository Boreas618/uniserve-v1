------------------------------ MODULE MC_Foreign ------------------------------
(* Two deployments on one server: each head claims its own, a process of   *)
(* each puts and maps one read-only key on one GPU under quotas.           *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, d2, h1, h2, p1, p2, s1, c1, w, g1
MCHeadOf == (h1 :> d1) @@ (h2 :> d2)
MCProcOf == (p1 :> [d |-> d1, s |-> s1, gen |-> 1]) @@ (p2 :> [d |-> d2, s |-> s1, gen |-> 1])
MCKeyAccess == w :> "ro"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
