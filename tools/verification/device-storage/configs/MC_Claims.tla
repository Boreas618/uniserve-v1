------------------------------ MODULE MC_Claims ------------------------------
(* Claims and tensors: two heads of one deployment claim it in turn, two    *)
(* processes (two generations of one scope) put, map,                      *)
(* write, stand by, promote and release an exclusive                       *)
(* tensor on one GPU, epochs are claimed, published, unclaimed, kept as    *)
(* their weights and retired, and a new head shoots the previous claim's   *)
(* processes down. No quota is stated and no task runs.                    *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, h2, p1, p2, s1, c1, c2, x, g1
MCHeadOf == (h1 :> d1) @@ (h2 :> d1)
MCProcOf == (p1 :> [d |-> d1, s |-> s1, gen |-> 1]) @@ (p2 :> [d |-> d1, s |-> s1, gen |-> 2])
MCKeyAccess == x :> "x"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
