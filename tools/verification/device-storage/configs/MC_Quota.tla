------------------------------ MODULE MC_Quota ------------------------------
(* Quotas: one deployment's two processes of one scope (two generations)  *)
(* and one of another scope state limits and reserve on one GPU beside the *)
(* tensors they put and the Transfer Server's reservation; processes end   *)
(* in order or are lost and leave their reservations to a relaunch; epochs *)
(* are kept as their weights and retired.                                  *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, p2, p3, s1, s2, c1, w, x, g1
MCHeadOf == h1 :> d1
MCProcOf == (p1 :> [d |-> d1, s |-> s1, gen |-> 1]) @@ (p2 :> [d |-> d1, s |-> s1, gen |-> 2])
MCKeyAccess == (w :> "ro") @@ (x :> "x")
=============================================================================
