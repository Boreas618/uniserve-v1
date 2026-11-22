----------------------------- MODULE MC_Sessions -----------------------------
(* Sessions: two heads of one deployment claim it in turn and open the      *)
(* sessions of their engines of two epochs, stating the current claim or a *)
(* token the server did not give; an opener closes its session or its       *)
(* connection closes and the session closes once its engine is out; epochs *)
(* are claimed, published and retired. No process holds storage.           *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, h2, c1, x, g1
MCHeadOf == (h1 :> d1) @@ (h2 :> d1)
MCProcOf == [p \in {} |-> [d |-> d1, s |-> 0, gen |-> 0]]
MCKeyAccess == x :> "x"
MCKeyOffset == x :> 0
=============================================================================
