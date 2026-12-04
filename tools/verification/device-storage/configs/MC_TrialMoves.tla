---------------------------- MODULE MC_TrialMoves ----------------------------
(* Weight moves beside an epoch on trial: one deployment's two processes   *)
(* of one scope (two generations), each of either epoch, put a read-only   *)
(* key on a GPU or in host storage; the head moves a copy to the other     *)
(* location, where the other epoch's copy of the key may lie, and claims,  *)
(* publishes and retires the epochs.                                       *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, p2, s1, c1, w, g1, m1
MCHeadOf == h1 :> d1
MCProcOf == (p1 :> [d |-> d1, s |-> s1, gen |-> 1]) @@ (p2 :> [d |-> d1, s |-> s1, gen |-> 2])
MCKeyAccess == w :> "ro"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
