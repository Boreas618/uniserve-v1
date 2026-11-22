------------------------------ MODULE MC_Restart ------------------------------
(* Restart in place: a process holds tensors, reserves, submits a task;  *)
(* the Transfer Server reserves its context; restarts in place begin, are  *)
(* given up or hand over at any step, and the successor starts a Transfer  *)
(* Server of its own.                                                      *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, s1, c1, w, x, g1, t1
MCHeadOf == h1 :> d1
MCProcOf == p1 :> [d |-> d1, s |-> s1, gen |-> 1]
MCKeyAccess == x :> "x"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
