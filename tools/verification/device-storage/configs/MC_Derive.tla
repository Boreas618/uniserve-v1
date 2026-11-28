------------------------------ MODULE MC_Derive ------------------------------
(* Derived storage: one process puts a read-only source key on one GPU and *)
(* derives a read-only key on another GPU from it by a task of two chunks; *)
(* the Transfer Server, started once, copies, dies mid-copy, loses its     *)
(* connection and is reaped; the process may release the source or end.   *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, s1, c1, w, v, ga, gb, t1
MCHeadOf == h1 :> d1
MCProcOf == p1 :> [d |-> d1, s |-> s1, gen |-> 1]
MCKeyAccess == (w :> "ro") @@ (v :> "ro")
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
