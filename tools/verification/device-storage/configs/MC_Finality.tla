------------------------------ MODULE MC_Finality ------------------------------
(* Tasks: one process submits two tasks of two priorities between two      *)
(* exclusive tensors, one with a deadline; the Transfer Server copies      *)
(* their chunks, is cancelled, dies, loses its connection, is reaped and   *)
(* started again; the process ends and its tasks are cancelled.            *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, s1, c1, x, y, g1, t1, t2
MCHeadOf == h1 :> d1
MCProcOf == p1 :> [d |-> d1, s |-> s1, gen |-> 1]
MCKeyAccess == x :> "x"
MCKeyOffset == [k \in DOMAIN MCKeyAccess |-> 0]
=============================================================================
