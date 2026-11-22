------------------------------ MODULE MC_Moves ------------------------------
(* Allocations and weight moves: one process of one deployment asks for     *)
(* allocations of one or two bytes on a GPU under its quota, which their    *)
(* allocator creates at an observed size of one or two bytes, puts two      *)
(* read-only keys packed in one allocation or one alone, and ends; its      *)
(* head offloads the weights to host storage and restores them, each copy   *)
(* relocating the tensors; the server forgets the ended process.           *)
EXTENDS StorageWitness, StorageFinality, TLC

CONSTANTS d1, h1, p1, s1, c1, w, v, g1, m1
MCHeadOf == h1 :> d1
MCProcOf == p1 :> [d |-> d1, s |-> s1, gen |-> 1]
MCKeyAccess == (w :> "ro") @@ (v :> "ro")
MCKeyOffset == (w :> 0) @@ (v :> 1)
=============================================================================
