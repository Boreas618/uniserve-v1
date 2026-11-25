------------------------------ MODULE MC_Arena ------------------------------
(* The arena section on one owner with a device arena and a host arena of  *)
(* four cells each, two blocks of pages of one or two cells, batches up to *)
(* stamp 2 and five numbers for questions and moves. The two blocks are    *)
(* the first blocks of two context classes (an appended context's and a    *)
(* recurrent state's), which a step reaches by one block or none each.     *)
EXTENDS Arena, TLC

CONSTANTS b1, b2

MCClassOf == (b1 :> "kv") @@ (b2 :> "state")
MCIndexOf == (b1 :> 0) @@ (b2 :> 0)
=============================================================================
