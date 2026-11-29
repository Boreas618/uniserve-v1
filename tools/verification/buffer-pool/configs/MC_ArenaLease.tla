---------------------------- MODULE MC_ArenaLease ----------------------------
(* The lease of one device arena of four cells between two principals,    *)
(* each of which opens, takes the lease and closes any number of times;   *)
(* two blocks of pages of one or two cells, the first blocks of two       *)
(* context classes, batches up to stamp 2 and five numbers for questions  *)
(* and moves.                                                              *)
EXTENDS ArenaLease, TLC

CONSTANTS b1, b2

MCClassOf == (b1 :> "kv") @@ (b2 :> "state")
MCIndexOf == (b1 :> 0) @@ (b2 :> 0)
=============================================================================
