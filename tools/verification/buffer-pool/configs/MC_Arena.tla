------------------------------ MODULE MC_Arena ------------------------------
(* The arena section on one owner with a device arena and a host arena of  *)
(* four cells each, two blocks of pages of one or two cells, batches up to *)
(* stamp 2 and five numbers for questions and moves.                       *)
EXTENDS Arena, TLC

Symmetry == Permutations(Blocks)
=============================================================================
