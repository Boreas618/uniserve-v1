------------------------------- MODULE MC_Step -------------------------------
(* Two requests of one prefix in a region with room for both and no other  *)
(* queue pair: the first prefills three blocks, so its third is asked one  *)
(* step ahead and may still be outstanding when its call comes; the second *)
(* reuses the first's first block.                                         *)
EXTENDS SchedulerSafety

MCOrder == <<"r1", "r2">>
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN 3 ELSE 2]
MCTotal == [r \in {"r1", "r2"} |-> IF r = "r1" THEN 4 ELSE 3]
MCPrefix == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "d">> ELSE <<"a", "c">>]
=============================================================================
