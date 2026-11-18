------------------------------- MODULE MC_Stale -------------------------------
(* Two requests of one prefix in a region of four units that another queue *)
(* pair shares: it caches, pins, unpins and evicts blocks and takes units  *)
(* behind the scheduler's view, up to three times, so the view holds       *)
(* blocks the pool no longer has or cannot evict for this queue pair.      *)
EXTENDS SchedulerSafety

MCOrder == <<"r1", "r2">>
MCPrompt == [r \in {"r1", "r2"} |-> 2]
MCTotal == [r \in {"r1", "r2"} |-> IF r = "r1" THEN 3 ELSE 2]
MCPrefix == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b">> ELSE <<"a", "c">>]
=============================================================================
