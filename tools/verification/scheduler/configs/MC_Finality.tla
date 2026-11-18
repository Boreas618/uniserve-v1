----------------------------- MODULE MC_Finality -----------------------------
(* The configuration of MC_Stale with one action of the other queue pair, *)
(* under fairness of the scheduler's loop, the pool and the executor: every *)
(* request ends.                                                           *)
EXTENDS SchedulerSafety

MCOrder == <<"r1", "r2">>
MCPrompt == [r \in {"r1", "r2"} |-> 2]
MCTotal == [r \in {"r1", "r2"} |-> IF r = "r1" THEN 3 ELSE 2]
MCPrefix == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b">> ELSE <<"a", "c">>]
=============================================================================
