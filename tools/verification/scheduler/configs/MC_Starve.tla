------------------------------ MODULE MC_Starve ------------------------------
(* A region of four units held whole by two requests: the first prefills  *)
(* three blocks and finds no unit for its third, the second holds every    *)
(* block it computes and decodes; a policy that names no request victim.   *)
(* The units come back only when the second request ends.                  *)
EXTENDS SchedulerSafety

MCOrder == <<"r1", "r2">>
MCPrompt == [r \in {"r1", "r2"} |-> IF r = "r1" THEN 3 ELSE 1]
MCTotal == [r \in {"r1", "r2"} |-> IF r = "r1" THEN 3 ELSE 2]
MCPrefix == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b", "d">> ELSE <<"c">>]
=============================================================================
