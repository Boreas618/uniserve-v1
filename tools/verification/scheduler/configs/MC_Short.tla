------------------------------- MODULE MC_Short -------------------------------
(* Two requests that together need more units than the region holds: the   *)
(* asks ahead fall short, a shortage takes victims, the order's pages and  *)
(* the request admitted last, which waits and is admitted again.           *)
EXTENDS SchedulerSafety

MCOrder == <<"r1", "r2">>
MCPrompt == [r \in {"r1", "r2"} |-> 2]
MCTotal == [r \in {"r1", "r2"} |-> 3]
MCPrefix == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b">> ELSE <<"a", "c">>]
=============================================================================
