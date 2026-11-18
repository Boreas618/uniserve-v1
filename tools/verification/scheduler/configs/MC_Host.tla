------------------------------- MODULE MC_Host -------------------------------
(* Two requests of one prefix with a host tier of one unit: committed      *)
(* blocks are offered to the host, a store finds no room or no device copy *)
(* and the block is offered again once the host region changed; another   *)
(* queue pair evicts host copies and device blocks.                        *)
EXTENDS SchedulerSafety

MCOrder == <<"r1", "r2">>
MCPrompt == [r \in {"r1", "r2"} |-> 2]
MCTotal == [r \in {"r1", "r2"} |-> 2]
MCPrefix == [r \in {"r1", "r2"} |-> IF r = "r1" THEN <<"a", "b">> ELSE <<"a", "c">>]
=============================================================================
