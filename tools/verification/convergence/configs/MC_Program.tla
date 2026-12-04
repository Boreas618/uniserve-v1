------------------------------ MODULE MC_Program ------------------------------
(* A program update of two replicas, each a world of one engine, with the  *)
(* deployment package's source, which is copied to hosts 1 and 2 before    *)
(* any program; host 2's copy may fail, which abandons the update. Replica *)
(* 1 (launch 1, host 1) builds the target's modules, replica 2 (launch 2,  *)
(* host 2) installs them, and the parked standby (launch 7, host 1)        *)
(* installs them once the update committed. Replica 2's engine may not     *)
(* take the program, which takes the update back by restoring replica 1;   *)
(* replica 1's engine may decline it as a generation's change, which       *)
(* leaves a generation update; one fault or loss anywhere.                 *)
EXTENDS ConvergenceWitness

N(l, h) == [launch |-> l, host |-> h, head |-> l, layout |-> "A", epoch |-> 1,
            scopes |-> {"model/" \o ToString(h - 1)}, gen |-> 0, shares |-> "none"]

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "program", digest |-> "target", se |-> 1,
               nodes |-> << N(1, 1), N(2, 2) >>, tmods |-> "m2", te |-> 0, launches |-> << >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {},
               bystanders |-> << >>, source |-> TRUE, standbys |-> << [host |-> 1, launch |-> 7] >>,
               replicas |-> << >>, rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (2 :> [host |-> 2, head |-> 2, epoch |-> 1, replica |-> 2, layout |-> "A", kind |-> "node"])
        @@ (7 :> [host |-> 1, head |-> 7, epoch |-> 1, replica |-> 3, layout |-> "A", kind |-> "standby"])
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1) @@ (2 :> 1)
MC_Seed == (1 :> "s1")
MC_Refusals == {[k |-> "program", launch |-> 2], [k |-> "decline", launch |-> 1], [k |-> "copy", host |-> 2]}
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
