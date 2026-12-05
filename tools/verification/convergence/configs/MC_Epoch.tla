------------------------------ MODULE MC_Epoch ------------------------------
(* An epoch update of one replica across layouts and nodes: the serving      *)
(* engine (launch 1, epoch 1, layout A) on host 1, the target's world        *)
(* (epoch 2, layout B) of a scheduler node on host 1 (launch 9) and a peer   *)
(* on host 2 (launch 10). Two requests, two pages on host 1 and one on host  *)
(* 2; the drain shrinks and the target grows into what it gives back; the    *)
(* previous epoch stays parked through the trial, so a rollback promotes it, *)
(* or starts it again (launch 21) once it exited; the operator commits or    *)
(* rolls back at any step. `MC_EpochFaults` adds the faults and the refused  *)
(* claim.                                                                    *)
EXTENDS ConvergenceWitness

N(l) == [launch |-> l, host |-> 1, head |-> l, layout |-> "A", epoch |-> 1,
         scopes |-> {"model/0"}, gen |-> 0, shares |-> "none"]
L(l, h, s) == [launch |-> l, host |-> h, head |-> 9, layout |-> "B", epoch |-> 2, scopes |-> {s}]

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "epoch", digest |-> "target", se |-> 1,
               nodes |-> << N(1) >>, tmods |-> "m2", te |-> 2,
               launches |-> << L(9, 1, "model/0"), L(10, 2, "model/1") >>,
               recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {"B"},
               bystanders |-> << >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>, rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (9 :> [host |-> 1, head |-> 9, epoch |-> 2, replica |-> 1, layout |-> "B", kind |-> "target"])
        @@ (10 :> [host |-> 2, head |-> 9, epoch |-> 2, replica |-> 1, layout |-> "B", kind |-> "target"])
        @@ (21 :> [host |-> 1, head |-> 21, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "relaunch"])
MC_Relaunch == (1 :> 21)
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1)
MC_Seed == (1 :> "s1") @@ (2 :> "s2")
Page(owners) == [owners |-> owners, holder |-> 0, content |-> None, key |-> None]
MC_Pages0 == (1 :> (1 :> Page({1}) @@ 2 :> Page({1}))) @@ (2 :> (1 :> Page({})))
MC_Refusals == {[k |-> "claim", host |-> 2, epoch |-> 2]}
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
