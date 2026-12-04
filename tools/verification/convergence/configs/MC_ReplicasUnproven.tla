------------------------- MODULE MC_ReplicasUnproven -------------------------
(* `MC_Replicas` whose node of replica 1 may not take its drain (a fault)  *)
(* and whose stops of it may end without proof while it serves on: the     *)
(* commit's claim of epoch 1 on host 1, where replica 2 executes nothing,  *)
(* must keep the storage the unproven engine may still use. One request,  *)
(* one role, one build. A rollback after the trial stopped replica 1's    *)
(* engine starts it again (launch 21).                                      *)
EXTENDS ConvergenceWitness

Eng(l, h) == [launch |-> l, host |-> h, head |-> l, layout |-> "A", epoch |-> 1,
              scopes |-> {"model/" \o ToString(h - 1)}, gen |-> 0, shares |-> "none"]
MC_Plan == << [k |-> "apply", n |-> 1, form |-> "epoch", digest |-> "target", se |-> 1,
               nodes |-> << Eng(1, 1) >>, tmods |-> "m2", te |-> 2,
               launches |-> << [launch |-> 9, host |-> 1, head |-> 9, layout |-> "B", epoch |-> 2,
                                scopes |-> {"model/0"}] >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {"B"},
               bystanders |-> << Eng(5, 2) >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>, rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (5 :> [host |-> 2, head |-> 5, epoch |-> 1, replica |-> 2, layout |-> "A", kind |-> "bystander"])
        @@ (9 :> [host |-> 1, head |-> 9, epoch |-> 2, replica |-> 1, layout |-> "B", kind |-> "target"])
        @@ (21 :> [host |-> 1, head |-> 21, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "relaunch"])
MC_Relaunch == (1 :> 21)
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1) @@ (2 :> 1)
MC_Seed == (1 :> "s1") @@ (2 :> "s2")
Page(owners) == [owners |-> owners, holder |-> 0, content |-> None, key |-> None]
MC_Pages0 == (1 :> (1 :> Page({1}) @@ 2 :> Page({1}))) @@ (2 :> (1 :> Page({1})))
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
MC_Losses == {[k |-> "stop", launch |-> 1]}
=============================================================================
