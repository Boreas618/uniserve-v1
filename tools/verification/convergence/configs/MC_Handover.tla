----------------------------- MODULE MC_Handover -----------------------------
(* A deployment moved off its leader's host by updates: an epoch update     *)
(* moves its replica from the serving engine on host 1 (launch 1, epoch 1,  *)
(* layout A) to a target on host 2 (launch 9, epoch 2, layout B), then the  *)
(* leader on host 1 hands over to the node on host 2 and ends with its      *)
(* host's processes and storage. One request; the drain may not reach the   *)
(* serving engine (one fault), which the update then stops, and that stop   *)
(* may end without proof, the engine serving its request on into the       *)
(* handover, as `MC_Unproven`. Host 2's page is the target's region, which  *)
(* its Storage Server admits as the target starts: no previous epoch on     *)
(* host 2 gives memory back for the target to grow into. The previous epoch *)
(* keeps its weights alone: a rollback after the trial stopped it starts it *)
(* again on host 1 (launch 21).                                             *)
EXTENDS HandoverWitness

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "epoch", digest |-> "target", se |-> 1,
               nodes |-> << [launch |-> 1, host |-> 1, head |-> 1, layout |-> "A", epoch |-> 1,
                             scopes |-> {"model/0"}, gen |-> 0, shares |-> "none"] >>,
               tmods |-> "m2", te |-> 2,
               launches |-> << [launch |-> 9, host |-> 2, head |-> 9, layout |-> "B", epoch |-> 2,
                                scopes |-> {"model/0"}] >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {"B"},
               bystanders |-> << >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>,
               rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (9 :> [host |-> 2, head |-> 9, epoch |-> 2, replica |-> 1, layout |-> "B", kind |-> "target"])
        @@ (21 :> [host |-> 1, head |-> 21, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "relaunch"])
MC_Relaunch == (1 :> 21)
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1)
MC_Seed == (1 :> "s1") @@ (2 :> "s2")
Page(owners) == [owners |-> owners, holder |-> 0, content |-> None, key |-> None]
MC_Pages0 == (1 :> (1 :> Page({1}))) @@ (2 :> (1 :> Page({2})))
MC_Losses == {[k |-> "stop", launch |-> 1]}
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
