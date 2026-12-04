----------------------------- MODULE MC_Unproven -----------------------------
(* An epoch update of one replica on one host whose previous engine may     *)
(* outlive its stops: the serving engine (launch 1, epoch 1, layout A) and  *)
(* the target (launch 9, epoch 2, layout B) on host 1, one request. The    *)
(* drain may not reach the serving engine, which the update then stops; a  *)
(* stop of it may end without the node reaping it, the engine serving its  *)
(* request on. Its storage stays held while its end is not proven. The    *)
(* previous epoch keeps its weights alone: a rollback after the trial       *)
(* stopped it starts it again (launch 21).                                  *)
EXTENDS ConvergenceWitness

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "epoch", digest |-> "target", se |-> 1,
               nodes |-> << [launch |-> 1, host |-> 1, head |-> 1, layout |-> "A", epoch |-> 1,
                             scopes |-> {"model/0"}, gen |-> 0, shares |-> "none"] >>,
               tmods |-> "m2", te |-> 2,
               launches |-> << [launch |-> 9, host |-> 1, head |-> 9, layout |-> "B", epoch |-> 2,
                                scopes |-> {"model/0"}] >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {"B"},
               bystanders |-> << >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>,
               rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (9 :> [host |-> 1, head |-> 9, epoch |-> 2, replica |-> 1, layout |-> "B", kind |-> "target"])
        @@ (21 :> [host |-> 1, head |-> 21, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "relaunch"])
MC_Relaunch == (1 :> 21)
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1)
MC_Seed == (1 :> "s1") @@ (2 :> "s2")
Page(owners) == [owners |-> owners, holder |-> 0, content |-> None, key |-> None]
MC_Pages0 == (1 :> (1 :> Page({1}) @@ 2 :> Page({})))
MC_Losses == {[k |-> "stop", launch |-> 1]}
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
