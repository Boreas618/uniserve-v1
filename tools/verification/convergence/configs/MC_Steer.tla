------------------------------ MODULE MC_Steer ------------------------------
(* An epoch update of one replica on one host whose target takes half of   *)
(* the new requests at first: the serving engine (launch 1, epoch 1,       *)
(* layout A) serves the rest beside the target (launch 9, epoch 2, layout  *)
(* B) through the trial, until the operator or a controller sets the share *)
(* whole, or a commit does, and it drains. The plan relaunches lost        *)
(* targets: the target may be lost on trial and is then started again in   *)
(* its place (launch 22), or its start fails, which rolls the trial back.  *)
(* The previous epoch keeps its weights alone: a rollback after the trial  *)
(* stopped it starts it again (launch 21). One request.                    *)
EXTENDS ConvergenceWitness

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "epoch", digest |-> "target", se |-> 1,
               nodes |-> << [launch |-> 1, host |-> 1, head |-> 1, layout |-> "A", epoch |-> 1,
                             scopes |-> {"model/0"}, gen |-> 0, shares |-> "none"] >>,
               tmods |-> "m2", te |-> 2,
               launches |-> << [launch |-> 9, host |-> 1, head |-> 9, layout |-> "B", epoch |-> 2,
                                scopes |-> {"model/0"}] >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {"B"},
               share |-> 500, relaunch |-> TRUE,
               bystanders |-> << >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>,
               rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (9 :> [host |-> 1, head |-> 9, epoch |-> 2, replica |-> 1, layout |-> "B", kind |-> "target"])
        @@ (22 :> [host |-> 1, head |-> 22, epoch |-> 2, replica |-> 1, layout |-> "B", kind |-> "relaunch"])
        @@ (21 :> [host |-> 1, head |-> 21, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "relaunch"])
MC_Relaunch == (1 :> 21) @@ (9 :> 22)
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1)
MC_Seed == (1 :> "s1") @@ (2 :> "s2")
Page(owners) == [owners |-> owners, holder |-> 0, content |-> None, key |-> None]
MC_Pages0 == (1 :> (1 :> Page({1}) @@ 2 :> Page({})))
MC_Refusals == {[k |-> "relaunch", launch |-> 9]}
MC_Steers == {[k |-> "steer", keeps |-> "weights", recompute |-> FALSE, share |-> Whole]}
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
