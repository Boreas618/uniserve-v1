------------------------------ MODULE MC_Shared ------------------------------
(* An epoch update of one replica whose target keeps its layout and seed     *)
(* (another build of the same weights): the target (launch 9) maps the      *)
(* serving epoch's segments on host 1, so a request on either reuses what   *)
(* the other cached, and the previous epoch keeps its weights alone through *)
(* the trial: its engine (launch 1) exits as the trial begins and a         *)
(* rollback starts it again (launch 21). One loss anywhere.                 *)
EXTENDS ConvergenceWitness

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "epoch", digest |-> "target", se |-> 1,
               nodes |-> << [launch |-> 1, host |-> 1, head |-> 1, layout |-> "A", epoch |-> 1,
                             scopes |-> {"model/0"}, gen |-> 0, shares |-> "none"] >>,
               tmods |-> "m2", te |-> 2,
               launches |-> << [launch |-> 9, host |-> 1, head |-> 9, layout |-> "A", epoch |-> 2,
                                scopes |-> {"model/0"}] >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {"A"},
               bystanders |-> << >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>, rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (9 :> [host |-> 1, head |-> 9, epoch |-> 2, replica |-> 1, layout |-> "A", kind |-> "target"])
        @@ (21 :> [host |-> 1, head |-> 21, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "relaunch"])
MC_Relaunch == (1 :> 21)
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1)
MC_Seed == (1 :> "s1") @@ (2 :> "s1")
Page(owners) == [owners |-> owners, holder |-> 0, content |-> None, key |-> None]
MC_Pages0 == (1 :> (1 :> Page({1}) @@ 2 :> Page({1})))
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
