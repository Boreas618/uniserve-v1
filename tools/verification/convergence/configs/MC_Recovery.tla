----------------------------- MODULE MC_Recovery -----------------------------
(* The recovery of closed replicas: replicas 1 and 2 serve epoch 1 on hosts *)
(* 1 and 2 (launches 1 and 2), one request. The leader may retain epoch     *)
(* 1's weights on both hosts (its engines stopped first, the stop of launch *)
(* 1 possibly ending without proof while the engine runs on), and recover   *)
(* both replicas at epoch 3:                                                *)
(* each starts again (launches 31 and 32) or fails to, at once; the epoch   *)
(* serves the replicas that started and every host publishes it.           *)
EXTENDS ConvergenceWitness

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "recovery", digest |-> "target", se |-> 1,
               nodes |-> << >>, tmods |-> "m3", te |-> 3, launches |-> << >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {},
               bystanders |-> << >>, source |-> FALSE, standbys |-> << >>,
               replicas |-> << [replica |-> 1, host |-> 1], [replica |-> 2, host |-> 2] >>,
               rhosts |-> << 1, 2 >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (2 :> [host |-> 2, head |-> 2, epoch |-> 1, replica |-> 2, layout |-> "A", kind |-> "node"])
        @@ (31 :> [host |-> 1, head |-> 31, epoch |-> 3, replica |-> 1, layout |-> "A", kind |-> "restart"])
        @@ (32 :> [host |-> 2, head |-> 32, epoch |-> 3, replica |-> 2, layout |-> "A", kind |-> "restart"])
MC_Restarts == (1 :> 31) @@ (2 :> 32)
MC_Retention == [engines |-> << 1, 2 >>, epochs |-> << 1 >>, hosts |-> << 1, 2 >>]
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1) @@ (2 :> 1)
MC_Seed == (1 :> "s1") @@ (3 :> "s3")
Page(owners) == [owners |-> owners, holder |-> 0, content |-> None, key |-> None]
MC_Pages0 == (1 :> (1 :> Page({1}))) @@ (2 :> (1 :> Page({1})))
MC_Refusals == {[k |-> "restart", replica |-> 1], [k |-> "restart", replica |-> 2]}
MC_Losses == {[k |-> "stop", launch |-> 1]}
EmptyFunction == [x \in {} |-> 0]
=============================================================================
