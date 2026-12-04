---------------------------- MODULE MC_Generation ----------------------------
(* A generation update of one replica whose world spans two hosts: its      *)
(* scheduler node (launch 1, host 1) and a peer (launch 2, host 2), each    *)
(* one rank, two buckets, up to two batches; one fault, loss or failed      *)
(* capture anywhere; the operator commits, rolls back or crosses a         *)
(* threshold at any time. `MC_Generation.cfg` takes one event per wake,     *)
(* `MC_GenerationWake.cfg` up to two with one batch.                       *)
EXTENDS ConvergenceWitness

Node(l, h) == [launch |-> l, host |-> h, head |-> 1, layout |-> "A", epoch |-> 1,
               scopes |-> {"model/" \o ToString(l - 1)}, gen |-> 0, shares |-> "none"]

MC_Plan == << [k |-> "apply", n |-> 1, form |-> "generation", digest |-> "target", se |-> 1,
               nodes |-> << Node(1, 1), Node(2, 2) >>, tmods |-> "m2", te |-> 0, launches |-> << >>,
               keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {},
               bystanders |-> << >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>, rhosts |-> << >>] >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (2 :> [host |-> 2, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1)
MC_Seed == (1 :> "s1")
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
