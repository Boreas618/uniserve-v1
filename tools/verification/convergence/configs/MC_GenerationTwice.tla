------------------------- MODULE MC_GenerationTwice -------------------------
(* Two generation updates one after the other, over two replicas whose      *)
(* worlds are one engine each: launch 1 on host 1 and launch 2 on host 2.   *)
(* The first update changes the first world alone, the second both, so the  *)
(* second update switches a world the first never touched and one whose     *)
(* generation the first may have rolled back. One bucket, one batch per     *)
(* world; one fault, loss or failed capture anywhere; the operator commits, *)
(* rolls back or crosses a threshold at any time.                           *)
EXTENDS ConvergenceWitness

Node(l, h) == [launch |-> l, host |-> h, head |-> l, layout |-> "A", epoch |-> 1,
               scopes |-> {"model/0"}, gen |-> 0, shares |-> "none"]
Update(n, nodes) ==
    [k |-> "apply", n |-> n, form |-> "generation", digest |-> "target" \o ToString(n), se |-> 1,
     nodes |-> nodes, tmods |-> "m" \o ToString(n + 1), te |-> 0, launches |-> << >>,
     keeps |-> "weights", recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {},
     bystanders |-> << >>, source |-> FALSE, standbys |-> << >>, replicas |-> << >>, rhosts |-> << >>]

MC_Plan == << Update(1, << Node(1, 1) >>), Update(2, << Node(1, 1), Node(2, 2) >>) >>
MC_Info == (1 :> [host |-> 1, head |-> 1, epoch |-> 1, replica |-> 1, layout |-> "A", kind |-> "node"])
        @@ (2 :> [host |-> 2, head |-> 2, epoch |-> 1, replica |-> 2, layout |-> "A", kind |-> "node"])
MC_Recs0 == (1 :> [status |-> "serving", mods |-> "m1", prev |-> "none", gen |-> 1])
MC_Route0 == (1 :> 1) @@ (2 :> 1)
MC_Seed == (1 :> "s1")
EmptyFunction == [x \in {} |-> 0]
RetainNothing == [engines |-> << >>, epochs |-> << >>, hosts |-> << >>]
=============================================================================
