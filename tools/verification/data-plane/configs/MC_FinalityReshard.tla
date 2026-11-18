------------------------ MODULE MC_FinalityReshard -------------------------
(* The configuration of MC_Reshard, with no symmetry (which liveness       *)
(* checking does not admit), under the fairness of PlaneFinality.           *)
EXTENDS PlaneFinality, PlaneInductive, TLC

CONSTANTS r1, r2, n1, d1, d2, d3, d4, h1, h2, q1, f1, a, s1, x1, x2, l1, l2

MCReplicaNode == (r1 :> n1) @@ (r2 :> n1)
MCFrameReplica == (d1 :> r1) @@ (d2 :> r1) @@ (d3 :> r2) @@ (d4 :> r2)
MCSlotNode == (h1 :> n1) @@ (h2 :> n1)
MCFull == q1 :> {f1}
MCPrefix == q1 :> (f1 :> a)
MCLast == q1 :> f1
MCSeed == (r1 :> s1) @@ (r2 :> s1)
(* l1: one rank holding both heads; l2: two ranks, one head each.           *)
MCPart == (l1 :> ((1 :> {x1, x2}) @@ (2 :> {}))) @@ (l2 :> ((1 :> {x1}) @@ (2 :> {x2})))
MCReplicaLayout == (r1 :> l2) @@ (r2 :> l1)
MCSlotLayout == (h1 :> l2) @@ (h2 :> l1)
MCRole == (r1 :> "mixed") @@ (r2 :> "mixed")


(* The proof's assumptions on the constants hold here.                      *)
ASSUME Sizes
=============================================================================
