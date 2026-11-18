------------------------- MODULE MC_FinalityHybrid -------------------------
(* A hybrid model's request (a full page and its live state, no tail)      *)
(* handed between two nodes as in MC_Hybrid, two device pages per replica,  *)
(* one move, with no symmetry, under the fairness of PlaneFinality.         *)
EXTENDS PlaneFinality, PlaneInductive, TLC

CONSTANTS r1, r2, n1, n2, d1, d2, d3, d4, h1, h2, q1, f1, a, s1, x1, l1

MCReplicaNode == (r1 :> n1) @@ (r2 :> n2)
MCFrameReplica == (d1 :> r1) @@ (d2 :> r1) @@ (d3 :> r2) @@ (d4 :> r2)
MCSlotNode == (h1 :> n1) @@ (h2 :> n2)
MCFull == q1 :> {f1}
MCPrefix == q1 :> (f1 :> a)
MCLast == q1 :> f1
MCSeed == (r1 :> s1) @@ (r2 :> s1)
(* One layout of one rank holding the one head: no resharding.               *)
MCPart == l1 :> (1 :> {x1})
MCReplicaLayout == [r \in DOMAIN MCReplicaNode |-> l1]
MCSlotLayout == [h \in DOMAIN MCSlotNode |-> l1]
MCRole == (r1 :> "prefill") @@ (r2 :> "decode")


(* The proof's assumptions on the constants hold here.                      *)
ASSUME Sizes
=============================================================================
