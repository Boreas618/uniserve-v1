------------------------- MODULE MC_FinalitySwitch -------------------------
(* Two requests of one prefix, full pages alone, on two replicas on two     *)
(* nodes, two device pages each, while up to two role or epoch switches     *)
(* happen at any step over two seeds, with no symmetry, under the fairness  *)
(* of PlaneFinality.                                                        *)
EXTENDS PlaneFinality, PlaneInductive, TLC

CONSTANTS r1, r2, n1, n2, d1, d2, d4, d5, q1, q2, f1, a, s1, s2, x1, l1

MCReplicaNode == (r1 :> n1) @@ (r2 :> n2)
MCFrameReplica == (d1 :> r1) @@ (d2 :> r1) @@ (d4 :> r2) @@ (d5 :> r2)
MCSlotNode == [h \in {} |-> n1]
MCFull == (q1 :> {f1}) @@ (q2 :> {f1})
MCPrefix == (q1 :> (f1 :> a)) @@ (q2 :> (f1 :> a))
MCLast == (q1 :> f1) @@ (q2 :> f1)
MCSeed == (r1 :> s1) @@ (r2 :> s1)
(* One layout of one rank holding the one head: no resharding.               *)
MCPart == l1 :> (1 :> {x1})
MCReplicaLayout == [r \in DOMAIN MCReplicaNode |-> l1]
MCSlotLayout == [h \in DOMAIN MCSlotNode |-> l1]
MCRole == (r1 :> "prefill") @@ (r2 :> "decode")


(* The proof's assumptions on the constants hold here.                      *)
ASSUME Sizes
=============================================================================
