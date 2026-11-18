----------------------------- MODULE MC_Hybrid ------------------------------
(* One request of a hybrid model, which keeps a live recurrent state       *)
(* beside its pages, handed from a prefill replica to a decode replica on   *)
(* another node: its full page by every path, its tail and its live state  *)
(* pushed, read or computed by the decode, the directory reported and       *)
(* lagging, two tiering moves, evictions everywhere; one seed, no switch.   *)
EXTENDS PlaneWitness, PlaneInductive, TLC

CONSTANTS r1, r2, n1, n2, d1, d2, d3, d4, d5, d6, h1, h2, q1, f1, a, s1, x1, l1

MCReplicaNode == (r1 :> n1) @@ (r2 :> n2)
MCFrameReplica == (d1 :> r1) @@ (d2 :> r1) @@ (d5 :> r1) @@ (d3 :> r2) @@ (d4 :> r2) @@ (d6 :> r2)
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

(* The pages of one replica are interchangeable, as are host pages.         *)
Symmetry == Permutations({d1, d2, d5}) \cup Permutations({d3, d4, d6})

(* The proof's assumptions on the constants hold here.                      *)
ASSUME Sizes
=============================================================================
