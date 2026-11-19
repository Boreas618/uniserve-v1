--------------------------- MODULE MC_FinalityRoom ---------------------------
(* Two requests of two prefixes, full pages alone, on two replicas that    *)
(* both take prefills and decodes, one device page each: a request's       *)
(* prefill can hold the only page of the other's decode replica. Under the  *)
(* fairness of PlaneFinality, with no symmetry: D8 holds since the decode   *)
(* reserves only after the prefill computed and the prefill's hold passes   *)
(* with the lend's lease; with ReserveFirst or UnleasedHold switched on,    *)
(* the two requests wait on each other forever.                             *)
EXTENDS PlaneFinality, PlaneInductive, TLC

CONSTANTS r1, r2, n1, n2, d1, d2, q1, q2, f1, a, b, s1, x1, l1

MCReplicaNode == (r1 :> n1) @@ (r2 :> n2)
MCFrameReplica == (d1 :> r1) @@ (d2 :> r2)
MCSlotNode == [h \in {} |-> n1]
MCFull == (q1 :> {f1}) @@ (q2 :> {f1})
MCPrefix == (q1 :> (f1 :> a)) @@ (q2 :> (f1 :> b))
MCLast == (q1 :> f1) @@ (q2 :> f1)
MCSeed == (r1 :> s1) @@ (r2 :> s1)
MCPart == l1 :> (1 :> {x1})
MCReplicaLayout == [r \in DOMAIN MCReplicaNode |-> l1]
MCSlotLayout == [h \in DOMAIN MCSlotNode |-> l1]
MCRole == (r1 :> "mixed") @@ (r2 :> "mixed")

ASSUME Sizes
=============================================================================
