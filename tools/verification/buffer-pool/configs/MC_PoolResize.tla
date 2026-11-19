---------------------------- MODULE MC_PoolResize ---------------------------
(* MC_Pool over two layouts not on trial: the serving epoch e1, its group  *)
(* ga in region A of a1 and a2, and the epoch e2, its group gb in region B *)
(* of b1 and b2 over the same two chunks of device memory (a1 and b1 the   *)
(* first, a2 and b2 the second), empty at first, with its slot row sc      *)
(* outside its region at first. Units and the slot row move into and out  *)
(* of their regions by `Resize` (R10). The configuration `resize` of the   *)
(* Rust buffer pool's enumeration, after `MC_Resize` of the suite.         *)
EXTENDS MC_PoolTrial
CONSTANTS a2, b2
MCResizeUnitRegion == [u \in Units |-> IF u \in {a1, a2} THEN "A" ELSE "B"]
MCResizeUnitChunk == [u \in Units |-> IF u \in {a1, b1} THEN 1 ELSE 2]
MCResizeInitialUnits == {a1, a2, sa}
MCResizeMovable == Units \cup {sc}
=============================================================================
