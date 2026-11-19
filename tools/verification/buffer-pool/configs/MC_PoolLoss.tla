----------------------------- MODULE MC_PoolLoss ----------------------------
(* MC_Pool over two sessions of one layout: ga of epoch e1 and gb of epoch *)
(* e2, both addressing one device memory and its one KV region, each with *)
(* a slot row and an owner, handing off between them by lend and import;   *)
(* either session's engine may be lost (`Lose`). The configuration `loss`  *)
(* of the Rust buffer pool's enumeration, after `MC_Loss` of the suite.    *)
EXTENDS MC_Pool
CONSTANTS e2, o1, o2
MCLossGroupEpoch == [g \in Groups |-> IF g = ga THEN e1 ELSE e2]
MCLossOwnerEpoch == [o \in Owners |-> IF o = o1 THEN e1 ELSE e2]
MCLossGroupMemory == [g \in Groups |-> ga]
=============================================================================
