-------------------------- MODULE MC_PoolHostParts --------------------------
(* MC_Pool over two host parts of two hosts: ga's ranks copy with part pa  *)
(* of one host, gb's with pb of the other, an owner in either group. The    *)
(* configuration `hostparts` of the Rust buffer pool's enumeration, after  *)
(* `MC_HostParts` of the suite.                                            *)
EXTENDS MC_Pool
CONSTANTS pa, pb
MCDisjointParts == [g \in Groups |-> IF g = ga THEN {pa} ELSE {pb}]
=============================================================================
