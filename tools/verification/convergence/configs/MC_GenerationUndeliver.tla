------------------------- MODULE MC_GenerationUndeliver -------------------------
(* `MC_Generation` whose world's scheduler node (launch 1) may miss a        *)
(* command: one undelivered command, fault, loss or failed capture anywhere. *)
(* A rollback that does not reach it stops it, and the rollback ends only    *)
(* once its exit is observed.                                                *)
EXTENDS MC_Generation
=============================================================================
