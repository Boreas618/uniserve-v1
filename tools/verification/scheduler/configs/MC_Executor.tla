----------------------------- MODULE MC_Executor -----------------------------
(* Two ranks, two positions and two units: a block released and allocated  *)
(* again to the other position while batches that read it may still run.   *)
EXTENDS ExecutorSafety, TLC
=============================================================================
