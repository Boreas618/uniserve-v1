----------------------------- MODULE MC_CapTail -----------------------------
(* Two sessions (`e1` predecessor, `e2` successor) sharing a 3-unit device  *)
(* region with dual-arena tail reclaim (`ro` and `rw`). Checks safety       *)
(* (`ActiveWriterCapExact`, `TailReclaimSafe`), symmetry-free liveness      *)
(* (`DrainedLenderUnblocksSuccessor`), witnesses, and all four 1A-2/1A-3    *)
(* hazards.                                                                 *)
EXTENDS SharedCapTail

MCEpoch == [s \in {"e1", "e2"} |-> IF s = "e1" THEN 1 ELSE 2]
=============================================================================
