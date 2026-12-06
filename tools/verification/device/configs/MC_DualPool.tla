----------------------------- MODULE MC_DualPool -----------------------------
(* Exhaustive TLC configuration for `DualPool.tla` (`Cap = 2`, `MaxSessions = 2`,
   no symmetry so both safety and liveness are checked directly). *)
EXTENDS DualPool, TLC
=============================================================================
