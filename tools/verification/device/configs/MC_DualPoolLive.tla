--------------------------- MODULE MC_DualPoolLive ---------------------------
(* Un-symmetrized TLC liveness configuration for `DualPool.tla` (`Cap = 2`,
   `MaxSessions = 2`): verifies `PendingRetireCompletes` and
   `ExpandFlightCompletes` alongside all safety invariants. *)
EXTENDS DualPool, TLC
=============================================================================
