--------------------------- MODULE MC_RollbackEnds ---------------------------
(* `MC_Unproven`'s epoch update with nothing failing, checked for C13: once *)
(* the operator rolls the update back in its switch or its trial, the       *)
(* update leaves the rollback, under the deployment's fairness and none of  *)
(* the target's own drain (`ConvergenceLiveness`). Hazard `NoHandBack`: a   *)
(* rollback that waits for the target's drain may never end.                *)
EXTENDS MC_Unproven, ConvergenceLiveness

NoLosses == {}
=============================================================================
