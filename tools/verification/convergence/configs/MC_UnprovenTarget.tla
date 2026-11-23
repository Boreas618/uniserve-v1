---------------------------- MODULE MC_UnprovenTarget ----------------------------
(* `MC_Unproven` whose target's stops may also end without the node reaping *)
(* it, the target serving on: a rollback awaits the target's exit or its    *)
(* revocation, which the leader completes once no replica routes to the     *)
(* target's epoch.                                                          *)
EXTENDS MC_Unproven

TargetLosses == {[k |-> "stop", launch |-> 1], [k |-> "stop", launch |-> 9]}
=============================================================================
