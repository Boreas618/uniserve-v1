---------------------------- MODULE MC_KeptRetired ----------------------------
(* `MC_Unproven`'s epoch update whose stops of the serving engine and of the *)
(* target may end without their node reaping them, each such engine then    *)
(* running on until it exits by itself, checked for C14 under the           *)
(* deployment's fairness: the storage the update left held for an engine    *)
(* not proven ended is retired once that engine ended, whichever update is  *)
(* in flight when its exit arrives, none included (`ConvergenceLiveness`).  *)
(* No request runs: the requests' pages under a retirement are checked by  *)
(* the safety configurations (`MC_Unproven`, `MC_UnprovenTarget`,          *)
(* `MC_Lease`), whose behaviours retire the same storage. Hazard            *)
(* `DropIdleExits`: an exit taken while no update is in flight is dropped,  *)
(* and the storage stays held for good.                                     *)
EXTENDS MC_Unproven, ConvergenceLiveness

KeptLosses == {[k |-> "stop", launch |-> 1], [k |-> "stop", launch |-> 9]}
=============================================================================
