--------------------------- MODULE MC_EpochFaults ---------------------------
(* `MC_Epoch` with one request, one fault or loss anywhere, and host 2's     *)
(* node refusing the target's claim at any of the daemon's steps.           *)
EXTENDS MC_Epoch
=============================================================================
