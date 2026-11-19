-------------------------- MODULE MC_PoolTrialTiers -------------------------
(* `MC_PoolTrial` with a host unit and one copy: what the target on trial  *)
(* stores, saves or restores is visible to it alone until its update is    *)
(* committed (R8). The configuration `trialtiers` of the Rust buffer      *)
(* pool's enumeration, after `MC_TrialTiers` of the suite.                 *)
EXTENDS MC_PoolTrial
(* The host unit is in the host region from the start.                    *)
MCTrialTiersInitialUnits == MCTrialInitialUnits \cup HostUnits
=============================================================================
